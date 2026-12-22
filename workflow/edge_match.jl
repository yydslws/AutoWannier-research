# Tasks 35/36/39: edge-buffered matching and the metal selection rule inside the pipeline.
#
# Julia port of tools/edge_match.py + tools/select10.py (same rules, same defaults), applied to the
# selection points of reference.json. Per k: AO and Wannier levels in [wlo - edge, whi + edge] are
# matched order-preservingly with skips on both sides; skipping an in-window level costs `skip_in`,
# a pair is allowed if both are inside and |dE| <= max_in, or it straddles ONE edge with |dE| <= edge
# (a crossing), or both are in the buffer (never scored). Unmatched in-window AO levels are true
# missing, unmatched in-window Wannier levels true spurious; crossings are reported, not penalised.
#
# Selection (`choose_metal`): RMS <= tol and no true in-window defect -> smallest NW (then RMS);
# otherwise fewest near-E_F defects, then fewest window defects, then smallest NW among those within
# tol (else lowest RMS). Acceptance (`metal_passed`): RMS <= tol and no true in-window defect.

module EdgeMatch

export match_with_edge, score_reference, metal_select_active, choose_metal, metal_passed, general_points

using Random

"""
    general_points(mesh, n; seed=20261221, periodic=[true,true,true], min_frac=0.15) -> Vector{Vector{Float64}}

`n` scattered internal selection points (task 36/39): uniform random fractional k on the periodic axes,
rejected when within `min_frac` of a build-mesh spacing of a mesh point on every periodic axis, or
when it or its time-reversal partner is within 1e-3 of an accepted point. Deterministic for a seed.
"""
function general_points(mesh, n::Int; seed::Int=20261221, periodic=[true, true, true], min_frac::Float64=0.15)
    rng = MersenneTwister(seed)
    pts = Vector{Vector{Float64}}()
    act = [Bool(periodic[a]) && Int(mesh[a]) >= 1 for a in 1:3]
    dist1(x, y) = (d = abs(x - y) % 1.0; min(d, 1.0 - d))
    tries = 0
    while length(pts) < n && tries < 100_000
        tries += 1
        k = [act[a] ? rand(rng) : 0.0 for a in 1:3]
        near_mesh = all(a -> !act[a] || abs(k[a] * mesh[a] - round(k[a] * mesh[a])) < min_frac, 1:3)
        near_mesh && continue
        dup = any(p -> all(a -> dist1(p[a], k[a]) < 1e-3, 1:3) || all(a -> dist1(p[a], -k[a]) < 1e-3, 1:3), pts)
        dup && continue
        push!(pts, k)
    end
    return pts
end

function match_with_edge(a::Vector{Float64}, w::Vector{Float64}, wlo::Float64, whi::Float64;
                         edge::Float64=0.015, max_in::Float64=0.050, skip_in::Float64=10.0)
    a = sort(filter(x -> wlo - edge <= x <= whi + edge, a))
    w = sort(filter(x -> wlo - edge <= x <= whi + edge, w))
    ain = [wlo <= x <= whi for x in a]; win = [wlo <= x <= whi for x in w]
    side(x) = x < wlo ? -1 : (x > whi ? 1 : 0)
    m, n = length(a), length(w)
    dp = fill(Inf, m + 1, n + 1); dp[1, 1] = 0.0
    mv = zeros(Int8, m + 1, n + 1)
    @inbounds for i in 0:m, j in 0:n
        (i == 0 && j == 0) && continue
        best, how = Inf, Int8(0)
        if i > 0
            c = dp[i, j+1] + (ain[i] ? skip_in : 0.0)
            c < best && ((best, how) = (c, Int8(1)))
        end
        if j > 0
            c = dp[i+1, j] + (win[j] ? skip_in : 0.0)
            c < best && ((best, how) = (c, Int8(2)))
        end
        if i > 0 && j > 0
            x, y = a[i], w[j]; d = abs(x - y); sx, sy = side(x), side(y)
            ok = (sx == 0 && sy == 0 && d <= max_in) ||
                 ((sx == 0) != (sy == 0) && sx + sy != 0 && d <= edge) || (sx != 0 && sy != 0)
            if ok
                c = dp[i, j] + d
                c < best && ((best, how) = (c, Int8(3)))
            end
        end
        dp[i+1, j+1] = best; mv[i+1, j+1] = how
    end
    pairs = Tuple{Int,Int}[]
    i, j = m, n
    while i > 0 || j > 0
        h = mv[i+1, j+1]
        if h == 3
            push!(pairs, (i, j)); i -= 1; j -= 1
        elseif h == 1
            i -= 1
        else
            j -= 1
        end
    end
    return reverse!(pairs), a, w, ain, win
end

"""Edge-buffered metrics over the selection points of a reference.json dict and the model levels."""
function score_reference(data::AbstractDict, wann_all::AbstractVector; edge::Float64=0.015,
                         max_in::Float64=0.050, local_half::Float64=0.05, return_per_k::Bool=false)
    win = data["window"]
    (isnothing(win) || !haskey(data, "ref_full")) && return nothing
    wlo, whi = Float64(win[1]), Float64(win[2])
    ef = Float64(something(get(data, "true_ef", nothing), data["ef"]))
    errs = Float64[]
    per_k = return_per_k ? Dict{String,Any}[] : nothing
    tot = Dict{String,Int}(k => 0 for k in ("true_missing", "true_spurious", "near_ef_missing", "near_ef_spurious",
                                             "cross_lo", "cross_hi", "suspect", "n_target", "deep_missing", "deep_spurious"))
    deep(x) = min(x - wlo, whi - x) > 2 * edge    # task 44: farther than twice the edge buffer from both edges
    for (ik, aoraw) in enumerate(data["ref_full"])
        ao = Float64[Float64(x) for x in aoraw]
        known = !isempty(ao) && minimum(ao) < wlo && maximum(ao) > whi
        known || (ao = filter(x -> wlo <= x <= whi, ao))
        pairs, a, w, ain, winm = match_with_edge(ao, Float64.(wann_all[ik]), wlo, whi; edge, max_in)
        pa = Set(p[1] for p in pairs); pw = Set(p[2] for p in pairs)
        for (i, j) in pairs
            (ain[i] || winm[j]) && push!(errs, (w[j] - a[i]) * 1000.0)
            if ain[i] != winm[j]
                min(a[i], w[j]) < wlo ? (tot["cross_lo"] += 1) : (tot["cross_hi"] += 1)
            end
        end
        miss = [i for i in eachindex(a) if ain[i] && !(i in pa)]
        spur = [j for j in eachindex(w) if winm[j] && !(j in pw)]
        tot["n_target"] += count(ain)
        tot["true_missing"] += length(miss); tot["true_spurious"] += length(spur)
        tot["suspect"] += min(length(miss), length(spur))
        tot["near_ef_missing"] += count(i -> abs(a[i] - ef) <= local_half, miss)
        tot["near_ef_spurious"] += count(j -> abs(w[j] - ef) <= local_half, spur)
        tot["deep_missing"] += count(i -> deep(a[i]), miss); tot["deep_spurious"] += count(j -> deep(w[j]), spur)
        if return_per_k
            ek_p = Float64[abs(w[j] - a[i]) * 1000.0 for (i, j) in pairs if (ain[i] || winm[j])]
            push!(per_k, Dict{String,Any}(
                "k_index" => ik, "true_missing" => length(miss), "true_spurious" => length(spur),
                "near_ef_missing" => count(i -> abs(a[i] - ef) <= local_half, miss),
                "near_ef_spurious" => count(j -> abs(w[j] - ef) <= local_half, spur),
                "rms_meV" => isempty(ek_p) ? 0.0 : sqrt(sum(abs2, ek_p) / length(ek_p)),
                "miss_ao_indices" => miss, "spur_wann_indices" => spur,
            ))
        end
    end
    e = isempty(errs) ? [0.0] : abs.(errs)
    out = Dict{String,Any}(k => v for (k, v) in tot)
    out["rms_meV"] = sqrt(sum(abs2, e) / length(e)); out["max_meV"] = maximum(e)
    out["edge_tol_eV"] = edge; out["max_in_eV"] = max_in
    return_per_k && (out["per_k"] = per_k)
    return out
end

"""Metal rule active: `metal_select` true, or `auto` (default) when the target window contains E_F."""
function metal_select_active(opt, win, ef)
    (opt === true || opt == "true") && return true
    (opt === false || opt == "false") && return false
    return !isnothing(win) && !isnothing(ef) && Float64(win[1]) < Float64(ef) < Float64(win[2])
end

_e(r) = get(r, "edge_match", nothing)
metal_passed(m, tol) = (e = _e(m); !isnothing(e) && e["rms_meV"] <= tol && e["true_missing"] == 0 && e["true_spurious"] == 0)

function choose_metal(results, tol::Real)
    ok = [r for r in results if !isnothing(_e(r))]
    isempty(ok) && return nothing
    nw(r) = Int(get(r, "num_wann", 0))
    clean = [r for r in ok if metal_passed(r, tol)]
    isempty(clean) || return argmin(r -> (nw(r), _e(r)["rms_meV"]), clean)
    # task 47: near-E_F, then deep-window, then all window defects (spurious and missing alike)
    dkey(r) = (_e(r)["near_ef_missing"] + _e(r)["near_ef_spurious"],
               get(_e(r), "deep_missing", 0) + get(_e(r), "deep_spurious", 0),
               _e(r)["true_missing"] + _e(r)["true_spurious"])
    best = minimum(dkey, ok)
    tied = [r for r in ok if dkey(r) == best]
    within = [r for r in tied if _e(r)["rms_meV"] <= tol]
    return isempty(within) ? argmin(r -> _e(r)["rms_meV"], tied) : argmin(r -> (nw(r), _e(r)["rms_meV"]), within)
end

end # module EdgeMatch
