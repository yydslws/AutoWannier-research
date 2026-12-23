# Tasks 35/36/39/101/104: edge-buffered matching with full-spectrum index tracking,
# decoupled E_F-crossing vs entangled-band predicates, and metal selection rule.

module EdgeMatch

export match_with_edge, match_with_edge_indexed, score_reference,
       metal_select_active, window_crosses_ef, target_bands_entangled, is_window_entangled_in_E,
       choose_metal, metal_passed, general_points

using Random

"""
    general_points(mesh, n; seed=20261221, periodic=[true,true,true], min_frac=0.15) -> Vector{Vector{Float64}}

`n` scattered internal selection points: uniform random fractional k on the periodic axes,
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

"""
    match_with_edge_indexed(a, w, wlo, whi; edge=0.015, max_in=0.050, skip_in=10.0)

Task 101: Preserves original full-spectrum column indices on BOTH AO (`a`) and Ritz/Wannier (`w`)
sides before window filtering and sorting (tie-breaking by original column index so degenerate
multiplicities are preserved without reverse energy lookup). Returns local AND full-spectrum indices.
"""
function match_with_edge_indexed(
    a_in::AbstractVector{<:Real}, w_in::AbstractVector{<:Real},
    wlo::Float64, whi::Float64;
    edge::Float64=0.015, max_in::Float64=0.050, skip_in::Float64=10.0,
)
    a_orig = Int[i for i in eachindex(a_in) if (wlo - edge <= Float64(a_in[i]) <= whi + edge)]
    sort!(a_orig; by=i -> (Float64(a_in[i]), i))
    w_orig = Int[j for j in eachindex(w_in) if (wlo - edge <= Float64(w_in[j]) <= whi + edge)]
    sort!(w_orig; by=j -> (Float64(w_in[j]), j))
    a = Float64[Float64(a_in[i]) for i in a_orig]
    w = Float64[Float64(w_in[j]) for j in w_orig]
    ain = Bool[wlo <= x <= whi for x in a]
    win = Bool[wlo <= x <= whi for x in w]
    side(x) = x < wlo ? -1 : (x > whi ? 1 : 0)
    m, n = length(a), length(w)
    dp = fill(Inf, m + 1, n + 1); dp[1, 1] = 0.0
    mv = zeros(Int8, m + 1, n + 1)
    @inbounds for i in 0:m, j in 0:n
        (i == 0 && j == 0) && continue
        best, how = Inf, Int8(0)
        if i > 0
            c = dp[i, j + 1] + (ain[i] ? skip_in : 0.0)
            c < best && ((best, how) = (c, Int8(1)))
        end
        if j > 0
            c = dp[i + 1, j] + (win[j] ? skip_in : 0.0)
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
        dp[i + 1, j + 1] = best; mv[i + 1, j + 1] = how
    end
    pairs = Tuple{Int,Int}[]
    i, j = m, n
    while i > 0 || j > 0
        h = mv[i + 1, j + 1]
        if h == 3
            push!(pairs, (i, j)); i -= 1; j -= 1
        elseif h == 1
            i -= 1
        else
            j -= 1
        end
    end
    reverse!(pairs)
    pa = Set(p[1] for p in pairs); pw = Set(p[2] for p in pairs)
    miss_local = Int[ii for ii in eachindex(a) if ain[ii] && !(ii in pa)]
    spur_local = Int[jj for jj in eachindex(w) if win[jj] && !(jj in pw)]
    miss_full = Int[a_orig[ii] for ii in miss_local]
    spur_full = Int[w_orig[jj] for jj in spur_local]
    pairs_full = Tuple{Int,Int}[(a_orig[p[1]], w_orig[p[2]]) for p in pairs]
    return (; pairs, a, w, ain, win, a_orig_idx=a_orig, w_orig_idx=w_orig,
              pairs_full, miss_local, spur_local, miss_full, spur_full)
end

function match_with_edge(a::Vector{Float64}, w::Vector{Float64}, wlo::Float64, whi::Float64;
                         edge::Float64=0.015, max_in::Float64=0.050, skip_in::Float64=10.0)
    r = match_with_edge_indexed(a, w, wlo, whi; edge=edge, max_in=max_in, skip_in=skip_in)
    return r.pairs, r.a, r.w, r.ain, r.win
end

"""Edge-buffered metrics over the selection points of a reference.json dict and the model levels.
When `return_per_k=true`, `miss_ao_indices` and `spur_wann_indices` are mapped back to original
full-spectrum column indices on BOTH AO and Wannier sides (Task 101)."""
function score_reference(data::AbstractDict, wann_all::AbstractVector; edge::Float64=0.015,
                         max_in::Float64=0.050, local_half::Float64=0.05, return_per_k::Bool=false)
    win = data["window"]
    (isnothing(win) || !haskey(data, "ref_full")) && return nothing
    wlo, whi = Float64(win[1]), Float64(win[2])
    ef = Float64(something(get(data, "true_ef", nothing), data["ef"]))
    errs = Float64[]
    per_k = return_per_k ? Dict{String,Any}[] : nothing
    tot = Dict{String,Int}(k => 0 for k in ("true_missing", "true_spurious", "near_ef_missing", "near_ef_spurious",
                                             "cross_lo", "cross_hi", "suspect", "n_target", "deep_missing", "deep_spurious",
                                             "deep_only_missing", "deep_only_spurious", "edge_only_missing", "edge_only_spurious"))
    deep(x) = min(x - wlo, whi - x) > 2 * edge
    for (ik, aoraw) in enumerate(data["ref_full"])
        ao_raw_f = Float64[Float64(x) for x in aoraw]
        known = !isempty(ao_raw_f) && minimum(ao_raw_f) < wlo && maximum(ao_raw_f) > whi
        # Keep original AO indices even if `known` restricts AO to in-window only
        ao_keep = known ? collect(eachindex(ao_raw_f)) : Int[i for i in eachindex(ao_raw_f) if wlo <= ao_raw_f[i] <= whi]
        ao_sub = Float64[ao_raw_f[i] for i in ao_keep]
        w_raw_f = Float64.(wann_all[ik])
        res = match_with_edge_indexed(ao_sub, w_raw_f, wlo, whi; edge=edge, max_in=max_in)
        pairs, a, w, ain, winm = res.pairs, res.a, res.w, res.ain, res.win
        for (i, j) in pairs
            (ain[i] || winm[j]) && push!(errs, (w[j] - a[i]) * 1000.0)
            if ain[i] != winm[j]
                min(a[i], w[j]) < wlo ? (tot["cross_lo"] += 1) : (tot["cross_hi"] += 1)
            end
        end
        miss = res.miss_local; spur = res.spur_local
        miss_full_ao = Int[ao_keep[i] for i in res.miss_full]
        spur_full_w = res.spur_full
        pairs_full_mapped = Tuple{Int,Int}[(ao_keep[p[1]], p[2]) for p in res.pairs_full]
        tot["n_target"] += count(ain)
        tot["true_missing"] += length(miss); tot["true_spurious"] += length(spur)
        tot["suspect"] += min(length(miss), length(spur))
        tot["near_ef_missing"] += count(i -> abs(a[i] - ef) <= local_half, miss)
        tot["near_ef_spurious"] += count(j -> abs(w[j] - ef) <= local_half, spur)
        tot["deep_missing"] += count(i -> deep(a[i]), miss); tot["deep_spurious"] += count(j -> deep(w[j]), spur)
        tot["deep_only_missing"] += count(i -> abs(a[i] - ef) > local_half && deep(a[i]), miss)
        tot["deep_only_spurious"] += count(j -> abs(w[j] - ef) > local_half && deep(w[j]), spur)
        tot["edge_only_missing"] += count(i -> abs(a[i] - ef) > local_half && !deep(a[i]), miss)
        tot["edge_only_spurious"] += count(j -> abs(w[j] - ef) > local_half && !deep(w[j]), spur)
        if return_per_k
            ek_p = Float64[abs(w[j] - a[i]) * 1000.0 for (i, j) in pairs if (ain[i] || winm[j])]
            push!(per_k, Dict{String,Any}(
                "k_index" => ik, "true_missing" => length(miss), "true_spurious" => length(spur),
                "near_ef_missing" => count(i -> abs(a[i] - ef) <= local_half, miss),
                "near_ef_spurious" => count(j -> abs(w[j] - ef) <= local_half, spur),
                "deep_missing" => count(i -> deep(a[i]), miss),
                "deep_spurious" => count(j -> deep(w[j]), spur),
                "rms_meV" => isempty(ek_p) ? 0.0 : sqrt(sum(abs2, ek_p) / length(ek_p)),
                "miss_ao_indices" => miss_full_ao,
                "spur_wann_indices" => spur_full_w,
                "miss_ao_local_indices" => miss,
                "spur_wann_local_indices" => spur,
                "matched_pairs_full" => pairs_full_mapped,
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

"""Task 104: Separate predicate for whether the target energy window strictly crosses E_F."""
function window_crosses_ef(win, ef)
    return !isnothing(win) && !isnothing(ef) && Float64(win[1]) < Float64(ef) < Float64(win[2])
end

"""Task 104/110.1: Gap-aware entanglement check separating undetermined boundary gaps from confirmed
isolation. Returns `true` when band counts vary across k, span exceeds max count, or both window
boundaries are explicitly confirmed gapless (`lo_gap == false && hi_gap == false`). When gap info
is missing (`nothing`), returns `false` if counts are uniform & span==nf_max (caller should probe
boundary gaps or use `entanglement_status` for tri-state `:entangled/:isolated/:undetermined`)."""
function target_bands_entangled(
    nf_min::Int, nf_max::Int, n_span::Int;
    lo_gap::Union{Nothing,Bool}=nothing, hi_gap::Union{Nothing,Bool}=nothing,
)
    nf_max <= 0 && return false
    (nf_min != nf_max || n_span > nf_max) && return true
    (lo_gap === false && hi_gap === false) && return true
    return false
end

function entanglement_status(
    nf_min::Int, nf_max::Int, n_span::Int;
    lo_gap::Union{Nothing,Bool}=nothing, hi_gap::Union{Nothing,Bool}=nothing,
)
    nf_max <= 0 && return :isolated
    (nf_min != nf_max || n_span > nf_max) && return :entangled
    (lo_gap === true || hi_gap === true) && return :isolated
    (lo_gap === false && hi_gap === false) && return :entangled
    return :undetermined
end

"""Task 104: Detect directly from computed `E` whether bands inside `win` are entangled
(varying band count across k, or no gap isolating the window on either side)."""
function is_window_entangled_in_E(E::AbstractVector, win; gap_tol_eV::Float64=0.05)
    (isnothing(win) || isempty(E)) && return false
    wlo, whi = Float64(win[1]), Float64(win[2])
    nfk = Int[count(x -> wlo <= Float64(x) <= whi, e) for e in E]
    nf_max = maximum(nfk); nf_min = minimum(nfk)
    nf_max <= 0 && return false
    nf_min != nf_max && return true
    has_near_lo = any(e -> any(x -> (wlo - gap_tol_eV) <= Float64(x) < wlo, e), E)
    has_near_hi = any(e -> any(x -> whi < Float64(x) <= (whi + gap_tol_eV), e), E)
    return has_near_lo && has_near_hi
end

"""Metal/entangled-window selection rule active: `metal_select` true, or `auto` when the window
crosses E_F OR target bands are explicitly detected as entangled (Task 104)."""
function metal_select_active(opt, win, ef; entangled::Bool=false)
    (opt === true || opt == "true") && return true
    (opt === false || opt == "false") && return false
    return window_crosses_ef(win, ef) || entangled
end

_e(r) = get(r, "edge_match", nothing)
metal_passed(m, tol) = (e = _e(m); !isnothing(e) && e["rms_meV"] <= tol && e["true_missing"] == 0 && e["true_spurious"] == 0)

function choose_metal(
    results, tol::Real;
    purpose::AbstractString="full_window",
    Q_query::Union{Nothing,Real}=nothing,
    preferred_winner=nothing,
)
    ok = [r for r in results if !isnothing(_e(r))]
    isempty(ok) && return nothing
    nw(r) = Int(get(r, "num_wann", 0))
    p_low = lowercase(String(purpose))
    q_pos = !isnothing(Q_query) && Float64(Q_query) > 0.0
    function _cost_val(r)
        rem_b = Float64(get(r, "rem_build_s", NaN))
        q_spk = Float64(get(r, "query_s_per_k_eff", get(r, "query_s_per_k", NaN)))
        if isfinite(rem_b)
            if q_pos
                if isfinite(q_spk)
                    return (0, rem_b + Float64(Q_query) * q_spk, _e(r)["rms_meV"], nw(r))
                else
                    return (1, rem_b, _e(r)["rms_meV"], nw(r))
                end
            end
            return (0, rem_b, _e(r)["rms_meV"], nw(r))
        end
        return (2, Float64(nw(r)), _e(r)["rms_meV"], nw(r))
    end
    function _pick_qualified(pool)
        # Task 117: preferred_winner only takes precedence when it is in the same-purpose qualified
        # pool AND no competing qualified model has a strictly lower comparable total cost.
        best_c = argmin(_cost_val, pool)
        if !isnothing(preferred_winner) && any(r -> r === preferred_winner, pool)
            kp = _cost_val(preferred_winner); kb = _cost_val(best_c)
            if kp[1] == kb[1] && kp[2] <= kb[2] + 1e-6
                return preferred_winner
            elseif kp[1] == 2 && kb[1] == 2
                return preferred_winner
            end
        end
        return best_c
    end
    clean = [r for r in ok if metal_passed(r, tol)]
    if !(p_low in ("full_window", "strict"))
        path_ok = [r for r in ok if (_e(r)["rms_meV"] <= tol &&
            (_e(r)["near_ef_missing"] + _e(r)["near_ef_spurious"]) == 0 &&
            (get(_e(r), "deep_only_missing", get(_e(r), "deep_missing", 0)) +
             get(_e(r), "deep_only_spurious", get(_e(r), "deep_spurious", 0))) == 0 &&
            (_e(r)["true_missing"] + _e(r)["true_spurious"]) <= 2)]
        isempty(path_ok) || return _pick_qualified(path_ok)
    end
    isempty(clean) || return _pick_qualified(clean)
    if !isnothing(preferred_winner) && any(r -> r === preferred_winner, ok)
        return preferred_winner
    end
    dkey(r) = (_e(r)["near_ef_missing"] + _e(r)["near_ef_spurious"],
               get(_e(r), "deep_only_missing", get(_e(r), "deep_missing", 0)) + get(_e(r), "deep_only_spurious", get(_e(r), "deep_spurious", 0)),
               _e(r)["true_missing"] + _e(r)["true_spurious"])
    best = minimum(dkey, ok)
    tied = [r for r in ok if dkey(r) == best]
    within = [r for r in tied if _e(r)["rms_meV"] <= tol]
    return isempty(within) ? argmin(r -> _e(r)["rms_meV"], tied) : argmin(_cost_val, within)
end

end # module EdgeMatch
