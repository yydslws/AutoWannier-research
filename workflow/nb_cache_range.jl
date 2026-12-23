"""
    NBCacheRange

Task 71: lightweight cached-spectrum NB planner for `_step_kmesh_refine!`.
Reads ONLY cached eigenvalues (`energy` in `.h5`, never `vectors`) and cached Sylvester
inertia counts (`inertia_*.json`, zero fresh LU), avoiding a full `job.prepare` to pick NB.
The first `n_prescreen` (8) k-points are used strictly to prescreen; every prescreened tier
and `nb_need` are audited over ALL independent (TRS-irreducible) k-points so missing
independent-kpoint solve costs are explicitly accounted for.
"""
module NBCacheRange

using SHA, JSON, HDF5
using ..NWFeasible

export build_cache_index, irreducible_k_groups, trs_group_ids, read_cached_energies_only,
       read_cached_inertia_only, prescreen_cached_nbs, audit_cached_nb,
       cached_range_for_nb, build_cached_range_fn, plan_refined_nb_from_cache

const _K_QUANT_SCALE = Int64(10)^9
const _PIVOT_GAP_EPS = 1e-6

function _normalize_k(k)
    v = Float64.(collect(k))
    length(v) == 2 && push!(v, 0.0)
    return map(x -> (y = mod(x, 1.0); (y < 1e-12 || abs(y - 1.0) < 1e-12) ? 0.0 : y), v)
end

_k_ints(k) = (kn = _normalize_k(k); ntuple(i -> mod(round(Int64, kn[i] * _K_QUANT_SCALE), _K_QUANT_SCALE), 3))
_k_tag(k) = ((a, b, c) = _k_ints(k); "k_$(a)_$(b)_$(c)")
_trs_k(k) = _normalize_k(-Float64.(collect(k)))
_same_k(k1, k2) = _k_ints(k1) == _k_ints(k2)
_eigen_key(k, ef, nb, dense) = join(("v1", bitstring(Float64(ef)), string(nb), string(dense), bitstring.(Float64.(k))...), "-")
_legacy_eigen_path(dir, k, ef, nb, dense) = joinpath(dir, bytes2hex(sha256(_eigen_key(k, ef, nb, dense))) * ".h5")
_tagged_eigen_path(dir, kn, ef, nb, dense) = joinpath(dir, _k_tag(kn) * "__" * bytes2hex(sha256(_eigen_key(kn, ef, nb, dense)))[1:24] * ".h5")
_inertia_path(dir, kn, ef) = joinpath(dir, "inertia_" * _k_tag(kn) * "_" * bytes2hex(sha256(bitstring(Float64(ef))))[1:16] * ".json")

function _default_interior_pivot(e::AbstractVector{<:Real}, ref_shift::Real)
    isempty(e) && return nothing
    e_lo, e_hi, rs = Float64(first(e)), Float64(last(e)), Float64(ref_shift)
    if e_lo + _PIVOT_GAP_EPS < rs < e_hi - _PIVOT_GAP_EPS && minimum(x -> abs(Float64(x) - rs), e) > _PIVOT_GAP_EPS
        return rs
    end
    length(e) < 2 && return nothing
    best_gap, best_mid = 0.0, nothing
    for i in 1:(length(e) - 1)
        g = Float64(e[i + 1]) - Float64(e[i])
        g > best_gap && (best_gap = g; best_mid = 0.5 * (Float64(e[i]) + Float64(e[i + 1])))
    end
    return best_gap > 2 * _PIVOT_GAP_EPS ? best_mid : nothing
end

function _construct_mesh_kpts(mesh::AbstractVector{<:Integer})
    nx, ny, nz = Int(mesh[1]), Int(mesh[2]), Int(mesh[3])
    ks = Matrix{Float64}(undef, 3, nx * ny * nz)
    idx = 0
    for ix in 0:(nx - 1), iy in 0:(ny - 1), iz in 0:(nz - 1)
        idx += 1
        ks[1, idx] = ix / nx; ks[2, idx] = iy / ny; ks[3, idx] = iz / nz
    end
    return ks
end

"""Index `.h5` cache files in `directory` by `k_tag` prefix in one `readdir` pass."""
function build_cache_index(directory)
    idx = Dict{String,Vector{String}}()
    (isnothing(directory) || !isdir(directory)) && return idx
    for fname in readdir(directory)
        endswith(fname, ".h5") || continue
        pos = findfirst("__", fname)
        isnothing(pos) && continue
        push!(get!(idx, fname[1:(first(pos) - 1)], String[]), fname)
    end
    for v in values(idx); sort!(v); end
    return idx
end

"""Partition columns of `ks` (3 x nk) into independent k-point groups (pairing `k`/`-k` under TRS)."""
function irreducible_k_groups(ks::AbstractMatrix; trs::Bool=true)
    groups = Vector{Vector{Int}}()
    seen = Dict{NTuple{3,Int64},Int}()
    for ik in 1:size(ks, 2)
        kv = vec(ks[:, ik]); ki = _k_ints(kv)
        canon = trs ? min(ki, _k_ints(_trs_k(kv))) : ki
        gidx = get(seen, canon, 0)
        if gidx == 0
            push!(groups, Int[ik]); seen[canon] = length(groups)
        else
            push!(groups[gidx], ik)
        end
    end
    return groups
end

"""Return per-k irreducible TRS group ID vector `Vector{Int}` of length `size(ks, 2)`."""
function trs_group_ids(ks::AbstractMatrix; trs::Bool=true)
    grps = irreducible_k_groups(ks; trs=trs)
    gids = zeros(Int, size(ks, 2))
    for (gi, g) in enumerate(grps), ik in g
        gids[ik] = gi
    end
    return gids
end

function _try_slice_superset_energies(e::Vector{Float64}, ef_req::Float64, nb_req::Int; ef_cached=nothing, tol::Float64=1e-9)
    n = length(e)
    (n >= nb_req && all(isfinite, e)) || return nothing
    es = issorted(e) ? e : sort(e)
    (n == nb_req && !isnothing(ef_cached) && Float64(ef_cached) == ef_req) && return es
    ids = sort!(partialsortperm(abs.(es .- ef_req), 1:nb_req))
    r = maximum(abs.(es[ids] .- ef_req))
    return (es[1] < ef_req - r - tol && ef_req + r + tol < es[end]) ? es[ids] : nothing
end

function _read_exact_energies(path::AbstractString, nb::Int)
    isfile(path) || return nothing
    try
        return h5open(path, "r") do f
            haskey(f, "energy") || return nothing
            e = Vector{Float64}(read(f["energy"]))
            (length(e) == nb && all(isfinite, e)) ? (issorted(e) ? e : sort(e)) : nothing
        end
    catch
        return nothing
    end
end

function _find_superset_energies(dir::AbstractString, kn, ef_req::Float64, nb_req::Int, dense::Bool, index)
    tag = _k_tag(kn)
    fnames = isnothing(index) ? sort!(filter(f -> startswith(f, tag * "__") && endswith(f, ".h5"), readdir(dir))) : get(index, tag, String[])
    for fname in fnames
        hit = try
            h5open(joinpath(dir, fname), "r") do f
                cached_dense = haskey(f, "dense") ? Bool(read(f["dense"])) : false
                (dense && !cached_dense) && return nothing
                haskey(f, "energy") || return nothing
                e = Vector{Float64}(read(f["energy"]))
                ef_c = haskey(f, "ef") ? Float64(read(f["ef"])) : nothing
                _try_slice_superset_energies(e, ef_req, nb_req; ef_cached=ef_c)
            end
        catch
            nothing
        end
        isnothing(hit) || return hit
    end
    return nothing
end

"""Read ONLY cached eigenvalues (never `vectors`) matching `eigen_cache.jl` rules."""
function read_cached_energies_only(directory, k, ef::Real, nb::Int, dense::Bool=false; trs::Bool=true, index=nothing)
    (isnothing(directory) || !isdir(directory)) && return (nothing, :missing)
    kn = _normalize_k(k); ef_f = Float64(ef)
    for p in (_tagged_eigen_path(directory, kn, ef_f, nb, dense),
              _legacy_eigen_path(directory, kn, ef_f, nb, dense),
              _legacy_eigen_path(directory, k, ef_f, nb, dense))
        e = _read_exact_energies(p, nb); isnothing(e) || return (e, :exact)
    end
    has_partner = trs && !_same_k(kn, _trs_k(kn))
    if has_partner
        k_neg = _trs_k(kn)
        for p in (_tagged_eigen_path(directory, k_neg, ef_f, nb, dense), _legacy_eigen_path(directory, k_neg, ef_f, nb, dense))
            e = _read_exact_energies(p, nb); isnothing(e) || return (e, :trs)
        end
    end
    sup = _find_superset_energies(directory, kn, ef_f, nb, dense, index)
    isnothing(sup) || return (sup, :superset)
    if has_partner
        sup_neg = _find_superset_energies(directory, _trs_k(kn), ef_f, nb, dense, index)
        isnothing(sup_neg) || return (sup_neg, :superset_trs)
    end
    return (nothing, :missing)
end

function _read_inertia_file(path::AbstractString, ef::Float64)
    isfile(path) || return nothing
    try
        obj = JSON.parsefile(path)
        return Float64(obj["ef"]) == ef ? Int(obj["below"]) : nothing
    catch
        return nothing
    end
end

"""Read ONLY cached Sylvester inertia at `(k, ef)` (or `-k` under TRS); `nothing` on miss."""
function read_cached_inertia_only(directory, k, ef::Real; trs::Bool=true)
    (isnothing(directory) || !isdir(directory)) && return nothing
    kn = _normalize_k(k); ef_f = Float64(ef)
    v = _read_inertia_file(_inertia_path(directory, kn, ef_f), ef_f)
    isnothing(v) || return v
    if trs
        k_neg = _trs_k(kn)
        !_same_k(kn, k_neg) && return _read_inertia_file(_inertia_path(directory, k_neg, ef_f), ef_f)
    end
    return nothing
end

"""Fast prescreen on the first `min(nk, n_prescreen)` k-points (energy-only)."""
function prescreen_cached_nbs(directory, ks::AbstractMatrix, ef::Real, cand_nbs::AbstractVector{<:Integer};
                              dense::Bool=false, trs::Bool=true, n_prescreen::Int=8, index=nothing, energy_fn=nothing)
    n_check = min(size(ks, 2), max(1, n_prescreen))
    idx = (isnothing(energy_fn) && isnothing(index)) ? build_cache_index(directory) : index
    passed = Int[]
    for nb_raw in cand_nbs
        nb_c = Int(nb_raw); ok_all = true
        for j in 1:n_check
            kv = vec(ks[:, j])
            e = isnothing(energy_fn) ? read_cached_energies_only(directory, kv, ef, nb_c, dense; trs=trs, index=idx)[1] : energy_fn(kv, nb_c)
            if isnothing(e) || length(e) < nb_c
                ok_all = false; break
            end
        end
        ok_all && push!(passed, nb_c)
    end
    return passed
end

"""Audit ALL independent (TRS-irreducible) k-points of `ks` for `nb` (energy-only)."""
function audit_cached_nb(directory, ks::AbstractMatrix, ef::Real, nb::Int;
                         dense::Bool=false, trs::Bool=true, per_k_solve_s::Float64=NaN,
                         semicore_dropped::Int=0, index=nothing, groups=nothing, energy_fn=nothing)
    nk = size(ks, 2)
    grps = isnothing(groups) ? irreducible_k_groups(ks; trs=trs) : groups
    idx = (isnothing(energy_fn) && isnothing(index)) ? build_cache_index(directory) : index
    nb_fetch = nb + max(0, semicore_dropped)
    n_irr = length(grps); n_cached_irr = 0
    status_counts = Dict{Symbol,Int}()
    E = Vector{Union{Nothing,Vector{Float64}}}(undef, nk); fill!(E, nothing)
    for g in grps
        kv = vec(ks[:, first(g)])
        e, st = isnothing(energy_fn) ? read_cached_energies_only(directory, kv, ef, nb_fetch, dense; trs=trs, index=idx) :
                                       ((ev = energy_fn(kv, nb_fetch)); isnothing(ev) ? (nothing, :missing) : (Vector{Float64}(ev), :injected))
        status_counts[st] = get(status_counts, st, 0) + 1
        if !isnothing(e) && length(e) >= nb_fetch
            n_cached_irr += 1
            es = (semicore_dropped > 0 && length(e) > nb) ? e[(semicore_dropped + 1):min(end, semicore_dropped + nb)] :
                 (length(e) > nb ? e[1:nb] : e)
            for ik in g; E[ik] = es; end
        end
    end
    n_missing_irr = n_irr - n_cached_irr
    fully_cached = (n_missing_irr == 0)
    E_full = fully_cached ? Vector{Float64}[E[ik]::Vector{Float64} for ik in 1:nk] : nothing
    missing_cost_s = isnan(per_k_solve_s) ? NaN : n_missing_irr * per_k_solve_s
    return (; nb, nb_fetch, nk, n_irr, n_cached_irr, n_missing_irr, fully_cached, missing_cost_s, E=E_full, status_counts)
end

"""Compute real-spectrum `NWFeasible.feasible_range` from cached energies + cached inertias only."""
function cached_range_for_nb(directory, ks::AbstractMatrix, win, ef::Real, nb::Int;
                             dense::Bool=false, trs::Bool=true, semicore_dropped::Int=0,
                             per_k_solve_s::Float64=NaN, inertia_dir=directory,
                             pivot_fn::Function=_default_interior_pivot,
                             index=nothing, groups=nothing, energy_fn=nothing, inertia_fn=nothing,
                             preloaded_audit=nothing)
    isnothing(win) && return (; range=nothing, audit=nothing, offset_stats=Dict{String,Int}(), offsets_ok=false)
    aud = isnothing(preloaded_audit) ? audit_cached_nb(directory, ks, ef, nb; dense=dense, trs=trs,
            per_k_solve_s=per_k_solve_s, semicore_dropped=semicore_dropped, index=index, groups=groups, energy_fn=energy_fn) : preloaded_audit
    aud.fully_cached || return (; range=nothing, audit=aud, offset_stats=Dict{String,Int}(), offsets_ok=false)
    E = aud.E; st = Dict{String,Int}()
    read_in(kv, sh) = isnothing(inertia_fn) ? read_cached_inertia_only(inertia_dir, kv, sh; trs=trs) : inertia_fn(kv, sh)
    center_fn = (kv, ik) -> (Float64(ef), read_in(kv, Float64(ef)))
    piv_inert = (kv, piv, ik) -> (v = read_in(kv, Float64(piv)); isnothing(v) && error("inertia miss"); v)
    offs = try
        NWFeasible.global_offsets(piv_inert, E, ks, Float64(ef); pivot_fn=pivot_fn, center_fn=center_fn, stats=st)
    catch
        nothing
    end
    isnothing(offs) && return (; range=nothing, audit=aud, offset_stats=st, offsets_ok=false)
    r = NWFeasible.feasible_range(E, NWFeasible.frozen_sets(E, Float64(win[1]), Float64(win[2])), offs)
    return (; range=r, audit=aud, offset_stats=st, offsets_ok=true)
end

"""Build a memoised lightweight `range_fn(nb::Int)` closure for `NWFeasible.plan_refined_nb`."""
function build_cached_range_fn(directory, ks::AbstractMatrix, win, ef::Real;
                               dense::Bool=false, trs::Bool=true, semicore_dropped::Int=0,
                               per_k_solve_s::Float64=NaN, inertia_dir=directory,
                               pivot_fn::Function=_default_interior_pivot,
                               index=nothing, groups=nothing, energy_fn=nothing, inertia_fn=nothing,
                               audit_store::Union{Nothing,Dict{Int,Any}}=nothing)
    idx = (isnothing(energy_fn) && isnothing(index)) ? build_cache_index(directory) : index
    grps = isnothing(groups) ? irreducible_k_groups(ks; trs=trs) : groups
    memo = Dict{Int,Any}()
    return function (nb::Int)
        haskey(memo, nb) && return memo[nb]
        res = cached_range_for_nb(directory, ks, win, ef, nb; dense=dense, trs=trs, semicore_dropped=semicore_dropped,
                                  per_k_solve_s=per_k_solve_s, inertia_dir=inertia_dir, pivot_fn=pivot_fn,
                                  index=idx, groups=grps, energy_fn=energy_fn, inertia_fn=inertia_fn)
        !isnothing(audit_store) && (audit_store[nb] = res)
        memo[nb] = res.range
        return res.range
    end
end

"""Task 71 one-call NB planner for `_step_kmesh_refine!`: 8-pt prescreen -> full independent-kpoint
audit & missing-cost accounting -> real-spectrum `NWFeasible.plan_refined_nb(...; range_fn)`."""
function plan_refined_nb_from_cache(
    old_nb::Int, r_old, nw_seed::Int, s1_ref::Int, n_ao_cap::Int,
    directory, next_mesh::AbstractVector{<:Integer}, win, ef::Real;
    margin::Int=8, q::Int=8, max_grow::Int=32, max_grow_scan::Int=48,
    dense::Bool=false, trs::Bool=true, semicore_dropped::Int=0,
    min_starts::Int=12, check_step_admissible::Bool=true, n_prescreen::Int=8,
    per_k_solve_s::Float64=NaN, inertia_dir=directory,
    ks_next::Union{Nothing,AbstractMatrix}=nothing,
    pivot_fn::Function=_default_interior_pivot, energy_fn=nothing, inertia_fn=nothing,
)
    t0 = time()
    raw = q * cld(s1_ref + (old_nb - r_old.nw_hi) + margin, q)
    lo_nb = min(n_ao_cap, nw_seed + q)
    hi_nb = min(n_ao_cap, max(old_nb, old_nb + max_grow))
    nb_need = clamp(raw, lo_nb, hi_nb)
    ks = isnothing(ks_next) ? _construct_mesh_kpts(next_mesh) : ks_next
    grps = irreducible_k_groups(ks; trs=trs); n_irr = length(grps)

    if isnothing(energy_fn) && (isnothing(directory) || !isdir(directory))
        c = isnan(per_k_solve_s) ? NaN : n_irr * per_k_solve_s
        return (; nb=nb_need, nb_need, n_irr, prescreened_nbs=Int[], fully_cached_nbs=Int[],
                  chosen_missing_irr=n_irr, nb_need_missing_irr=n_irr, avoided_solve_irr=0,
                  chosen_missing_cost_s=c, nb_need_missing_cost_s=c, saved_solve_cost_s=isnan(per_k_solve_s) ? NaN : 0.0,
                  chosen_range=nothing, audits=Dict{Int,Any}(), elapsed_s=round(time() - t0; digits=3))
    end

    idx = isnothing(energy_fn) ? build_cache_index(directory) : nothing
    cand_nbs = collect(min(old_nb, lo_nb):q:min(n_ao_cap, max(hi_nb, old_nb + max_grow_scan)))
    nb_need in cand_nbs || sort!(push!(cand_nbs, nb_need))

    pre_ok = Set(prescreen_cached_nbs(directory, ks, ef, [nb_c + max(0, semicore_dropped) for nb_c in cand_nbs];
                                      dense=dense, trs=trs, n_prescreen=n_prescreen, index=idx, energy_fn=energy_fn))
    prescreened_nbs = [nb_c for nb_c in cand_nbs if (nb_c + max(0, semicore_dropped)) in pre_ok]

    audits = Dict{Int,Any}(); fully_cached_nbs = Int[]
    for nb_c in sort!(unique(vcat(prescreened_nbs, Int[nb_need])))
        aud = audit_cached_nb(directory, ks, ef, nb_c; dense=dense, trs=trs, per_k_solve_s=per_k_solve_s,
                              semicore_dropped=semicore_dropped, index=idx, groups=grps, energy_fn=energy_fn)
        audits[nb_c] = aud
        aud.fully_cached && push!(fully_cached_nbs, nb_c)
    end

    range_memo = Dict{Int,Any}()
    function range_fn(nb_c::Int)
        haskey(range_memo, nb_c) && return range_memo[nb_c]
        aud = get(audits, nb_c, nothing)
        (isnothing(aud) || !aud.fully_cached) && return nothing
        res = cached_range_for_nb(directory, ks, win, ef, nb_c; dense=dense, trs=trs, semicore_dropped=semicore_dropped,
                                  per_k_solve_s=per_k_solve_s, inertia_dir=inertia_dir, pivot_fn=pivot_fn,
                                  index=idx, groups=grps, inertia_fn=inertia_fn, preloaded_audit=aud)
        range_memo[nb_c] = res.range
        return res.range
    end

    chosen_nb = NWFeasible.plan_refined_nb(old_nb, r_old, nw_seed, s1_ref, n_ao_cap;
        margin=margin, q=q, max_grow=max_grow, existing_nbs=fully_cached_nbs,
        range_fn=range_fn, min_starts=min_starts, check_step_admissible=check_step_admissible)

    chosen_miss = haskey(audits, chosen_nb) ? audits[chosen_nb].n_missing_irr : n_irr
    if chosen_miss > 0
        for nb_c in sort!(filter(x -> nb_need <= x <= hi_nb, collect(keys(audits))))
            if audits[nb_c].n_missing_irr < chosen_miss
                chosen_nb = nb_c; chosen_miss = audits[nb_c].n_missing_irr
            end
        end
    end

    need_miss = haskey(audits, nb_need) ? audits[nb_need].n_missing_irr : n_irr
    avoided = max(0, need_miss - chosen_miss)
    chosen_range = get(range_memo, chosen_nb, nothing)
    (isnothing(chosen_range) && chosen_miss == 0 && !isnothing(win)) && (chosen_range = range_fn(chosen_nb))

    return (; nb=chosen_nb, nb_need, n_irr, prescreened_nbs, fully_cached_nbs,
              chosen_missing_irr=chosen_miss, nb_need_missing_irr=need_miss, avoided_solve_irr=avoided,
              chosen_missing_cost_s=isnan(per_k_solve_s) ? NaN : chosen_miss * per_k_solve_s,
              nb_need_missing_cost_s=isnan(per_k_solve_s) ? NaN : need_miss * per_k_solve_s,
              saved_solve_cost_s=isnan(per_k_solve_s) ? NaN : avoided * per_k_solve_s,
              chosen_range, audits, elapsed_s=round(time() - t0; digits=3))
end

end # module NBCacheRange
