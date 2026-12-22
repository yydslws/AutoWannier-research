"""
    NWFeasible

Tasks 40-42 (metal automatic parameter choice). One AO data set at one mesh supports a closed range of
Wannier dimensions for the global-index-consistent Split pools; this module computes that range once
per data set and derives from it the NW candidates, the NB actually needed, and the mesh point cap.

For every construction point k let the solved global band range be [a_k, d_k] and the frozen set be
[b_k, c_k] (closed, global indices). With A = max a_k, D = min d_k (intersection of all outer spectra)
and B = min b_k, C = max c_k (envelope of all frozen sets), a constant global slice of width NW exists
iff A <= B, C <= D and C-B+1 <= NW <= D-A+1; its start may lie in [max(A, C-NW+1), min(B, D-NW+1)].
This is the same condition as SubspacePolicy.compute_index_consistent_split_pools, evaluated once.
"""
module NWFeasible

export frozen_sets, global_offsets, feasible_range, start_range, start_count, admissible,
       metal_initial_candidates, metal_escalation, nb_for_target, nb_from_probe, mesh_point_cap,
       range_for_data, nw_step_weak, probe_nb_estimate, cached_offsets, store_offsets!, offset_from_center,
       cached_nb_feasible

_ceil_q(x, q) = q * cld(Int(ceil(x)), q)
_floor_q(x, q) = q * fld(Int(floor(x)), q)
_even_down(w) = iseven(w) ? w : w - 1

# Task 44: the global offsets of one AO data set are computed once per process and reused by every
# candidate built on it (the per-candidate code re-ran 64 FP64 inertias, ~20 min per Cu6 candidate).
const OFFSETS = Dict{UInt64,Vector{Int}}()
_offkey(E, ef) = hash((Float64(ef), length(E), map(hash, E)))
const OFFSETS_LOCK = ReentrantLock()   # candidates of dense cells are built on threads
cached_offsets(E, ef) = lock(() -> get(OFFSETS, _offkey(E, ef), nothing), OFFSETS_LOCK)
store_offsets!(E, ef, offs) = lock(() -> (OFFSETS[_offkey(E, ef)] = Vector{Int}(offs); offs), OFFSETS_LOCK)

const _CENTER_EPS = 1e-6   # same guard as WindowBracket._PIVOT_GAP_EPS

"""
    offset_from_center(ek, c, n_c) -> Int or nothing

Task 49. `n_c` = number of states below the AO solve centre `c` (the FP64 solve stores it in the eigen
cache for free). The solved spectrum `ek` holds the bands nearest `c` and is complete over its span, so
the offset of local band 1 is `n_c - #(ek < c)` whatever pivot a fresh count would use. Valid only when
`c` lies strictly inside the span and away from every level; `nothing` otherwise (or when `n_c` is missing).
"""
function offset_from_center(ek, c::Real, n_c)
    (isnothing(n_c) || isempty(ek)) && return nothing
    cf = Float64(c)
    lo, hi = Float64(minimum(ek)), Float64(maximum(ek))
    (lo + _CENTER_EPS < cf < hi - _CENTER_EPS && minimum(x -> abs(Float64(x) - cf), ek) > _CENTER_EPS) || return nothing
    return Int(n_c) - count(<(cf), ek)
end

"""Frozen set per k: local indices of `E[k]` inside the closed energy interval [lo, hi]."""
frozen_sets(E, lo::Real, hi::Real) = [findall(x -> lo <= x <= hi, e) for e in E]

"""
    global_offsets(inertia_fn, E, ks, ef; pivot_fn) -> Vector{Int}

Global index offset of local band 1 at every k: `inertia_fn(kvec, pivot, ik)` returns the number of
states below `pivot = pivot_fn(E[k], ef)` (Sylvester inertia, normally served from the eigen cache).
Same rule as the per-candidate code in fewband.jl `construct`. Throws if any inertia is unavailable.
"""
function global_offsets(inertia_fn::Function, E, ks::AbstractMatrix, ef::Real; pivot_fn::Function,
                        center_fn=nothing, stats=nothing)
    offs = Vector{Int}(undef, length(E))
    for ik in eachindex(E)
        ek = E[ik]
        if !isnothing(center_fn)   # task 49: a stored count at the solve centre needs no new factorisation
            cc = center_fn(ks[:, ik], ik)
            o = isnothing(cc) ? nothing : offset_from_center(ek, cc[1], cc[2])
            if !isnothing(o)
                offs[ik] = o
                isnothing(stats) || (stats["center"] = get(stats, "center", 0) + 1)
                continue
            end
        end
        isnothing(stats) || (stats["pivot"] = get(stats, "pivot", 0) + 1)
        piv = pivot_fn(ek, ef)
        p = isnothing(piv) ? Float64(ef) : Float64(piv)
        offs[ik] = Int(inertia_fn(ks[:, ik], p, ik)) - count(<(p), ek)
    end
    return offs
end

"""
    feasible_range(E, frz, offs) -> NamedTuple or nothing

Returns `(; ok, A, B, C, D, nw_lo, nw_hi, lo_short, hi_short, nk)`. `lo_short` lists `(k, n)` where
the outer spectrum at k starts `n` bands above the frozen envelope bottom B (k lacks bands below);
`hi_short` lists `(k, n)` where it ends `n` bands below the envelope top C. `nothing` if any frozen set
is empty or non-contiguous (global offsets cannot be used then).
"""
function feasible_range(E, frz, offs)
    nk = length(E)
    (nk == 0 || length(frz) != nk || length(offs) != nk) && return nothing
    a = Vector{Int}(undef, nk); d = similar(a); b = similar(a); c = similar(a)
    for k in 1:nk
        f = frz[k]
        isempty(f) && return nothing
        f1, f2 = Int(first(f)), Int(last(f))
        f2 - f1 + 1 == length(f) || return nothing
        o = Int(offs[k])
        a[k] = o + 1
        d[k] = o + length(E[k])
        b[k] = o + f1
        c[k] = o + f2
    end
    A, D, B, C = maximum(a), minimum(d), minimum(b), maximum(c)
    lo_short = [(k, a[k] - B) for k in 1:nk if a[k] > B]
    hi_short = [(k, C - d[k]) for k in 1:nk if d[k] < C]
    return (; ok=(A <= B && C <= D), A, B, C, D, nw_lo=C - B + 1, nw_hi=D - A + 1, lo_short, hi_short, nk, offsets=Int.(offs))
end

"""Allowed start indices of the global slice for `nw` (empty when lo > hi)."""
start_range(r, nw::Integer) = (max(r.A, r.C - nw + 1), min(r.B, r.D - nw + 1))

"""Number of legal global slice starting points for `nw` (0 when `r` is invalid or infeasible)."""
function start_count(r, nw::Integer)
    (!isnothing(r) && r.ok) || return 0
    lo, hi = start_range(r, nw)
    return max(0, hi - lo + 1)
end

admissible(r, nw::Integer) = !isnothing(r) && r.ok && r.nw_lo <= nw <= r.nw_hi

_upper(r; spinful::Bool=false) = spinful ? _even_down(r.nw_hi) : r.nw_hi

"""
    metal_initial_candidates(nf, min_nw, r; spinful=false) -> Vector{Int}

The existing 3D-metal physical heuristic (FewbandLib.num_wann_candidates, metal_3d branch) without its
NB-tied caps (0.80*NB, NB-32): the three NWs are projected into the feasible range instead.
"""
function metal_initial_candidates(nf::Int, min_nw::Int, r; spinful::Bool=false)
    hi = _upper(r; spinful)
    lo = max(r.nw_lo, nf)
    init = clamp(max(ceil(Int, 2.0 * nf), ceil(Int, 1.35 * max(min_nw, nf))), 64, 224)
    raw = Int[init, max(init + 32, 3 * nf), max(init + 48, 3 * nf + 32, 192)]
    out = Int[]
    for w in raw
        w = clamp(w, lo, hi)
        spinful && isodd(w) && (w = w + 1 <= hi ? w + 1 : w - 1)
        w in out || push!(out, w)
    end
    return out
end

"""
    metal_escalation(tested, r; frac=0.05, quantum=8, spinful=false, max_steps=2, margin=8)

Small NW step inside the feasible range: the first candidate is `cur*(1+frac)` rounded up to a multiple
of `quantum` (at least `cur + quantum`), the second the feasible upper end. Candidates are run one by
one by the caller (stop at the first good model). When even the first step does not fit,
`needs_nb_expand` is true and `nb_needed` is the NB that makes it fit (same shape as
DiagnosticRouter.propose_nw_escalation plus `nb_needed`, `range`).
"""
function metal_escalation(tested::AbstractVector{<:Integer}, r; nb::Int=0, frac::Float64=0.05,
                          quantum::Int=8, spinful::Bool=false, max_steps::Int=2, margin::Int=8,
                          skip_small_step::Bool=false)
    hi = _upper(r; spinful)
    cur = isempty(tested) ? r.nw_lo : maximum(Int, tested)
    s1 = max(cur + quantum, _ceil_q(cur * (1 + frac), quantum))
    spinful && isodd(s1) && (s1 += 1)
    top = _floor_q(hi, quantum) > s1 ? _floor_q(hi, quantum) : hi
    spinful && isodd(top) && (top -= 1)
    cands = Int[]
    order = (skip_small_step && cur < top <= hi && !(top in tested)) ? (top,) : (s1, top)
    for w in order
        cur < w <= hi && !(w in tested) && !(w in cands) && push!(cands, w)
    end
    if isempty(cands) && cur < hi && !(hi in tested)
        push!(cands, hi)        # less than one quantum left: the upper end itself
    end
    cands = cands[1:min(max_steps, length(cands))]
    needs = s1 > hi
    nb_need = (needs && nb > 0) ? nb_for_target(r, nb, s1; margin=margin, quantum=quantum) : nb
    return (; candidates=cands, needs_nb_expand=needs, desired_nw=s1, headroom=hi, nb_needed=nb_need, range=r)
end

"""
    nb_for_target(r, nb, nw_target; margin=8, quantum=8) -> Int

NB needed on the same k set so that `nw_target` becomes admissible, for a solver that takes the `nb`
states nearest a fixed centre (roughly symmetric in index): a one-sided shortage of n bands costs about
2n more bands in total, a too-narrow intersection costs `nw_target - nw_hi`. Never below the current
need: returns `nb` unchanged when `nw_target` already fits.
"""
function nb_for_target(r, nb::Int, nw_target::Int; margin::Int=8, quantum::Int=8)
    admissible(r, nw_target) && return nb
    side = 2 * max(0, r.A - r.B, r.C - r.D)
    width = max(0, nw_target - r.nw_hi)
    need = nb + max(side, width) + margin
    return _ceil_q(need, quantum)
end

"""
    nb_from_probe(c, nlo, nhi, nw_target; margin=nothing, quantum=8) -> NamedTuple

Initial NB from a few probe points before any full-mesh solve. Per probe k: `c[k]` states below the
solver centre, `nlo[k]` below the window bottom, `nhi[k]` up to the window top. Modelling the solver's
`nb` nearest states as the index slab [c-nb/2+1, c+nb/2]: A <= B needs nb >= 2(max c - min nlo),
C <= D needs nb >= 2(max nhi - min c), NW range width needs nb >= nw_target + (max c - min c).
The spread of c already enters the width term; the margin is a fixed 8 (task 45: the three probes
overestimated the full-mesh spread in both metals, Cu4 34 vs 12 and Al5 27 vs 20, and a margin of
max(8, spread) gave Cu4 NB280 where NB256 was already complete).
"""
function nb_from_probe(c::AbstractVector{<:Integer}, nlo::AbstractVector{<:Integer},
                       nhi::AbstractVector{<:Integer}, nw_target::Int; margin=nothing, quantum::Int=8)
    spread = maximum(c) - minimum(c)
    lo_need = 2 * (maximum(c) - minimum(nlo))
    hi_need = 2 * (maximum(nhi) - minimum(c))
    w_need = nw_target + spread
    m = isnothing(margin) ? 8 : Int(margin)
    nb = _ceil_q(max(lo_need, hi_need, w_need) + m, quantum)
    return (; nb, spread, lo_need, hi_need, w_need, margin=m)
end

"""
    mesh_point_cap(mesh, n_ao, nb, lu_mem_gb, ram_budget_gb; trs=true, k_workers=1) -> NamedTuple

Resource check for a refined mesh, replacing the fixed 64/36-point caps of the sparse branches when
the job fits: irreducible points (TRS halves the mesh), concurrent LU factorisations, and resident
eigenvectors + neighbour overlaps (complex double). `fits` when at most 60 % of the RAM budget is used
with `workers` concurrent LUs (reduced to 1 before giving up).
"""
function mesh_point_cap(mesh::AbstractVector{<:Integer}, n_ao::Int, nb::Int, lu_mem_gb::Float64,
                        ram_budget_gb::Float64; trs::Bool=true, k_workers::Int=1, n_nbr::Int=12)
    nk = prod(Int.(mesh))
    n_irr = trs ? cld(nk + 8, 2) : nk
    resident = (16.0 * n_ao * nb * nk + 16.0 * nb * nb * nk * n_nbr) / 1024.0^3
    budget = 0.60 * ram_budget_gb
    w = max(1, k_workers)
    while w > 1 && w * lu_mem_gb + resident > budget
        w -= 1
    end
    fits = lu_mem_gb + resident <= budget
    return (; fits, nk, n_irr, workers=w, resident_gb=round(resident; digits=2), budget_gb=round(budget; digits=1))
end

"""
    range_for_data(memo, data, win, ef; active, pivot_fn, inertia_fn) -> range or nothing

Feasible range of one prepared AO data set, computed once and memoised on the data object (and NB).
`inertia_fn(kvec, pivot, ik)` must return the cached Sylvester count used by the Split pools.
"""
function range_for_data(memo::AbstractDict, data, win, ef; active::Bool, pivot_fn::Function, inertia_fn::Function,
                        center_fn=nothing)
    (active && !isnothing(win)) || return nothing
    key = (objectid(data), length(data.E[1]))
    haskey(memo, key) && return memo[key]
    t0 = time()
    st = Dict{String,Int}()
    r = try
        offs = cached_offsets(data.E, ef)    # not `something(a, b)`: that evaluates b (the inertias) eagerly
        isnothing(offs) && (offs = store_offsets!(data.E, ef, global_offsets(inertia_fn, data.E, data.ks, ef; pivot_fn=pivot_fn,
                                                                                center_fn=center_fn, stats=st)))
        feasible_range(data.E, frozen_sets(data.E, win[1], win[2]), offs)
    catch err
        @info "NWFeasible range unavailable: $(first(sprint(showerror, err), 160))"
        nothing
    end
    if !isnothing(r)
        @info "NWFeasible range (nb=$(length(data.E[1])), $(round(time() - t0; digits=1)) s): NW in [$(r.nw_lo)..$(r.nw_hi)], " *
              "A=$(r.A) B=$(r.B) C=$(r.C) D=$(r.D) ok=$(r.ok) lo_short=$(length(r.lo_short)) hi_short=$(length(r.hi_short)) " *
              "offsets: centre=$(get(st, "center", 0)) pivot=$(get(st, "pivot", 0))"
    end
    memo[key] = r
    return r
end

"""
    nw_step_weak(results, mesh, nb) -> Bool

Task 42 signal on one mesh and one NB: comparing the two largest NWs built there (edge-buffered metrics),
the larger NW did not reduce the near-E_F defects and removed less than half of the true missing states.
Not raised when the larger NW is already clean near E_F with at most two window defects.
"""
function nw_step_weak(results, mesh, nb::Int)
    rs = [r for r in results if haskey(r, "edge_match") && !isnothing(r["edge_match"]) &&
          Int.(get(r, "kmesh", Int[])) == Int.(mesh) && Int(get(r, "outer_nb", -1)) == nb]
    nws = sort!(unique(Int[Int(r["num_wann"]) for r in rs]))
    length(nws) >= 2 || return false
    near(r) = Int(r["edge_match"]["near_ef_missing"]) + Int(r["edge_match"]["near_ef_spurious"])
    miss(r) = Int(r["edge_match"]["true_missing"])
    best_at(w) = first(sort([r for r in rs if Int(r["num_wann"]) == w]; by=r -> (near(r), miss(r))))
    prev, cur = best_at(nws[end - 1]), best_at(nws[end])
    (near(cur) == 0 && miss(cur) <= 2) && return false
    return near(cur) >= near(prev) && miss(cur) > 0.5 * miss(prev)
end

"""
    probe_nb_estimate(inertia_fn, kpts, win, sigma, nf_est, n_span_est; quantum=8)

Task 41: initial NB from the window-count probe points. The NW target is the top of the 3D-metal
heuristic (`metal_initial_candidates` without range caps) plus one small step; `inertia_fn(k, shift)`
is the probe's own (memoised) Sylvester count, so only the centre shift costs new factorisations.
"""
function probe_nb_estimate(inertia_fn::Function, kpts, win, sigma::Real, nf_est::Int, n_span_est::Int; quantum::Int=8)
    wlo = Float64(win[1]) - 1e-4
    whi = Float64(win[2]) + 1e-4
    c = Int[inertia_fn(kv, Float64(sigma)) for kv in kpts]
    nlo = Int[inertia_fn(kv, wlo) for kv in kpts]
    nhi = Int[inertia_fn(kv, whi) for kv in kpts]
    nf = max(nf_est, 1)
    init = clamp(max(2 * nf, ceil(Int, 1.35 * max(n_span_est, nf))), 64, 224)
    top = max(init + 48, 3 * nf + 32, 192)
    target = max(top + quantum, _ceil_q(1.05 * top, quantum))
    p = nb_from_probe(c, nlo, nhi, target; quantum=quantum)
    return (; p..., nw_target=target, nw_top=top, c, nlo, nhi)
end


"""Task 69.2: verify on the actual refined-mesh spectrum `r` whether a cached NB tier
genuinely accommodates `nw_target` with at least `min_starts` legal Split starting points
(and optionally keeps `s1_ref` admissible). Feasibility only allows reusing the cached AO
tier; it does not certify model quality."""
function cached_nb_feasible(
    r,
    nw_target::Int;
    s1_ref::Int=nw_target,
    min_starts::Int=12,
    check_step_admissible::Bool=true,
)
    admissible(r, nw_target) || return false
    start_count(r, nw_target) >= min_starts || return false
    if check_step_admissible && s1_ref > nw_target
        admissible(r, s1_ref) || return false
    end
    return true
end

"""Task 53 / Task 69.2: plan NB on a refined mesh without clamping back to `old_nb` when
the estimated need exceeds `old_nb`. Prefers the smallest cached NB in `existing_nbs`
covering `nb_need` within `[lo_nb, hi_nb]`. When none meets `nb_need` and `range_fn(nb)`
is provided to evaluate the real refined-mesh spectrum, checks lower cached tiers in
`[lo_nb, nb_need)` from largest to smallest and reuses the largest one that passes
`cached_nb_feasible(r, nw_seed; s1_ref, min_starts, check_step_admissible)`."""
function plan_refined_nb(
    old_nb::Int,
    r_old,
    nw_seed::Int,
    s1_ref::Int,
    n_ao_cap::Int;
    margin::Int=8,
    q::Int=8,
    max_grow::Int=32,
    existing_nbs::AbstractVector{<:Integer}=Int[],
    range_fn=nothing,
    min_starts::Int=12,
    check_step_admissible::Bool=true,
)
    raw = q * cld(s1_ref + (old_nb - r_old.nw_hi) + margin, q)
    lo_nb = min(n_ao_cap, nw_seed + q)
    hi_nb = min(n_ao_cap, max(old_nb, old_nb + max_grow))
    nb_need = clamp(raw, lo_nb, hi_nb)
    cands = sort!(filter(x -> nb_need <= x <= hi_nb, Int.(existing_nbs)))
    !isempty(cands) && return first(cands)
    if !isnothing(range_fn)
        lower = sort!(unique(filter(x -> lo_nb <= x < nb_need, Int.(existing_nbs))); rev=true)
        for nb_c in lower
            r_c = try range_fn(nb_c) catch; nothing end
            if cached_nb_feasible(r_c, nw_seed; s1_ref=s1_ref, min_starts=min_starts,
                                  check_step_admissible=check_step_admissible)
                return nb_c
            end
        end
    end
    return nb_need
end

"""Task 53: decide whether the top-down metal screen may try one downward probe
even after the upper candidate misses states (crowded upper end with few legal starts,
simultaneous spurious+missing, or near-E_F defects)."""
function allow_one_screen_descend(em::AbstractDict, r, nw_cur::Int; min_starts::Int=12)
    sp = Int(get(em, "true_spurious", 0))
    ms = Int(get(em, "true_missing", 0))
    ms > 0 || return false
    # Task 86: pure missing states (even near E_F) with sp==0 and ample legal starts cannot be fixed
    # by shrinking NW; only allow a downward probe when crowded, mixed (sp>0 & ms>0), or near-E_F spurious.
    near_sp = Int(get(em, "near_ef_spurious", 0))
    return (start_count(r, nw_cur) < min_starts) || (sp > 0 && ms > 0) || (near_sp > 0)
end

end # module NWFeasible
