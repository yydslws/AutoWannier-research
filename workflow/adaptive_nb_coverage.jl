"""
    AdaptiveNBCoverage

Tasks 88, 95 & 102: On-demand band-range and per-k coverage planner for `NB`.
- Never infers `NB` from an empirical `NW` target or fixed `N_AO` rule.
- Task 102.1: Fixes symmetric inertia bracketing so BOTH endpoints `(sigma - rho, sigma + rho)`
  are guaranteed evaluated at the SAME final radius `rho` before computing `cnt_hi - cnt_lo`,
  and returns explicit `uncovered_bands` when bracketing fails or hits resource cap.
- Task 102.3: Iteratively protects degenerate cluster boundaries across all k-points until
  convergence; returns deficient k-points instead of falling back to a cluster-splitting slice.
"""
module AdaptiveNBCoverage

using LinearAlgebra

export protect_degenerate_cluster_bounds, per_k_band_intervals, missing_coverage_kpoints, required_nb_for_global_range,
       estimate_nb_from_inertia_span, choose_cached_or_missing_nb,
       plan_partial_nb_expansion, bracket_inertia_radius_for_slab,
       slice_common_working_width, initial_frozen_boundary_request

"""Compute cached global band interval `[lo_k, hi_k]` for each k-point given `E[k]` and
global offset `offs[k]` (where `E[k][1]` has global index `offs[k] + 1`)."""
function per_k_band_intervals(
    E::AbstractVector{<:AbstractVector{<:Real}},
    offs::AbstractVector{<:Integer},
)
    nk = length(E)
    lo = Vector{Int}(undef, nk)
    hi = Vector{Int}(undef, nk)
    for ik in 1:nk
        nb_k = length(E[ik])
        lo[ik] = Int(offs[ik]) + 1
        hi[ik] = Int(offs[ik]) + nb_k
    end
    return (; lo, hi)
end

"""Identify which k-points (and irreducible representatives under TRS if `trs_keys` given)
fail to cover the requested global band slab `[req_lo, req_hi]` (or per-k `(req_lo[k], req_hi[k])`)."""
function missing_coverage_kpoints(
    E::AbstractVector{<:AbstractVector{<:Real}},
    offs::AbstractVector{<:Integer},
    req_lo::Union{Int,AbstractVector{<:Integer}},
    req_hi::Union{Int,AbstractVector{<:Integer}};
    trs_keys::Union{Nothing,AbstractVector}=nothing,
)
    iv = per_k_band_intervals(E, offs)
    nk = length(E)
    need_pts = Int[]
    deficits_lo = zeros(Int, nk)
    deficits_hi = zeros(Int, nk)
    for ik in 1:nk
        rl = req_lo isa Integer ? Int(req_lo) : Int(req_lo[ik])
        rh = req_hi isa Integer ? Int(req_hi) : Int(req_hi[ik])
        d_lo = max(0, iv.lo[ik] - rl)
        d_hi = max(0, rh - iv.hi[ik])
        deficits_lo[ik] = d_lo
        deficits_hi[ik] = d_hi
        (d_lo > 0 || d_hi > 0) && push!(need_pts, ik)
    end
    if isnothing(trs_keys)
        n_irr_tot = nk
        n_irr_need = length(need_pts)
    else
        tot_set = Set(trs_keys)
        need_set = Set(trs_keys[ik] for ik in need_pts)
        n_irr_tot = length(tot_set)
        n_irr_need = length(need_set)
    end
    lo_short = Tuple{Int,Int}[(ik, deficits_lo[ik]) for ik in need_pts if deficits_lo[ik] > 0]
    hi_short = Tuple{Int,Int}[(ik, deficits_hi[ik]) for ik in need_pts if deficits_hi[ik] > 0]
    return (; need_pts, deficits_lo, deficits_hi, lo_short, hi_short, n_need=length(need_pts), nk,
              n_irr_need, n_irr_tot,
              point_saving_frac=(n_irr_tot > 0 ? 1.0 - n_irr_need / n_irr_tot : 0.0),
              intervals=iv)
end

"""Task 102.1: Certified symmetric shift-invert inertia bracketing for global band slab `[l_k, u_k]`.
Expands radius `rho` updating only unsatisfied side(s) during search, then ALWAYS reconciles the
other endpoint at the FINAL `rho` so `cnt_hi - cnt_lo` is the exact state count in `[sigma-rho, sigma+rho]`.
Returns explicit `uncovered_bands` if bracketing fails or exceeds `nb_cap`."""
function protect_degenerate_cluster_bounds(
    ek::AbstractVector{<:Real}, lo_i::Int, hi_i::Int; gap_tol::Float64=1e-4,
)
    n = length(ek)
    (n == 0 || lo_i < 1 || hi_i > n || lo_i > hi_i) && return (lo_i, hi_i)
    lo = lo_i; hi = hi_i
    while lo > 1 && abs(Float64(ek[lo]) - Float64(ek[lo - 1])) <= gap_tol; lo -= 1; end
    while hi < n && abs(Float64(ek[hi + 1]) - Float64(ek[hi])) <= gap_tol; hi += 1; end
    return (lo, hi)
end

function bracket_inertia_radius_for_slab(
    inertia_fn::Function, sigma::Real, l_k::Int, u_k::Int;
    rho0::Union{Nothing,Real}=nothing, rho_init::Real=0.35, rho_max::Float64=20.0,
    growth::Union{Nothing,Float64}=nothing, expand_factor::Float64=1.5,
    max_iter::Union{Nothing,Int}=nothing, max_steps::Int=12,
    tighten_steps::Int=2,
    align_block::Int=8, nb_cap::Union{Nothing,Int}=nothing, n_ao_cap::Union{Nothing,Int}=nothing,
)
    sigma = Float64(sigma)
    rho = max(0.05, Float64(isnothing(rho0) ? rho_init : rho0))
    growth = Float64(isnothing(growth) ? expand_factor : growth)
    max_iter = Int(isnothing(max_iter) ? max_steps : max_iter)
    nb_cap = isnothing(nb_cap) ? n_ao_cap : nb_cap
    cnt_lo = Int(inertia_fn(sigma - rho))
    cnt_hi = Int(inertia_fn(sigma + rho))
    r_lo = rho; r_hi = rho
    rho_prev = 0.0
    n_evals = 2
    it = 0
    lo_ok = (cnt_lo < l_k)
    hi_ok = (cnt_hi >= u_k)
    while !(lo_ok && hi_ok) && it < max_iter && rho < rho_max
        it += 1
        rho_prev = rho
        rho = min(rho_max, rho * growth)
        if !lo_ok
            cnt_lo = Int(inertia_fn(sigma - rho))
            r_lo = rho; n_evals += 1
            lo_ok = (cnt_lo < l_k)
        end
        if !hi_ok
            cnt_hi = Int(inertia_fn(sigma + rho))
            r_hi = rho; n_evals += 1
            hi_ok = (cnt_hi >= u_k)
        end
    end
    # Task 114.1: Tighten between last non-covering radius and first covering radius
    if lo_ok && hi_ok && rho_prev > 0.0 && tighten_steps > 0
        a_r, b_r = rho_prev, rho
        for _ in 1:tighten_steps
            mid_r = 0.5 * (a_r + b_r)
            cl_m = Int(inertia_fn(sigma - mid_r))
            ch_m = Int(inertia_fn(sigma + mid_r))
            n_evals += 2
            if cl_m < l_k && ch_m >= u_k
                b_r = mid_r; rho = mid_r; cnt_lo = cl_m; cnt_hi = ch_m; r_lo = mid_r; r_hi = mid_r
            else
                a_r = mid_r
            end
        end
    end
    # Task 102.1: Reconcile both endpoints at the EXACT same final radius `rho`!
    if r_lo != rho
        cnt_lo = Int(inertia_fn(sigma - rho))
        r_lo = rho; n_evals += 1
        lo_ok = (cnt_lo < l_k)
    end
    if r_hi != rho
        cnt_hi = Int(inertia_fn(sigma + rho))
        r_hi = rho; n_evals += 1
        hi_ok = (cnt_hi >= u_k)
    end
    sym_count = max(0, cnt_hi - cnt_lo)
    nb_raw = max(sym_count, u_k - l_k + 1)
    nb_need = align_block > 1 ? align_block * cld(nb_raw, align_block) : nb_raw
    cap_ok = isnothing(nb_cap) || nb_need <= Int(nb_cap)
    ok = lo_ok && hi_ok && cap_ok
    uncovered = Int[]
    if !lo_ok
        append!(uncovered, l_k:min(u_k, cnt_lo))
    end
    if !hi_ok
        append!(uncovered, max(l_k, cnt_hi + 1):u_k)
    end
    if lo_ok && hi_ok && !cap_ok
        uncovered = collect(l_k:u_k)
    end
    sort!(unique!(uncovered))
    return (; ok, rho, cnt_lo, cnt_hi, c_lo=cnt_lo, c_hi=cnt_hi, sym_count,
              nb_raw, nb_need, nb_exact=nb_raw, n_evals, n_inertia_evals=n_evals,
              lo_ok, hi_ok, cap_ok, uncovered_bands=uncovered)
end

"""Minimal symmetric shift-invert `NB` around `sigma` needed to cover `[req_lo, req_hi]` at k-point `ik`."""
function required_nb_for_global_range(
    e_k::AbstractVector{<:Real}, off_k::Int, req_lo::Int, req_hi::Int,
    sigma::Float64; safety_bands::Int=4, align_block::Int=8,
    inertia_fn::Union{Nothing,Function}=nothing,
    nb_cap::Union{Nothing,Int}=nothing,
)
    nb_cur = length(e_k)
    lo_cur = off_k + 1
    hi_cur = off_k + nb_cur
    if lo_cur <= req_lo && hi_cur >= req_hi
        return (; ok=true, needed_nb=nb_cur, d_lo=0, d_hi=0,
                  already_covered=true, certified=true, uncovered_bands=Int[])
    end
    d_lo = max(0, lo_cur - req_lo)
    d_hi = max(0, req_hi - hi_cur)
    if !isnothing(inertia_fn)
        rho0 = isempty(e_k) ? 0.5 : max(abs(Float64(first(e_k)) - sigma), abs(Float64(last(e_k)) - sigma), 0.25)
        br = bracket_inertia_radius_for_slab(inertia_fn, sigma, req_lo, req_hi;
                                             rho0=rho0, align_block=align_block, nb_cap=nb_cap)
        if br.ok
            return (; ok=true, needed_nb=max(nb_cur, br.nb_need), d_lo, d_hi,
                      already_covered=false, certified=true, sym_count=br.sym_count,
                      rho=br.rho, n_evals=br.n_evals, uncovered_bands=Int[])
        else
            return (; ok=false, needed_nb=max(nb_cur, br.nb_need), d_lo, d_hi,
                      already_covered=false, certified=false, sym_count=br.sym_count,
                      rho=br.rho, n_evals=br.n_evals, uncovered_bands=br.uncovered_bands)
        end
    end
    n_below = count(<=(sigma), e_k)
    n_above = nb_cur - n_below
    req_half = max(n_below + d_lo, n_above + d_hi) + safety_bands
    nb_raw = 2 * req_half
    nb_need = align_block > 1 ? align_block * cld(nb_raw, align_block) : nb_raw
    cap_ok = isnothing(nb_cap) || nb_need <= Int(nb_cap)
    return (; ok=cap_ok, needed_nb=max(nb_cur, nb_need), d_lo, d_hi,
              already_covered=false, certified=false,
              uncovered_bands=(cap_ok ? Int[] : collect(req_lo:req_hi)))
end

"""Plan partial-k NB expansion for global band range `[req_lo, req_hi]`."""
function plan_partial_nb_expansion(
    E::AbstractVector{<:AbstractVector{<:Real}},
    offs::AbstractVector{<:Integer},
    req_lo::Union{Int,AbstractVector{<:Integer}},
    req_hi::Union{Int,AbstractVector{<:Integer}},
    sigma::Float64;
    trs_keys::Union{Nothing,AbstractVector}=nothing,
    safety_bands::Int=4, align_block::Int=8,
    inertia_fn_by_k::Union{Nothing,Function}=nothing,
    nb_cap::Union{Nothing,Int}=nothing,
)
    cov = missing_coverage_kpoints(E, offs, req_lo, req_hi; trs_keys)
    nk = length(E)
    per_k_nb = Int[length(E[ik]) for ik in 1:nk]
    uncovered_by_k = Dict{Int,Vector{Int}}()
    all_ok = true
    for ik in cov.need_pts
        rl = req_lo isa Integer ? Int(req_lo) : Int(req_lo[ik])
        rh = req_hi isa Integer ? Int(req_hi) : Int(req_hi[ik])
        ifn = isnothing(inertia_fn_by_k) ? nothing : (sh -> inertia_fn_by_k(ik, sh))
        req = required_nb_for_global_range(E[ik], Int(offs[ik]), rl, rh, sigma;
                                           safety_bands, align_block, inertia_fn=ifn, nb_cap=nb_cap)
        per_k_nb[ik] = req.needed_nb
        if !req.ok
            all_ok = false
            uncovered_by_k[ik] = req.uncovered_bands
        end
    end
    return (; ok=all_ok, need_pts=cov.need_pts, per_k_nb,
              max_needed_nb=maximum(per_k_nb),
              n_need=cov.n_need, nk=cov.nk,
              n_irr_need=cov.n_irr_need, n_irr_tot=cov.n_irr_tot,
              point_saving_frac=cov.point_saving_frac,
              uncovered_by_k)
end

"""Task 102.2: Initial minimal spectrum request covering ONLY complete frozen clusters across
probed k-points plus `boundary_pad` adjacent bands on each side to identify upper/lower boundaries
(without guessing an empirical `NW` target upfront)."""
function initial_frozen_boundary_request(
    n_below_lo_by_k::AbstractVector{<:Integer},
    n_below_hi_by_k::AbstractVector{<:Integer};
    boundary_pad::Int=12, align_block::Int=8,
)
    isempty(n_below_lo_by_k) && return (; req_lo=1, req_hi=align_block, min_width=align_block)
    req_lo = max(1, minimum(Int.(n_below_lo_by_k)) + 1 - boundary_pad)
    req_hi = maximum(Int.(n_below_hi_by_k)) + boundary_pad
    w = max(1, req_hi - req_lo + 1)
    w_al = align_block > 1 ? align_block * cld(w, align_block) : w
    return (; req_lo, req_hi, min_width=w_al, n_span=max(1, maximum(Int.(n_below_hi_by_k)) - minimum(Int.(n_below_lo_by_k))))
end

"""Task 102.3: Assemble a uniform-width working slice `[lo_g, hi_g]` from heterogeneous per-k
eigenpairs WITHOUT zero-padding. Iteratively protects degenerate cluster boundaries across ALL
k-points until a fixed point; if any k-point lacks coverage for the protected range, returns
`ok=false` and `deficient_kpoints` instead of falling back to a cluster-splitting interval."""
function slice_common_working_width(
    E::AbstractVector{<:AbstractVector{<:Real}},
    C::AbstractVector{<:AbstractMatrix},
    offs::AbstractVector{<:Integer},
    req_lo::Int, req_hi::Int;
    deg_tol_eV::Float64=1e-4,
)
    nk = length(E)
    iv = per_k_band_intervals(E, offs)
    lo = Int(req_lo); hi = Int(req_hi)
    # Iteratively protect degenerate clusters at both endpoints across ALL k-points until convergence!
    changed = true; iter = 0
    while changed && iter < 64
        changed = false; iter += 1
        for ik in 1:nk
            ek = E[ik]; off = Int(offs[ik]); nb_k = length(ek)
            # Lower boundary protection
            l_idx = lo - off
            while 1 < l_idx <= nb_k && abs(Float64(ek[l_idx]) - Float64(ek[l_idx - 1])) <= deg_tol_eV
                l_idx -= 1; lo -= 1; changed = true
            end
            # Upper boundary protection
            h_idx = hi - off
            while 1 <= h_idx < nb_k && abs(Float64(ek[h_idx + 1]) - Float64(ek[h_idx])) <= deg_tol_eV
                h_idx += 1; hi += 1; changed = true
            end
        end
    end
    # Check if EVERY k-point covers the protected range `[lo, hi]`
    deficient_kpoints = Int[]
    deficits_lo = zeros(Int, nk); deficits_hi = zeros(Int, nk)
    for ik in 1:nk
        d_lo = max(0, iv.lo[ik] - lo)
        d_hi = max(0, hi - iv.hi[ik])
        deficits_lo[ik] = d_lo; deficits_hi[ik] = d_hi
        (d_lo > 0 || d_hi > 0) && push!(deficient_kpoints, ik)
    end
    if !isempty(deficient_kpoints)
        return (; ok=false, all_covered=false, lo_g=lo, hi_g=hi,
                  common_width=(hi - lo + 1), deficient_kpoints, uncovered_ks=deficient_kpoints,
                  deficits_lo, deficits_hi,
                  E_sliced=Vector{Vector{Float64}}(), C_sliced=Vector{Matrix{ComplexF64}}(),
                  offs_sliced=Int[], E_work=nothing, C_work=nothing, offs_work=nothing,
                  slices=UnitRange{Int}[])
    end
    E_sl = Vector{Vector{Float64}}(undef, nk)
    C_sl = Vector{Matrix{ComplexF64}}(undef, nk)
    offs_sl = fill(lo - 1, nk)
    slices = Vector{UnitRange{Int}}(undef, nk)
    for ik in 1:nk
        off = Int(offs[ik])
        r = (lo - off):(hi - off)
        slices[ik] = r
        E_sl[ik] = Float64.(E[ik][r])
        C_sl[ik] = Matrix{ComplexF64}(C[ik][:, r])
    end
    return (; ok=true, all_covered=true, lo_g=lo, hi_g=hi,
              common_width=(hi - lo + 1), deficient_kpoints=Int[], uncovered_ks=Int[],
              deficits_lo, deficits_hi,
              E_sliced=E_sl, C_sliced=C_sl, offs_sliced=offs_sl,
              E_work=E_sl, C_work=C_sl, offs_work=offs_sl, slices)
end


function estimate_nb_from_inertia_span(
    E_vis::AbstractVector{<:AbstractVector{<:Real}}, offs::AbstractVector{<:Integer},
    sigma::Real, tgt_A::Int, tgt_D::Int;
    inertia_span_fn=nothing, quantum::Int=8, n_ao_cap::Int=typemax(Int),
)
    pl = plan_partial_nb_expansion(E_vis, offs, tgt_A, tgt_D, Float64(sigma);
        align_block=quantum, nb_cap=(n_ao_cap == typemax(Int) ? nothing : n_ao_cap),
        inertia_fn_by_k=isnothing(inertia_span_fn) ? nothing : ((ik, sh) -> inertia_span_fn(ik, sh)))
    nb_m = min(n_ao_cap, pl.max_needed_nb)
    return (; nb_req=nb_m, nb_max=nb_m, need_pts=pl.need_pts, ok=pl.ok,
              n_need=pl.n_need, per_k_nb=pl.per_k_nb, uncovered_by_k=pl.uncovered_by_k)
end

function choose_cached_or_missing_nb(
    avail_nbs::AbstractVector{<:Integer}, nb_needed::Int; max_nb::Int=typemax(Int),
)
    hits = sort!(filter(x -> x >= nb_needed && x <= max_nb, Int.(avail_nbs)))
    !isempty(hits) && return (; use_cache=true, nb=first(hits))
    return (; use_cache=false, nb=min(max_nb, nb_needed))
end

function choose_cached_or_missing_nb(
    tier_map::AbstractDict{Int,<:Any}, tgt_A::Int, tgt_D::Int, nb_est::Int,
)
    best_nb = nothing
    for (nb_k, info) in tier_map
        if get(info, :ok, false) && Int(get(info, :A, typemax(Int))) <= tgt_A && Int(get(info, :D, -1)) >= tgt_D
            (isnothing(best_nb) || nb_k < best_nb) && (best_nb = nb_k)
        end
    end
    !isnothing(best_nb) && return (; source=:cached_tier, use_cache=true, nb=best_nb)
    return (; source=:missing_solve, use_cache=false, nb=nb_est)
end

end # module AdaptiveNBCoverage
