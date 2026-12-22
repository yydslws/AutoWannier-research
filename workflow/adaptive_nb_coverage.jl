"""
    AdaptiveNBCoverage

Task 88: Determine outer NB and missing k-point eigenpair coverage directly from Sylvester
inertia counts, solved spectral spans `[a_k, d_k]`, and target frozen intervals `[b_k, c_k]`
(protecting indivisible degenerate clusters), without NW-multiplier heuristics or fixed margins.
"""
module AdaptiveNBCoverage

export protect_degenerate_cluster_bounds, missing_coverage_kpoints,
       estimate_nb_from_inertia_span, choose_cached_or_missing_nb

"""Expand `[lo_i, hi_i]` outward if a boundary slices through an indivisible degenerate cluster
(level spacing <= `gap_tol`), keeping the full cluster intact for candidate subspace construction."""
function protect_degenerate_cluster_bounds(
    ek::AbstractVector{<:Real}, lo_i::Int, hi_i::Int; gap_tol::Float64=1e-4,
)
    n = length(ek)
    (n == 0 || lo_i < 1 || hi_i > n || lo_i > hi_i) && return (lo_i, hi_i)
    lo = lo_i; hi = hi_i
    while lo > 1 && abs(Float64(ek[lo]) - Float64(ek[lo - 1])) <= gap_tol
        lo -= 1
    end
    while hi < n && abs(Float64(ek[hi + 1]) - Float64(ek[hi])) <= gap_tol
        hi += 1
    end
    return (lo, hi)
end

"""Identify which k-points in `[a_k, d_k]` fail to cover required global index slab `[tgt_A, tgt_D]`,
separating low-side shortages, high-side shortages, and already-covered points."""
function missing_coverage_kpoints(
    E_vis::AbstractVector{<:AbstractVector{<:Real}},
    offs::AbstractVector{<:Integer},
    tgt_A::Int, tgt_D::Int;
    trs_keys::Union{Nothing,AbstractVector}=nothing,
)
    nk = length(E_vis)
    lo_short = Tuple{Int,Int}[]; hi_short = Tuple{Int,Int}[]; need_pts = Int[]
    irr_need = Set{Any}(); irr_all = Set{Any}()
    for ik in 1:nk
        ak = Int(offs[ik]) + 1
        dk = Int(offs[ik]) + length(E_vis[ik])
        sl = max(0, ak - tgt_A); sh = max(0, tgt_D - dk)
        if !isnothing(trs_keys); push!(irr_all, trs_keys[ik]); end
        if sl > 0 || sh > 0
            push!(need_pts, ik)
            sl > 0 && push!(lo_short, (ik, sl))
            sh > 0 && push!(hi_short, (ik, sh))
            if !isnothing(trs_keys); push!(irr_need, trs_keys[ik]); end
        end
    end
    n_irr_tot = isnothing(trs_keys) ? nk : length(irr_all)
    n_irr_need = isnothing(trs_keys) ? length(need_pts) : length(irr_need)
    return (; need_pts, lo_short, hi_short, n_need=length(need_pts), nk,
              n_irr_need, n_irr_tot,
              point_saving_frac=(n_irr_tot > 0 ? Float64(n_irr_tot - n_irr_need) / Float64(n_irr_tot) : 0.0))
end

"""Estimate required NB for a shift-invert solver centered at `sigma` (returning states nearest
`sigma` in `|E - sigma| <= rho`) using visible spectrum + local edge spacing / inertia counts."""
function estimate_nb_from_inertia_span(
    E_vis::AbstractVector{<:AbstractVector{<:Real}},
    offs::AbstractVector{<:Integer},
    sigma::Real, tgt_A::Int, tgt_D::Int;
    inertia_span_fn=nothing, quantum::Int=8, n_ao_cap::Int=typemax(Int),
)
    sig = Float64(sigma)
    nk = length(E_vis)
    per_k_nb = Vector{Int}(undef, nk)
    for ik in 1:nk
        ek = Float64.(E_vis[ik])
        nb_cur = length(ek)
        ak = Int(offs[ik]) + 1; dk = Int(offs[ik]) + nb_cur
        sl = max(0, ak - tgt_A); sh = max(0, tgt_D - dk)
        if sl == 0 && sh == 0
            per_k_nb[ik] = nb_cur
            continue
        end
        # Use half-spectrum mean spacing (robust against degenerate band-edge clusters)
        mid_i = max(2, div(nb_cur, 2))
        dE_lo = nb_cur >= 2 ? max(1e-3, (ek[mid_i] - ek[1]) / Float64(mid_i - 1)) : 0.01
        dE_hi = nb_cur >= 2 ? max(1e-3, (ek[end] - ek[mid_i]) / Float64(max(1, nb_cur - mid_i))) : 0.01
        rho_lo = (sig - ek[1]) + sl * dE_lo
        rho_hi = (ek[end] - sig) + sh * dE_hi
        rho = max(rho_lo, rho_hi)
        if !isnothing(inertia_span_fn)
            n_lo_c = Int(inertia_span_fn(ik, sig - rho))
            n_hi_c = Int(inertia_span_fn(ik, sig + rho))
            est_k = max(nb_cur, n_hi_c - n_lo_c + 2)
        else
            n_bel = count(<(sig), ek); n_abv = nb_cur - n_bel
            ext_lo = rho > (sig - ek[1]) ? ceil(Int, (rho - (sig - ek[1])) / dE_lo) : 0
            ext_hi = rho > (ek[end] - sig) ? ceil(Int, (rho - (ek[end] - sig)) / dE_hi) : 0
            est_k = max(nb_cur, n_bel + ext_lo + n_abv + ext_hi)
        end
        per_k_nb[ik] = min(n_ao_cap, quantum * cld(est_k, quantum))
    end
    return (; nb_max=maximum(per_k_nb), per_k_nb)
end

"""Prefer an existing cached NB tier covering `[tgt_A, tgt_D]` before computing new eigenpairs."""
function choose_cached_or_missing_nb(
    cached_ranges::AbstractDict{Int,<:Any},
    tgt_A::Int, tgt_D::Int, nb_est::Int,
)
    valid = Int[]
    for (nb, r) in cached_ranges
        (!isnothing(r) && r.ok && r.A <= tgt_A && r.D >= tgt_D) && push!(valid, nb)
    end
    if !isempty(valid)
        return (; source=:cached_tier, nb=minimum(valid))
    end
    return (; source=:solve_missing, nb=nb_est)
end

end # module AdaptiveNBCoverage
