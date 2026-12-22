"""
    AdaptiveNBCoverage

Tasks 88 & 95: Determine outer NB and missing k-point eigenpair coverage directly from Sylvester
inertia counts `I_k(E)`, solved spectral spans `[a_k, d_k]`, and target frozen intervals
`[b_k, c_k]` (protecting indivisible degenerate clusters), without NW-multiplier heuristics.
Task 95 adds:
- Bracketed inertia radius search enforcing `I_k(sigma - rho) < l_k && I_k(sigma + rho) >= u_k`.
- Per-k cached interval coverage check BEFORE exact-NB match.
- Common-working-width contiguous slicing without zero-padding.
"""
module AdaptiveNBCoverage

export protect_degenerate_cluster_bounds, missing_coverage_kpoints,
       estimate_nb_from_inertia_span, choose_cached_or_missing_nb,
       bracket_inertia_radius_for_slab, slice_common_working_width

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
        sl = max(0, ak - tgt_A)
        sh = max(0, tgt_D - dk)
        !isnothing(trs_keys) && push!(irr_all, trs_keys[ik])
        if sl > 0 || sh > 0
            push!(need_pts, ik)
            sl > 0 && push!(lo_short, (ik, sl))
            sh > 0 && push!(hi_short, (ik, sh))
            !isnothing(trs_keys) && push!(irr_need, trs_keys[ik])
        end
    end
    n_irr_tot = isnothing(trs_keys) ? nk : length(irr_all)
    n_irr_need = isnothing(trs_keys) ? length(need_pts) : length(irr_need)
    return (; need_pts, lo_short, hi_short, n_need=length(need_pts), nk,
              n_irr_need, n_irr_tot,
              point_saving_frac=(n_irr_tot > 0 ? Float64(n_irr_tot - n_irr_need) / Float64(n_irr_tot) : 0.0))
end

"""Task 95: Bracketed symmetric radius `rho` around solver center `sigma` satisfying BOTH
`I_k(sigma - rho) < l_k` AND `I_k(sigma + rho) >= u_k` via `inertia_fn(E) -> I_k(E)` (expanding
only the deficient side). Returns exact `nb_needed = I_k(sigma + rho) - I_k(sigma - rho)`."""
function bracket_inertia_radius_for_slab(
    inertia_fn::Function, sigma::Real, l_k::Int, u_k::Int;
    rho_init::Real=0.35, max_steps::Int=8, expand_factor::Float64=1.5, n_ao_cap::Int=typemax(Int),
)
    sig = Float64(sigma)
    rho = max(0.05, Float64(rho_init))
    n_evals = 0
    c_lo = Int(inertia_fn(sig - rho)); n_evals += 1
    c_hi = Int(inertia_fn(sig + rho)); n_evals += 1
    step = 0
    while (c_lo >= l_k || c_hi < u_k) && step < max_steps
        step += 1
        rho *= expand_factor
        if c_lo >= l_k
            c_lo = Int(inertia_fn(sig - rho)); n_evals += 1
        end
        if c_hi < u_k
            c_hi = Int(inertia_fn(sig + rho)); n_evals += 1
        end
    end
    ok = (c_lo < l_k) && (c_hi >= u_k)
    nb_exact = min(n_ao_cap, max(u_k - l_k + 1, c_hi - c_lo))
    return (; ok, rho, c_lo, c_hi, nb_exact, n_inertia_evals=n_evals, steps=step)
end

"""Estimate required NB for a shift-invert solver centered at `sigma` (returning states nearest
`sigma` in `|E - sigma| <= rho`) using visible spectrum + half-spectrum mean DOS / bracketed inertia."""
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
        mid_i = max(2, div(nb_cur, 2))
        dE_lo = nb_cur >= 2 ? max(1e-3, (ek[mid_i] - ek[1]) / Float64(mid_i - 1)) : 0.01
        dE_hi = nb_cur >= 2 ? max(1e-3, (ek[end] - ek[mid_i]) / Float64(max(1, nb_cur - mid_i))) : 0.01
        rho_lo = (sig - ek[1]) + sl * dE_lo
        rho_hi = (ek[end] - sig) + sh * dE_hi
        rho = max(rho_lo, rho_hi)
        if !isnothing(inertia_span_fn)
            br = bracket_inertia_radius_for_slab(E -> inertia_span_fn(ik, E), sig, tgt_A, tgt_D;
                                                 rho_init=rho, n_ao_cap=n_ao_cap)
            est_k = max(nb_cur, br.nb_exact + 2)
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

"""Task 95: Slice variable-width per-k solved spectra `(E_full, C_full, offs)` onto a common
contiguous working width covering `[tgt_A, tgt_D]` without cutting degenerate clusters and NEVER
using zero-padding. Returns `(; ok, common_width, E_work, C_work, offs_work, uncovered_ks)`."""
function slice_common_working_width(
    E_full::AbstractVector{<:AbstractVector{<:Real}},
    C_full::AbstractVector{<:AbstractMatrix},
    offs::AbstractVector{<:Integer},
    tgt_A::Int, tgt_D::Int;
    gap_tol::Float64=1e-4,
)
    nk = length(E_full)
    uncovered = Int[]
    # First protect degenerate clusters at [tgt_A, tgt_D] across all k-points to find safe common global slab [gA, gD]
    gA = tgt_A; gD = tgt_D
    for ik in 1:nk
        ak = Int(offs[ik]) + 1; dk = Int(offs[ik]) + length(E_full[ik])
        if ak > tgt_A || dk < tgt_D
            push!(uncovered, ik)
            continue
        end
        lo_loc, hi_loc = protect_degenerate_cluster_bounds(E_full[ik], tgt_A - Int(offs[ik]), tgt_D - Int(offs[ik]); gap_tol=gap_tol)
        gA = min(gA, Int(offs[ik]) + lo_loc)
        gD = max(gD, Int(offs[ik]) + hi_loc)
    end
    if !isempty(uncovered)
        return (; ok=false, common_width=0, E_work=nothing, C_work=nothing, offs_work=nothing,
                  slab=(gA, gD), uncovered_ks=uncovered)
    end
    # Verify protected slab [gA, gD] fits inside every k-point (else fall back to exact [tgt_A, tgt_D] if safe)
    if any(ik -> Int(offs[ik]) + 1 > gA || Int(offs[ik]) + length(E_full[ik]) < gD, 1:nk)
        gA = tgt_A; gD = tgt_D
    end
    E_work = Vector{Vector{Float64}}(undef, nk)
    C_work = Vector{Matrix{ComplexF64}}(undef, nk)
    offs_work = fill(gA - 1, nk)
    for ik in 1:nk
        i1 = gA - Int(offs[ik]); i2 = gD - Int(offs[ik])
        E_work[ik] = Float64.(E_full[ik][i1:i2])
        C_work[ik] = Matrix{ComplexF64}(C_full[ik][:, i1:i2])
    end
    return (; ok=true, common_width=(gD - gA + 1), E_work, C_work, offs_work,
              slab=(gA, gD), uncovered_ks=Int[])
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
