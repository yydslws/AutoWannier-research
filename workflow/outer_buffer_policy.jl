# Frozen inner window + buffered outer window (M > N_W) + smooth energy-weighted
# disentanglement & complementary-spectrum ghost exclusion penalty (P0).
#
# Prevents two confirmed failure modes in entangled 3D metals, dispersive alloy
# band edges, and tight moire windows:
#   1. Window escape (missing_bands > 0) when M == N_W leaves zero Grassmann
#      variational freedom or frozen margin starves unfrozen buffer directions.
#   2. Complementary spectral pollution (spurious_bands >> 0 in unsplit joint_manifold),
#      where mixing below-window (-1) and above-window (+1) eigenstates yields
#      complementary Ritz eigenvalues Q' D_u Q inside the frozen target window.

module OuterBufferPolicy

using LinearAlgebra, Statistics

export recommend_outer_buffer_nb,
       is_entangled_window,
       choose_adaptive_frozen_margin,
       compute_energy_penalty_weights,
       recommend_energy_tau,
       energy_penalty_and_grad!,
       complementary_ghost_penalty_and_grad!,
       complementary_ghost_audit,
       fermi_target_weights,
       spectral_coverage_penalty_and_grad!

"""
    recommend_outer_buffer_nb(nb_current, nw_max, n_ao; ratio=1.4, min_extra=8) -> Int

Ensure the sparse eigensolver solves 30%-50% extra outer-window buffer eigenstates
(`M >= ceil(ratio * N_W_max)`) before disentanglement so Grassmann freedom
`2 (N_W - n_f)(M - N_W)` stays non-zero.
"""
function recommend_outer_buffer_nb(
    nb_current::Int,
    nw_max::Int,
    n_ao::Int;
    ratio::Float64=1.4,
    min_extra::Int=8,
)::Int
    nw_max <= 0 && return nb_current
    cap = max(nb_current, n_ao - 2)
    req = max(nb_current, ceil(Int, ratio * nw_max), nw_max + min_extra)
    return min(cap, req)
end

"""
    is_entangled_window(E, win; gap_tol_eV=0.05) -> Bool

Return `true` ONLY when `win = (wlo, whi)` is a non-isolated entangled energy window
(varying `nf(k)` across k-points, or lacking a confirmed gap >= `gap_tol_eV` on either
side). Cleanly isolated flat bands and mid-gap defect clusters return `false` so
isolated fast paths remain untouched.
"""
function is_entangled_window(
    E::AbstractVector{<:AbstractVector{<:Real}},
    win::Union{Nothing,Tuple{<:Real,<:Real},AbstractVector{<:Real}};
    gap_tol_eV::Float64=0.05,
)::Bool
    (isnothing(win) || isempty(E)) && return false
    wlo, whi = Float64(win[1]), Float64(win[2])
    nf_k = Int[count(x -> wlo <= Float64(x) <= whi, e) for e in E]
    minimum(nf_k) != maximum(nf_k) && return true
    minimum(nf_k) == 0 && return true

    for e in E
        ids = findall(x -> wlo <= Float64(x) <= whi, e)
        isempty(ids) && return true
        i_lo, i_hi = first(ids), last(ids)
        if i_lo > 1
            (Float64(e[i_lo]) - Float64(e[i_lo - 1])) < gap_tol_eV && return true
        end
        if i_hi < length(e)
            (Float64(e[i_hi + 1]) - Float64(e[i_hi])) < gap_tol_eV && return true
        end
    end
    return false
end

"""
    choose_adaptive_frozen_margin(E, win, nw; ...) -> Float64

Fine-grained adaptive frozen-margin ladder (from 0.5 eV down to 5 meV) that:
  - Preserves >= `min_unfrozen_frac` (default 30%) unfrozen Wannier headroom
    whenever `nf(k)` varies across k-points.
  - Requires `[wlo - m, whi + m]` to remain bracketed inside `E[k]` at every k
    (avoiding expanding past the solved outer spectrum).
"""
function choose_adaptive_frozen_margin(
    E::AbstractVector{<:AbstractVector{<:Real}},
    win::Union{Nothing,Tuple{<:Real,<:Real},AbstractVector{<:Real}},
    nw::Int;
    requested_margin::Union{Nothing,Real}=nothing,
    allow_margin::Bool=true,
    min_unfrozen_frac::Float64=0.30,
    candidates=(0.5, 0.3, 0.15, 0.10, 0.05, 0.025, 0.01, 0.005),
)::Float64
    (!allow_margin || isnothing(win) || isempty(E) || nw <= 1) && return 0.0
    wlo, whi = Float64(win[1]), Float64(win[2])
    nf_k = Int[count(x -> wlo <= Float64(x) <= whi, e) for e in E]
    nf_varies = minimum(nf_k) != maximum(nf_k)

    if !isnothing(requested_margin)
        m = Float64(requested_margin)
        m <= 0.0 && return 0.0
        nfz = maximum(e -> count(x -> (wlo - m) <= Float64(x) <= (whi + m), e), E)
        return nfz <= nw - 1 ? m : 0.0
    end

    max_nfz = nf_varies ? min(nw - 1, floor(Int, (1.0 - min_unfrozen_frac) * nw)) : (nw - 1)
    max_nfz < maximum(nf_k) && return 0.0

    for m_raw in candidates
        m = Float64(m_raw)
        lo_m, hi_m = wlo - m, whi + m
        bracketed = all(e -> !isempty(e) && Float64(first(e)) < lo_m && Float64(last(e)) > hi_m, E)
        bracketed || continue
        nfz = maximum(e -> count(x -> lo_m <= Float64(x) <= hi_m, e), E)
        if nfz <= max_nfz
            return m
        end
    end
    return 0.0
end

"""Compute smooth outer-buffer penalty weights `a_i = 1 - exp(-2 (d_i / tau)^2)` in [0, 1]."""
function compute_energy_penalty_weights(
    e_unfrz::AbstractVector{<:Real},
    wlo::Float64,
    whi::Float64,
    tau::Float64,
)::Vector{Float64}
    t = max(tau, 1e-3)
    inv_t2 = 1.0 / (t * t)
    a = Vector{Float64}(undef, length(e_unfrz))
    @inbounds for i in eachindex(e_unfrz)
        ei = Float64(e_unfrz[i])
        d = max(wlo - ei, 0.0, ei - whi)
        w = exp(-d * d * inv_t2)
        a[i] = 1.0 - w * w
    end
    return a
end

"""Choose smooth energy decay width `tau` (eV) from the solved outer spectrum around `win`."""
function recommend_energy_tau(
    E::AbstractVector{<:AbstractVector{<:Real}},
    win::Tuple{Float64,Float64},
    nw::Int,
)::Float64
    wlo, whi = win
    dists = Float64[]
    for e in E
        ds = sort!(Float64[max(wlo - Float64(x), 0.0, Float64(x) - whi) for x in e])
        idx = min(length(ds), max(1, nw))
        idx > 0 && push!(dists, ds[idx])
    end
    isempty(dists) && return 0.5
    return clamp(max(0.15, median(dists)), 0.15, 2.5)
end

"""
    energy_penalty_and_grad!(GQ, Q, a_vec, coeff) -> Float64

Evaluate smooth energy-weighted outer-buffer penalty
`J_E = coeff * tr(Q' * Diagonal(a_vec) * Q)` and accumulate its Euclidean Wirtinger
gradient `GQ .+= 2 * coeff * Diagonal(a_vec) * Q` (matching `subspace_opt.jl` convention).
"""
function energy_penalty_and_grad!(
    GQ::Union{Nothing,AbstractMatrix{ComplexF64}},
    Q::AbstractMatrix{ComplexF64},
    a_vec::AbstractVector{Float64},
    coeff::Float64,
)::Float64
    (coeff <= 0.0 || isempty(Q)) && return 0.0
    nu, nr = size(Q)
    val = 0.0
    @inbounds for j in 1:nr, i in 1:nu
        val += a_vec[i] * abs2(Q[i, j])
    end
    if !isnothing(GQ)
        c2 = 2.0 * coeff
        @inbounds for j in 1:nr, i in 1:nu
            GQ[i, j] += (c2 * a_vec[i]) * Q[i, j]
        end
    end
    return coeff * val
end

@inline function _phi_and_dphi(x::Float64, c::Float64, inv_a2::Float64)::Tuple{Float64,Float64}
    u = x - c
    s = 1.0 - (u * u) * inv_a2
    if s <= 0.0
        return 0.0, 0.0
    end
    return s * s, (-4.0 * u * inv_a2) * s
end

"""
    complementary_ghost_penalty_and_grad!(GQ, Q, e_unfrz, wlo, whi, guard_eV, coeff; exclude_rows=nothing) -> Float64

Evaluate smooth complementary-spectrum ghost exclusion penalty
`J_G = coeff * tr(phi(Q_sub' * diag(e_sub) * Q_sub))` with
`phi(x) = max(0, 1 - ((x - c) / a)^2)^2`, `c = (wlo + whi)/2`, `a = (whi - wlo)/2 + guard_eV`,
and accumulate its exact complex Euclidean gradient into `GQ`.
When `exclude_rows` is non-empty, those unfrozen target rows are masked out so ghost
exclusion remains active alongside soft-target protection.
"""
function complementary_ghost_penalty_and_grad!(
    GQ::Union{Nothing,AbstractMatrix{ComplexF64}},
    Q::AbstractMatrix{ComplexF64},
    e_unfrz::AbstractVector{Float64},
    wlo::Float64,
    whi::Float64,
    guard_eV::Float64,
    coeff::Float64;
    exclude_rows::Union{Nothing,AbstractVector{Int}}=nothing,
)::Float64
    (coeff <= 0.0 || isempty(Q)) && return 0.0
    nu, nr = size(Q)
    c = 0.5 * (wlo + whi)
    a = 0.5 * (whi - wlo) + max(0.0, guard_eV)
    a <= 1e-12 && return 0.0
    inv_a2 = 1.0 / (a * a)

    use_mask = !isnothing(exclude_rows) && !isempty(exclude_rows)
    keep_rows = use_mask ? begin
        ex = Set{Int}(exclude_rows)
        Int[i for i in 1:nu if !(i in ex)]
    end : Int[]
    use_mask && isempty(keep_rows) && return 0.0

    Q_eff = use_mask ? Q[keep_rows, :] : Q
    e_eff = use_mask ? e_unfrz[keep_rows] : e_unfrz
    nu_eff = length(e_eff)

    DQ = Matrix{ComplexF64}(undef, nu_eff, nr)
    @inbounds for j in 1:nr, i in 1:nu_eff
        DQ[i, j] = e_eff[i] * Q_eff[i, j]
    end
    B = Q_eff' * DQ
    F = eigen(Hermitian(0.5 .* (B .+ B')))
    vals = F.values
    V = F.vectors

    phi_sum = 0.0
    dphi = Vector{Float64}(undef, nr)
    @inbounds for m in 1:nr
        p, dp = _phi_and_dphi(vals[m], c, inv_a2)
        phi_sum += p
        dphi[m] = dp
    end

    if !isnothing(GQ) && any(!=(0.0), dphi)
        Vd = V .* transpose(dphi)
        phi_prime_B = Vd * V'
        if use_mask
            dQ_sub = Matrix{ComplexF64}(undef, nu_eff, nr)
            mul!(dQ_sub, DQ, phi_prime_B)
            @inbounds for j in 1:nr, (ii, r) in enumerate(keep_rows)
                GQ[r, j] += ComplexF64(2.0 * coeff) * dQ_sub[ii, j]
            end
        else
            mul!(GQ, DQ, phi_prime_B, ComplexF64(2.0 * coeff), ComplexF64(1.0))
        end
    end
    return coeff * phi_sum
end

"""
    fermi_target_weights(e_unfrz, ut_local, ef; alpha=1.5, sigma_eV=0.15) -> Vector{Float64}

Per-target-row weights `w_i = 1 + alpha * exp(-((E_i - E_F)/sigma_eV)^2)` emphasizing
deep/near-Fermi states inside `ut_local`.
"""
function fermi_target_weights(
    e_unfrz::AbstractVector{<:Real},
    ut_local::AbstractVector{<:Integer},
    ef::Real;
    alpha::Float64=1.5,
    sigma_eV::Float64=0.15,
)::Vector{Float64}
    inv_s2 = 1.0 / (max(sigma_eV, 1e-3)^2)
    ef_f = Float64(ef)
    out = Vector{Float64}(undef, length(ut_local))
    @inbounds for (j, idx) in enumerate(ut_local)
        de = Float64(e_unfrz[idx]) - ef_f
        out[j] = 1.0 + alpha * exp(-de * de * inv_s2)
    end
    return out
end

@inline function _sigmoid_clamped(z::Float64)::Float64
    if z >= 35.0
        return 1.0
    elseif z <= -35.0
        return 0.0
    end
    return 1.0 / (1.0 + exp(-z))
end

"""
    spectral_coverage_penalty_and_grad!(GU_k, U_k, E_k, wlo, whi, n_target_k, tau_eV,
                                        coeff_miss, coeff_spur) -> Float64

Differentiable smooth-window occupancy loss on `H_W(k) = U_k' * diag(E_k) * U_k`:
`f_win(e) = sigma((e - wlo)/tau) - sigma((e - whi)/tau)`, `Delta = sum_m f_win(eps_m) - n_target_k`,
`J = coeff_miss * max(0, -Delta)^2 + coeff_spur * max(0, Delta)^2`.
Accumulates the exact Euclidean Wirtinger gradient `GU_k .+= 2 * diag(E_k) * U_k * V * diag(c_eff * f') * V'`.
"""
function spectral_coverage_penalty_and_grad!(
    GU_k::Union{Nothing,AbstractMatrix{ComplexF64}},
    U_k::AbstractMatrix{ComplexF64},
    E_k::AbstractVector{<:Real},
    wlo::Float64,
    whi::Float64,
    n_target_k::Float64,
    tau_eV::Float64,
    coeff_miss::Float64,
    coeff_spur::Float64,
)::Float64
    ((coeff_miss <= 0.0 && coeff_spur <= 0.0) || isempty(U_k)) && return 0.0
    nb, nw = size(U_k)
    width = max(whi - wlo, 1e-4)
    tau = clamp(min(tau_eV, 0.10 * width), 1e-3, 0.05)
    inv_tau = 1.0 / tau

    EU = Matrix{ComplexF64}(undef, nb, nw)
    @inbounds for j in 1:nw, i in 1:nb
        EU[i, j] = Float64(E_k[i]) * U_k[i, j]
    end
    H_raw = U_k' * EU
    F = eigen(Hermitian(0.5 .* (H_raw .+ H_raw')))
    vals = F.values
    V = F.vectors

    n_occ = 0.0
    df = Vector{Float64}(undef, nw)
    @inbounds for m in 1:nw
        em = vals[m]
        s_lo = _sigmoid_clamped((em - wlo) * inv_tau)
        s_hi = _sigmoid_clamped((em - whi) * inv_tau)
        n_occ += (s_lo - s_hi)
        df[m] = (s_lo * (1.0 - s_lo) - s_hi * (1.0 - s_hi)) * inv_tau
    end
    delta = n_occ - n_target_k
    if delta < 0.0
        coeff_miss <= 0.0 && return 0.0
        jval = coeff_miss * delta * delta
        c_eff = 2.0 * coeff_miss * delta
    elseif delta > 0.0
        coeff_spur <= 0.0 && return 0.0
        jval = coeff_spur * delta * delta
        c_eff = 2.0 * coeff_spur * delta
    else
        return 0.0
    end

    if !isnothing(GU_k) && c_eff != 0.0
        cd = c_eff .* df
        Vd = V .* transpose(cd)
        M_k = Vd * V'
        mul!(GU_k, EU, M_k, ComplexF64(2.0), ComplexF64(1.0))
    end
    return jval
end

"""
    complementary_ghost_audit(E, U, frozen_ids, win; tol_eV=0.0)

Exact training-grid spectral audit separating on-grid complementary Ritz ghosts
from off-grid Fourier interpolation artifacts.
"""
function complementary_ghost_audit(
    E::AbstractVector{<:AbstractVector{<:Real}},
    U::AbstractVector{<:AbstractMatrix{ComplexF64}},
    frozen_ids::AbstractVector{<:AbstractVector{<:Integer}},
    win::Tuple{Float64,Float64};
    tol_eV::Float64=0.0,
)
    wlo, whi = win[1] - tol_eV, win[2] + tol_eV
    nk = length(E)
    excess_per_k = zeros(Int, nk)
    missing_per_k = zeros(Int, nk)
    max_frz_err = 0.0
    for k in 1:nk
        ek = Float64.(E[k])
        Uk = U[k]
        Hk_raw = Uk' * (ek .* Uk)
        Hk = Hermitian(0.5 .* (Hk_raw .+ Hk_raw'))
        ew = eigvals(Hk)
        n_ao_win = count(x -> wlo <= x <= whi, ek)
        n_w_win = count(x -> wlo <= x <= whi, ew)
        excess_per_k[k] = max(0, n_w_win - n_ao_win)
        missing_per_k[k] = max(0, n_ao_win - n_w_win)
        if !isempty(frozen_ids[k])
            P = Uk * Uk'
            for idx in frozen_ids[k]
                err = norm(@view(P[:, idx]) .- (1:length(ek) .== idx))
                err > max_frz_err && (max_frz_err = err)
            end
        end
    end
    return (;
        total_excess_ongrid=sum(excess_per_k),
        total_missing_ongrid=sum(missing_per_k),
        max_excess_per_k=isempty(excess_per_k) ? 0 : maximum(excess_per_k),
        max_frozen_proj_err=max_frz_err,
        excess_per_k=excess_per_k,
        missing_per_k=missing_per_k,
    )
end

end # module OuterBufferPolicy
