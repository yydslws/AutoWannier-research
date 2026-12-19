# V7 Metal Spectral-Coverage Losses:
#   - Scheme A: Multi-energy cumulative DOS matching (L_spec) using the EXACT same
#     sigmoid on both AO and Wannier spectra, anchored at the lower window edge E_l,
#     with Fermi-level weighting and optional tau annealing.
#   - Scheme B: Direct S(k)-metric target-subspace projection-miss penalty (L_miss)
#     in the S-orthonormal AO eigenbasis (C_k' * S_k * C_k = I).
#
# Kept in a standalone module so workflow/outer_buffer_policy.jl stays compact (<20 KiB).

module SpectralCoverage

using LinearAlgebra

export build_dos_energy_samples,
       annealed_dos_tau,
       cumulative_dos_ao,
       cumulative_dos_penalty_and_grad!,
       projection_miss_penalty_and_grad!

@inline function _sigmoid_clamped(z::Float64)::Float64
    if z >= 35.0
        return 1.0
    elseif z <= -35.0
        return 0.0
    end
    return 1.0 / (1.0 + exp(-z))
end

"""
    build_dos_energy_samples(wlo, whi, ef; n_pts=7, ef_alpha=1.5, ef_sigma_eV=0.12)

Place `n_pts` energy sampling points spanning `(wlo, whi]` (excluding `wlo` where
`N_tilde(wlo) == 0` identically) with normalized weights emphasizing near-`E_F` energies.
"""
function build_dos_energy_samples(
    wlo::Float64,
    whi::Float64,
    ef::Float64;
    n_pts::Int=7,
    ef_alpha::Float64=1.5,
    ef_sigma_eV::Float64=0.12,
)::Tuple{Vector{Float64},Vector{Float64}}
    np = max(1, n_pts)
    width = max(whi - wlo, 1e-4)
    # Place samples at (j / np) of the window so the top point enforces total state count
    e_samples = Float64[wlo + width * (j / np) for j in 1:np]
    inv_s2 = 1.0 / (max(ef_sigma_eV, 1e-3)^2)
    w_raw = Float64[1.0 + ef_alpha * exp(-((ej - ef)^2) * inv_s2) for ej in e_samples]
    w_sum = sum(w_raw)
    w_samples = w_raw ./ (w_sum > 0.0 ? w_sum : 1.0)
    return e_samples, w_samples
end

"""Geometric annealing schedule from `tau_start` to `tau_end` across fraction `frac in [0, 1]`."""
function annealed_dos_tau(tau_start::Float64, tau_end::Float64, frac::Float64)::Float64
    f = clamp(frac, 0.0, 1.0)
    ts = max(tau_start, 1e-3)
    te = max(tau_end, 1e-3)
    return exp((1.0 - f) * log(ts) + f * log(te))
end

"""
    cumulative_dos_ao(E_k, e_samples, wlo, tau_eV) -> Vector{Float64}

Compute smooth anchored cumulative AO state counts
`N_tilde_AO(E_j) = sum_n [sigma((E_j - E_n)/tau) - sigma((wlo - E_n)/tau)]`.
"""
function cumulative_dos_ao(
    E_k::AbstractVector{<:Real},
    e_samples::AbstractVector{Float64},
    wlo::Float64,
    tau_eV::Float64,
)::Vector{Float64}
    inv_tau = 1.0 / max(tau_eV, 1e-3)
    out = zeros(Float64, length(e_samples))
    @inbounds for j in eachindex(e_samples)
        ej = e_samples[j]
        acc = 0.0
        for e in E_k
            ef = Float64(e)
            acc += _sigmoid_clamped((ej - ef) * inv_tau) - _sigmoid_clamped((wlo - ef) * inv_tau)
        end
        out[j] = acc
    end
    return out
end

"""
    cumulative_dos_penalty_and_grad!(GU_k, U_k, E_k, e_samples, w_samples, n_ao_cum,
                                     wlo, tau_eV, coeff) -> Float64

Scheme A: multi-energy cumulative DOS matching loss on `H_W(k) = U_k' * diag(E_k) * U_k`:
`L_spec = coeff * sum_j w_j * (N_tilde_W(E_j) - N_tilde_AO(E_j))^2`.
Both AO and Wannier sides use the exact same sigmoid with smoothing width `tau_eV`.
Accumulates the exact Euclidean Wirtinger gradient into `GU_k` (matching `real(dot(GU_k, dU_k))`).
"""
function cumulative_dos_penalty_and_grad!(
    GU_k::Union{Nothing,AbstractMatrix{ComplexF64}},
    U_k::AbstractMatrix{ComplexF64},
    E_k::AbstractVector{<:Real},
    e_samples::AbstractVector{Float64},
    w_samples::AbstractVector{Float64},
    n_ao_cum::AbstractVector{Float64},
    wlo::Float64,
    tau_eV::Float64,
    coeff::Float64,
)::Float64
    (coeff <= 0.0 || isempty(U_k) || isempty(e_samples)) && return 0.0
    nb, nw = size(U_k)
    ns = length(e_samples)
    tau = max(tau_eV, 1e-3)
    inv_tau = 1.0 / tau

    EU = Matrix{ComplexF64}(undef, nb, nw)
    @inbounds for j in 1:nw, i in 1:nb
        EU[i, j] = Float64(E_k[i]) * U_k[i, j]
    end
    H_raw = U_k' * EU
    F = eigen(Hermitian(0.5 .* (H_raw .+ H_raw')))
    vals = F.values
    V = F.vectors

    # Precompute sigma((wlo - eps_m)/tau) once per band
    s_lo = Vector{Float64}(undef, nw)
    ds_lo = Vector{Float64}(undef, nw)
    @inbounds for m in 1:nw
        sl = _sigmoid_clamped((wlo - vals[m]) * inv_tau)
        s_lo[m] = sl
        ds_lo[m] = sl * (1.0 - sl)
    end

    jval = 0.0
    d_eps = zeros(Float64, nw)
    @inbounds for j in 1:ns
        ej = e_samples[j]
        wj = w_samples[j]
        nw_j = 0.0
        for m in 1:nw
            nw_j += _sigmoid_clamped((ej - vals[m]) * inv_tau) - s_lo[m]
        end
        delta_j = nw_j - n_ao_cum[j]
        jval += wj * delta_j * delta_j
        if !isnothing(GU_k) && delta_j != 0.0
            scale_j = -2.0 * coeff * wj * delta_j * inv_tau
            for m in 1:nw
                sj = _sigmoid_clamped((ej - vals[m]) * inv_tau)
                d_eps[m] += scale_j * (sj * (1.0 - sj) - ds_lo[m])
            end
        end
    end

    if !isnothing(GU_k) && any(!=(0.0), d_eps)
        Vd = V .* transpose(d_eps)
        M_k = Vd * V'
        mul!(GU_k, EU, M_k, ComplexF64(2.0), ComplexF64(1.0))
    end
    return coeff * jval
end

"""
    projection_miss_penalty_and_grad!(GU_k, U_k, tgt_rows, weights, coeff) -> Float64

Scheme B: direct S(k)-metric target-subspace projection-miss penalty in the
S-orthonormal AO eigenbasis (`C_k' S_k C_k = I`), where `p_{nk} = sum_c |U_k[n, c]|^2`:
`L_miss = coeff * sum_{n in tgt_rows} w_n * (1 - p_{nk})^2`.
Exact Wirtinger gradient: `GU_k[n, c] += -4 * coeff * w_n * (1 - p_{nk}) * U_k[n, c]`.
"""
function projection_miss_penalty_and_grad!(
    GU_k::Union{Nothing,AbstractMatrix{ComplexF64}},
    U_k::AbstractMatrix{ComplexF64},
    tgt_rows::AbstractVector{<:Integer},
    weights::AbstractVector{Float64},
    coeff::Float64,
)::Float64
    (coeff <= 0.0 || isempty(U_k) || isempty(tgt_rows)) && return 0.0
    nw = size(U_k, 2)
    jval = 0.0
    @inbounds for (ii, row) in enumerate(tgt_rows)
        p = 0.0
        for c in 1:nw
            p += abs2(U_k[row, c])
        end
        miss = 1.0 - p
        wi = weights[ii]
        jval += wi * miss * miss
        if !isnothing(GU_k) && miss != 0.0
            scale = -4.0 * coeff * wi * miss
            for c in 1:nw
                GU_k[row, c] += scale * U_k[row, c]
            end
        end
    end
    return coeff * jval
end

end # module SpectralCoverage
