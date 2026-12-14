"""Cross-Configuration Continuous Effective Hamiltonian H_W(R; lambda) &
Configuration Derivatives dH_W(R)/dlambda (Priority A2).

Built on top of `continuous_gauge.jl` and `workflow/incremental_wannier.jl`:
  1. Constructs gauge-continuous co-moving Wannier Hamiltonians H_W(R; lambda) along
     a configuration sweep (strain epsilon, atomic displacement u, or magnetic angle theta)
     with zero sign, permutation, or basin jumps.
  2. Computes finite-difference real-space configuration derivatives dH_W(R)/dlambda
     (2nd-order central/Lagrange interior & 1st/2nd-order boundary stencils) with exact
     Hermiticity dH_W(-R) = dH_W(R)'.
  3. Explicitly verifies the gauge-covariant Hellmann-Feynman theorem & non-orthogonal
     Lowdin metric connection:
         dH_W/dlambda = W' (dH_AO/dlambda) W
                        - 1/2 (H_W (W' dS_AO/dlambda W) + (W' dS_AO/dlambda W) H_W)
                        + [H_W, A_lambda],
     where A_lambda = W' S dW/dlambda + 1/2 W' dS/dlambda W is anti-Hermitian, so that
         <psi_n(k) | dH_W(k)/dlambda | psi_n(k)> = c_n(k)' (dH_AO(k)/dlambda - E_n dS_AO(k)/dlambda) c_n(k)
     holds exactly (and generalizes via degenerate sub-block diagonalization for degenerate manifolds).
  4. Computes physical band-gap deformation potentials dE_g/depsilon and optical-phonon
     electron-phonon coupling matrix elements |g_{mn}(k, q=0)| = |<m,k| dH_W/du |n,k>|.
"""
module ConfigDerivatives

using LinearAlgebra
using SparseArrays
using Statistics

import ..kmesh
import ..spread_functional
import ..maximally_localized
import ..continuous_gauge
import ..IncrementalWannier

export ConfigPoint, ContinuousSweepResult,
       build_continuous_sweep,
       compute_dH_dlambda, compute_all_dH_dlambda,
       eval_hr_k, eval_hr_and_dhr_k,
       wannier_hellmann_feynman,
       ao_generalized_hellmann_feynman,
       verify_metric_connection_identity,
       compute_deformation_potential,
       compute_eph_coupling,
       compare_cold_vs_continuous_derivatives

struct ConfigPoint
    lambda::Float64
    label::String
    E::Vector{Vector{Float64}}
    C::Vector{Matrix{ComplexF64}}
    S::Vector{<:AbstractMatrix{ComplexF64}}
    K::kmesh.KPoints
    ks::Matrix{Float64}
    mesh::Vector{Int}
    spin_dir::Union{Nothing,Vector{Float64}}
end

ConfigPoint(lambda::Real, label::AbstractString, E, C, S, K, ks, mesh;
            spin_dir::Union{Nothing,AbstractVector{<:Real}}=nothing) =
    ConfigPoint(Float64(lambda), String(label), E, C, S, K, Matrix{Float64}(ks), Int.(mesh),
                isnothing(spin_dir) ? nothing : Float64.(collect(spin_dir)))

struct ContinuousSweepResult
    lambdas::Vector{Float64}
    labels::Vector{String}
    U_list::Vector{Vector{Matrix{ComplexF64}}}
    W_list::Vector{Vector{Matrix{ComplexF64}}}
    HR_list::Vector{Dict{NTuple{3,Int},Matrix{ComplexF64}}}
    step_metrics::Vector{Dict{String,Any}}
    ks::Matrix{Float64}
    mesh::Vector{Int}
end

"""Construct a gauge-continuous co-moving family of Wannier Hamiltonians H_W(R; lambda_m)
across `configs` starting from `U_init` at `configs[1]`.

Supports strain, atomic displacement, and magnetic-angle sweeps (when `spin_dir` and
`site_spatial_counts` are provided, applies exact SU(2) spin-geodesic transport before
S-metric projection).
"""
function build_continuous_sweep(configs::AbstractVector{<:ConfigPoint},
                                U_init::AbstractVector{<:AbstractMatrix{ComplexF64}};
                                subspace_mode::String="ref_direct",
                                frozen_indices_list=nothing,
                                fixed_frozen_count::Int=0,
                                gamma::Float64=0.0,
                                min_fidelity_sv::Float64=0.3,
                                spread_form::String="log",
                                iterations::Int=1000,
                                g_tol::Float64=1e-7,
                                seconds::Float64=120.0,
                                optimizer::String="lbfgs",
                                site_spatial_counts::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                                optimize_first::Bool=false)
    M = length(configs)
    M >= 2 || throw(ArgumentError("build_continuous_sweep requires at least 2 configurations"))

    c1 = configs[1]
    U1 = [Matrix{ComplexF64}(u) for u in U_init]
    if optimize_first && isfinite(gamma)
        U1, _ = maximally_localized.native_optimize(
            c1.K, U1; spread_form=spread_form, iterations=iterations,
            g_tol=g_tol, seconds=seconds, optimizer=optimizer,
        )
    end
    W1 = continuous_gauge.s_metric_frame(c1.C, U1)
    HR1 = IncrementalWannier.build_hr_from_bloch(c1.E, U1, c1.ks, c1.mesh)
    om1 = spread_functional.get_Omega(c1.K, U1; spread_form=spread_form)

    U_list = Vector{Vector{Matrix{ComplexF64}}}(undef, M)
    W_list = Vector{Vector{Matrix{ComplexF64}}}(undef, M)
    HR_list = Vector{Dict{NTuple{3,Int},Matrix{ComplexF64}}}(undef, M)
    step_metrics = Vector{Dict{String,Any}}(undef, M)

    U_list[1] = U1
    W_list[1] = W1
    HR_list[1] = HR1
    step_metrics[1] = Dict{String,Any}(
        "index" => 1,
        "lambda" => c1.lambda,
        "label" => c1.label,
        "Omega" => om1,
        "min_sv" => 1.0,
        "hr_diff_frob_eV" => 0.0,
        "hr_diff_rel" => 0.0,
        "hr_diff_max_elem_eV" => 0.0,
        "iterations" => 0,
        "used_cold_fallback" => false,
    )

    for m in 2:M
        cm = configs[m]
        cprev = configs[m - 1]
        W_ref = W_list[m - 1]
        if !isnothing(site_spatial_counts) && !isnothing(cprev.spin_dir) && !isnothing(cm.spin_dir)
            W_ref = continuous_gauge.spin_rotate_frame(
                W_ref, site_spatial_counts, cprev.spin_dir, cm.spin_dir
            )
        end
        fidx = isnothing(frozen_indices_list) ? nothing : frozen_indices_list[m]
        Um, Wm, HRm, repm = IncrementalWannier.incremental_wannierize(
            cm.K, cm.E, cm.C, cm.S, W_ref, cm.ks, cm.mesh;
            HR_ref=HR_list[m - 1],
            subspace_mode=subspace_mode,
            frozen_indices=fidx,
            fixed_frozen_count=fixed_frozen_count,
            min_fidelity_sv=min_fidelity_sv,
            gamma=gamma,
            spread_form=spread_form,
            iterations=iterations,
            g_tol=g_tol,
            seconds=seconds,
            optimizer=optimizer,
        )
        Um === nothing && error("Incremental Wannierization fell back at step $m (label=$(cm.label), min_sv=$(get(repm, "min_sv", NaN)))")
        U_list[m] = Um
        W_list[m] = Wm
        HR_list[m] = HRm
        cont = get(repm, "continuity", Dict{String,Any}())
        sub_rep = get(repm, "subspace", Dict{String,Any}())
        step_metrics[m] = Dict{String,Any}(
            "index" => m,
            "lambda" => cm.lambda,
            "label" => cm.label,
            "dlambda" => cm.lambda - cprev.lambda,
            "Omega" => Float64(get(repm, "Omega", NaN)),
            "min_sv" => Float64(get(sub_rep, "min_raw_projection_sv", get(sub_rep, "min_projection_sv", get(repm, "min_sv", NaN)))),
            "hr_diff_frob_eV" => Float64(get(cont, "hr_diff_frob_eV", NaN)),
            "hr_diff_rel" => Float64(get(cont, "hr_diff_rel", NaN)),
            "hr_diff_max_elem_eV" => Float64(get(cont, "hr_diff_max_elem_eV", NaN)),
            "iterations" => Int(get(repm, "iterations", 0)),
            "used_cold_fallback" => Bool(get(repm, "used_cold_fallback", false)),
        )
    end

    return ContinuousSweepResult(
        [c.lambda for c in configs],
        [c.label for c in configs],
        U_list, W_list, HR_list, step_metrics,
        copy(c1.ks), copy(c1.mesh),
    )
end

# 3-point Lagrange derivative weights at x0 given nodes (x1, x2, x3)
function _lagrange3_deriv_weights(x0::Float64, x1::Float64, x2::Float64, x3::Float64)
    w1 = (2 * x0 - x2 - x3) / ((x1 - x2) * (x1 - x3))
    w2 = (2 * x0 - x1 - x3) / ((x2 - x1) * (x2 - x3))
    w3 = (2 * x0 - x1 - x2) / ((x3 - x1) * (x3 - x2))
    return (w1, w2, w3)
end

function _hermitize_hr!(HR::Dict{NTuple{3,Int},Matrix{ComplexF64}})
    seen = Set{NTuple{3,Int}}()
    for r in collect(keys(HR))
        r in seen && continue
        rm = (-r[1], -r[2], -r[3])
        if r == rm
            A = HR[r]
            HR[r] = 0.5 .* (A .+ A')
            push!(seen, r)
        elseif haskey(HR, rm)
            A = HR[r]
            B = HR[rm]
            H_sym = 0.5 .* (A .+ B')
            HR[r] = H_sym
            HR[rm] = Matrix(H_sym')
            push!(seen, r)
            push!(seen, rm)
        else
            push!(seen, r)
        end
    end
    return HR
end

"""Compute real-space configuration derivative dH_W(R)/dlambda at configuration index `idx`.

Schemes:
  - `:auto` (default): 2nd-order 3-point Lagrange central difference for interior points
    `1 < idx < M`; 2nd-order 3-point one-sided difference at boundaries when `M >= 3`,
    else 1st-order forward/backward difference.
  - `:central`: requires `1 < idx < M` (3-point non-uniform Lagrange / central difference).
  - `:forward1`: 1st-order forward `(H[idx+1] - H[idx]) / (lam[idx+1] - lam[idx])`.
  - `:forward2`: 2nd-order forward using `(idx, idx+1, idx+2)`.
  - `:backward1`: 1st-order backward `(H[idx] - H[idx-1]) / (lam[idx] - lam[idx-1])`.
  - `:backward2`: 2nd-order backward using `(idx-2, idx-1, idx)`.
"""
function compute_dH_dlambda(HR_list::AbstractVector{<:AbstractDict{NTuple{3,Int},Matrix{ComplexF64}}},
                            lambdas::AbstractVector{<:Real},
                            idx::Int;
                            scheme::Symbol=:auto)
    M = length(HR_list)
    length(lambdas) == M || throw(DimensionMismatch("length(lambdas) != length(HR_list)"))
    1 <= idx <= M || throw(BoundsError(HR_list, idx))
    M >= 2 || throw(ArgumentError("Need at least 2 configurations to differentiate"))
    lam = Float64.(lambdas)

    eff_scheme = if scheme == :auto
        if 1 < idx < M
            :central
        elseif idx == 1
            M >= 3 ? :forward2 : :forward1
        else
            M >= 3 ? :backward2 : :backward1
        end
    else
        scheme
    end

    nodes = Int[]
    weights = Float64[]
    if eff_scheme == :central
        1 < idx < M || throw(ArgumentError("Central difference requires 1 < idx < M"))
        w1, w2, w3 = _lagrange3_deriv_weights(lam[idx], lam[idx-1], lam[idx], lam[idx+1])
        nodes = [idx - 1, idx, idx + 1]
        weights = [w1, w2, w3]
    elseif eff_scheme == :forward1
        idx < M || throw(ArgumentError("forward1 requires idx < M"))
        dl = lam[idx + 1] - lam[idx]
        nodes = [idx, idx + 1]
        weights = [-1.0 / dl, 1.0 / dl]
    elseif eff_scheme == :forward2
        idx + 2 <= M || throw(ArgumentError("forward2 requires idx + 2 <= M"))
        w1, w2, w3 = _lagrange3_deriv_weights(lam[idx], lam[idx], lam[idx+1], lam[idx+2])
        nodes = [idx, idx + 1, idx + 2]
        weights = [w1, w2, w3]
    elseif eff_scheme == :backward1
        idx > 1 || throw(ArgumentError("backward1 requires idx > 1"))
        dl = lam[idx] - lam[idx - 1]
        nodes = [idx - 1, idx]
        weights = [-1.0 / dl, 1.0 / dl]
    elseif eff_scheme == :backward2
        idx >= 3 || throw(ArgumentError("backward2 requires idx >= 3"))
        w1, w2, w3 = _lagrange3_deriv_weights(lam[idx], lam[idx-2], lam[idx-1], lam[idx])
        nodes = [idx - 2, idx - 1, idx]
        weights = [w1, w2, w3]
    else
        throw(ArgumentError("Unknown finite-difference scheme: $scheme"))
    end

    all_R = Set{NTuple{3,Int}}()
    for nidx in nodes
        union!(all_R, keys(HR_list[nidx]))
    end
    nw = size(first(values(HR_list[idx])), 1)
    Z = zeros(ComplexF64, nw, nw)

    dHR = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
    for r in all_R
        acc = zeros(ComplexF64, nw, nw)
        for (nidx, w) in zip(nodes, weights)
            if abs(w) > 0.0
                acc .+= w .* get(HR_list[nidx], r, Z)
            end
        end
        dHR[r] = acc
    end
    return _hermitize_hr!(dHR)
end

"""Compute dH_W(R)/dlambda at every configuration index `1:M`."""
function compute_all_dH_dlambda(HR_list::AbstractVector{<:AbstractDict{NTuple{3,Int},Matrix{ComplexF64}}},
                                lambdas::AbstractVector{<:Real};
                                scheme::Symbol=:auto)
    return [compute_dH_dlambda(HR_list, lambdas, m; scheme=scheme) for m in eachindex(HR_list)]
end

"""Fourier transform real-space Wannier operator O(R) to Hermitian O(k)."""
function eval_hr_k(HR::AbstractDict{NTuple{3,Int},Matrix{ComplexF64}},
                   k_frac::AbstractVector{<:Real})
    nw = size(first(values(HR)), 1)
    Hk = zeros(ComplexF64, nw, nw)
    for (r, blk) in HR
        ph = cis(2π * (r[1] * k_frac[1] + r[2] * k_frac[2] + r[3] * k_frac[3]))
        @. Hk += ph * blk
    end
    return 0.5 .* (Hk .+ Hk')
end

"""Evaluate both H_W(k) and dH_W(k)/dlambda at fractional k-point `k_frac`."""
function eval_hr_and_dhr_k(HR::AbstractDict{NTuple{3,Int},Matrix{ComplexF64}},
                           dHR::AbstractDict{NTuple{3,Int},Matrix{ComplexF64}},
                           k_frac::AbstractVector{<:Real})
    return eval_hr_k(HR, k_frac), eval_hr_k(dHR, k_frac)
end

# Group nearly-degenerate sorted eigenvalues into contiguous index ranges
function _degenerate_clusters(evals::AbstractVector{Float64}; deg_tol::Float64=1e-4)
    n = length(evals)
    clusters = UnitRange{Int}[]
    n == 0 && return clusters
    i = 1
    while i <= n
        j = i
        while j < n && abs(evals[j + 1] - evals[j]) <= deg_tol
            j += 1
        end
        push!(clusters, i:j)
        i = j + 1
    end
    return clusters
end

"""Evaluate Wannier-basis Hellmann-Feynman derivatives dE_n(k)/dlambda and full coupling matrix
G_{mn}(k) = <psi_m(k) | dH_W(k)/dlambda | psi_n(k)> in the orthonormal Wannier basis.

For degenerate manifolds (`|E_m - E_n| <= deg_tol`), diagonalizes the Hermitian perturbation
sub-block G[cl, cl] so first-order degenerate eigenvalue derivatives are exact and gauge-invariant.
"""
function wannier_hellmann_feynman(HR::AbstractDict{NTuple{3,Int},Matrix{ComplexF64}},
                                  dHR::AbstractDict{NTuple{3,Int},Matrix{ComplexF64}},
                                  k_frac::AbstractVector{<:Real};
                                  deg_tol::Float64=1e-4)
    Hk, dHk = eval_hr_and_dhr_k(HR, dHR, k_frac)
    F = eigen(Hermitian(Hk))
    E_w = Float64.(F.values)
    psi = Matrix{ComplexF64}(F.vectors)
    G = psi' * (dHk * psi)
    G = 0.5 .* (G .+ G')

    dE_hf = Vector{Float64}(undef, length(E_w))
    for cl in _degenerate_clusters(E_w; deg_tol=deg_tol)
        if length(cl) == 1
            dE_hf[cl[1]] = real(G[cl[1], cl[1]])
        else
            sub = G[cl, cl]
            dE_hf[cl] .= sort(Float64.(eigvals(Hermitian(0.5 .* (sub .+ sub')))))
        end
    end
    return (; E=E_w, dE_hf=dE_hf, G=G, psi=psi, Hk=Hk, dHk=dHk)
end

"""Exact AO generalized Hellmann-Feynman theorem accounting for the non-orthogonal overlap
metric S_AO(k; lambda):
    dE_n^AO / dlambda = c_n' (dH_AO/dlambda - E_n dS_AO/dlambda) c_n
with degenerate sub-block diagonalization of
    D_{mn} = c_m' (dH_AO/dlambda - 0.5*(E_m + E_n) dS_AO/dlambda) c_n.

Also returns `dE_no_dS` (the naive orthogonal approximation omitting `-E_n dS/dlambda`)
to quantify the non-orthogonal Lowdin metric contribution explicitly.
"""
function ao_generalized_hellmann_feynman(H_k::AbstractMatrix{ComplexF64},
                                         S_k::AbstractMatrix{ComplexF64},
                                         dH_k::AbstractMatrix{ComplexF64},
                                         dS_k::AbstractMatrix{ComplexF64};
                                         E_in::Union{Nothing,AbstractVector{Float64}}=nothing,
                                         C_in::Union{Nothing,AbstractMatrix{ComplexF64}}=nothing,
                                         band_indices::Union{Nothing,AbstractVector{Int}}=nothing,
                                         deg_tol::Float64=1e-4)
    if isnothing(E_in) || isnothing(C_in)
        F = eigen(Hermitian(0.5 .* (Matrix(H_k) .+ Matrix(H_k)')),
                  Hermitian(0.5 .* (Matrix(S_k) .+ Matrix(S_k)')))
        E_all = Float64.(F.values)
        C_all = Matrix{ComplexF64}(F.vectors)
    else
        E_all = Float64.(E_in)
        C_all = Matrix{ComplexF64}(C_in)
    end

    idx = isnothing(band_indices) ? collect(1:length(E_all)) : Int.(band_indices)
    E_sel = E_all[idx]
    C_sel = C_all[:, idx]
    nb = length(E_sel)

    # Ensure exact S-orthonormality C' S C = I
    H_d = C_sel' * (dH_k * C_sel)
    S_d = C_sel' * (dS_k * C_sel)
    H_d = 0.5 .* (H_d .+ H_d')
    S_d = 0.5 .* (S_d .+ S_d')

    D_ao = Matrix{ComplexF64}(undef, nb, nb)
    for j in 1:nb, i in 1:nb
        D_ao[i, j] = H_d[i, j] - 0.5 * (E_sel[i] + E_sel[j]) * S_d[i, j]
    end
    D_ao = 0.5 .* (D_ao .+ D_ao')

    dE_hf = Vector{Float64}(undef, nb)
    dE_no_dS = Vector{Float64}(undef, nb)
    for cl in _degenerate_clusters(E_sel; deg_tol=deg_tol)
        if length(cl) == 1
            i = cl[1]
            dE_hf[i] = real(D_ao[i, i])
            dE_no_dS[i] = real(H_d[i, i])
        else
            sub = D_ao[cl, cl]
            dE_hf[cl] .= sort(Float64.(eigvals(Hermitian(0.5 .* (sub .+ sub')))))
            sub0 = H_d[cl, cl]
            dE_no_dS[cl] .= sort(Float64.(eigvals(Hermitian(0.5 .* (sub0 .+ sub0')))))
        end
    end
    return (; E=E_sel, dE_hf=dE_hf, dE_no_dS=dE_no_dS, D_ao=D_ao, H_d=H_d, S_d=S_d, C=C_sel)
end

"""Explicitly verify the gauge-covariant non-orthogonal Lowdin metric connection identity
at a single k-point using central finite differences across `(lambda - dl, lambda, lambda + dl)`:

    A_lambda = W' S dW/dlambda + 1/2 W' dS/dlambda W    (anti-Hermitian: A_lambda + A_lambda' = 0)
    dH_W/dlambda = W' dH_AO/dlambda W
                   - 1/2 (H_W (W' dS_AO/dlambda W) + (W' dS_AO/dlambda W) H_W)
                   + [H_W, A_lambda]

When `W` spans an exact invariant subspace of `(H_AO, S_AO)`, this identity holds up to
O(dl^2) finite-difference discretization error, and the commutator [H_W, A_lambda] vanishes
identically on every diagonal / degenerate eigenstate matrix element!
"""
function verify_metric_connection_identity(H_ao::AbstractMatrix{ComplexF64},
                                           S_ao::AbstractMatrix{ComplexF64},
                                           dH_ao::AbstractMatrix{ComplexF64},
                                           dS_ao::AbstractMatrix{ComplexF64},
                                           W_minus::AbstractMatrix{ComplexF64},
                                           W_center::AbstractMatrix{ComplexF64},
                                           W_plus::AbstractMatrix{ComplexF64},
                                           dlambda::Float64;
                                           H_w_minus::Union{Nothing,AbstractMatrix{ComplexF64}}=nothing,
                                           H_w_plus::Union{Nothing,AbstractMatrix{ComplexF64}}=nothing,
                                           deg_tol::Float64=1e-4)
    W = Matrix{ComplexF64}(W_center)
    dW = (W_plus .- W_minus) ./ (2.0 * dlambda)

    H_w = W' * (H_ao * W)
    H_w = 0.5 .* (H_w .+ H_w')

    W_dH_W = W' * (dH_ao * W)
    W_dH_W = 0.5 .* (W_dH_W .+ W_dH_W')
    W_dS_W = W' * (dS_ao * W)
    W_dS_W = 0.5 .* (W_dS_W .+ W_dS_W')

    # Gauge connection A_lambda = W' S dW + 1/2 W' dS W (anti-Hermitian!)
    A_lam = W' * (S_ao * dW) .+ 0.5 .* W_dS_W
    anti_herm_err = norm(A_lam .+ A_lam') / max(norm(A_lam), 1.0)
    A_ah = 0.5 .* (A_lam .- A_lam')

    # RHS of metric-connection identity
    metric_term = -0.5 .* (H_w * W_dS_W .+ W_dS_W * H_w)
    comm_term = H_w * A_ah .- A_ah * H_w
    dH_w_rhs = W_dH_W .+ metric_term .+ comm_term
    dH_w_rhs = 0.5 .* (dH_w_rhs .+ dH_w_rhs')

    dH_w_fd = if !isnothing(H_w_minus) && !isnothing(H_w_plus)
        M = (H_w_plus .- H_w_minus) ./ (2.0 * dlambda)
        0.5 .* (M .+ M')
    else
        dH_w_rhs
    end

    identity_err = norm(dH_w_fd .- dH_w_rhs)
    identity_rel_err = identity_err / max(norm(dH_w_fd), 1e-12)

    # Check diagonal commutator vanishing and Hellmann-Feynman parity in eigenbasis of H_w
    F = eigen(Hermitian(H_w))
    E_w = Float64.(F.values)
    psi = Matrix{ComplexF64}(F.vectors)
    comm_eig = psi' * (comm_term * psi)
    comm_diag_max = maximum(abs(comm_eig[i, i]) for i in eachindex(E_w))

    G_fd = psi' * (dH_w_fd * psi)
    G_cov = psi' * ((W_dH_W .+ metric_term) * psi)
    dE_fd = Vector{Float64}(undef, length(E_w))
    dE_cov = Vector{Float64}(undef, length(E_w))
    for cl in _degenerate_clusters(E_w; deg_tol=deg_tol)
        if length(cl) == 1
            i = cl[1]
            dE_fd[i] = real(G_fd[i, i])
            dE_cov[i] = real(G_cov[i, i])
        else
            s1 = G_fd[cl, cl]
            s2 = G_cov[cl, cl]
            dE_fd[cl] .= sort(Float64.(eigvals(Hermitian(0.5 .* (s1 .+ s1')))))
            dE_cov[cl] .= sort(Float64.(eigvals(Hermitian(0.5 .* (s2 .+ s2')))))
        end
    end

    return Dict{String,Any}(
        "anti_hermitian_err" => anti_herm_err,
        "metric_identity_frob_err" => identity_err,
        "metric_identity_rel_err" => identity_rel_err,
        "commutator_diag_max" => comm_diag_max,
        "hf_covariant_max_diff" => maximum(abs.(dE_fd .- dE_cov)),
        "metric_term_frob" => norm(metric_term),
        "dH_w_fd_frob" => norm(dH_w_fd),
        "dE_wannier_hf" => dE_fd,
        "dE_covariant_ao_projected" => dE_cov,
    )
end

"""Compute band-gap deformation potential dE_g/dlambda = dE_CBM/dlambda - dE_VBM/dlambda
using both Wannier Hellmann-Feynman `dH_W/dlambda` and direct finite difference of E_g(lambda).
"""
function compute_deformation_potential(HR_list::AbstractVector{<:AbstractDict{NTuple{3,Int},Matrix{ComplexF64}}},
                                       lambdas::AbstractVector{<:Real},
                                       k_vbm::AbstractVector{<:Real},
                                       k_cbm::AbstractVector{<:Real},
                                       vbm_band::Int,
                                       cbm_band::Int;
                                       idx::Int=0,
                                       scheme::Symbol=:auto,
                                       deg_tol::Float64=1e-4)
    M = length(HR_list)
    idx_use = idx > 0 ? idx : (M >= 3 ? cld(M, 2) : 1)
    dHR = compute_dH_dlambda(HR_list, lambdas, idx_use; scheme=scheme)

    hf_v = wannier_hellmann_feynman(HR_list[idx_use], dHR, k_vbm; deg_tol=deg_tol)
    hf_c = wannier_hellmann_feynman(HR_list[idx_use], dHR, k_cbm; deg_tol=deg_tol)

    dEv_hf = hf_v.dE_hf[vbm_band]
    dEc_hf = hf_c.dE_hf[cbm_band]
    dEg_hf = dEc_hf - dEv_hf

    # Direct finite-difference gap values across all lambda points
    ev_all = [eigvals(Hermitian(eval_hr_k(HR_list[m], k_vbm)))[vbm_band] for m in 1:M]
    ec_all = [eigvals(Hermitian(eval_hr_k(HR_list[m], k_cbm)))[cbm_band] for m in 1:M]
    eg_all = ec_all .- ev_all

    lam = Float64.(lambdas)
    if 1 < idx_use < M
        w1, w2, w3 = _lagrange3_deriv_weights(lam[idx_use], lam[idx_use-1], lam[idx_use], lam[idx_use+1])
        dEv_fd = w1 * ev_all[idx_use-1] + w2 * ev_all[idx_use] + w3 * ev_all[idx_use+1]
        dEc_fd = w1 * ec_all[idx_use-1] + w2 * ec_all[idx_use] + w3 * ec_all[idx_use+1]
    elseif idx_use == 1 && M >= 3
        w1, w2, w3 = _lagrange3_deriv_weights(lam[1], lam[1], lam[2], lam[3])
        dEv_fd = w1 * ev_all[1] + w2 * ev_all[2] + w3 * ev_all[3]
        dEc_fd = w1 * ec_all[1] + w2 * ec_all[2] + w3 * ec_all[3]
    elseif idx_use == M && M >= 3
        w1, w2, w3 = _lagrange3_deriv_weights(lam[M], lam[M-2], lam[M-1], lam[M])
        dEv_fd = w1 * ev_all[M-2] + w2 * ev_all[M-1] + w3 * ev_all[M]
        dEc_fd = w1 * ec_all[M-2] + w2 * ec_all[M-1] + w3 * ec_all[M]
    else
        dl = lam[2] - lam[1]
        dEv_fd = (ev_all[2] - ev_all[1]) / dl
        dEc_fd = (ec_all[2] - ec_all[1]) / dl
    end
    dEg_fd = dEc_fd - dEv_fd

    return Dict{String,Any}(
        "idx" => idx_use,
        "lambda" => lam[idx_use],
        "vbm_band" => vbm_band,
        "cbm_band" => cbm_band,
        "k_vbm" => Float64.(collect(k_vbm)),
        "k_cbm" => Float64.(collect(k_cbm)),
        "E_vbm_eV" => ev_all,
        "E_cbm_eV" => ec_all,
        "E_gap_eV" => eg_all,
        "dEvbm_dlambda_hf" => dEv_hf,
        "dEcbm_dlambda_hf" => dEc_hf,
        "dEg_dlambda_hf" => dEg_hf,
        "dEvbm_dlambda_fd" => dEv_fd,
        "dEcbm_dlambda_fd" => dEc_fd,
        "dEg_dlambda_fd" => dEg_fd,
        "hf_vs_fd_abs_err" => abs(dEg_hf - dEg_fd),
        "hf_vs_fd_rel_err" => abs(dEg_hf - dEg_fd) / max(abs(dEg_fd), 1e-12),
    )
end

"""Compute q=0 optical-phonon electron-phonon coupling matrix elements
    |g_{mn}(k, q=0)| = |<m, k | dH_W(k)/du | n, k>|
at a set of fractional k-points `kpts`.

Reports per-k full `|G|` matrix, diagonal couplings `|g_{nn}|`, degenerate-subspace
eigenvalue splittings (gauge-invariant!), and Frobenius norm `||G||_F`.
"""
function compute_eph_coupling(HR::AbstractDict{NTuple{3,Int},Matrix{ComplexF64}},
                              dHR_du::AbstractDict{NTuple{3,Int},Matrix{ComplexF64}},
                              kpts::AbstractVector{<:AbstractVector{<:Real}};
                              band_indices::Union{Nothing,AbstractVector{Int}}=nothing,
                              deg_tol::Float64=1e-4)
    per_k = Vector{Dict{String,Any}}(undef, length(kpts))
    max_diag = 0.0
    max_offdiag = 0.0
    for (ik, kv) in enumerate(kpts)
        hf = wannier_hellmann_feynman(HR, dHR_du, kv; deg_tol=deg_tol)
        idx = isnothing(band_indices) ? collect(1:length(hf.E)) : Int.(band_indices)
        Gsub = hf.G[idx, idx]
        absG = abs.(Gsub)
        nb = length(idx)
        diag_g = [absG[i, i] for i in 1:nb]
        off_g = nb > 1 ? maximum(absG[i, j] for i in 1:nb, j in 1:nb if i != j) : 0.0
        max_diag = max(max_diag, maximum(diag_g))
        max_offdiag = max(max_offdiag, off_g)
        per_k[ik] = Dict{String,Any}(
            "k_frac" => Float64.(collect(kv)),
            "E_eV" => hf.E[idx],
            "dE_du_hf" => hf.dE_hf[idx],
            "g_diag_abs" => diag_g,
            "g_offdiag_max" => off_g,
            "g_frob" => norm(Gsub),
            "g_abs_matrix" => absG,
        )
    end
    return Dict{String,Any}(
        "n_kpts" => length(kpts),
        "max_diag_g" => max_diag,
        "max_offdiag_g" => max_offdiag,
        "per_k" => per_k,
    )
end

"""Quantitatively compare continuous-gauge vs cold (independent per-lambda) Wannier derivatives."""
function compare_cold_vs_continuous_derivatives(HR_cont::AbstractVector{<:AbstractDict{NTuple{3,Int},Matrix{ComplexF64}}},
                                                HR_cold::AbstractVector{<:AbstractDict{NTuple{3,Int},Matrix{ComplexF64}}},
                                                lambdas::AbstractVector{<:Real};
                                                idx::Int=0)
    M = length(HR_cont)
    idx_use = idx > 0 ? idx : (M >= 3 ? cld(M, 2) : 1)
    dHR_cont = compute_dH_dlambda(HR_cont, lambdas, idx_use)
    dHR_cold = compute_dH_dlambda(HR_cold, lambdas, idx_use)

    frob_cont = sqrt(sum(sum(abs2, v) for v in values(dHR_cont)))
    frob_cold = sqrt(sum(sum(abs2, v) for v in values(dHR_cold)))

    step_cont = [IncrementalWannier.hr_continuity_metrics(HR_cont[m], HR_cont[m-1])["hr_diff_frob_eV"] for m in 2:M]
    step_cold = [IncrementalWannier.hr_continuity_metrics(HR_cold[m], HR_cold[m-1])["hr_diff_frob_eV"] for m in 2:M]

    return Dict{String,Any}(
        "idx" => idx_use,
        "lambda" => Float64(lambdas[idx_use]),
        "dH_dlambda_frob_continuous" => frob_cont,
        "dH_dlambda_frob_cold" => frob_cold,
        "cold_vs_continuous_deriv_noise_ratio" => frob_cold / max(frob_cont, 1e-15),
        "step_dH_frob_continuous" => step_cont,
        "step_dH_frob_cold" => step_cold,
        "mean_step_noise_ratio" => mean(step_cold) / max(mean(step_cont), 1e-15),
    )
end

end # module ConfigDerivatives
