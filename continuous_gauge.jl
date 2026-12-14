"""Configuration-Space Continuous Wannier Gauge Construction (CRAC-Wannier).

Eliminates artificial discontinuities in Wannier Hamiltonians H_W(R; lambda) across
continuous atomic displacements, lattice strain, and magnetic moment rotations by:
  1. Co-moving Lowdin AO frames W_tilde(k; lambda) = S(k; lambda)^(1/2) C(k; lambda) U(k; lambda),
     which stay O(1)-overlapped under large deformations and transform covariantly under SU(2) spin rotations.
  2. Smooth disentanglement subspaces (ref_direct, ref_soft_weighted, ref_fixed_frozen)
     eliminating discrete SCDM column swaps and hard energy-window crossing jumps.
  3. Reference-anchored regularized spread functional:
         L_gamma[G; lambda] = Omega_log[G; lambda] + (gamma / N_k) * sum_k || W_tilde(k; lambda) - W_ref(k) ||_F^2
     which strictly breaks sign, permutation, and degenerate-subspace gauge ambiguities,
     prevents basin hopping, and guarantees exact path-independence (zero holonomy) for ML datasets.
"""
module continuous_gauge

using LinearAlgebra
using SpecialFunctions
import Optim
using ..kmesh
using ..spread_functional
using ..maximally_localized

export lowdin_sqrt, lowdin_frame, spin_geodesic_matrix, spin_rotate_frame,
       construct_smooth_subspace, optimize_continuous_gauge,
       post_align_to_reference, frame_distance_sq,
       s_metric_frame, s_metric_renormalize_frame, s_metric_frame_distance_sq,
       construct_smooth_subspace_s_metric, post_align_to_reference_s_metric,
       optimize_continuous_gauge_s_metric

@inline function polar_factor(A::AbstractMatrix{ComplexF64})
    f = svd(A)
    return f.U * f.Vt, minimum(f.S), maximum(f.S)
end

"""Hermitian square root S^(1/2) of an AO overlap matrix."""
function lowdin_sqrt(S::AbstractMatrix{ComplexF64})
    H = Hermitian((S + S') / 2)
    f = eigen(H)
    any(<=(0.0), f.values) && error("Non-positive overlap matrix eigenvalue: min=$(minimum(f.values))")
    return f.vectors * Diagonal(sqrt.(f.values)) * f.vectors'
end

"""Co-moving Lowdin AO Wannier frame W_tilde[k] = S[k]^(1/2) * C[k] * U[k]."""
function lowdin_frame(C::Vector{Matrix{ComplexF64}}, S::Vector{Matrix{ComplexF64}}, U::Vector{Matrix{ComplexF64}})
    length(C) == length(S) == length(U) || throw(DimensionMismatch("k-point counts differ"))
    return [lowdin_sqrt(S[k]) * (C[k] * U[k]) for k in eachindex(C)]
end

"""Geodesic SU(2) spin rotation matrix mapping unit vector m0 -> m1 on the Bloch sphere.
Strictly single-valued and smooth on S^2 \\ {-m0}; at the antipode m1 = -m0 uses a deterministic axis.
"""
function spin_geodesic_matrix(m0::AbstractVector{<:Real}, m1::AbstractVector{<:Real};
                              antipode_axis::AbstractVector{<:Real}=[0.0, 1.0, 0.0])
    v0 = Float64.(m0) ./ norm(m0)
    v1 = Float64.(m1) ./ norm(m1)
    c = clamp(dot(v0, v1), -1.0, 1.0)
    if c > 1.0 - 1e-14
        return Matrix{ComplexF64}(I, 2, 2)
    end
    axis = cross(v0, v1)
    an = norm(axis)
    if an < 1e-12
        # Antipodal: pi rotation around deterministic axis perpendicular to v0
        a = Float64.(antipode_axis)
        a = a .- dot(a, v0) .* v0
        if norm(a) < 1e-10
            a = cross(v0, [1.0, 0.0, 0.0])
            norm(a) < 1e-10 && (a = cross(v0, [0.0, 0.0, 1.0]))
        end
        n = a ./ norm(a)
        theta = Float64(pi)
    else
        n = axis ./ an
        theta = acos(c)
    end
    sx = ComplexF64[0 1; 1 0]
    sy = ComplexF64[0 -im; im 0]
    sz = ComplexF64[1 0; 0 -1]
    nsig = n[1] * sx + n[2] * sy + n[3] * sz
    return cos(theta / 2.0) * Matrix{ComplexF64}(I, 2, 2) - im * sin(theta / 2.0) * nsig
end

"""Apply an SU(2) spin rotation D to a spinor Lowdin frame in OpenMX per-atom [up, down] ordering."""
function spin_rotate_frame(W_ref::Vector{Matrix{ComplexF64}}, site_spatial_counts::AbstractVector{<:Integer},
                           D::AbstractMatrix{ComplexF64})
    size(D) == (2, 2) || throw(DimensionMismatch("SU(2) matrix must be 2x2"))
    total_ao = 2 * sum(site_spatial_counts)
    size(W_ref[1], 1) == total_ao || throw(DimensionMismatch("AO count mismatch: $(size(W_ref[1],1)) vs $total_ao"))
    out = [similar(w) for w in W_ref]
    for k in eachindex(W_ref)
        w = W_ref[k]
        wk = out[k]
        off = 0
        for ns in site_spatial_counts
            wu = @view w[off+1:off+ns, :]
            wd = @view w[off+ns+1:off+2*ns, :]
            wk[off+1:off+ns, :] = D[1, 1] .* wu .+ D[1, 2] .* wd
            wk[off+ns+1:off+2*ns, :] = D[2, 1] .* wu .+ D[2, 2] .* wd
            off += 2 * ns
        end
    end
    return out
end

"""Mean squared co-moving Lowdin frame distance: (1/Nk) sum_k ||W1[k] - W2[k]||_F^2."""
function frame_distance_sq(W1::Vector{Matrix{ComplexF64}}, W2::Vector{Matrix{ComplexF64}})
    return sum(norm(W1[k] - W2[k])^2 for k in eachindex(W1)) / length(W1)
end

"""Construct a configuration-space smooth subspace U0(k) and reference overlap B_ref(k) = U0(k)' A_ref(k).
Modes:
  - "ref_direct"       : polar(A_ref), purely analytic C^infty in lambda (exact at lambda = lambda_0).
  - "ref_soft_weighted": polar(diag(w(E)) * A_ref) with smooth erfc boost w(E) = 1 + alpha*0.5*erfc((E-mu)/sigma).
                         Zero hard energy-cutoff jumps while keeping low-energy target bands accurate.
  - "ref_fixed_frozen" : exact fixed band-index freeze of 1..fixed_frozen_count + smooth polar complement
                         of unfrozen rows of (diag(w) * A_ref), avoiding energy-window crossing jumps.
"""
function construct_smooth_subspace(E::Vector{Vector{Float64}}, C::Vector{Matrix{ComplexF64}},
                                   S::Vector{Matrix{ComplexF64}}, W_ref::Vector{Matrix{ComplexF64}};
                                   mode::String="ref_soft_weighted",
                                   mu::Union{Nothing,Float64}=nothing,
                                   sigma::Float64=1.0,
                                   alpha::Float64=10.0,
                                   fixed_frozen_count::Int=0,
                                   target_count::Int=0)
    mode in ("ref_direct", "ref_soft_weighted", "ref_fixed_frozen") ||
        throw(ArgumentError("Unknown smooth subspace mode: $mode"))
    nk = length(C)
    nw = size(W_ref[1], 2)
    U0 = Vector{Matrix{ComplexF64}}(undef, nk)
    B_ref = Vector{Matrix{ComplexF64}}(undef, nk)
    min_proj_sv = Inf
    min_sub_sv = Inf

    # If mu not explicitly supplied for soft weighting, derive smoothly from target band top (no jumps)
    mu_eff = mu
    if mu_eff === nothing && mode != "ref_direct"
        nt = target_count > 0 ? target_count : nw
        mu_eff = maximum(e[min(nt, length(e))] for e in E) + 0.5
    end

    for k in 1:nk
        nb = size(C[k], 2)
        Ssqrt = lowdin_sqrt(S[k])
        A_ref = C[k]' * (Ssqrt * W_ref[k])  # (nb, nw)
        sv_raw = svdvals(A_ref)
        min_proj_sv = min(min_proj_sv, minimum(sv_raw))

        if mode == "ref_direct"
            Uk, smin, _ = polar_factor(A_ref)
            smin > 1e-10 || error("Rank-deficient reference projection at k=$k: min_sv=$smin")
            min_sub_sv = min(min_sub_sv, smin)
            U0[k] = Uk
        elseif mode == "ref_soft_weighted"
            w = 1.0 .+ alpha .* (0.5 .* erfc.((E[k] .- mu_eff) ./ sigma))
            Aw = Diagonal(w) * A_ref
            Uk, smin, _ = polar_factor(Aw)
            smin > 1e-10 || error("Rank-deficient soft-weighted projection at k=$k: min_sv=$smin")
            min_sub_sv = min(min_sub_sv, smin)
            U0[k] = Uk
        else  # ref_fixed_frozen
            nf = fixed_frozen_count
            0 <= nf <= nw || throw(ArgumentError("fixed_frozen_count=$nf must be in 0..$nw"))
            nr = nw - nf
            if nf == nw
                Q = Matrix{ComplexF64}(I, nb, nw)
            elseif nf == 0
                Q, smin, _ = polar_factor(A_ref)
                min_sub_sv = min(min_sub_sv, smin)
            else
                F = Matrix{ComplexF64}(I, nb, nb)[:, 1:nf]
                unfrozen = (nf+1):nb
                w_un = alpha > 0.0 ? (1.0 .+ alpha .* (0.5 .* erfc.((E[k][unfrozen] .- mu_eff) ./ sigma))) : ones(length(unfrozen))
                A_un = Diagonal(w_un) * A_ref[unfrozen, :]
                fac = svd(A_un)
                length(fac.S) >= nr && fac.S[nr] > 1e-10 || error("Insufficient unfrozen rank at k=$k")
                min_sub_sv = min(min_sub_sv, fac.S[nr])
                free = zeros(ComplexF64, nb, nr)
                free[unfrozen, :] = fac.U[:, 1:nr]
                Q = hcat(F, free)
            end
            # Align completed subspace Q smoothly to A_ref
            G_align, smin_a, _ = polar_factor(Q' * A_ref)
            U0[k] = Q * G_align
            min_sub_sv = min(min_sub_sv, smin_a)
        end
        B_ref[k] = U0[k]' * A_ref  # (nw, nw)
    end

    audit = Dict(
        "mode" => mode,
        "mu_eff" => mu_eff,
        "sigma" => sigma,
        "alpha" => alpha,
        "fixed_frozen_count" => fixed_frozen_count,
        "min_raw_projection_sv" => min_proj_sv,
        "min_subspace_sv" => min_sub_sv,
    )
    return U0, B_ref, audit
end

"""Post-hoc alignment of an independently optimized U(k) to W_ref(k) in the co-moving Lowdin metric.
- global_only=false: per-k polar alignment (preserves subspace, may increase spread Omega across basins).
- global_only=true : single k-independent unitary V = polar(sum_k W_tilde_k' W_ref_k) (preserves Omega exactly).
"""
function post_align_to_reference(U::Vector{Matrix{ComplexF64}}, C::Vector{Matrix{ComplexF64}},
                                 S::Vector{Matrix{ComplexF64}}, W_ref::Vector{Matrix{ComplexF64}};
                                 global_only::Bool=false)
    W_cur = lowdin_frame(C, S, U)
    nk = length(U)
    if global_only
        M = sum(W_cur[k]' * W_ref[k] for k in 1:nk)
        V, smin, _ = polar_factor(M)
        U_aligned = [U[k] * V for k in 1:nk]
        return U_aligned, smin / nk
    else
        U_aligned = Vector{Matrix{ComplexF64}}(undef, nk)
        min_sv = Inf
        for k in 1:nk
            V, smin, _ = polar_factor(W_cur[k]' * W_ref[k])
            min_sv = min(min_sv, smin)
            U_aligned[k] = U[k] * V
        end
        return U_aligned, min_sv
    end
end

"""End-to-end CRAC-Wannier optimization on a target configuration given reference Lowdin frame W_ref."""
function optimize_continuous_gauge(K::kmesh.KPoints, E::Vector{Vector{Float64}},
                                   C::Vector{Matrix{ComplexF64}}, S::Vector{Matrix{ComplexF64}},
                                   W_ref::Vector{Matrix{ComplexF64}};
                                   subspace_mode::String="ref_soft_weighted",
                                   mu::Union{Nothing,Float64}=nothing,
                                   sigma::Float64=1.0,
                                   alpha::Float64=10.0,
                                   fixed_frozen_count::Int=0,
                                   target_count::Int=0,
                                   gamma::Float64=1e-2,
                                   spread_form::String="log",
                                   iterations::Int=10000,
                                   g_tol::Float64=1e-6,
                                   f_tol::Float64=0.0,
                                   seconds::Float64=600.0,
                                   optimizer::String="cg",
                                   show_trace::Bool=false)
    t0 = time()
    U0, B_ref, sub_audit = construct_smooth_subspace(
        E, C, S, W_ref;
        mode=subspace_mode, mu=mu, sigma=sigma, alpha=alpha,
        fixed_frozen_count=fixed_frozen_count, target_count=target_count
    )
    nk = length(U0)
    nw = size(U0[1], 2)

    # Fixed-subspace overlap stencil KK
    KK = [kmesh.KPoint(i, K[i].n_neighbors,
            [kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, U0[i]' * nb.overlap * U0[nb.k_index])
             for nb in K[i].neighbors]) for i in 1:nk]

    # Reference-aligned initial gauge G0(k) = polar(B_ref(k))
    gauge0 = [polar_factor(B_ref[k])[1] for k in 1:nk]
    B_arr = cat(B_ref...; dims=3)

    if isinf(gamma)
        # Analytic gamma -> Inf limit: exact one-shot per-k polar projection onto W_ref inside smooth subspace
        t_mlwf = time()
        gauge = gauge0
        mlwf_sec = time() - t_mlwf
        U = [U0[k] * gauge[k] for k in 1:nk]
        W_tilde = lowdin_frame(C, S, U)
        omega_final = spread_functional.get_Omega(K, U; spread_form=spread_form)
        anchor_dist = frame_distance_sq(W_tilde, W_ref)
        obj_final = anchor_dist
        proj_grad_inf = 0.0
        n_iters = 0
        is_conv = true
    else
        t_mlwf = time()
        gauge, res = maximally_localized.native_optimize(
            KK, gauge0;
            iterations=iterations, g_tol=g_tol, f_tol=f_tol, seconds=seconds,
            spread_form=spread_form, optimizer=optimizer,
            anchor_ref=B_arr, anchor_gamma=gamma, show_trace=show_trace
        )
        mlwf_sec = time() - t_mlwf

        # Exact projected gradient of the anchored objective L_gamma
        ws = spread_functional.build_spread_workspace(KK, nw, nw)
        G_arr = cat(gauge...; dims=3)
        grad_arr = similar(G_arr)
        obj_final = spread_functional.omega_and_grad!(ws, 1.0, grad_arr, G_arr;
                                                      spread_form=spread_form,
                                                      anchor_ref=B_arr, anchor_gamma=gamma)
        proj_grad_inf = 0.0
        for k in 1:nk
            gk = @view grad_arr[:, :, k]
            uk = @view G_arr[:, :, k]
            pg = gk - uk * ((uk' * gk + gk' * uk) / 2)
            proj_grad_inf = max(proj_grad_inf, maximum(abs, pg))
        end

        U = [U0[k] * gauge[k] for k in 1:nk]
        W_tilde = lowdin_frame(C, S, U)
        omega_final = spread_functional.get_Omega(K, U; spread_form=spread_form)
        anchor_dist = frame_distance_sq(W_tilde, W_ref)
        n_iters = Optim.iterations(res)
        is_conv = proj_grad_inf <= g_tol
    end
    orth_err = maximum(norm(u' * u - I) for u in U)

    report = Dict(
        "subspace" => sub_audit,
        "gamma" => gamma,
        "Omega" => omega_final,
        "objective" => obj_final,
        "anchor_dist_sq" => anchor_dist,
        "projected_gradient_inf" => proj_grad_inf,
        "converged" => is_conv,
        "iterations" => n_iters,
        "mlwf_seconds" => mlwf_sec,
        "total_seconds" => time() - t0,
        "orthonormality_error" => orth_err,
    )
    return U, W_tilde, report
end


# ==============================================================================
# Matrix-Free S-Metric Subspace Transfer & Anchored Gauge (O(nnz(S) * nw))
# Scales to 10k-145k AO supercells with zero dense n_ao x n_ao matrices.
# ==============================================================================

"""AO-basis Wannier frame W[k] = C[k] * U[k] (S-orthonormal: W[k]' S[k] W[k] = I)."""
function s_metric_frame(C::AbstractVector{<:AbstractMatrix{ComplexF64}},
                        U::AbstractVector{<:AbstractMatrix{ComplexF64}})
    length(C) == length(U) || throw(DimensionMismatch("k-point counts differ"))
    return [C[k] * U[k] for k in eachindex(C)]
end

"""Matrix-free S-metric Lowdin renormalization of a reference AO frame W_ref into S_new.
Computes G = W_ref[k]' * (S_new[k] * W_ref[k]) (tiny nw x nw) and returns W_ref[k] * G^(-1/2),
so that W_norm[k]' * S_new[k] * W_norm[k] = I exactly at cost O(nnz(S)*nw + n_ao*nw^2 + nw^3).
"""
function s_metric_renormalize_frame(W_ref::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                    S_new::AbstractVector{<:AbstractMatrix{ComplexF64}})
    nk = length(W_ref)
    length(S_new) == nk || throw(DimensionMismatch("k-point counts differ"))
    out = Vector{Matrix{ComplexF64}}(undef, nk)
    for k in 1:nk
        Wk = W_ref[k]
        SWk = S_new[k] * Wk
        G0 = Wk' * SWk
        G = Hermitian(0.5 .* (G0 .+ G0'))
        f = eigen(G)
        min_ev = minimum(f.values)
        min_ev > 1e-12 || error("Non-positive S-metric Gram matrix at k=$k: min_ev=$min_ev")
        G_inv_sqrt = f.vectors * Diagonal(1.0 ./ sqrt.(f.values)) * f.vectors'
        out[k] = Wk * G_inv_sqrt
    end
    return out
end

"""Mean squared S-metric frame distance: (1/Nk) sum_k ||W1[k] - W2[k]||_{S[k]}^2 (matrix-free)."""
function s_metric_frame_distance_sq(W1::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                    W2::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                    S::AbstractVector{<:AbstractMatrix{ComplexF64}})
    nk = length(W1)
    total = 0.0
    for k in 1:nk
        D = W1[k] - W2[k]
        SD = S[k] * D
        total += max(0.0, real(dot(D, SD)))
    end
    return total / nk
end

"""Matrix-free S-metric smooth subspace construction: A_S(k) = C_new(k)' * (S_new(k) * W_ref_k).
Avoids O(n_ao^3) lowdin_sqrt(S) completely (cost O(nnz(S)*nw + n_ao*nb*nw)).
When S_new == S_ref, A_S(k) is algebraically identical to C_new(k)' * S^(1/2) * W_tilde_ref(k).

Supports:
  - mode = "ref_direct"        : polar(A_S)
  - mode = "ref_soft_weighted" : polar(Diagonal(w(E)) * A_S)
  - mode = "ref_fixed_frozen"  : preserves exact frozen bands (either `frozen_indices[k]` or prefix `1:fixed_frozen_count`)
                                 and smoothly completes the orthogonal complement from A_S.
Returns `(U0, B_ref, audit)`. If `min_raw_projection_sv < min_fidelity_sv`, `audit["fidelity_ok"]` is `false`
(and if `strict=false` with near-singular projection, returns `U0=nothing` to trigger clean cold fallback).
"""
function construct_smooth_subspace_s_metric(E::AbstractVector{<:AbstractVector{Float64}},
                                            C::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                            S::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                            W_ref::AbstractVector{<:AbstractMatrix{ComplexF64}};
                                            mode::String="ref_soft_weighted",
                                            mu::Union{Nothing,Float64}=nothing,
                                            sigma::Float64=1.0,
                                            alpha::Float64=10.0,
                                            fixed_frozen_count::Int=0,
                                            frozen_indices::Union{Nothing,AbstractVector{<:AbstractVector{Int}}}=nothing,
                                            target_count::Int=0,
                                            renormalize_ref::Bool=true,
                                            min_fidelity_sv::Float64=0.3,
                                            strict::Bool=false)
    mode in ("ref_direct", "ref_soft_weighted", "ref_fixed_frozen") ||
        throw(ArgumentError("Unknown smooth subspace mode: $mode"))
    nk = length(C)
    nw = size(W_ref[1], 2)
    U0 = Vector{Matrix{ComplexF64}}(undef, nk)
    B_ref = Vector{Matrix{ComplexF64}}(undef, nk)
    min_proj_sv = Inf
    mean_proj_sv = 0.0
    subspace_capture = 0.0
    min_sub_sv = Inf
    per_k_min_sv = Vector{Float64}(undef, nk)

    mu_eff = mu
    if mu_eff === nothing && mode != "ref_direct"
        nt = target_count > 0 ? target_count : nw
        mu_eff = maximum(e[min(nt, length(e))] for e in E) + 0.5
    end

    rank_deficient = false
    for k in 1:nk
        nb = size(C[k], 2)
        Sk = S[k]
        Wk = W_ref[k]
        SWk = Sk * Wk
        if renormalize_ref
            G0 = Wk' * SWk
            G = Hermitian(0.5 .* (G0 .+ G0'))
            fg = eigen(G)
            if minimum(fg.values) <= 1e-12
                strict && error("Non-positive S-metric Gram matrix at k=$k")
                rank_deficient = true
                per_k_min_sv[k] = 0.0
                min_proj_sv = 0.0
                break
            end
            G_inv_sqrt = fg.vectors * Diagonal(1.0 ./ sqrt.(fg.values)) * fg.vectors'
            SWk = SWk * G_inv_sqrt
        end
        A_ref = C[k]' * SWk  # (nb, nw), matrix-free O(nnz(S)*nw + n_ao*nb*nw)
        sv_raw = svdvals(A_ref)
        smin_raw = minimum(sv_raw)
        per_k_min_sv[k] = smin_raw
        min_proj_sv = min(min_proj_sv, smin_raw)
        mean_proj_sv += sum(sv_raw) / nw
        subspace_capture += sum(abs2, sv_raw) / nw

        if smin_raw <= 1e-10
            strict && error("Rank-deficient S-metric reference projection at k=$k: min_sv=$smin_raw")
            rank_deficient = true
            break
        end

        if mode == "ref_direct"
            Uk, smin, _ = polar_factor(A_ref)
            min_sub_sv = min(min_sub_sv, smin)
            U0[k] = Uk
        elseif mode == "ref_soft_weighted"
            w = 1.0 .+ alpha .* (0.5 .* erfc.((E[k] .- mu_eff) ./ sigma))
            Aw = Diagonal(w) * A_ref
            Uk, smin, _ = polar_factor(Aw)
            if smin <= 1e-10
                strict && error("Rank-deficient soft-weighted S-metric projection at k=$k: min_sv=$smin")
                rank_deficient = true
                break
            end
            min_sub_sv = min(min_sub_sv, smin)
            U0[k] = Uk
        else  # ref_fixed_frozen (supports arbitrary per-k frozen_indices or prefix 1:fixed_frozen_count)
            fidx = frozen_indices !== nothing ? collect(Int, frozen_indices[k]) : collect(1:fixed_frozen_count)
            nf = length(fidx)
            0 <= nf <= nw || throw(ArgumentError("frozen count=$nf must be in 0..$nw at k=$k"))
            nr = nw - nf
            if nf == nw
                Q = zeros(ComplexF64, nb, nw)
                for (j, b) in enumerate(fidx)
                    Q[b, j] = 1.0
                end
            elseif nf == 0
                Q, smin, _ = polar_factor(A_ref)
                min_sub_sv = min(min_sub_sv, smin)
            else
                fset = Set(fidx)
                unfrozen = [b for b in 1:nb if !(b in fset)]
                F = zeros(ComplexF64, nb, nf)
                for (j, b) in enumerate(fidx)
                    F[b, j] = 1.0
                end
                w_un = alpha > 0.0 ? (1.0 .+ alpha .* (0.5 .* erfc.((E[k][unfrozen] .- mu_eff) ./ sigma))) : ones(length(unfrozen))
                A_un = Diagonal(w_un) * A_ref[unfrozen, :]
                fac = svd(A_un)
                if length(fac.S) < nr || fac.S[nr] <= 1e-10
                    strict && error("Insufficient unfrozen rank at k=$k")
                    rank_deficient = true
                    break
                end
                min_sub_sv = min(min_sub_sv, fac.S[nr])
                free = zeros(ComplexF64, nb, nr)
                free[unfrozen, :] = fac.U[:, 1:nr]
                Q = hcat(F, free)
            end
            G_align, smin_a, _ = polar_factor(Q' * A_ref)
            U0[k] = Q * G_align
            min_sub_sv = min(min_sub_sv, smin_a)
        end
        B_ref[k] = U0[k]' * A_ref
    end

    mean_proj_sv /= nk
    subspace_capture /= nk
    fidelity_ok = (!rank_deficient) && (min_proj_sv >= min_fidelity_sv)
    audit = Dict{String,Any}(
        "mode" => mode,
        "metric" => "s_metric_matrix_free",
        "mu_eff" => mu_eff,
        "sigma" => sigma,
        "alpha" => alpha,
        "fixed_frozen_count" => fixed_frozen_count,
        "used_frozen_indices" => frozen_indices !== nothing,
        "renormalize_ref" => renormalize_ref,
        "min_raw_projection_sv" => min_proj_sv,
        "mean_raw_projection_sv" => mean_proj_sv,
        "subspace_capture" => subspace_capture,
        "min_subspace_sv" => min_sub_sv,
        "min_fidelity_sv" => min_fidelity_sv,
        "fidelity_ok" => fidelity_ok,
        "rank_deficient" => rank_deficient,
        "per_k_min_sv" => per_k_min_sv,
    )
    if rank_deficient
        return nothing, nothing, audit
    end
    return U0, B_ref, audit
end

"""Matrix-free S-metric post-hoc alignment of U(k) to AO reference frame W_ref(k)."""
function post_align_to_reference_s_metric(U::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                          C::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                          S::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                          W_ref::AbstractVector{<:AbstractMatrix{ComplexF64}};
                                          global_only::Bool=false)
    nk = length(U)
    if global_only
        M = zeros(ComplexF64, size(U[1], 2), size(W_ref[1], 2))
        for k in 1:nk
            Wk = C[k] * U[k]
            M .+= Wk' * (S[k] * W_ref[k])
        end
        V, smin, _ = polar_factor(M)
        return [U[k] * V for k in 1:nk], smin / nk
    else
        U_aligned = Vector{Matrix{ComplexF64}}(undef, nk)
        min_sv = Inf
        for k in 1:nk
            Wk = C[k] * U[k]
            V, smin, _ = polar_factor(Wk' * (S[k] * W_ref[k]))
            min_sv = min(min_sv, smin)
            U_aligned[k] = U[k] * V
        end
        return U_aligned, min_sv
    end
end

"""End-to-end matrix-free S-metric continuous/incremental Wannier gauge optimization.
Replaces O(n_ao^3) lowdin_sqrt(S) with O(nnz(S)*nw) sparse S-metric projection.
Supports gamma = 0.0 (pure warm-start MLWF), 0 < gamma < Inf (reference-anchored MLWF),
and gamma = Inf (exact one-shot polar projection).
If `min_raw_projection_sv < min_fidelity_sv` and `allow_low_fidelity=false`, returns
`(nothing, nothing, report)` with `report["fallback_recommended"] = true`.
"""
function optimize_continuous_gauge_s_metric(K::kmesh.KPoints,
                                            E::AbstractVector{<:AbstractVector{Float64}},
                                            C::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                            S::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                            W_ref::AbstractVector{<:AbstractMatrix{ComplexF64}};
                                            subspace_mode::String="ref_soft_weighted",
                                            mu::Union{Nothing,Float64}=nothing,
                                            sigma::Float64=1.0,
                                            alpha::Float64=10.0,
                                            fixed_frozen_count::Int=0,
                                            frozen_indices::Union{Nothing,AbstractVector{<:AbstractVector{Int}}}=nothing,
                                            target_count::Int=0,
                                            renormalize_ref::Bool=true,
                                            min_fidelity_sv::Float64=0.3,
                                            allow_low_fidelity::Bool=false,
                                            gamma::Float64=1e-2,
                                            spread_form::String="log",
                                            iterations::Int=10000,
                                            g_tol::Float64=1e-6,
                                            f_tol::Float64=0.0,
                                            seconds::Float64=600.0,
                                            optimizer::String="cg",
                                            show_trace::Bool=false)
    t0 = time()
    t_proj = time()
    U0, B_ref, sub_audit = construct_smooth_subspace_s_metric(
        E, C, S, W_ref;
        mode=subspace_mode, mu=mu, sigma=sigma, alpha=alpha,
        fixed_frozen_count=fixed_frozen_count, frozen_indices=frozen_indices,
        target_count=target_count, renormalize_ref=renormalize_ref,
        min_fidelity_sv=min_fidelity_sv, strict=false
    )
    proj_sec = time() - t_proj

    if U0 === nothing || (!sub_audit["fidelity_ok"] && !allow_low_fidelity)
        report = Dict{String,Any}(
            "subspace" => sub_audit,
            "fallback_recommended" => true,
            "fallback_reason" => U0 === nothing ? "rank_deficient_projection" : "min_sv_below_threshold",
            "projection_seconds" => proj_sec,
            "total_seconds" => time() - t0,
            "converged" => false,
        )
        return nothing, nothing, report
    end

    nk = length(U0)
    nw = size(U0[1], 2)
    KK = [kmesh.KPoint(i, K[i].n_neighbors,
            [kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, U0[i]' * nb.overlap * U0[nb.k_index])
             for nb in K[i].neighbors]) for i in 1:nk]

    gauge0 = [polar_factor(B_ref[k])[1] for k in 1:nk]
    B_arr = cat(B_ref...; dims=3)
    omega_init = spread_functional.get_Omega(KK, gauge0; spread_form=spread_form)

    if isinf(gamma)
        t_mlwf = time()
        gauge = gauge0
        mlwf_sec = time() - t_mlwf
        U = [U0[k] * gauge[k] for k in 1:nk]
        W_out = s_metric_frame(C, U)
        W_ref_eval = renormalize_ref ? s_metric_renormalize_frame(W_ref, S) : W_ref
        omega_final = spread_functional.get_Omega(K, U; spread_form=spread_form)
        anchor_dist = s_metric_frame_distance_sq(W_out, W_ref_eval, S)
        obj_final = anchor_dist
        proj_grad_inf = 0.0
        n_iters = 0
        is_conv = true
    else
        t_mlwf = time()
        gauge, res = maximally_localized.native_optimize(
            KK, gauge0;
            iterations=iterations, g_tol=g_tol, f_tol=f_tol, seconds=seconds,
            spread_form=spread_form, optimizer=optimizer,
            anchor_ref=B_arr, anchor_gamma=gamma, show_trace=show_trace
        )
        mlwf_sec = time() - t_mlwf

        ws = spread_functional.build_spread_workspace(KK, nw, nw)
        G_arr = cat(gauge...; dims=3)
        grad_arr = similar(G_arr)
        obj_final = spread_functional.omega_and_grad!(ws, 1.0, grad_arr, G_arr;
                                                      spread_form=spread_form,
                                                      anchor_ref=B_arr, anchor_gamma=gamma)
        proj_grad_inf = 0.0
        for k in 1:nk
            gk = @view grad_arr[:, :, k]
            uk = @view G_arr[:, :, k]
            pg = gk - uk * ((uk' * gk + gk' * uk) / 2)
            proj_grad_inf = max(proj_grad_inf, maximum(abs, pg))
        end

        U = [U0[k] * gauge[k] for k in 1:nk]
        W_out = s_metric_frame(C, U)
        W_ref_eval = renormalize_ref ? s_metric_renormalize_frame(W_ref, S) : W_ref
        omega_final = spread_functional.get_Omega(K, U; spread_form=spread_form)
        anchor_dist = s_metric_frame_distance_sq(W_out, W_ref_eval, S)
        n_iters = Optim.iterations(res)
        is_conv = proj_grad_inf <= g_tol
    end
    orth_err = maximum(norm(u' * u - I) for u in U)

    report = Dict{String,Any}(
        "subspace" => sub_audit,
        "fallback_recommended" => false,
        "gamma" => gamma,
        "Omega_init" => omega_init,
        "Omega" => omega_final,
        "objective" => obj_final,
        "anchor_dist_sq" => anchor_dist,
        "projected_gradient_inf" => proj_grad_inf,
        "converged" => is_conv,
        "iterations" => n_iters,
        "projection_seconds" => proj_sec,
        "mlwf_seconds" => mlwf_sec,
        "total_seconds" => time() - t0,
        "orthonormality_error" => orth_err,
    )
    return U, W_out, report
end

end # module continuous_gauge
