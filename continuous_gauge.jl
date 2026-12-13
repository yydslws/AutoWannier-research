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
using SparseArrays
using SpecialFunctions
import Optim
using ..kmesh
using ..spread_functional
using ..maximally_localized

export lowdin_sqrt, lowdin_frame, ao_frame, sparse_s_overlap,
       spin_geodesic_matrix, spin_rotate_frame,
       construct_smooth_subspace, optimize_continuous_gauge,
       post_align_to_reference, frame_distance_sq, sparse_s_frame_distance_sq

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
function lowdin_frame(C::Vector{Matrix{ComplexF64}}, S::Vector{<:AbstractMatrix{ComplexF64}}, U::Vector{Matrix{ComplexF64}})
    length(C) == length(S) == length(U) || throw(DimensionMismatch("k-point counts differ"))
    return [lowdin_sqrt(Matrix{ComplexF64}(S[k])) * (C[k] * U[k]) for k in eachindex(C)]
end

"""Sparse-friendly AO Wannier frame W[k] = C[k] * U[k] satisfying W[k]' * S[k] * W[k] == I.
Avoids O(N_AO^3) dense Lowdin S^(1/2) factorization for large supercells.
"""
function ao_frame(C::Vector{Matrix{ComplexF64}}, U::Vector{Matrix{ComplexF64}})
    length(C) == length(U) || throw(DimensionMismatch("k-point counts differ"))
    return [C[k] * U[k] for k in eachindex(C)]
end

"""Canonical S(lambda)-orthonormalized cross-configuration overlap in sparse O(nnz(S)*nw) cost:
    W_ref^(lambda) = W_ref * (W_ref' * S(lambda) * W_ref)^(-1/2)
    A[k] = C[k]' * S(lambda) * W_ref^(lambda) = (C[k]' * (S(lambda) * W_ref)) * G^(-1/2)
At lambda == lambda_0 (S == S_ref), G == I and A[k] == U_ref[k] identically.
Under finite strain or atomic displacement, canonical S(lambda)-orthonormalization removes
O(||Delta S||) metric distortion without ever forming dense O(N_AO^3) Lowdin S^(1/2), while
remaining strictly path-independent (exact zero holonomy on closed loops).
"""
function sparse_s_overlap(Ck::AbstractMatrix{ComplexF64}, Sk::AbstractMatrix{ComplexF64},
                          W_ref_k::AbstractMatrix{ComplexF64};
                          S_ref_k::Union{Nothing,AbstractMatrix{ComplexF64}}=nothing)
    SW = Sk * W_ref_k
    G = Hermitian(W_ref_k' * SW)
    F = eigen(G)
    inv_sqrt = F.vectors * Diagonal(1.0 ./ sqrt.(max.(F.values, 1e-12))) * F.vectors'
    return (Ck' * SW) * inv_sqrt
end

"""Mean squared S-metric frame distance (1/Nk) sum_k ||W1[k] - W2[k]||_{S_mid}^2 using only sparse S*W matvecs."""
function sparse_s_frame_distance_sq(W1::Vector{Matrix{ComplexF64}}, W2::Vector{Matrix{ComplexF64}},
                                    S1::Vector{<:AbstractMatrix{ComplexF64}};
                                    S2::Union{Nothing,Vector{<:AbstractMatrix{ComplexF64}}}=nothing)
    nk = length(W1)
    acc = 0.0
    for k in 1:nk
        D = W1[k] - W2[k]
        SD = S2 === nothing ? (S1[k] * D) : (0.5 .* (S1[k] * D .+ S2[k] * D))
        acc += max(0.0, real(dot(D, SD)))
    end
    return acc / nk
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
                                   S::Vector{<:AbstractMatrix{ComplexF64}}, W_ref::Vector{Matrix{ComplexF64}};
                                   mode::String="ref_soft_weighted",
                                   metric::String="lowdin",
                                   S_ref::Union{Nothing,Vector{<:AbstractMatrix{ComplexF64}}}=nothing,
                                   mu::Union{Nothing,Float64}=nothing,
                                   sigma::Float64=1.0,
                                   alpha::Float64=10.0,
                                   fixed_frozen_count::Int=0,
                                   target_count::Int=0)
    mode in ("ref_direct", "ref_soft_weighted", "ref_fixed_frozen") ||
        throw(ArgumentError("Unknown smooth subspace mode: $mode"))
    metric in ("lowdin", "sparse_s") ||
        throw(ArgumentError("Unknown frame metric: $metric (expected \"lowdin\" or \"sparse_s\")"))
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
        if metric == "sparse_s"
            Sref_k = S_ref === nothing ? nothing : S_ref[k]
            A_ref = sparse_s_overlap(C[k], S[k], W_ref[k]; S_ref_k=Sref_k)
        else
            Ssqrt = lowdin_sqrt(Matrix{ComplexF64}(S[k]))
            A_ref = C[k]' * (Ssqrt * W_ref[k])  # (nb, nw)
        end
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
        "metric" => metric,
        "mu_eff" => mu_eff,
        "sigma" => sigma,
        "alpha" => alpha,
        "fixed_frozen_count" => fixed_frozen_count,
        "min_raw_projection_sv" => min_proj_sv,
        "min_subspace_sv" => min_sub_sv,
    )
    return U0, B_ref, audit
end

"""Post-hoc alignment of an independently optimized U(k) to W_ref(k) in the co-moving Lowdin or sparse S metric.
- global_only=false: per-k polar alignment (preserves subspace, may increase spread Omega across basins).
- global_only=true : single k-independent unitary V = polar(sum_k M_k) (preserves Omega exactly).
"""
function post_align_to_reference(U::Vector{Matrix{ComplexF64}}, C::Vector{Matrix{ComplexF64}},
                                 S::Vector{<:AbstractMatrix{ComplexF64}}, W_ref::Vector{Matrix{ComplexF64}};
                                 global_only::Bool=false,
                                 metric::String="lowdin",
                                 S_ref::Union{Nothing,Vector{<:AbstractMatrix{ComplexF64}}}=nothing)
    metric in ("lowdin", "sparse_s") || throw(ArgumentError("Unknown frame metric: $metric"))
    nk = length(U)
    overlaps = Vector{Matrix{ComplexF64}}(undef, nk)
    if metric == "sparse_s"
        W_cur = ao_frame(C, U)
        for k in 1:nk
            Sref_k = S_ref === nothing ? nothing : S_ref[k]
            overlaps[k] = sparse_s_overlap(W_cur[k], S[k], W_ref[k]; S_ref_k=Sref_k)
        end
    else
        W_cur = lowdin_frame(C, S, U)
        for k in 1:nk
            overlaps[k] = W_cur[k]' * W_ref[k]
        end
    end
    if global_only
        M = sum(overlaps)
        V, smin, _ = polar_factor(M)
        U_aligned = [U[k] * V for k in 1:nk]
        return U_aligned, smin / nk
    else
        U_aligned = Vector{Matrix{ComplexF64}}(undef, nk)
        min_sv = Inf
        for k in 1:nk
            V, smin, _ = polar_factor(overlaps[k])
            min_sv = min(min_sv, smin)
            U_aligned[k] = U[k] * V
        end
        return U_aligned, min_sv
    end
end

"""End-to-end CRAC-Wannier optimization on a target configuration given reference frame W_ref.
Supports `metric="lowdin"` (W_ref = S_ref^(1/2) C_ref U_ref) and `metric="sparse_s"` (W_ref = C_ref U_ref,
strictly O(nnz(S)*nw) with zero dense S^(1/2) factorization).
"""
function optimize_continuous_gauge(K::kmesh.KPoints, E::Vector{Vector{Float64}},
                                   C::Vector{Matrix{ComplexF64}}, S::Vector{<:AbstractMatrix{ComplexF64}},
                                   W_ref::Vector{Matrix{ComplexF64}};
                                   subspace_mode::String="ref_soft_weighted",
                                   metric::String="lowdin",
                                   S_ref::Union{Nothing,Vector{<:AbstractMatrix{ComplexF64}}}=nothing,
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
        mode=subspace_mode, metric=metric, S_ref=S_ref,
        mu=mu, sigma=sigma, alpha=alpha,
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
        if metric == "sparse_s"
            W_out = ao_frame(C, U)
            anchor_dist = sparse_s_frame_distance_sq(W_out, W_ref, S; S2=S_ref)
        else
            W_out = lowdin_frame(C, S, U)
            anchor_dist = frame_distance_sq(W_out, W_ref)
        end
        omega_final = spread_functional.get_Omega(K, U; spread_form=spread_form)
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
        if metric == "sparse_s"
            W_out = ao_frame(C, U)
            anchor_dist = sparse_s_frame_distance_sq(W_out, W_ref, S; S2=S_ref)
        else
            W_out = lowdin_frame(C, S, U)
            anchor_dist = frame_distance_sq(W_out, W_ref)
        end
        omega_final = spread_functional.get_Omega(K, U; spread_form=spread_form)
        n_iters = Optim.iterations(res)
        is_conv = proj_grad_inf <= g_tol
    end
    orth_err = maximum(norm(u' * u - I) for u in U)

    report = Dict(
        "subspace" => sub_audit,
        "metric" => metric,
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
    return U, W_out, report
end

end # module continuous_gauge
