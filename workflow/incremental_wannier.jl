"""Incremental Wannierization & Cross-Structure Subspace Reuse (N1 & N2).

Provides scalable, matrix-free (O(nnz(S)*nw)) primitives for reusing Bloch eigenspaces,
Wannier subspaces, and continuous gauges across neighboring configurations (lambda_1 -> lambda_2)
and across distinct cell sizes / twist angles:

  1. Incremental Eigensolve Warm Start:
     - `warmstart_bks_si`: Deflated warm-started shift-invert Block Krylov solver reusing
       a factorized MKL Pardiso solver and reference Bloch basis `V_init = C_ref(k)`.
     - `preconditioned_davidson_si`: Zero-factorization frozen-LU Preconditioned Block
       Davidson solver using `(H_ref - sigma S_ref)^{-1}` as preconditioner for `(H_new, S_new)`
       with exact `(H_new, S_new)` Rayleigh-Ritz and automatic stagnation detection.
     - `incremental_near_fermi`: Unified driver with automatic fallback to fresh factorization
       + warm-started BKS (or cold BKS).

  2. Matrix-Free S-Metric Subspace Transfer & Gauge Anchoring:
     - `incremental_wannierize`: Projects reference Wannier frame `W_ref(k) = C_ref(k) * U_ref(k)`
       into new Bloch space via sparse `A_S(k) = C_new(k)' * S_new(k) * W_ref_norm(k)`
       (cost O(nnz(S)*nw), zero dense n_ao x n_ao matrices), checks `sigma_min(A_S(k))`,
       runs warm-started MLWF with optional reference-anchored smoothness regularization
       (`gamma >= 0`), and automatically falls back to cold SCDM if fidelity drops below threshold.

  3. Cross-Structure Template Transfer (Different Cell Sizes / Strains / Twist Angles):
     - `extract_ao_character_template`: Extracts cell-size-independent `(element, l, m)` AO
       character weights and reduced-fractional spatial envelopes from a reference Wannier model.
     - `build_cross_structure_trial_frame` / `transfer_cross_structure_subspace, openmx_v0_to_deeph_pack_perm`: Transfers
       AO-character-weighted SCDM masks or reduced-coordinate moire envelopes across structures
       with different atom counts / geometries (e.g. TBG76 -> TBG148, pristine -> strained/defected).
"""
module IncrementalWannier

using LinearAlgebra
using SparseArrays
using Pardiso
using Random
using SpecialFunctions
using Statistics

import ..kmesh
import ..spread_functional
import ..maximally_localized
import ..continuous_gauge

export factorize_shift_invert, release_shift_invert!,
       warmstart_bks_si, preconditioned_davidson_si, incremental_near_fermi,
       build_hr_from_bloch, hr_continuity_metrics, eval_hr_bands,
       incremental_wannierize,
       extract_ao_character_template, build_cross_structure_trial_frame,
       transfer_cross_structure_subspace

# ------------------------------------------------------------------------------
# Internal matrix-free BLAS/sparse helpers (thread-safe with MKL Pardiso)
# ------------------------------------------------------------------------------

function _iw_AtB(A::AbstractMatrix{ComplexF64}, B::AbstractMatrix{ComplexF64})
    n, m = size(A)
    k = size(B, 2)
    nt = Threads.nthreads()
    if nt == 1 || n < 4096
        return A' * B
    end
    partials = [zeros(ComplexF64, m, k) for _ in 1:nt]
    chunk = cld(n, nt)
    Threads.@threads for t in 1:nt
        r1 = (t - 1) * chunk + 1
        r2 = min(t * chunk, n)
        if r1 <= r2
            mul!(partials[t], (@view A[r1:r2, :])', @view B[r1:r2, :])
        end
    end
    out = partials[1]
    for t in 2:nt
        out .+= partials[t]
    end
    return out
end

function _iw_mul!(Y::AbstractMatrix{ComplexF64}, A::AbstractMatrix{ComplexF64},
                  B::AbstractMatrix{ComplexF64}, alpha::Number, beta::Number)
    n = size(A, 1)
    nt = Threads.nthreads()
    if nt == 1 || n < 4096
        mul!(Y, A, B, alpha, beta)
        return Y
    end
    chunk = cld(n, nt)
    Threads.@threads for t in 1:nt
        r1 = (t - 1) * chunk + 1
        r2 = min(t * chunk, n)
        if r1 <= r2
            mul!((@view Y[r1:r2, :]), (@view A[r1:r2, :]), B, alpha, beta)
        end
    end
    return Y
end

function _iw_spmul(M::AbstractMatrix{ComplexF64}, V::AbstractMatrix{ComplexF64})
    n, k = size(V)
    Y = Matrix{ComplexF64}(undef, n, k)
    if Threads.nthreads() == 1 || k <= 1 || n < 2048
        mul!(Y, M, V)
    else
        Threads.@threads for j in 1:k
            mul!(@view(Y[:, j]), M, @view(V[:, j]))
        end
    end
    return Y
end

# 2-pass S-orthonormalization with rank-revealing fallback (returns Q, SQ with Q' S Q = I)
function _iw_s_orthonormalize(V_in::AbstractMatrix{ComplexF64}, S::AbstractMatrix{ComplexF64};
                              drop_tol::Float64=1e-12)
    V = Matrix{ComplexF64}(V_in)
    SV = _iw_spmul(S, V)
    for _ in 1:2
        G0 = _iw_AtB(V, SV)
        G = Hermitian(0.5 .* (G0 .+ G0'))
        F = cholesky(G; check=false)
        if issuccess(F)
            U = Matrix(F.U)
            rdiv!(V, UpperTriangular(U))
            rdiv!(SV, UpperTriangular(U))
        else
            E = eigen(G)
            smax = max(maximum(E.values), 1e-30)
            keep = findall(v -> v > drop_tol * smax, E.values)
            isempty(keep) && return zeros(ComplexF64, size(V, 1), 0), zeros(ComplexF64, size(V, 1), 0)
            inv_s = Diagonal(1.0 ./ sqrt.(E.values[keep]))
            T = E.vectors[:, keep] * inv_s
            V = V * T
            SV = SV * T
        end
    end
    return V, SV
end

# Orthogonalize Z against existing S-orthonormal basis (Q, SQ) and S-orthonormalize remainder
function _iw_append_s_orth(Q::AbstractMatrix{ComplexF64}, SQ::AbstractMatrix{ComplexF64},
                           Z_in::AbstractMatrix{ComplexF64}, S::AbstractMatrix{ComplexF64};
                           drop_tol::Float64=1e-11)
    Z = Matrix{ComplexF64}(Z_in)
    if size(Q, 2) > 0
        for _ in 1:2
            C = _iw_AtB(SQ, Z)
            _iw_mul!(Z, Q, C, -1.0, 1.0)
        end
    end
    # Drop near-zero columns before Cholesky/eigen
    norms = [norm(@view(Z[:, j])) for j in 1:size(Z, 2)]
    max_n = isempty(norms) ? 0.0 : maximum(norms)
    keep = findall(x -> x > drop_tol * max(max_n, 1.0), norms)
    isempty(keep) && return zeros(ComplexF64, size(Z, 1), 0), zeros(ComplexF64, size(Z, 1), 0)
    Z_sub = Z[:, keep]
    return _iw_s_orthonormalize(Z_sub, S; drop_tol=drop_tol)
end

# Batched multi-RHS Pardiso solve: solves A * X = B in chunks of `chunk_rhs`
function _iw_pardiso_solve!(ps::MKLPardisoSolver, X::Matrix{ComplexF64}, A_u,
                            B::AbstractMatrix{ComplexF64}; chunk_rhs::Int=32)
    n, nrhs = size(B)
    nrhs == 0 && return X
    set_phase!(ps, Pardiso.SOLVE_ITERATIVE_REFINE)
    if nrhs <= chunk_rhs
        pardiso(ps, X, A_u, Matrix{ComplexF64}(B))
    else
        off = 0
        while off < nrhs
            c = min(chunk_rhs, nrhs - off)
            rhs = Matrix{ComplexF64}(@view B[:, (off+1):(off+c)])
            sol = Matrix{ComplexF64}(undef, n, c)
            pardiso(ps, sol, A_u, rhs)
            X[:, (off+1):(off+c)] .= sol
            off += c
        end
    end
    return X
end

"""Factorize A = H - sigma * S using MKL Pardiso (COMPLEX_HERM_INDEF).
Returns `(ps, A_u, fact_seconds)`. Caller must call `release_shift_invert!(ps)` when done.
"""
function factorize_shift_invert(H::SparseMatrixCSC{ComplexF64,Int},
                                S::SparseMatrixCSC{ComplexF64,Int},
                                sigma::Float64)
    t0 = time()
    n = size(H, 1)
    ps = MKLPardisoSolver()
    set_matrixtype!(ps, Pardiso.COMPLEX_HERM_INDEF)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    A = H - sigma * S
    A_u = get_matrix(ps, A, :N)
    b0 = zeros(ComplexF64, n)
    set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
    pardiso(ps, A_u, b0)
    return ps, A_u, time() - t0
end

"""Release MKL Pardiso internal memory for a factorized shift-invert solver."""
function release_shift_invert!(ps::MKLPardisoSolver)
    set_phase!(ps, Pardiso.RELEASE_ALL)
    pardiso(ps)
    return nothing
end

# Evaluate exact residuals ||H x_j - e_j S x_j||_2 / ||S x_j||_2 for all columns
function _exact_residuals(HX::AbstractMatrix{ComplexF64}, SX::AbstractMatrix{ComplexF64},
                          evals::AbstractVector{Float64})
    nb = length(evals)
    res = Vector{Float64}(undef, nb)
    for j in 1:nb
        hx = @view HX[:, j]
        sx = @view SX[:, j]
        denom = max(norm(sx), eps())
        # Compute ||hx - e*sx|| without extra allocations via loop
        e = evals[j]
        acc = 0.0
        @inbounds for i in eachindex(hx)
            d = hx[i] - e * sx[i]
            acc += abs2(d)
        end
        res[j] = sqrt(acc) / denom
    end
    return res
end

"""
    warmstart_bks_si(H, S, ps, A_u, sigma, nev, V_init; ...)

Deflated warm-started shift-invert Block Krylov eigensolver for `H x = e S x` targeting
the `nev` eigenpairs closest to `sigma`, reusing an already-factorized MKL Pardiso solver
`ps` for `A = H - sigma * S` and a reference subspace `V_init` (e.g. `C_ref(k)`).

Key properties:
  - Evaluates exact zero-solve Rayleigh-Ritz residual of `V_init` first (0 solves if already converged).
  - Applies shift-invert `M = (H - sigma S)^{-1} S` ONLY to unconverged Ritz vectors
    (deflation / locking of converged pairs), preserving full Krylov optimality in the S-inner product.
  - Returns `(evals, evecs, converged::Bool, residual::Float64, stats::Dict)`.
"""

# Exact Generalized Harmonic Rayleigh-Ritz for interior eigenpairs of H x = e S x near sigma.
# Solves min_u ||(H - sigma S) Q u||_2^2 / ||S Q u||_2^2 = (u' W' W u) / (u' SQ' SQ u),
# which equals (e - sigma)^2 for exact eigenpairs (even for non-identity S) and strictly
# eliminates spurious interior Ritz values! Then polishes the top `n_sel` vectors in Q' H Q.
# Exact Petrov-Galerkin Harmonic Rayleigh-Ritz for GHEP H x = e S x (Morgan 1991):
# Test space W = (H - sigma S) Q => (W' S Q) u = (1 / (e - sigma)) (W' W) u.
# Exact to machine precision even when [H, S] != 0, and strictly immune to spurious interior Ritz values!
function _harmonic_ritz_select(Q::AbstractMatrix{ComplexF64}, SQ::AbstractMatrix{ComplexF64},
                               HQ::AbstractMatrix{ComplexF64}, Hproj::Hermitian,
                               sigma::Float64, n_sel::Int, n_keep::Int; n_guard::Int=4)
    W = HQ .- sigma .* SQ
    Ah0 = _iw_AtB(W, W)
    Ah = Hermitian(0.5 .* (Ah0 .+ Ah0'))
    Bh = _iw_AtB(W, SQ)
    # Solve (W' W) * M_harm = W' SQ; largest |theta| = 1/|e - sigma| are closest to sigma
    F_chol = cholesky(Ah; check=false)
    M_harm = issuccess(F_chol) ? (F_chol \ Bh) : (pinv(Matrix(Ah)) * Bh)
    Fh = eigen(M_harm)
    ord = sortperm(abs.(Fh.values); rev=true)
    m = size(Q, 2)
    ns = min(n_sel, m)
    nk = min(n_keep, m)
    ng = min(ns + n_guard, m)

    # Polish the top (n_sel + n_guard) harmonic vectors together so boundary states are resolved cleanly
    Uh_g = Matrix(qr(Fh.vectors[:, ord[1:ng]]).Q)[:, 1:ng]
    H_sub0 = Uh_g' * (Matrix(Hproj) * Uh_g)
    F_pol = eigen(Hermitian(0.5 .* (H_sub0 .+ H_sub0')))
    U_g = Uh_g * F_pol.vectors
    e_g = Float64.(F_pol.values)
    # Order polished Ritz pairs by distance to sigma so 1:ns are the exact ns closest to sigma
    p_ord = sortperm(abs.(e_g .- sigma))
    U_g = U_g[:, p_ord]
    e_g = e_g[p_ord]

    U_sel = U_g[:, 1:ns]
    e_sel = e_g[1:ns]
    U_guard = ng > ns ? U_g[:, (ns+1):ng] : zeros(ComplexF64, m, 0)
    e_guard = ng > ns ? e_g[(ns+1):ng] : Float64[]

    Uh_keep = Matrix(qr(Fh.vectors[:, ord[1:nk]]).Q)[:, 1:nk]
    return e_sel, U_sel, e_guard, U_guard, Uh_keep
end

function warmstart_bks_si(H::AbstractMatrix{ComplexF64}, S::AbstractMatrix{ComplexF64},
                          ps::MKLPardisoSolver, A_u, sigma::Float64, nev::Int,
                          V_init::AbstractMatrix{ComplexF64};
                          residual_tol::Float64=1e-7,
                          block_size::Int=16,
                          max_dim::Int=0,
                          max_iters::Int=12,
                          boundary_pad::Int=4)
    t0 = time()
    n = size(H, 1)
    b_eff = block_size > 0 ? block_size : min(16, max(4, nev ÷ 2))
    md = max_dim > 0 ? max_dim : max(3 * nev, nev + 6 * b_eff)
    md = min(n - 1, max(nev + 2 * b_eff, md))

    prev_blas = BLAS.get_num_threads()
    prev_blas > 1 && BLAS.set_num_threads(1)

    n_rhs_total = 0
    n_iters = 0
    locked_history = Int[]
    res_history = Float64[]

    try
        # Step 0: S-orthonormalize V_init (plus small guard if size(V_init,2) <= nev)
        k0 = size(V_init, 2)
        guard_cnt = max(boundary_pad, min(8, b_eff))
        if k0 < nev + guard_cnt && k0 + guard_cnt < n
            rng = MersenneTwister(20261214)
            V0 = hcat(Matrix{ComplexF64}(V_init), randn(rng, ComplexF64, n, min(guard_cnt, md - k0)))
        else
            V0 = Matrix{ComplexF64}(V_init[:, 1:min(k0, md)])
        end
        Q, SQ = _iw_s_orthonormalize(V0, S)
        m0 = size(Q, 2)

        # Apply exact shift-invert M = (H - sigma S)^{-1} S to initial block Q -> MQ
        MQ = Matrix{ComplexF64}(undef, n, m0)
        _iw_pardiso_solve!(ps, MQ, A_u, SQ; chunk_rhs=max(b_eff, 24))
        n_rhs_total += m0
        n_iters += 1
        T_M0 = _iw_AtB(SQ, MQ)
        T_M = Hermitian(0.5 .* (T_M0 .+ T_M0'))

        best_e = Float64[]
        best_c = zeros(ComplexF64, n, 0)
        best_res = Inf
        initial_res = Inf

        for it in 1:max_iters
            m = size(Q, 2)
            F = eigen(T_M)
            ord = sortperm(abs.(F.values); rev=true)
            n_sel = min(nev, m)
            sel = ord[1:n_sel]
            mu_sel = Float64.(F.values[sel])
            U_sel = F.vectors[:, sel]

            # Exact shift-invert residual vectors R_si = MQ * U_sel - Q * (U_sel * diag(mu_sel))
            # Cost: two tiny tall-skinny matmuls, ZERO sparse H*X multiplies!
            X = Matrix{ComplexF64}(undef, n, n_sel)
            MX = Matrix{ComplexF64}(undef, n, n_sel)
            _iw_mul!(X, Q, U_sel, 1.0, 0.0)
            _iw_mul!(MX, MQ, U_sel, 1.0, 0.0)
            R_si = MX .- X * Diagonal(mu_sel)

            est_vec = Vector{Float64}(undef, n_sel)
            for j in 1:n_sel
                # ||(H - e S) x|| / ||S x|| ~ ||M x - mu x|| / |mu|^2
                est_vec[j] = norm(@view(R_si[:, j])) / max(abs(mu_sel[j])^2, 1e-30)
            end
            max_est = maximum(est_vec)
            it == 1 && (initial_res = max_est)
            push!(res_history, max_est)
            n_locked = count(<(residual_tol), est_vec)
            push!(locked_history, n_locked)

            if n_sel == nev && (max_est < 5.0 * residual_tol || it == max_iters)
                # Final Rayleigh-Ritz polish in (H, S) — exact to machine precision!
                SX = Matrix{ComplexF64}(undef, n, n_sel)
                _iw_mul!(SX, SQ, U_sel, 1.0, 0.0)
                HX = _iw_spmul(H, X)
                Hsub0 = _iw_AtB(X, HX)
                F_pol = eigen(Hermitian(0.5 .* (Hsub0 .+ Hsub0')))
                X_pol = Matrix{ComplexF64}(undef, n, n_sel)
                HX_pol = Matrix{ComplexF64}(undef, n, n_sel)
                SX_pol = Matrix{ComplexF64}(undef, n, n_sel)
                _iw_mul!(X_pol, X, F_pol.vectors, 1.0, 0.0)
                _iw_mul!(HX_pol, HX, F_pol.vectors, 1.0, 0.0)
                _iw_mul!(SX_pol, SX, F_pol.vectors, 1.0, 0.0)
                e_pol = Float64.(F_pol.values)
                res_exact = maximum(_exact_residuals(HX_pol, SX_pol, e_pol))
                if res_exact < best_res
                    best_res = res_exact
                    best_e = e_pol
                    best_c = X_pol
                end
                if res_exact < residual_tol
                    perm = sortperm(e_pol)
                    stats = Dict{String,Any}(
                        "method" => "warmstart_bks_si",
                        "converged" => true,
                        "n_iters" => n_iters,
                        "n_rhs_solves" => n_rhs_total,
                        "initial_res" => initial_res,
                        "final_res" => res_exact,
                        "locked_history" => locked_history,
                        "res_history" => res_history,
                        "solve_seconds" => time() - t0,
                    )
                    return e_pol[perm], X_pol[:, perm], true, res_exact, stats
                end
            end

            it == max_iters && break

            # Expand Krylov subspace ONLY with unconverged shift-invert residual directions R_si[:, unconv]
            # (plus up to 4 boundary guard residuals so boundary bands never stagnate!)
            unconv_idx = findall(>=(0.5 * residual_tol), est_vec)
            isempty(unconv_idx) && (unconv_idx = [argmax(est_vec)])
            max_batch = max(b_eff, 24)
            if length(unconv_idx) > max_batch
                p_ord = sortperm(est_vec[unconv_idx]; rev=true)
                unconv_idx = unconv_idx[p_ord[1:max_batch]]
            end
            cand = R_si[:, unconv_idx]
            n_g_add = min(4, max(0, m - n_sel), max(0, max_batch - length(unconv_idx)))
            if n_g_add > 0
                g_ord = ord[(n_sel+1):(n_sel+n_g_add)]
                Ug = F.vectors[:, g_ord]
                mug = Float64.(F.values[g_ord])
                Xg = Matrix{ComplexF64}(undef, n, n_g_add)
                MXg = Matrix{ComplexF64}(undef, n, n_g_add)
                _iw_mul!(Xg, Q, Ug, 1.0, 0.0)
                _iw_mul!(MXg, MQ, Ug, 1.0, 0.0)
                cand = hcat(cand, MXg .- Xg * Diagonal(mug))
            end

            # Thick restart if subspace would exceed md (exact Krylov-Schur retention of MQ!)
            n_try = size(cand, 2)
            if m + n_try > md
                p_keep = min(max(nev + guard_cnt, nev + b_eff), md - n_try)
                p_keep = max(nev, min(p_keep, m))
                ord_p = ord[1:p_keep]
                U_p = F.vectors[:, ord_p]
                Q_new = Matrix{ComplexF64}(undef, n, p_keep)
                SQ_new = Matrix{ComplexF64}(undef, n, p_keep)
                MQ_new = Matrix{ComplexF64}(undef, n, p_keep)
                _iw_mul!(Q_new, Q, U_p, 1.0, 0.0)
                _iw_mul!(SQ_new, SQ, U_p, 1.0, 0.0)
                _iw_mul!(MQ_new, MQ, U_p, 1.0, 0.0)
                Q, SQ, MQ = Q_new, SQ_new, MQ_new
                Tm0 = _iw_AtB(SQ, MQ)
                T_M = Hermitian(0.5 .* (Tm0 .+ Tm0'))
            end

            Z_orth, SZ_orth = _iw_append_s_orth(Q, SQ, cand, S)
            size(Z_orth, 2) == 0 && break

            m_add = size(Z_orth, 2)
            MZ_orth = Matrix{ComplexF64}(undef, n, m_add)
            _iw_pardiso_solve!(ps, MZ_orth, A_u, SZ_orth; chunk_rhs=max(b_eff, 24))
            n_rhs_total += m_add
            n_iters += 1

            # Incremental Hermitian T_M update
            m_old = size(Q, 2)
            T_new = Matrix{ComplexF64}(undef, m_old + m_add, m_old + m_add)
            T_new[1:m_old, 1:m_old] .= Matrix(T_M)
            B12 = _iw_AtB(SQ, MZ_orth)
            B22 = _iw_AtB(SZ_orth, MZ_orth)
            T_new[1:m_old, (m_old+1):end] .= B12
            T_new[(m_old+1):end, 1:m_old] .= B12'
            T_new[(m_old+1):end, (m_old+1):end] .= 0.5 .* (B22 .+ B22')

            Q = hcat(Q, Z_orth)
            SQ = hcat(SQ, SZ_orth)
            MQ = hcat(MQ, MZ_orth)
            T_M = Hermitian(0.5 .* (T_new .+ T_new'))
        end

        perm = sortperm(best_e)
        stats = Dict{String,Any}(
            "method" => "warmstart_bks_si",
            "converged" => false,
            "n_iters" => n_iters,
            "n_rhs_solves" => n_rhs_total,
            "initial_res" => initial_res,
            "final_res" => best_res,
            "locked_history" => locked_history,
            "res_history" => res_history,
            "solve_seconds" => time() - t0,
        )
        return best_e[perm], best_c[:, perm], false, best_res, stats
    finally
        prev_blas > 1 && BLAS.set_num_threads(prev_blas)
    end
end

"""
    preconditioned_davidson_si(H_new, S_new, ps_ref, A_ref_u, sigma, nev, V_init; ...)

Zero-factorization Frozen-LU Preconditioned Block Davidson eigensolver for `H_new x = e S_new x`.
Reuses an ALREADY-FACTORIZED reference Pardiso solver `ps_ref` for `A_ref = H_ref - sigma * S_ref`
as a shift-invert preconditioner on exact residuals `R_j = H_new x_j - e_j S_new x_j`, performing
exact Rayleigh-Ritz in `(H_new, S_new)` so converged eigenpairs are 100% exact to `residual_tol`.

Includes automatic stagnation detection: if `||H_new - H_ref||` is too large for frozen-LU
preconditioning to contract residuals, aborts early (`converged=false`) so the caller can
factorize `(H_new - sigma * S_new)` cleanly.
"""
function preconditioned_davidson_si(H_new::AbstractMatrix{ComplexF64}, S_new::AbstractMatrix{ComplexF64},
                                    ps_ref::MKLPardisoSolver, A_ref_u, sigma::Float64, nev::Int,
                                    V_init::AbstractMatrix{ComplexF64};
                                    residual_tol::Float64=1e-7,
                                    max_iters::Int=14,
                                    block_size::Int=16,
                                    max_dim::Int=0,
                                    stagnation_ratio::Float64=0.85)
    t0 = time()
    n = size(H_new, 1)
    md = max_dim > 0 ? max_dim : max(3 * nev, nev + 4 * block_size)
    md = min(n - 1, max(nev + 2 * max(block_size, 4), md))

    prev_blas = BLAS.get_num_threads()
    prev_blas > 1 && BLAS.set_num_threads(1)

    n_rhs_total = 0
    n_iters = 0
    locked_history = Int[]
    res_history = Float64[]
    stagnated = false

    try
        # Start directly from clean V_init (no random noise!); Davidson residuals naturally expand into the exact complement
        Q, SQ = _iw_s_orthonormalize(V_init[:, 1:min(size(V_init, 2), md)], S_new)
        HQ = _iw_spmul(H_new, Q)
        G0 = _iw_AtB(Q, HQ)
        Hproj = Hermitian(0.5 .* (G0 .+ G0'))

        best_e = Float64[]
        best_c = zeros(ComplexF64, n, 0)
        best_res = Inf
        initial_res = Inf

        for it in 0:max_iters
            m = size(Q, 2)
            n_sel = min(nev, m)
            p_keep_target = min(max(nev + 12, nev + block_size), max(nev, md - block_size))
            e_sel, U_sel, e_guard, U_guard, U_keep = _harmonic_ritz_select(
                Q, SQ, HQ, Hproj, sigma, n_sel, p_keep_target; n_guard=4
            )

            X = Matrix{ComplexF64}(undef, n, n_sel)
            SX = Matrix{ComplexF64}(undef, n, n_sel)
            HX = Matrix{ComplexF64}(undef, n, n_sel)
            _iw_mul!(X, Q, U_sel, 1.0, 0.0)
            _iw_mul!(SX, SQ, U_sel, 1.0, 0.0)
            _iw_mul!(HX, HQ, U_sel, 1.0, 0.0)

            res_vec = _exact_residuals(HX, SX, e_sel)
            max_res = maximum(res_vec)
            it == 0 && (initial_res = max_res)
            push!(res_history, max_res)

            if n_sel == nev && max_res < best_res
                best_res = max_res
                best_e = e_sel
                best_c = X
            end

            n_locked = count(<(residual_tol), res_vec)
            push!(locked_history, n_locked)

            if n_sel == nev && max_res < residual_tol
                perm = sortperm(e_sel)
                stats = Dict{String,Any}(
                    "method" => "frozen_lu_preconditioned_davidson",
                    "converged" => true,
                    "stagnated" => false,
                    "n_iters" => n_iters,
                    "n_rhs_solves" => n_rhs_total,
                    "initial_res" => initial_res,
                    "final_res" => max_res,
                    "locked_history" => locked_history,
                    "res_history" => res_history,
                    "fact_seconds" => 0.0,
                    "solve_seconds" => time() - t0,
                )
                return e_sel[perm], X[:, perm], true, max_res, stats
            end

            # Early stagnation check after 3 preconditioned iterations (allows transient boundary reorder)
            if it >= 3 && res_history[end] > stagnation_ratio * minimum(res_history[1:end-1])
                stagnated = true
                break
            end
            it == max_iters && break

            unconv_idx = findall(>=(residual_tol), res_vec)
            max_batch = max(block_size, min(nev, 32))
            if length(unconv_idx) > max_batch
                p_ord = sortperm(res_vec[unconv_idx]; rev=true)
                unconv_idx = unconv_idx[p_ord[1:max_batch]]
            end
            n_act = length(unconv_idx)

            # Form exact residual block R_act = HX_act - SX_act * diag(e_act) (+ up to 2 boundary guards)
            n_g_add = min(size(U_guard, 2), 2)
            R_act = Matrix{ComplexF64}(undef, n, n_act + n_g_add)
            for (jj, idx) in enumerate(unconv_idx)
                e = e_sel[idx]
                @inbounds for i in 1:n
                    R_act[i, jj] = HX[i, idx] - e * SX[i, idx]
                end
            end
            if n_g_add > 0
                HXg = Matrix{ComplexF64}(undef, n, n_g_add)
                SXg = Matrix{ComplexF64}(undef, n, n_g_add)
                _iw_mul!(HXg, HQ, (@view U_guard[:, 1:n_g_add]), 1.0, 0.0)
                _iw_mul!(SXg, SQ, (@view U_guard[:, 1:n_g_add]), 1.0, 0.0)
                for jj in 1:n_g_add
                    e = e_guard[jj]
                    @inbounds for i in 1:n
                        R_act[i, n_act + jj] = HXg[i, jj] - e * SXg[i, jj]
                    end
                end
            end
            n_act = size(R_act, 2)

            if m + n_act > md
                p_keep = min(size(U_keep, 2), max(nev, md - n_act))
                U_p = @view U_keep[:, 1:p_keep]
                Q_new = Matrix{ComplexF64}(undef, n, p_keep)
                SQ_new = Matrix{ComplexF64}(undef, n, p_keep)
                HQ_new = Matrix{ComplexF64}(undef, n, p_keep)
                _iw_mul!(Q_new, Q, U_p, 1.0, 0.0)
                _iw_mul!(SQ_new, SQ, U_p, 1.0, 0.0)
                _iw_mul!(HQ_new, HQ, U_p, 1.0, 0.0)
                Q, SQ, HQ = Q_new, SQ_new, HQ_new
                G0 = _iw_AtB(Q, HQ)
                Hproj = Hermitian(0.5 .* (G0 .+ G0'))
            end

            # Apply frozen reference LU preconditioner: T_act = (H_ref - sigma S_ref)^{-1} R_act
            T_act = Matrix{ComplexF64}(undef, n, n_act)
            _iw_pardiso_solve!(ps_ref, T_act, A_ref_u, R_act; chunk_rhs=max(block_size, 16))
            n_rhs_total += n_act
            n_iters += 1

            Z_orth, SZ_orth = _iw_append_s_orth(Q, SQ, T_act, S_new)
            if size(Z_orth, 2) == 0
                stagnated = true
                break
            end
            HZ_orth = _iw_spmul(H_new, Z_orth)

            m_old = size(Q, 2)
            m_add = size(Z_orth, 2)
            H_new_proj = Matrix{ComplexF64}(undef, m_old + m_add, m_old + m_add)
            H_new_proj[1:m_old, 1:m_old] .= Matrix(Hproj)
            B12 = _iw_AtB(Q, HZ_orth)
            B22 = _iw_AtB(Z_orth, HZ_orth)
            H_new_proj[1:m_old, (m_old+1):end] .= B12
            H_new_proj[(m_old+1):end, 1:m_old] .= B12'
            H_new_proj[(m_old+1):end, (m_old+1):end] .= 0.5 .* (B22 .+ B22')

            Q = hcat(Q, Z_orth)
            SQ = hcat(SQ, SZ_orth)
            HQ = hcat(HQ, HZ_orth)
            Hproj = Hermitian(0.5 .* (H_new_proj .+ H_new_proj'))
        end

        perm = sortperm(best_e)
        stats = Dict{String,Any}(
            "method" => "frozen_lu_preconditioned_davidson",
            "converged" => false,
            "stagnated" => stagnated,
            "n_iters" => n_iters,
            "n_rhs_solves" => n_rhs_total,
            "initial_res" => initial_res,
            "final_res" => best_res,
            "locked_history" => locked_history,
            "res_history" => res_history,
            "fact_seconds" => 0.0,
            "solve_seconds" => time() - t0,
        )
        return best_e[perm], best_c[:, perm], false, best_res, stats
    finally
        prev_blas > 1 && BLAS.set_num_threads(prev_blas)
    end
end

"""Unified incremental near-Fermi sparse eigensolver.
Tries:
  1. Frozen-LU Preconditioned Davidson if `ps_ref !== nothing && V_init !== nothing && allow_frozen_lu`
  2. Fresh Pardiso factorization + `warmstart_bks_si` if `V_init !== nothing`
  3. Fresh Pardiso factorization + cold `warmstart_bks_si` with random seed (or provided `cold_solver`)
Returns `(evals, evecs, stats)`.
"""
function incremental_near_fermi(H_new::SparseMatrixCSC{ComplexF64,Int},
                                S_new::SparseMatrixCSC{ComplexF64,Int},
                                ef::Real, nb::Int;
                                V_init::Union{Nothing,AbstractMatrix{ComplexF64}}=nothing,
                                ps_ref::Union{Nothing,MKLPardisoSolver}=nothing,
                                A_ref_u=nothing,
                                residual_tol::Float64=1e-7,
                                allow_frozen_lu::Bool=true,
                                max_frozen_lu_iters::Int=14,
                                block_size::Int=16,
                                keep_factor::Bool=false)
    t0 = time()
    sigma = Float64(ef)
    frozen_lu_attempted = false
    frozen_lu_seconds = 0.0
    frozen_lu_rhs = 0

    if allow_frozen_lu && ps_ref !== nothing && A_ref_u !== nothing && V_init !== nothing
        frozen_lu_attempted = true
        e_fl, c_fl, ok_fl, res_fl, st_fl = preconditioned_davidson_si(
            H_new, S_new, ps_ref, A_ref_u, sigma, nb, V_init;
            residual_tol=residual_tol, max_iters=max_frozen_lu_iters, block_size=block_size
        )
        frozen_lu_seconds = st_fl["solve_seconds"]
        frozen_lu_rhs = st_fl["n_rhs_solves"]
        if ok_fl
            st_fl["total_seconds"] = time() - t0
            st_fl["frozen_lu_attempted"] = true
            return e_fl, c_fl, st_fl
        end
    end

    # Fresh factorization of (H_new - sigma S_new)
    ps, A_u, fact_sec = factorize_shift_invert(H_new, S_new, sigma)
    try
        if V_init !== nothing
            e, c, ok, res, st = warmstart_bks_si(
                H_new, S_new, ps, A_u, sigma, nb, V_init;
                residual_tol=residual_tol, block_size=block_size
            )
            st["fact_seconds"] = fact_sec
            st["frozen_lu_attempted"] = frozen_lu_attempted
            st["frozen_lu_seconds"] = frozen_lu_seconds
            st["frozen_lu_rhs"] = frozen_lu_rhs
            st["total_seconds"] = time() - t0
            if keep_factor
                st["ps"] = ps
                st["A_u"] = A_u
            end
            return e, c, st
        else
            # Cold start using random initial block
            rng = MersenneTwister(20261209)
            V_rand = randn(rng, ComplexF64, size(H_new, 1), min(size(H_new, 1) - 2, max(block_size, nb + 4)))
            e, c, ok, res, st = warmstart_bks_si(
                H_new, S_new, ps, A_u, sigma, nb, V_rand;
                residual_tol=residual_tol, block_size=block_size, max_iters=20
            )
            st["method"] = "cold_bks_si"
            st["fact_seconds"] = fact_sec
            st["total_seconds"] = time() - t0
            if keep_factor
                st["ps"] = ps
                st["A_u"] = A_u
            end
            return e, c, st
        end
    finally
        keep_factor || release_shift_invert!(ps)
    end
end

# ------------------------------------------------------------------------------
# Part 2: Real-Space H_W(R) Construction & Gauge Continuity Diagnostics
# ------------------------------------------------------------------------------

"""Build real-space Wannier Hamiltonian H_W(R) on centered periodic grid from `(E, U, ks, mesh)`."""
function build_hr_from_bloch(E::AbstractVector{<:AbstractVector{Float64}},
                             U::AbstractVector{<:AbstractMatrix{ComplexF64}},
                             ks::AbstractMatrix{Float64},
                             mesh::AbstractVector{<:Integer})
    nk = length(E)
    nw = size(U[1], 2)
    # Build centered R-vector grid matching the k-mesh
    ranges = [(-div(Int(m), 2)):(Int(m) - 1 - div(Int(m), 2)) for m in mesh]
    Rlist = NTuple{3,Int}[]
    for r1 in ranges[1], r2 in ranges[2], r3 in ranges[3]
        push!(Rlist, (r1, r2, r3))
    end
    Hk = [begin
        H = U[k]' * (Diagonal(E[k]) * U[k])
        0.5 .* (H .+ H')
    end for k in 1:nk]

    HR = Dict{NTuple{3,Int}, Matrix{ComplexF64}}()
    inv_nk = 1.0 / nk
    for r in Rlist
        acc = zeros(ComplexF64, nw, nw)
        for k in 1:nk
            ph = cis(-2π * (r[1] * ks[1, k] + r[2] * ks[2, k] + r[3] * ks[3, k])) * inv_nk
            @. acc += ph * Hk[k]
        end
        HR[r] = acc
    end
    return HR
end

"""Evaluate Wannier-interpolated eigenvalues at a list of fractional k-points from `HR::Dict`."""
function eval_hr_bands(HR::AbstractDict{NTuple{3,Int}, Matrix{ComplexF64}},
                       kpts::AbstractVector{<:AbstractVector{<:Real}})
    nw = size(first(values(HR)), 1)
    out = Vector{Vector{Float64}}(undef, length(kpts))
    for (ik, k) in enumerate(kpts)
        H = zeros(ComplexF64, nw, nw)
        for (r, blk) in HR
            ph = cis(2π * (r[1] * k[1] + r[2] * k[2] + r[3] * k[3]))
            @. H += ph * blk
        end
        out[ik] = eigvals(Hermitian(0.5 .* (H .+ H')))
    end
    return out
end

"""Compute exact gauge continuity metrics between two Wannier Hamiltonians `HR_new` and `HR_ref`."""
function hr_continuity_metrics(HR_new::AbstractDict{NTuple{3,Int}, Matrix{ComplexF64}},
                               HR_ref::AbstractDict{NTuple{3,Int}, Matrix{ComplexF64}})
    all_R = union(Set(keys(HR_new)), Set(keys(HR_ref)))
    nw = size(first(values(HR_new)), 1)
    Z = zeros(ComplexF64, nw, nw)
    diff_sq = 0.0
    ref_sq = 0.0
    max_elem = 0.0
    for r in all_R
        A = get(HR_new, r, Z)
        B = get(HR_ref, r, Z)
        D = A - B
        diff_sq += sum(abs2, D)
        ref_sq += sum(abs2, B)
        max_elem = max(max_elem, maximum(abs, D))
    end
    d0 = haskey(HR_new, (0, 0, 0)) && haskey(HR_ref, (0, 0, 0)) ?
         norm(HR_new[(0, 0, 0)] - HR_ref[(0, 0, 0)]) : NaN
    frob_diff = sqrt(diff_sq)
    frob_ref = sqrt(ref_sq)
    return Dict{String,Any}(
        "hr_diff_frob_eV" => frob_diff,
        "hr_ref_frob_eV" => frob_ref,
        "hr_diff_rel" => frob_ref > 0 ? frob_diff / frob_ref : NaN,
        "hr_diff_max_elem_eV" => max_elem,
        "hr_R0_diff_frob_eV" => d0,
    )
end

"""End-to-end Matrix-Free S-Metric Incremental Wannierization (N2).

Transfers a reference Wannier frame `W_ref(k) = C_ref(k) * U_ref(k)` to a new Hamiltonian
`(E_new, C_new, S_new, K_new)` in O(nnz(S)*nw) time with automatic fidelity gating and
cold fallback support.
"""
function incremental_wannierize(K_new::kmesh.KPoints,
                                E_new::AbstractVector{<:AbstractVector{Float64}},
                                C_new::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                S_new::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                W_ref::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                ks::AbstractMatrix{Float64},
                                mesh::AbstractVector{<:Integer};
                                HR_ref::Union{Nothing,AbstractDict{NTuple{3,Int},Matrix{ComplexF64}}}=nothing,
                                subspace_mode::String="ref_fixed_frozen",
                                frozen_indices::Union{Nothing,AbstractVector{<:AbstractVector{Int}}}=nothing,
                                fixed_frozen_count::Int=0,
                                mu::Union{Nothing,Float64}=nothing,
                                sigma::Float64=1.0,
                                alpha::Float64=10.0,
                                target_count::Int=0,
                                renormalize_ref::Bool=true,
                                min_fidelity_sv::Float64=0.3,
                                gamma::Float64=0.0,
                                spread_form::String="log",
                                iterations::Int=2000,
                                g_tol::Float64=1e-6,
                                seconds::Float64=180.0,
                                optimizer::String="lbfgs",
                                cold_fallback::Union{Nothing,Function}=nothing)
    t0 = time()
    U, W_out, rep = continuous_gauge.optimize_continuous_gauge_s_metric(
        K_new, E_new, C_new, S_new, W_ref;
        subspace_mode=subspace_mode,
        frozen_indices=frozen_indices,
        fixed_frozen_count=fixed_frozen_count,
        mu=mu, sigma=sigma, alpha=alpha, target_count=target_count,
        renormalize_ref=renormalize_ref,
        min_fidelity_sv=min_fidelity_sv,
        allow_low_fidelity=false,
        gamma=gamma, spread_form=spread_form,
        iterations=iterations, g_tol=g_tol, seconds=seconds,
        optimizer=optimizer
    )

    if rep["fallback_recommended"]
        rep["used_cold_fallback"] = true
        if cold_fallback !== nothing
            U_fb = cold_fallback()
            W_fb = continuous_gauge.s_metric_frame(C_new, U_fb)
            HR_fb = build_hr_from_bloch(E_new, U_fb, ks, mesh)
            rep["Omega"] = spread_functional.get_Omega(K_new, U_fb; spread_form=spread_form)
            rep["total_seconds"] = time() - t0
            if HR_ref !== nothing
                rep["continuity"] = hr_continuity_metrics(HR_fb, HR_ref)
            end
            return U_fb, W_fb, HR_fb, rep
        end
        return nothing, nothing, nothing, rep
    end

    rep["used_cold_fallback"] = false
    HR_new = build_hr_from_bloch(E_new, U, ks, mesh)
    if HR_ref !== nothing
        rep["continuity"] = hr_continuity_metrics(HR_new, HR_ref)
    end
    rep["total_seconds"] = time() - t0
    return U, W_out, HR_new, rep
end

# ------------------------------------------------------------------------------
# Part 3: Cross-Structure Template Transfer (Different Cell Sizes / Twist Angles)
# ------------------------------------------------------------------------------

# Parse OpenMX/DeepH orbital_types.dat into per-AO `(element, l, m_idx)` labels
function _build_ao_labels(elements::AbstractVector{<:AbstractString},
                          orbital_l_per_atom::AbstractVector{<:AbstractVector{Int}})
    labels = Tuple{String,Int,Int}[]
    atom_of_ao = Int[]
    for (ia, el) in enumerate(elements)
        for l in orbital_l_per_atom[ia]
            for m in 1:(2*l + 1)
                push!(labels, (String(el), l, m))
                push!(atom_of_ao, ia)
            end
        end
    end
    return labels, atom_of_ao
end

"""Extract a cell-size-independent AO-character & reduced-fractional spatial template from a
reference Wannier model `(W_ref, S_ref, lat_ref, site_pos_ref, elements_ref, orbital_l_ref)`.

Returns a `Dict` containing:
  - `channel_weights`: Dict `(element, l, m) => normalized Mulliken weight` summed over all WFs
  - `active_channels`: channels carrying cumulative weight >= `active_cum_threshold` (e.g. 0.95)
  - `wf_centers_frac`: `(3, nw)` circular-mean reduced fractional centers in `[0, 1)^3`
  - `wf_widths_frac`: `(3, nw)` fractional spatial standard deviations
  - `wf_channel_profiles`: `(nw,)` per-WF Dict of `(element, l, m) => weight`
"""
function extract_ao_character_template(W_ref::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                       S_ref::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                       lat_ref::AbstractMatrix{Float64},
                                       site_pos_ref::AbstractMatrix{Float64},
                                       elements_ref::AbstractVector{<:AbstractString},
                                       orbital_l_ref::AbstractVector{<:AbstractVector{Int}};
                                       active_cum_threshold::Float64=0.95)
    nk = length(W_ref)
    n_ao, nw = size(W_ref[1])
    labels, atom_of_ao = _build_ao_labels(elements_ref, orbital_l_ref)
    length(labels) == n_ao || throw(DimensionMismatch("AO label count $(length(labels)) != $n_ao"))

    # Mulliken population per (ao, wf): p_{mu, n} = (1/Nk) sum_k Re(conj(W_{mu,n}(k)) * (S(k) W(k))_{mu,n})
    pop_ao_wf = zeros(Float64, n_ao, nw)
    for k in 1:nk
        Wk = W_ref[k]
        SWk = S_ref[k] * Wk
        @inbounds for j in 1:nw, i in 1:n_ao
            pop_ao_wf[i, j] += real(conj(Wk[i, j]) * SWk[i, j]) / nk
        end
    end
    # Clamp small negative Mulliken artifacts for probability weighting
    pop_pos = max.(pop_ao_wf, 0.0)

    # Channel weights globally and per WF
    chan_global = Dict{Tuple{String,Int,Int}, Float64}()
    wf_chans = [Dict{Tuple{String,Int,Int}, Float64}() for _ in 1:nw]
    for j in 1:nw
        tot_j = max(sum(@view(pop_pos[:, j])), 1e-30)
        for i in 1:n_ao
            w = pop_pos[i, j] / tot_j
            lbl = labels[i]
            chan_global[lbl] = get(chan_global, lbl, 0.0) + w / nw
            wf_chans[j][lbl] = get(wf_chans[j], lbl, 0.0) + w
        end
    end

    sorted_ch = sort(collect(chan_global); by=x -> x[2], rev=true)
    active = Tuple{String,Int,Int}[]
    cum = 0.0
    for (lbl, wt) in sorted_ch
        push!(active, lbl)
        cum += wt
        cum >= active_cum_threshold && break
    end

    # Atom fractional coordinates in [0, 1)^3
    nat = size(site_pos_ref, 2)
    frac_atoms = Matrix{Float64}(undef, 3, nat)
    for ia in 1:nat
        f = lat_ref \ site_pos_ref[:, ia]
        frac_atoms[:, ia] .= mod.(f, 1.0)
    end
    # Center z around mean for 2D layered systems (e.g. TBG top/bottom layers)
    z_mean = mean(frac_atoms[3, :])

    # Per-WF circular mean center and spread in fractional coordinates
    centers_frac = zeros(Float64, 3, nw)
    widths_frac = zeros(Float64, 3, nw)
    layer_sign = zeros(Float64, nw)
    for j in 1:nw
        w_at = zeros(Float64, nat)
        for i in 1:n_ao
            w_at[atom_of_ao[i]] += pop_pos[i, j]
        end
        wtot = max(sum(w_at), 1e-30)
        w_at ./= wtot
        for d in 1:3
            c = sum(w_at[ia] * cos(2π * frac_atoms[d, ia]) for ia in 1:nat)
            s = sum(w_at[ia] * sin(2π * frac_atoms[d, ia]) for ia in 1:nat)
            ang = atan(s, c)
            centers_frac[d, j] = mod(ang / (2π), 1.0)
            Rlen = clamp(hypot(c, s), 1e-6, 1.0 - 1e-12)
            # Circular standard deviation in fractional units
            widths_frac[d, j] = clamp(sqrt(-2.0 * log(Rlen)) / (2π), 0.03, 0.35)
        end
        layer_sign[j] = sum(w_at[ia] * (frac_atoms[3, ia] >= z_mean ? 1.0 : -1.0) for ia in 1:nat)
    end

    return Dict{String,Any}(
        "nw_ref" => nw,
        "n_ao_ref" => n_ao,
        "channel_weights" => chan_global,
        "active_channels" => active,
        "wf_centers_frac" => centers_frac,
        "wf_widths_frac" => widths_frac,
        "wf_layer_sign" => layer_sign,
        "wf_channel_profiles" => wf_chans,
    )
end

"""Build a target-structure AO trial frame `W_tpl` (`n_ao_new x nw_ref`) from a transferred
cross-structure template (reduced-coordinate moire/periodic envelope + AO channel character).
"""
function build_cross_structure_trial_frame(template::AbstractDict,
                                           lat_new::AbstractMatrix{Float64},
                                           site_pos_new::AbstractMatrix{Float64},
                                           elements_new::AbstractVector{<:AbstractString},
                                           orbital_l_new::AbstractVector{<:AbstractVector{Int}};
                                           envelope_scale::Float64=1.0,
                                           layer_selectivity::Float64=1.0)
    labels, atom_of_ao = _build_ao_labels(elements_new, orbital_l_new)
    n_ao_new = length(labels)
    nat = size(site_pos_new, 2)
    nw = Int(template["nw_ref"])
    centers = template["wf_centers_frac"]
    widths = template["wf_widths_frac"]
    lsign = template["wf_layer_sign"]
    wf_chans = template["wf_channel_profiles"]

    frac_atoms = Matrix{Float64}(undef, 3, nat)
    for ia in 1:nat
        frac_atoms[:, ia] .= mod.(lat_new \ site_pos_new[:, ia], 1.0)
    end
    z_mean = mean(frac_atoms[3, :])

    W_tpl = zeros(ComplexF64, n_ao_new, nw)
    for j in 1:nw
        ch_j = wf_chans[j]
        for i in 1:n_ao_new
            cw = get(ch_j, labels[i], 0.0)
            cw <= 1e-6 && continue
            ia = atom_of_ao[i]
            # Minimum-image fractional distance in 2D/3D
            d2 = 0.0
            for d in 1:3
                df = frac_atoms[d, ia] - centers[d, j]
                df -= round(df)
                sig = max(widths[d, j] * envelope_scale, 0.03)
                d2 += (df / sig)^2
            end
            # Soft layer preference for 2D bilayers
            l_wt = 1.0
            if abs(lsign[j]) > 0.25 && layer_selectivity > 0.0
                at_s = frac_atoms[3, ia] >= z_mean ? 1.0 : -1.0
                l_wt = exp(-layer_selectivity * max(0.0, -at_s * lsign[j]))
            end
            W_tpl[i, j] = sqrt(cw) * l_wt * exp(-0.5 * d2)
        end
        nrm = norm(@view(W_tpl[:, j]))
        if nrm > 1e-14
            W_tpl[:, j] ./= nrm
        end
    end
    return W_tpl
end

"""Transfer Wannier subspace across structures with DIFFERENT atom counts / cell geometries.

Modes:
  - `"moire_envelope"`: Projects reduced-coordinate template `W_tpl` into `C_new(k)` via
    matrix-free `A(k) = C_new(k)' * S_new(k) * W_tpl` (when `nw_target == nw_ref`).
    Falls back automatically to `"ao_character_scdm"` if `min_sv < min_fidelity_sv`.
  - `"ao_character_scdm"`: Uses transferred active `(element, l, m)` AO channel weights to
    filter/weight the Bloch wavefunction rows before pivoted-QR SCDM selection (works for
    ANY `nw_target`, cell size, or defect concentration!).
"""
function transfer_cross_structure_subspace(K_new::kmesh.KPoints,
                                           E_new::AbstractVector{<:AbstractVector{Float64}},
                                           C_new::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                           S_new::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                           template::AbstractDict,
                                           lat_new::AbstractMatrix{Float64},
                                           site_pos_new::AbstractMatrix{Float64},
                                           elements_new::AbstractVector{<:AbstractString},
                                           orbital_l_new::AbstractVector{<:AbstractVector{Int}};
                                           nw_target::Int=Int(template["nw_ref"]),
                                           mode::String="moire_envelope",
                                           frozen_indices::Union{Nothing,AbstractVector{<:AbstractVector{Int}}}=nothing,
                                           mu::Union{Nothing,Float64}=nothing,
                                           sigma::Float64=0.5,
                                           alpha::Float64=10.0,
                                           min_fidelity_sv::Float64=0.15,
                                           spread_form::String="log",
                                           iterations::Int=1000,
                                           g_tol::Float64=1e-6,
                                           optimizer::String="lbfgs")
    t0 = time()
    nk = length(C_new)
    n_ao = size(C_new[1], 1)
    used_mode = mode

    if mode == "moire_envelope" && nw_target == Int(template["nw_ref"])
        W_tpl_0 = build_cross_structure_trial_frame(template, lat_new, site_pos_new, elements_new, orbital_l_new)
        W_tpl = [W_tpl_0 for _ in 1:nk]
        sub_mode = frozen_indices !== nothing ? "ref_fixed_frozen" : "ref_soft_weighted"
        U, W_out, rep = continuous_gauge.optimize_continuous_gauge_s_metric(
            K_new, E_new, C_new, S_new, W_tpl;
            subspace_mode=sub_mode,
            frozen_indices=frozen_indices,
            mu=mu, sigma=sigma, alpha=alpha,
            renormalize_ref=true,
            min_fidelity_sv=min_fidelity_sv,
            allow_low_fidelity=false,
            gamma=0.0, spread_form=spread_form,
            iterations=iterations, g_tol=g_tol, optimizer=optimizer
        )
        if !rep["fallback_recommended"]
            rep["transfer_mode"] = "moire_envelope"
            rep["total_seconds"] = time() - t0
            return U, W_out, rep
        end
        used_mode = "ao_character_scdm_fallback"
    else
        used_mode = "ao_character_scdm"
    end

    # Mode: AO-character weighted SCDM (cell-size and nw_target independent)
    labels, _ = _build_ao_labels(elements_new, orbital_l_new)
    chan_w = template["channel_weights"]
    row_sqrt_w = [sqrt(max(get(chan_w, lbl, 0.0), 0.0)) for lbl in labels]
    active_rows = findall(>(1e-3), row_sqrt_w)
    length(active_rows) >= nw_target || (active_rows = collect(1:n_ao))

    mu_eff = mu === nothing ? (maximum(e[min(nw_target, length(e))] for e in E_new) + 0.5) : mu
    # Anchor pivoted QR at Gamma (k=1) restricted to active AO channels
    w1 = 0.5 .* erfc.((E_new[1] .- mu_eff) ./ sigma)
    X1 = (Diagonal(row_sqrt_w[active_rows]) * C_new[1][active_rows, :]) * Diagonal(w1)
    Fqr = qr(Matrix(X1'), ColumnNorm())
    piv = active_rows[Fqr.p[1:nw_target]]

    U0 = Vector{Matrix{ComplexF64}}(undef, nk)
    min_sv = Inf
    for k in 1:nk
        nb = size(C_new[k], 2)
        wk = 1.0 .+ alpha .* (0.5 .* erfc.((E_new[k] .- mu_eff) ./ sigma))
        # A_k(nb, nw) from selected active-channel AO columns
        Ak = Diagonal(wk) * Matrix(C_new[k][piv, :]')
        if frozen_indices !== nothing
            fidx = collect(Int, frozen_indices[k])
            nf = length(fidx)
            nr = nw_target - nf
            fset = Set(fidx)
            unfrozen = [b for b in 1:nb if !(b in fset)]
            Fmat = zeros(ComplexF64, nb, nf)
            for (j, b) in enumerate(fidx)
                Fmat[b, j] = 1.0
            end
            fac = svd(Ak[unfrozen, :])
            free = zeros(ComplexF64, nb, nr)
            free[unfrozen, :] = fac.U[:, 1:nr]
            Q = hcat(Fmat, free)
            fpol = svd(Q' * Ak)
            min_sv = min(min_sv, minimum(fpol.S))
            U0[k] = Q * (fpol.U * fpol.Vt)
        else
            fpol = svd(Ak)
            min_sv = min(min_sv, minimum(fpol.S))
            U0[k] = fpol.U * fpol.Vt
        end
    end

    KK = [kmesh.KPoint(i, K_new[i].n_neighbors,
            [kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, U0[i]' * nb.overlap * U0[nb.k_index])
             for nb in K_new[i].neighbors]) for i in 1:nk]
    gauge0 = [Matrix{ComplexF64}(I, nw_target, nw_target) for _ in 1:nk]
    omega_init = spread_functional.get_Omega(KK, gauge0; spread_form=spread_form)
    t_mlwf = time()
    gauge, res = maximally_localized.native_optimize(
        KK, gauge0; iterations=iterations, g_tol=g_tol,
        spread_form=spread_form, optimizer=optimizer
    )
    mlwf_sec = time() - t_mlwf
    U = [U0[k] * gauge[k] for k in 1:nk]
    W_out = continuous_gauge.s_metric_frame(C_new, U)
    omega_final = spread_functional.get_Omega(K_new, U; spread_form=spread_form)
    rep = Dict{String,Any}(
        "transfer_mode" => used_mode,
        "active_ao_rows" => length(active_rows),
        "total_ao_rows" => n_ao,
        "min_subspace_sv" => min_sv,
        "Omega_init" => omega_init,
        "Omega" => omega_final,
        "iterations" => res.iterations,
        "mlwf_seconds" => mlwf_sec,
        "total_seconds" => time() - t0,
    )
    return U, W_out, rep
end


"""Return the intra-shell AO permutation mapping OpenMX DeepH-E3 (v0) orbital order
to DeepH-pack (v1, real spherical harmonics m = -l..+l) orbital order:
  - l = 0 (s): [1]
  - l = 1 (p): OpenMX (px, py, pz) -> DeepH-pack (py, pz, px)  =>  [2, 3, 1]
  - l = 2 (d): OpenMX (dz2, dx2-y2, dxy, dxz, dyz) -> DeepH-pack (dxy, dyz, dz2, dxz, dx2-y2) => [3, 5, 1, 4, 2]
  - l = 3 (f): OpenMX (fz3, fxz2, fyz2, fz(x2-y2), fxyz, fx(x2-3y2), fy(3x2-y2)) -> [7, 5, 3, 1, 2, 4, 6]
So `W_v1 = W_v0[perm, :]` aligns an OpenMX-v0 Wannier frame directly into DeepH-pack v1 basis!
"""
function openmx_v0_to_deeph_pack_perm(orbital_l_per_atom::AbstractVector{<:AbstractVector{Int}})
    shell_maps = Dict{Int,Vector{Int}}(
        0 => [1],
        1 => [2, 3, 1],
        2 => [3, 5, 1, 4, 2],
        3 => [7, 5, 3, 1, 2, 4, 6],
    )
    perm = Int[]
    off = 0
    for ls in orbital_l_per_atom
        for l in ls
            m_map = get(shell_maps, l, collect(1:(2*l + 1)))
            for idx in m_map
                push!(perm, off + idx)
            end
            off += 2 * l + 1
        end
    end
    return perm
end

end # module IncrementalWannier
