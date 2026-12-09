using LinearAlgebra, SparseArrays, Pardiso, Random

# Row-chunked threaded C = A' * B (works with OPENBLAS_NUM_THREADS=1 to avoid spin contention with MKL Pardiso)
function _bks_AtB(A::AbstractMatrix{ComplexF64}, B::AbstractMatrix{ComplexF64})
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

# Row-chunked threaded Y = alpha * A * B + beta * Y
function _bks_mul!(Y::AbstractMatrix{ComplexF64}, A::AbstractMatrix{ComplexF64}, B::AbstractMatrix{ComplexF64},
                   alpha::Number, beta::Number)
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

# Column-parallel sparse * dense multiply: Y = M * V
function _bks_spmul(M::AbstractMatrix{ComplexF64}, V::AbstractMatrix{ComplexF64})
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

# 2-pass Cholesky-QR in the S-inner product: returns (Q, SQ, R) with V_in = Q * R and Q' S Q = I.
function _bks_s_qr2!(V::Matrix{ComplexF64}, S::AbstractMatrix{ComplexF64})
    b = size(V, 2)
    SV = _bks_spmul(S, V)
    R_tot = Matrix{ComplexF64}(I, b, b)
    for _ in 1:2
        G = Hermitian(_bks_AtB(V, SV))
        F = cholesky(G; check=false)
        if issuccess(F)
            U = Matrix(F.U)
            rdiv!(V, UpperTriangular(U))
            rdiv!(SV, UpperTriangular(U))
            R_tot = U * R_tot
        else
            E = eigen(G)
            vals = max.(real.(E.values), 1e-30)
            s_inv = Diagonal(1.0 ./ sqrt.(vals))
            s_fwd = Diagonal(sqrt.(vals))
            V = V * (E.vectors * s_inv)
            SV = SV * (E.vectors * s_inv)
            R_tot = (s_fwd * E.vectors') * R_tot
        end
    end
    return V, SV, R_tot
end

"""
    block_krylov_schur_si(H, S, ps, A_u, sigma, nev; ...)

Exact Thick-Restart Block Shift-and-Invert Krylov-Schur solver for the generalized
Hermitian eigenproblem `H x = λ S x` targeting the `nev` eigenvalues closest to `sigma`,
reusing an already-factorized MKL Pardiso solver `ps` for `A = H - sigma * S`.

Exploits multi-RHS Pardiso solves (`nrhs = block_size`, 10x-24x faster per RHS than
single-RHS Arpack on large sparse matrices) while maintaining the exact Krylov-Schur
invariant `M Q = Q T + W_next B` for `M = (H - sigma S)^{-1} S`.

Returns `(evals, evecs, converged::Bool, residual::Float64)`.
"""
function block_krylov_schur_si(H::AbstractMatrix{ComplexF64}, S::AbstractMatrix{ComplexF64},
                               ps::MKLPardisoSolver, A_u, sigma::Float64, nev::Int;
                               block_size::Int=0, max_dim::Int=0,
                               residual_tol::Float64=1e-7, max_restarts::Int=12)
    n = size(H, 1)
    b = block_size > 0 ? block_size : min(16, max(4, nev ÷ 2))
    b = min(b, max(1, (n - 1) ÷ 4))
    md = max_dim > 0 ? max_dim : max(3 * nev, nev + 8 * b)
    md = min(n - 1, max(nev + 2 * b, md))
    # Round md down to a multiple of b when larger than nev + 2b
    md = max(nev + 2 * b, (md ÷ b) * b)
    md = min(n - 1, md)

    prev_blas = BLAS.get_num_threads()
    if prev_blas > 1
        BLAS.set_num_threads(1)
    end
    try
        rng = MersenneTwister(20261209)
        Q = zeros(ComplexF64, n, md)
        SQ = zeros(ComplexF64, n, md)
        T = zeros(ComplexF64, md, md)

        W_next, SW_next, _ = _bks_s_qr2!(randn(rng, ComplexF64, n, b), S)
        B = zeros(ComplexF64, b, 0)
        Z = zeros(ComplexF64, n, b)
        m = 0

        best_e = Float64[]
        best_c = zeros(ComplexF64, n, 0)
        best_res = Inf

        for _restart in 1:max_restarts
            while m + b <= md
                idx_new = (m + 1):(m + b)
                Q[:, idx_new] .= W_next
                SQ[:, idx_new] .= SW_next

                set_phase!(ps, Pardiso.SOLVE_ITERATIVE_REFINE)
                pardiso(ps, Z, A_u, SW_next)

                m_next = m + b
                Qv = @view Q[:, 1:m_next]
                SQv = @view SQ[:, 1:m_next]
                C = zeros(ComplexF64, m_next, b)
                for _ in 1:2
                    dC = _bks_AtB(SQv, Z)
                    C .+= dC
                    _bks_mul!(Z, Qv, dC, -1.0, 1.0)
                end

                if m > 0
                    T[1:m, idx_new] .= B'
                    T[idx_new, 1:m] .= B
                end
                T_bb = @view C[idx_new, :]
                T[idx_new, idx_new] .= 0.5 .* (T_bb .+ T_bb')

                W_next, SW_next, R_new = _bks_s_qr2!(copy(Z), S)
                B = zeros(ComplexF64, b, m_next)
                B[:, idx_new] .= R_new
                m = m_next
            end

            Tm = Hermitian(@view T[1:m, 1:m])
            F = eigen(Tm)
            ord = sortperm(abs.(F.values), rev=true)
            mu_sel = F.values[ord[1:nev]]
            U_sel = F.vectors[:, ord[1:nev]]

            BU_sel = B * U_sel
            # Estimated ||(H - λ S) x||_2 / ||S x||_2 bound from shift-invert residual
            est_res = maximum(norm(@view(BU_sel[:, j])) / max(abs(mu_sel[j])^2, 1e-30) for j in 1:nev)

            if est_res < 5.0 * residual_tol || _restart == max_restarts
                X = Matrix{ComplexF64}(undef, n, nev)
                SX = Matrix{ComplexF64}(undef, n, nev)
                _bks_mul!(X, (@view Q[:, 1:m]), U_sel, 1.0, 0.0)
                _bks_mul!(SX, (@view SQ[:, 1:m]), U_sel, 1.0, 0.0)
                HX = _bks_spmul(H, X)
                # Final Rayleigh-Ritz polish in the converged S-orthonormal subspace
                F_pol = eigen(Hermitian(_bks_AtB(X, HX)))
                X_pol = Matrix{ComplexF64}(undef, n, nev)
                HX_pol = Matrix{ComplexF64}(undef, n, nev)
                SX_pol = Matrix{ComplexF64}(undef, n, nev)
                _bks_mul!(X_pol, X, F_pol.vectors, 1.0, 0.0)
                _bks_mul!(HX_pol, HX, F_pol.vectors, 1.0, 0.0)
                _bks_mul!(SX_pol, SX, F_pol.vectors, 1.0, 0.0)
                e_pol = Float64.(F_pol.values)
                res_exact = maximum(
                    norm(@view(HX_pol[:, j]) .- e_pol[j] .* @view(SX_pol[:, j])) / max(norm(@view(SX_pol[:, j])), eps())
                    for j in 1:nev
                )
                if res_exact < best_res
                    best_res = res_exact
                    best_e = e_pol
                    best_c = X_pol
                end
                if res_exact < residual_tol
                    perm = sortperm(e_pol)
                    return e_pol[perm], X_pol[:, perm], true, res_exact
                end
            end

            # Exact thick restart: keep top p Ritz vectors (preserves M Q_p = Q_p diag(mu_p) + W_next (B U_p))
            p = min(nev + max(b, 24), m - b)
            p = max(nev, p)
            ord_p = ord[1:p]
            U_p = F.vectors[:, ord_p]
            mu_p = F.values[ord_p]
            Q_p = Matrix{ComplexF64}(undef, n, p)
            SQ_p = Matrix{ComplexF64}(undef, n, p)
            _bks_mul!(Q_p, (@view Q[:, 1:m]), U_p, 1.0, 0.0)
            _bks_mul!(SQ_p, (@view SQ[:, 1:m]), U_p, 1.0, 0.0)
            Q[:, 1:p] .= Q_p
            SQ[:, 1:p] .= SQ_p
            fill!(T, 0.0)
            for i in 1:p
                T[i, i] = mu_p[i]
            end
            B = B * U_p
            m = p
        end
        return best_e, best_c, false, best_res
    finally
        if prev_blas > 1
            BLAS.set_num_threads(prev_blas)
        end
    end
end
