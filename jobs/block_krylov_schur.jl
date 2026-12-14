using LinearAlgebra, SparseArrays, Pardiso, Random

# Row-chunked threaded C = A' * B (works cleanly with OPENBLAS_NUM_THREADS=1 to avoid spin contention with MKL Pardiso)
function _bks_AtB(A::AbstractMatrix{T}, B::AbstractMatrix{T}) where {T<:Union{Float64,ComplexF64}}
    n, m = size(A)
    k = size(B, 2)
    nt = Threads.nthreads()
    if nt == 1 || n < 4096
        return A' * B
    end
    partials = [zeros(T, m, k) for _ in 1:nt]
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
function _bks_mul!(Y::AbstractMatrix{T}, A::AbstractMatrix{T}, B::AbstractMatrix{T},
                   alpha::Number, beta::Number) where {T<:Union{Float64,ComplexF64}}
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
function _bks_spmul(M::AbstractMatrix, V::AbstractMatrix{T}) where {T<:Union{Float64,ComplexF64}}
    n, k = size(V)
    Y = Matrix{T}(undef, n, k)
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
function _bks_s_qr2!(V::Matrix{T}, S::AbstractMatrix) where {T<:Union{Float64,ComplexF64}}
    b = size(V, 2)
    SV = _bks_spmul(S, V)
    R_tot = Matrix{T}(I, b, b)
    for _ in 1:2
        G = Hermitian(_bks_AtB(V, SV))
        F = cholesky(G; check=false)
        if issuccess(F)
            U = Matrix{T}(F.U)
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

function _bks_select_warm_block(H::AbstractMatrix{T}, S::AbstractMatrix{T},
                                V0::AbstractMatrix, sigma::Float64, b::Int, rng::AbstractRNG) where {T<:Union{Float64,ComplexF64}}
    n = size(H, 1)
    V_cast = T === Float64 ? Float64.(real.(V0)) : ComplexF64.(V0)
    k0 = size(V_cast, 2)
    if k0 == 0
        return randn(rng, T, n, b)
    end
    # Project V0 onto (H, S) via Rayleigh-Ritz so the b vectors closest to sigma are selected cleanly
    # even across band crossings or ordering changes between adjacent k-points.
    Q0, SQ0, _ = _bks_s_qr2!(copy(V_cast), S)
    HQ0 = _bks_spmul(H, Q0)
    Hproj = Hermitian(_bks_AtB(Q0, HQ0))
    F0 = eigen(Hproj)
    ord = sortperm(abs.(Float64.(F0.values) .- sigma))
    take = min(b, k0)
    U_take = Matrix{T}(F0.vectors[:, ord[1:take]])
    W0 = Matrix{T}(undef, n, b)
    _bks_mul!(@view(W0[:, 1:take]), Q0, U_take, one(T), zero(T))
    if take < b
        W0[:, (take + 1):b] .= randn(rng, T, n, b - take)
    end
    return W0
end

"""
    block_krylov_schur_solve(H, S, solve_fn!, sigma, nev; ...)

Generic Thick-Restart Block Shift-and-Invert Krylov-Schur solver for the generalized
Hermitian/symmetric eigenproblem `H x = λ S x` targeting the `nev` eigenvalues closest to `sigma`.
Parametric over `T <: Union{Float64, ComplexF64}` so real TRIM points run in pure `Float64`
(2x less memory and ~2x faster linear algebra + SpMM) while non-TRIM/SOC points run in `ComplexF64`.

`solve_fn!(Z, RHS)` must solve `(H - sigma * S) Z = RHS` for `b` right-hand sides simultaneously
(e.g. MKL Pardiso FP64, or FP32-Pardiso + FP64-IR/FGMRES).

Optional `outer_res_ref` receives the live outer Ritz residual estimate before each block solve
(enabling adaptive-tolerance inexact shift-invert mixed-precision linear solves).
Optional `V0` seeds the initial Krylov block with adjacent-k / symmetry-rotated Ritz vectors.
Returns `(evals, evecs, converged::Bool, residual::Float64)`.
"""
function block_krylov_schur_solve(
    H::AbstractMatrix{T}, S::AbstractMatrix{T},
    solve_fn!, sigma::Float64, nev::Int;
    block_size::Int=0, max_dim::Int=0,
    residual_tol::Float64=1e-7, max_restarts::Int=12,
    V0::Union{Nothing,AbstractMatrix}=nothing,
    stats::Union{Nothing,Dict{String,Any}}=nothing,
    outer_res_ref::Union{Nothing,Base.RefValue{Float64}}=nothing,
    early_check::Bool=true,
) where {T<:Union{Float64,ComplexF64}}
    n = size(H, 1)
    b = block_size > 0 ? block_size : min(16, max(4, nev ÷ 2))
    b = min(b, max(1, (n - 1) ÷ 4))
    md = max_dim > 0 ? max_dim : max(3 * nev, nev + 8 * b)
    md = min(n - 1, max(nev + 2 * b, md))
    md = max(nev + 2 * b, (md ÷ b) * b)
    md = min(n - 1, md)

    # Avoid OpenBLAS vs MKL Pardiso spin contention:
    # - When Julia has multiple threads, keep OpenBLAS=1 (Threads.@threads handles dense ops).
    # - When Julia has 1 thread, allow OpenBLAS to use up to min(prev_blas, 8) for dense ops
    #   and drop OpenBLAS to 1 ONLY while inside `solve_fn!` (MKL Pardiso).
    prev_blas = BLAS.get_num_threads()
    jt = Threads.nthreads()
    dense_blas = jt > 1 ? 1 : min(prev_blas, 8)
    if BLAS.get_num_threads() != dense_blas
        BLAS.set_num_threads(dense_blas)
    end

    t_solve = 0.0
    t_orth = 0.0
    n_block_solves = 0
    n_rhs_total = 0
    restarts_used = 0
    warm_used = false
    if !isnothing(outer_res_ref)
        outer_res_ref[] = 1.0
    end

    try
        rng = MersenneTwister(20261209)
        Q = zeros(T, n, md)
        SQ = zeros(T, n, md)
        Tmat = zeros(T, md, md)

        W_init = if !isnothing(V0) && size(V0, 1) == n && size(V0, 2) >= 1
            warm_used = true
            _bks_select_warm_block(H, S, V0, sigma, b, rng)
        else
            randn(rng, T, n, b)
        end
        W_next, SW_next, _ = _bks_s_qr2!(W_init, S)
        B = zeros(T, b, 0)
        Z = zeros(T, n, b)
        m = 0

        best_e = Float64[]
        best_c = zeros(T, n, 0)
        best_res = Inf

        for _restart in 1:max_restarts
            restarts_used = _restart
            while m + b <= md
                idx_new = (m + 1):(m + b)
                Q[:, idx_new] .= W_next
                SQ[:, idx_new] .= SW_next

                if dense_blas > 1
                    BLAS.set_num_threads(1)
                end
                t_solve += @elapsed solve_fn!(Z, SW_next)
                if dense_blas > 1
                    BLAS.set_num_threads(dense_blas)
                end
                n_block_solves += 1
                n_rhs_total += b

                t_orth += @elapsed begin
                    m_next = m + b
                    Qv = @view Q[:, 1:m_next]
                    SQv = @view SQ[:, 1:m_next]
                    C = zeros(T, m_next, b)
                    for _ in 1:2
                        dC = _bks_AtB(SQv, Z)
                        C .+= dC
                        _bks_mul!(Z, Qv, dC, -one(T), one(T))
                    end

                    if m > 0
                        Tmat[1:m, idx_new] .= B'
                        Tmat[idx_new, 1:m] .= B
                    end
                    T_bb = @view C[idx_new, :]
                    Tmat[idx_new, idx_new] .= 0.5 .* (T_bb .+ T_bb')

                    W_next, SW_next, R_new = _bks_s_qr2!(copy(Z), S)
                    B = zeros(T, b, m_next)
                    B[:, idx_new] .= R_new
                    m = m_next
                end

                # Cheap projected Ritz residual estimate on tiny m x m Tmat:
                # 1) updates outer_res_ref for adaptive-tolerance inexact shift-invert solves
                # 2) exits early if converged before hitting full md (saves wasted block solves!)
                if (early_check || !isnothing(outer_res_ref)) && m >= max(nev + b, 2 * b) && m < md
                    Tm_chk = Hermitian(@view Tmat[1:m, 1:m])
                    F_chk = eigen(Tm_chk)
                    ord_chk = sortperm(abs.(F_chk.values), rev=true)
                    mu_chk = F_chk.values[ord_chk[1:nev]]
                    U_chk = F_chk.vectors[:, ord_chk[1:nev]]
                    BU_chk = B * U_chk
                    est_chk = maximum(norm(@view(BU_chk[:, j])) / max(abs(mu_chk[j])^2, 1e-30) for j in 1:nev)
                    if !isnothing(outer_res_ref) && isfinite(est_chk)
                        outer_res_ref[] = est_chk
                    end
                    if (warm_used || early_check) && m >= max(nev + 2 * b, 2 * nev) && est_chk < 0.35 * residual_tol
                        break
                    end
                end
            end

            Tm = Hermitian(@view Tmat[1:m, 1:m])
            F = eigen(Tm)
            ord = sortperm(abs.(F.values), rev=true)
            mu_sel = F.values[ord[1:nev]]
            U_sel = Matrix{T}(F.vectors[:, ord[1:nev]])

            BU_sel = B * U_sel
            est_res = maximum(norm(@view(BU_sel[:, j])) / max(abs(mu_sel[j])^2, 1e-30) for j in 1:nev)
            if !isnothing(outer_res_ref) && isfinite(est_res)
                outer_res_ref[] = est_res
            end

            if est_res < 5.0 * residual_tol || _restart == max_restarts
                X = Matrix{T}(undef, n, nev)
                SX = Matrix{T}(undef, n, nev)
                _bks_mul!(X, (@view Q[:, 1:m]), U_sel, one(T), zero(T))
                _bks_mul!(SX, (@view SQ[:, 1:m]), U_sel, one(T), zero(T))
                HX = _bks_spmul(H, X)
                F_pol = eigen(Hermitian(_bks_AtB(X, HX)))
                U_pol = Matrix{T}(F_pol.vectors)
                X_pol = Matrix{T}(undef, n, nev)
                HX_pol = Matrix{T}(undef, n, nev)
                SX_pol = Matrix{T}(undef, n, nev)
                _bks_mul!(X_pol, X, U_pol, one(T), zero(T))
                _bks_mul!(HX_pol, HX, U_pol, one(T), zero(T))
                _bks_mul!(SX_pol, SX, U_pol, one(T), zero(T))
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
                    if !isnothing(stats)
                        stats["n_block_solves"] = n_block_solves
                        stats["n_rhs_total"] = n_rhs_total
                        stats["n_restarts"] = restarts_used
                        stats["solve_seconds"] = t_solve
                        stats["orth_seconds"] = t_orth
                        stats["warm_started"] = warm_used
                        stats["is_real"] = (T === Float64)
                        stats["residual"] = res_exact
                    end
                    return e_pol[perm], X_pol[:, perm], true, res_exact
                end
            end

            p = min(nev + max(b, 24), m - b)
            p = max(nev, p)
            ord_p = ord[1:p]
            U_p = Matrix{T}(F.vectors[:, ord_p])
            mu_p = F.values[ord_p]
            Q_p = Matrix{T}(undef, n, p)
            SQ_p = Matrix{T}(undef, n, p)
            _bks_mul!(Q_p, (@view Q[:, 1:m]), U_p, one(T), zero(T))
            _bks_mul!(SQ_p, (@view SQ[:, 1:m]), U_p, one(T), zero(T))
            Q[:, 1:p] .= Q_p
            SQ[:, 1:p] .= SQ_p
            fill!(Tmat, zero(T))
            for i in 1:p
                Tmat[i, i] = mu_p[i]
            end
            B = B * U_p
            m = p
        end
        if !isnothing(stats)
            stats["n_block_solves"] = n_block_solves
            stats["n_rhs_total"] = n_rhs_total
            stats["n_restarts"] = restarts_used
            stats["solve_seconds"] = t_solve
            stats["orth_seconds"] = t_orth
            stats["warm_started"] = warm_used
            stats["is_real"] = (T === Float64)
            stats["residual"] = best_res
        end
        return best_e, best_c, false, best_res
    finally
        if BLAS.get_num_threads() != prev_blas
            BLAS.set_num_threads(prev_blas)
        end
    end
end

"""
    block_krylov_schur_si(H, S, ps, A_u, sigma, nev; ...)

Exact Thick-Restart Block Shift-and-Invert Krylov-Schur solver reusing an already-factorized
MKL Pardiso solver `ps` for `A = H - sigma * S` (supports both real `Float64` TRIM and
`ComplexF64` general k-points).
"""
function block_krylov_schur_si(
    H::AbstractMatrix{T}, S::AbstractMatrix{T},
    ps::MKLPardisoSolver, A_u, sigma::Float64, nev::Int;
    block_size::Int=0, max_dim::Int=0,
    residual_tol::Float64=1e-7, max_restarts::Int=12,
    V0::Union{Nothing,AbstractMatrix}=nothing,
    stats::Union{Nothing,Dict{String,Any}}=nothing,
) where {T<:Union{Float64,ComplexF64}}
    solve_fn!(Z, RHS) = begin
        set_phase!(ps, Pardiso.SOLVE_ITERATIVE_REFINE)
        pardiso(ps, Z, A_u, RHS)
    end
    return block_krylov_schur_solve(
        H, S, solve_fn!, sigma, nev;
        block_size=block_size, max_dim=max_dim,
        residual_tol=residual_tol, max_restarts=max_restarts,
        V0=V0, stats=stats,
    )
end
