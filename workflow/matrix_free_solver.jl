# Priority A3: True Matrix-Free / Strictly O(nnz)-RAM Interior Eigensolvers
# for Generalized Hermitian Eigenproblems H(k) c = lambda S(k) c near sigma = E_F.
#
# Zero full sparse LU factorizations! All storage scales strictly as
# O(nnz(H) + nnz(S) + N * m_sub), breaking the sparse-LU fill-in RAM wall
# (O(N^{4/3}) in 3D, O(N log N) in 2D) toward 100k-1M+ atoms.
#
# Implemented Solver Families:
#   1. :harmonic_davidson — Preconditioned Folded-Spectrum / Harmonic-Ritz Block Davidson
#      (with exact Rayleigh-Ritz polishing and strict O(nnz) preconditioners).
#   2. :chebyshev_filter  — Chebyshev-Filtered Folded-Spectrum Subspace Iteration (CheFSI)
#      using atom-block-Jacobi PCG for S^{-1} (exploiting kappa(S) ~ 10-100) + exact RR.
#   3. :feast_iterative   — Matrix-Free Rational-Contour FEAST with Gauss-Legendre contour
#      quadrature + batched right-preconditioned GMRES(m) (using complex contour shifts z_q).
#
# Lightweight O(nnz) Preconditioners:
#   - :none              (0 bytes)
#   - :diag              (O(N) regularized diagonal inverse of H - sigma S)
#   - :atom_block_jacobi (O(N * n_a) exact inverse of intra-atomic n_a x n_a blocks)
#   - :block_tridiag     (O(N * n_a) coupled adjacent-atom block-Thomas LU)
#   - :ilu0              (O(nnz_prec) <= O(nnz(H)) zero-fill ILU(0) on H - sigma S)
#   - :complex_ilu0      (O(nnz_prec) <= O(nnz(H)) complex-shifted ILU(0) on H - (sigma+i*eta) S)

using LinearAlgebra, SparseArrays, Random

# =============================================================================
# 1. Atom-block range inference & memory accounting helpers
# =============================================================================

function _mf_infer_atom_ranges(n::Int, atom_counts::Union{Nothing,AbstractVector{<:Integer}}=nothing;
                               default_block::Int=13)
    ranges = UnitRange{Int}[]
    if !isnothing(atom_counts) && !isempty(atom_counts) && sum(atom_counts) == n
        pos = 1
        for c in atom_counts
            ci = Int(c)
            ci > 0 || continue
            push!(ranges, pos:(pos + ci - 1))
            pos += ci
        end
        return ranges
    end
    bs = (n % default_block == 0) ? default_block : min(default_block, n)
    pos = 1
    while pos <= n
        r2 = min(n, pos + bs - 1)
        push!(ranges, pos:r2)
        pos = r2 + 1
    end
    return ranges
end

function _mf_extract_dense_block(A::SparseMatrixCSC{T,Int}, r1::UnitRange{Int}, r2::UnitRange{Int}) where {T}
    nr, nc = length(r1), length(r2)
    B = zeros(T, nr, nc)
    row_lo, row_hi = first(r1), last(r1)
    rv = rowvals(A)
    nz = nonzeros(A)
    @inbounds for (jj, col) in enumerate(r2)
        for p in nzrange(A, col)
            r = rv[p]
            if row_lo <= r <= row_hi
                B[r - row_lo + 1, jj] = nz[p]
            elseif r > row_hi
                break
            end
        end
    end
    return B
end

function _mf_regularized_inv(B::Matrix{T}; reg_floor::Float64=1e-4) where {T<:Union{Float64,ComplexF64}}
    scale = max(norm(B, Inf), 1.0)
    floor_val = reg_floor * scale
    # Use SVD regularization so indefinite near-singular atom blocks never explode
    F = svd(B)
    sinv = [s > floor_val ? (1.0 / s) : (s / (s^2 + floor_val^2)) for s in F.S]
    return F.Vt' * (Diagonal(sinv) * F.U')
end

# =============================================================================
# 2. Fast Atom-Block-Jacobi Preconditioned CG for SPD S * X = B
# =============================================================================

struct AtomBlockSPrec{T<:Union{Float64,ComplexF64}}
    ranges::Vector{UnitRange{Int}}
    inv_blocks::Vector{Matrix{T}}
    bytes::Int
end

function build_atom_block_s_prec(S::SparseMatrixCSC{T,Int}, ranges::Vector{UnitRange{Int}}) where {T<:Union{Float64,ComplexF64}}
    nb = length(ranges)
    inv_blocks = Vector{Matrix{T}}(undef, nb)
    Threads.@threads for b in 1:nb
        rng = ranges[b]
        B = _mf_extract_dense_block(S, rng, rng)
        B = 0.5 .* (B .+ B')
        F = cholesky(Hermitian(B); check=false)
        if issuccess(F)
            inv_blocks[b] = Matrix{T}(inv(F))
        else
            inv_blocks[b] = _mf_regularized_inv(B; reg_floor=1e-6)
        end
    end
    bytes = sum(sizeof(M) for M in inv_blocks)
    return AtomBlockSPrec{T}(ranges, inv_blocks, bytes)
end

function apply_prec!(Y::AbstractMatrix{T}, P::AtomBlockSPrec{T}, X::AbstractMatrix{T}) where {T<:Union{Float64,ComplexF64}}
    nb = length(P.ranges)
    Threads.@threads for b in 1:nb
        rng = P.ranges[b]
        mul!(@view(Y[rng, :]), P.inv_blocks[b], @view(X[rng, :]))
    end
    return Y
end

"""
Batched Atom-Block-Jacobi Preconditioned Conjugate Gradient for SPD `S * X = B`.
Exploits `kappa(S) ~ 10-100` (and `kappa(D_S^{-1} S) ~ 5-20`) so convergence to `1e-10`
typically takes only ~12-25 sparse matvecs with strictly O(N * nrhs) workspace.
Returns `(X, total_spmm_cols, max_rel_res)`.
"""
function _mf_solve_s_pcg!(
    X::Matrix{T}, S::SparseMatrixCSC{T,Int}, P_S::AtomBlockSPrec{T},
    B::AbstractMatrix{T};
    tol::Float64=1e-10, max_iters::Int=80, use_initial_guess::Bool=false,
) where {T<:Union{Float64,ComplexF64}}
    n, nrhs = size(B)
    bnorms = [max(norm(@view B[:, j]), eps()) for j in 1:nrhs]
    if !use_initial_guess
        fill!(X, zero(T))
        R = copy(B)
    else
        R = B .- _bks_spmul(S, X)
    end
    Z = similar(R)
    apply_prec!(Z, P_S, R)
    Pdir = copy(Z)
    rz = [real(dot(@view(R[:, j]), @view(Z[:, j]))) for j in 1:nrhs]

    active = [j for j in 1:nrhs if norm(@view(R[:, j])) / bnorms[j] > tol]
    spmm_cols = 0
    isempty(active) && return X, spmm_cols, maximum(norm(@view(R[:, j])) / bnorms[j] for j in 1:nrhs)

    for _it in 1:max_iters
        na = length(active)
        P_act = Pdir[:, active]
        AP_act = _bks_spmul(S, P_act)
        spmm_cols += na

        next_active = Int[]
        for (idx, j) in enumerate(active)
            p_j = @view P_act[:, idx]
            ap_j = @view AP_act[:, idx]
            pAp = real(dot(p_j, ap_j))
            if pAp <= 1e-30 || !isfinite(pAp)
                continue
            end
            alpha = rz[j] / pAp
            axpy!(alpha, p_j, @view(X[:, j]))
            axpy!(-alpha, ap_j, @view(R[:, j]))
            if norm(@view(R[:, j])) / bnorms[j] > tol
                push!(next_active, j)
            end
        end
        active = next_active
        isempty(active) && break

        # Precondition only active columns
        R_act = R[:, active]
        Z_act = similar(R_act)
        apply_prec!(Z_act, P_S, R_act)
        for (idx, j) in enumerate(active)
            z_new = @view Z_act[:, idx]
            rz_new = real(dot(@view(R[:, j]), z_new))
            beta = rz[j] > 1e-30 ? (rz_new / rz[j]) : 0.0
            rz[j] = rz_new
            @views Pdir[:, j] .= z_new .+ beta .* Pdir[:, j]
        end
    end
    max_res = maximum(norm(@view(R[:, j])) / bnorms[j] for j in 1:nrhs)
    return X, spmm_cols, max_res
end

# =============================================================================
# 3. Lightweight O(nnz) Preconditioners for Indefinite A = H - sigma * S
# =============================================================================

abstract type AbstractMFPreconditioner end

struct IdentityMFPrec <: AbstractMFPreconditioner end
prec_bytes(::IdentityMFPrec) = 0
apply_mf_prec!(Y::AbstractMatrix, ::IdentityMFPrec, X::AbstractMatrix) = (Y .= X; Y)

struct DiagMFPrec{T<:Union{Float64,ComplexF64}} <: AbstractMFPreconditioner
    inv_diag::Vector{T}
end
prec_bytes(P::DiagMFPrec) = sizeof(P.inv_diag)
function build_diag_prec(A::SparseMatrixCSC{T,Int}; reg_floor::Float64=0.05) where {T<:Union{Float64,ComplexF64}}
    n = size(A, 1)
    # SPD folded-operator diagonal Jacobi: inv(diag(A' A)) = 1 / ||A[:, j]||_2^2
    # Guaranteed positive definite even when A = H - sigma S is strongly indefinite!
    col_sq = zeros(Float64, n)
    nz = nonzeros(A)
    @inbounds for j in 1:n
        acc = 0.0
        for p in nzrange(A, j)
            acc += abs2(nz[p])
        end
        col_sq[j] = acc
    end
    fl2 = (reg_floor^2) * max(maximum(col_sq), 1.0)
    d = Vector{T}(undef, n)
    @inbounds for j in 1:n
        d[j] = T(1.0 / (col_sq[j] + fl2))
    end
    return DiagMFPrec{T}(d)
end
function apply_mf_prec!(Y::AbstractMatrix{T}, P::DiagMFPrec{T}, X::AbstractMatrix{T}) where {T}
    @inbounds for j in 1:size(X, 2)
        for i in 1:size(X, 1)
            Y[i, j] = P.inv_diag[i] * X[i, j]
        end
    end
    return Y
end

struct AtomBlockJacobiPrec{T<:Union{Float64,ComplexF64}} <: AbstractMFPreconditioner
    ranges::Vector{UnitRange{Int}}
    inv_blocks::Vector{Matrix{T}}
    bytes::Int
end
prec_bytes(P::AtomBlockJacobiPrec) = P.bytes
function build_atom_block_jacobi_prec(
    A::SparseMatrixCSC{T,Int}, S::SparseMatrixCSC{T,Int},
    ranges::Vector{UnitRange{Int}};
    reg_floor::Float64=1e-3, shift_imag::Float64=0.0,
) where {T<:Union{Float64,ComplexF64}}
    nb = length(ranges)
    T_out = (shift_imag != 0.0) ? ComplexF64 : T
    inv_blocks = Vector{Matrix{T_out}}(undef, nb)
    Threads.@threads for b in 1:nb
        rng = ranges[b]
        B = Matrix{T_out}(_mf_extract_dense_block(A, rng, rng))
        if shift_imag != 0.0
            Bs = _mf_extract_dense_block(S, rng, rng)
            B .-= ComplexF64(0.0, shift_imag) .* Bs
        end
        inv_blocks[b] = _mf_regularized_inv(B; reg_floor=reg_floor)
    end
    bytes = sum(sizeof(M) for M in inv_blocks)
    return AtomBlockJacobiPrec{T_out}(ranges, inv_blocks, bytes)
end
function apply_mf_prec!(Y::AbstractMatrix{T}, P::AtomBlockJacobiPrec{T}, X::AbstractMatrix{T}) where {T}
    nb = length(P.ranges)
    Threads.@threads for b in 1:nb
        rng = P.ranges[b]
        mul!(@view(Y[rng, :]), P.inv_blocks[b], @view(X[rng, :]))
    end
    return Y
end
function apply_mf_prec!(Y::AbstractMatrix{Float64}, P::AtomBlockJacobiPrec{ComplexF64}, X::AbstractMatrix{Float64})
    nb = length(P.ranges)
    Threads.@threads for b in 1:nb
        rng = P.ranges[b]
        Yc = P.inv_blocks[b] * ComplexF64.(@view(X[rng, :]))
        @views Y[rng, :] .= real.(Yc)
    end
    return Y
end

struct BlockTridiagPrec{T<:Union{Float64,ComplexF64}} <: AbstractMFPreconditioner
    ranges::Vector{UnitRange{Int}}
    D_inv::Vector{Matrix{T}}  # Schur complement inverses in block-Thomas factorization
    L_blk::Vector{Matrix{T}}  # Sub-diagonal blocks (length nb-1)
    U_blk::Vector{Matrix{T}}  # Super-diagonal blocks (length nb-1)
    bytes::Int
end
prec_bytes(P::BlockTridiagPrec) = P.bytes
function build_block_tridiag_prec(
    A::SparseMatrixCSC{T,Int}, ranges::Vector{UnitRange{Int}};
    reg_floor::Float64=2e-3,
) where {T<:Union{Float64,ComplexF64}}
    nb = length(ranges)
    D_inv = Vector{Matrix{T}}(undef, nb)
    L_blk = Vector{Matrix{T}}(undef, max(0, nb - 1))
    U_blk = Vector{Matrix{T}}(undef, max(0, nb - 1))
    # Sequential block-Thomas elimination: strictly O(nb * n_a^3) flops, O(nb * n_a^2) bytes
    D1 = _mf_extract_dense_block(A, ranges[1], ranges[1])
    D_inv[1] = _mf_regularized_inv(D1; reg_floor=reg_floor)
    for b in 2:nb
        Lb = _mf_extract_dense_block(A, ranges[b], ranges[b - 1])
        Ub = _mf_extract_dense_block(A, ranges[b - 1], ranges[b])
        Db = _mf_extract_dense_block(A, ranges[b], ranges[b])
        L_blk[b - 1] = Lb
        U_blk[b - 1] = Ub
        # Schur complement: S_b = D_b - L_{b-1} * D_{b-1}^{-1} * U_{b-1}
        Schur = Db - Lb * (D_inv[b - 1] * Ub)
        D_inv[b] = _mf_regularized_inv(Schur; reg_floor=reg_floor)
    end
    bytes = sum(sizeof, D_inv) + (isempty(L_blk) ? 0 : sum(sizeof, L_blk) + sum(sizeof, U_blk))
    return BlockTridiagPrec{T}(ranges, D_inv, L_blk, U_blk, bytes)
end
function apply_mf_prec!(Y::AbstractMatrix{T}, P::BlockTridiagPrec{T}, X::AbstractMatrix{T}) where {T}
    nb = length(P.ranges)
    # Forward sweep: y_b = D_inv[b] * (x_b - L_{b-1} * y_{b-1})
    rhs = Matrix{T}(X)
    @views mul!(Y[P.ranges[1], :], P.D_inv[1], rhs[P.ranges[1], :])
    for b in 2:nb
        rb = P.ranges[b]
        rprev = P.ranges[b - 1]
        tmp = Matrix{T}(@view rhs[rb, :])
        mul!(tmp, P.L_blk[b - 1], @view(Y[rprev, :]), -one(T), one(T))
        mul!(@view(Y[rb, :]), P.D_inv[b], tmp)
    end
    # Backward sweep: y_b = y_b - D_inv[b] * (U_b * y_{b+1})
    for b in (nb - 1):-1:1
        rb = P.ranges[b]
        rnext = P.ranges[b + 1]
        tmp = P.U_blk[b] * @view(Y[rnext, :])
        mul!(@view(Y[rb, :]), P.D_inv[b], tmp, -one(T), one(T))
    end
    return Y
end

# Sparsified Zero-Fill ILU(0) (Real or Complex-Shifted) stored in row-CSR L and U
# Strictly O(nnz_prec) <= O(nnz(H)) RAM!
struct SparseILU0Prec{T<:Union{Float64,ComplexF64}} <: AbstractMFPreconditioner
    n::Int
    L_rowptr::Vector{Int}
    L_colval::Vector{Int}
    L_nzval::Vector{T}
    U_rowptr::Vector{Int}
    U_colval::Vector{Int}
    U_nzval::Vector{T}
    U_diag_inv::Vector{T}
    nnz_prec::Int
    bytes::Int
end
prec_bytes(P::SparseILU0Prec) = P.bytes

"""
Symmetric sparsification keeping each atom's diagonal block plus the top `max_deg`
strongest entries per column so ILU(0) factorization remains fast and strictly O(N * max_deg) << O(nnz(H))
even on dense-stencil 134k-AO Hamiltonians with ~1000 nonzeros/row.
"""
function _mf_sparsify_for_ilu(
    A::SparseMatrixCSC{T,Int}, ranges::Vector{UnitRange{Int}};
    max_deg::Int=48,
) where {T<:Union{Float64,ComplexF64}}
    n = size(A, 1)
    if nnz(A) <= max_deg * n
        return copy(A)
    end
    atom_of = Vector{Int}(undef, n)
    for (a, rng) in enumerate(ranges)
        atom_of[rng] .= a
    end
    I_idx = Int[]
    J_idx = Int[]
    V_val = T[]
    sizehint!(I_idx, min(nnz(A), (max_deg + 16) * n))
    sizehint!(J_idx, min(nnz(A), (max_deg + 16) * n))
    sizehint!(V_val, min(nnz(A), (max_deg + 16) * n))

    rv = rowvals(A)
    nz = nonzeros(A)
    for col in 1:n
        ac = atom_of[col]
        p1, p2 = A.colptr[col], A.colptr[col + 1] - 1
        off_pos = Int[]
        off_mag = Float64[]
        for p in p1:p2
            r = rv[p]
            v = nz[p]
            if r == col || atom_of[r] == ac
                push!(I_idx, r); push!(J_idx, col); push!(V_val, v)
            else
                push!(off_pos, p)
                push!(off_mag, abs(v))
            end
        end
        keep_extra = max(0, max_deg - length(ranges[ac]))
        if keep_extra > 0 && !isempty(off_pos)
            k = min(keep_extra, length(off_pos))
            perm = partialsortperm(off_mag, 1:k; rev=true)
            for idx in perm
                p = off_pos[idx]
                push!(I_idx, rv[p]); push!(J_idx, col); push!(V_val, nz[p])
            end
        end
    end
    As = sparse(I_idx, J_idx, V_val, n, n)
    return 0.5 .* (As .+ sparse(As'))
end

function build_ilu0_prec(
    A::SparseMatrixCSC{T,Int}, S::SparseMatrixCSC{T,Int},
    ranges::Vector{UnitRange{Int}};
    shift_imag::Float64=0.0, max_deg::Int=48, piv_floor::Float64=1e-3,
) where {T<:Union{Float64,ComplexF64}}
    n = size(A, 1)
    T_out = (shift_imag != 0.0) ? ComplexF64 : T
    As_raw = _mf_sparsify_for_ilu(A, ranges; max_deg=max_deg)
    As = if shift_imag != 0.0
        Ss_raw = _mf_sparsify_for_ilu(S, ranges; max_deg=max_deg)
        SparseMatrixCSC{ComplexF64,Int}(As_raw) - ComplexF64(0.0, shift_imag) * SparseMatrixCSC{ComplexF64,Int}(Ss_raw)
    else
        SparseMatrixCSC{T_out,Int}(As_raw)
    end

    AT = sparse(transpose(As))
    rowptr = copy(AT.colptr)
    colval = copy(AT.rowval)
    val = copy(AT.nzval)

    diag_pos = zeros(Int, n)
    @inbounds for i in 1:n
        for p in rowptr[i]:(rowptr[i + 1] - 1)
            if colval[p] == i
                diag_pos[i] = p
                break
            end
        end
    end
    if any(==(0), diag_pos)
        As = As + T_out(piv_floor) * sparse(I, n, n)
        AT = sparse(transpose(As))
        rowptr = copy(AT.colptr)
        colval = copy(AT.rowval)
        val = copy(AT.nzval)
        for i in 1:n
            for p in rowptr[i]:(rowptr[i + 1] - 1)
                colval[p] == i && (diag_pos[i] = p; break)
            end
        end
    end

    col_marker = zeros(Int, n)
    @inbounds for i in 1:n
        p_start = rowptr[i]
        p_end = rowptr[i + 1] - 1
        for p in p_start:p_end
            col_marker[colval[p]] = p
        end
        for p in p_start:(diag_pos[i] - 1)
            k = colval[p]
            u_kk = val[diag_pos[k]]
            if abs(u_kk) < piv_floor
                u_kk = (shift_imag != 0.0) ? (u_kk - ComplexF64(0.0, piv_floor)) :
                       (real(u_kk) >= 0 ? T_out(piv_floor) : -T_out(piv_floor))
                val[diag_pos[k]] = u_kk
            end
            lik = val[p] / u_kk
            # Clamp extreme multipliers on indefinite near-zero pivots to prevent triangular solve overflow
            if abs(lik) > 20.0
                lik = lik * (20.0 / abs(lik))
            end
            val[p] = lik
            for q in (diag_pos[k] + 1):(rowptr[k + 1] - 1)
                j = colval[q]
                pos_ij = col_marker[j]
                if pos_ij != 0
                    val[pos_ij] -= lik * val[q]
                end
            end
        end
        p_diag = diag_pos[i]
        if abs(val[p_diag]) < piv_floor
            val[p_diag] = (shift_imag != 0.0) ? (val[p_diag] - ComplexF64(0.0, piv_floor)) :
                          (real(val[p_diag]) >= 0 ? T_out(piv_floor) : -T_out(piv_floor))
        end
        for p in p_start:p_end
            col_marker[colval[p]] = 0
        end
    end

    L_rowptr = Vector{Int}(undef, n + 1)
    U_rowptr = Vector{Int}(undef, n + 1)
    U_diag_inv = Vector{T_out}(undef, n)
    L_nnz = 0
    U_nnz = 0
    @inbounds for i in 1:n
        L_rowptr[i] = L_nnz + 1
        U_rowptr[i] = U_nnz + 1
        L_nnz += diag_pos[i] - rowptr[i]
        U_nnz += (rowptr[i + 1] - 1) - diag_pos[i]
        U_diag_inv[i] = inv(val[diag_pos[i]])
    end
    L_rowptr[n + 1] = L_nnz + 1
    U_rowptr[n + 1] = U_nnz + 1

    L_colval = Vector{Int}(undef, L_nnz)
    L_nzval = Vector{T_out}(undef, L_nnz)
    U_colval = Vector{Int}(undef, U_nnz)
    U_nzval = Vector{T_out}(undef, U_nnz)
    lp = 1
    up = 1
    @inbounds for i in 1:n
        for p in rowptr[i]:(diag_pos[i] - 1)
            L_colval[lp] = colval[p]
            L_nzval[lp] = val[p]
            lp += 1
        end
        for p in (diag_pos[i] + 1):(rowptr[i + 1] - 1)
            U_colval[up] = colval[p]
            U_nzval[up] = val[p]
            up += 1
        end
    end
    bytes = sizeof(L_rowptr) + sizeof(L_colval) + sizeof(L_nzval) +
            sizeof(U_rowptr) + sizeof(U_colval) + sizeof(U_nzval) + sizeof(U_diag_inv)
    return SparseILU0Prec{T_out}(n, L_rowptr, L_colval, L_nzval, U_rowptr, U_colval, U_nzval, U_diag_inv, L_nnz + U_nnz + n, bytes)
end

function _ilu0_solve_col!(y::AbstractVector{T}, P::SparseILU0Prec{T}, x::AbstractVector{T}) where {T}
    n = P.n
    Lrp, Lcv, Lnz = P.L_rowptr, P.L_colval, P.L_nzval
    Urp, Ucv, Unz, Udi = P.U_rowptr, P.U_colval, P.U_nzval, P.U_diag_inv
    @inbounds for i in 1:n
        s = x[i]
        for p in Lrp[i]:(Lrp[i + 1] - 1)
            s -= Lnz[p] * y[Lcv[p]]
        end
        y[i] = s
    end
    @inbounds for i in n:-1:1
        s = y[i]
        for p in Urp[i]:(Urp[i + 1] - 1)
            s -= Unz[p] * y[Ucv[p]]
        end
        yi = s * Udi[i]
        if !isfinite(yi) || abs(yi) > 1e12
            y .= x
            return y
        end
        y[i] = yi
    end
    return y
end

function apply_mf_prec!(Y::AbstractMatrix{T}, P::SparseILU0Prec{T}, X::AbstractMatrix{T}) where {T}
    nrhs = size(X, 2)
    if Threads.nthreads() > 1 && nrhs > 1
        Threads.@threads for j in 1:nrhs
            _ilu0_solve_col!(@view(Y[:, j]), P, @view(X[:, j]))
        end
    else
        for j in 1:nrhs
            _ilu0_solve_col!(@view(Y[:, j]), P, @view(X[:, j]))
        end
    end
    return Y
end
function apply_mf_prec!(Y::AbstractMatrix{Float64}, P::SparseILU0Prec{ComplexF64}, X::AbstractMatrix{Float64})
    Yc = Matrix{ComplexF64}(undef, size(X))
    Xc = ComplexF64.(X)
    apply_mf_prec!(Yc, P, Xc)
    Y .= real.(Yc)
    return Y
end

function build_mf_preconditioner(
    preconditioner::Symbol,
    A::SparseMatrixCSC{T,Int}, S::SparseMatrixCSC{T,Int},
    ranges::Vector{UnitRange{Int}};
    shift_imag::Float64=0.05, ilu_max_deg::Int=48,
) where {T<:Union{Float64,ComplexF64}}
    if preconditioner == :none
        return IdentityMFPrec()
    elseif preconditioner == :diag
        return build_diag_prec(A)
    elseif preconditioner == :atom_block_jacobi
        return build_atom_block_jacobi_prec(A, S, ranges; shift_imag=0.0)
    elseif preconditioner == :complex_atom_block
        return build_atom_block_jacobi_prec(A, S, ranges; shift_imag=shift_imag)
    elseif preconditioner == :block_tridiag
        return build_block_tridiag_prec(A, ranges)
    elseif preconditioner == :ilu0
        return build_ilu0_prec(A, S, ranges; shift_imag=0.0, max_deg=ilu_max_deg)
    elseif preconditioner == :complex_ilu0
        return build_ilu0_prec(A, S, ranges; shift_imag=shift_imag, max_deg=ilu_max_deg)
    else
        error("Unsupported matrix-free preconditioner: $preconditioner")
    end
end

# =============================================================================
# 4. Solver Family A: Preconditioned Folded-Spectrum / Harmonic-Ritz Block Davidson
# =============================================================================

"""
    matrix_free_harmonic_davidson(H, S, sigma, nev; ...)

True matrix-free O(nnz)-RAM interior eigensolver using Folded-Spectrum Rayleigh-Ritz
or S^{-1}-Weighted Harmonic Ritz inside Thick-Restart Block Davidson, with selectable
lightweight O(nnz) preconditioners (`:none`, `:diag`, `:atom_block_jacobi`, `:block_tridiag`,
`:ilu0`, `:complex_ilu0`).

ZERO sparse LU factorizations! Memory scales strictly as O(nnz(H) + nnz(S) + N * max_dim).
"""
function matrix_free_harmonic_davidson(
    H::SparseMatrixCSC{T,Int}, S::SparseMatrixCSC{T,Int},
    sigma::Float64, nev::Int;
    preconditioner::Symbol=:atom_block_jacobi,
    extraction::Symbol=:folded_rr, # :folded_rr or :harmonic_s_inv
    atom_counts::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    block_size::Int=0,
    max_dim::Int=0,
    tol::Float64=1e-8,
    max_iters::Int=80,
    max_seconds::Float64=300.0,
    s_pcg_tol::Float64=1e-10,
    shift_imag::Float64=0.05,
    ilu_max_deg::Int=48,
    V0::Union{Nothing,AbstractMatrix}=nothing,
) where {T<:Union{Float64,ComplexF64}}
    t0 = time()
    n = size(H, 1)
    A = H - T(sigma) * S
    ranges = _mf_infer_atom_ranges(n, atom_counts)

    t_prec0 = time()
    P_S = build_atom_block_s_prec(S, ranges)
    P_A = build_mf_preconditioner(preconditioner, A, S, ranges; shift_imag=shift_imag, ilu_max_deg=ilu_max_deg)
    t_prec = time() - t_prec0

    b = block_size > 0 ? block_size : min(16, max(4, nev))
    b = min(b, max(1, (n - 1) ÷ 4))
    m_max = max_dim > 0 ? max_dim : max(4 * nev, nev + 6 * b, 48)
    m_max = min(n, max(nev + 2 * b, m_max))

    rng = MersenneTwister(20261214)
    init_k = min(m_max, max(nev + b, 2 * b))
    V_init = if !isnothing(V0) && size(V0, 1) == n && size(V0, 2) >= 1
        k0 = min(size(V0, 2), init_k)
        W = Matrix{T}(undef, n, init_k)
        W[:, 1:k0] .= (T === Float64 ? Float64.(real.(@view V0[:, 1:k0])) : ComplexF64.(@view V0[:, 1:k0]))
        if k0 < init_k
            W[:, (k0 + 1):init_k] .= randn(rng, T, n, init_k - k0)
        end
        W
    else
        randn(rng, T, n, init_k)
    end

    # Pre-allocated basis storage: strictly 4 * n * m_max * sizeof(T)
    V = zeros(T, n, m_max)
    HV = zeros(T, n, m_max)
    SV = zeros(T, n, m_max)
    ZAV = zeros(T, n, m_max) # S^{-1} * (H - sigma S) * V

    Q0, SQ0, _ = _bks_s_qr2!(V_init, S)
    m = size(Q0, 2)
    V[:, 1:m] .= Q0
    SV[:, 1:m] .= SQ0
    HV[:, 1:m] .= _bks_spmul(H, Q0)
    AV0 = @view(HV[:, 1:m]) .- T(sigma) .* @view(SV[:, 1:m])
    Z0 = zeros(T, n, m)
    _, spmm_s, _ = _mf_solve_s_pcg!(Z0, S, P_S, AV0; tol=s_pcg_tol)
    ZAV[:, 1:m] .= Z0

    n_spmm_H = m
    n_spmm_S = m + spmm_s
    n_prec_cols = 0

    best_e = Float64[]
    best_c = zeros(T, n, 0)
    best_res = Inf
    converged = false
    iters_done = 0

    for it in 1:max_iters
        iters_done = it
        Vv = @view V[:, 1:m]
        HVv = @view HV[:, 1:m]
        SVv = @view SV[:, 1:m]
        ZAVv = @view ZAV[:, 1:m]
        AVv = HVv .- T(sigma) .* SVv

        # Exact projected matrices: H_V = V' H V, F_V = (AV)' S^{-1} (AV)
        H_V = Hermitian(_bks_AtB(Vv, HVv))
        A_V = Hermitian(Matrix{T}(H_V) - T(sigma) * I)
        F_V = Hermitian(_bks_AtB(AVv, ZAVv))

        k_ext = min(m, nev)
        Y_sel = if extraction == :harmonic_s_inv
            # Solve A_V y = mu F_V y (F_V HPD); largest |mu| => smallest |lambda - sigma|
            E_f = eigen(F_V)
            vals_f = max.(real.(E_f.values), 1e-24)
            inv_sq = Diagonal(1.0 ./ sqrt.(vals_f))
            M_h = Hermitian(inv_sq * (E_f.vectors' * (Matrix{T}(A_V) * E_f.vectors)) * inv_sq)
            E_h = eigen(M_h)
            ord_h = sortperm(abs.(Float64.(E_h.values)); rev=true)
            Y_raw = E_f.vectors * (inv_sq * E_h.vectors[:, ord_h[1:k_ext]])
            Matrix{T}(qr(Y_raw).Q)
        else
            # :folded_rr: smallest eigenvalues of F_V = V' A S^{-1} A V
            E_f = eigen(F_V)
            ord_f = sortperm(real.(E_f.values))
            Matrix{T}(E_f.vectors[:, ord_f[1:k_ext]])
        end

        # Exact Rayleigh-Ritz polishing in selected subspace Y_sel for quadratic eigenvalue accuracy
        H_sub = Hermitian(Y_sel' * (Matrix{T}(H_V) * Y_sel))
        E_pol = eigen(H_sub)
        e_cur = Float64.(E_pol.values)
        W_pol = Y_sel * Matrix{T}(E_pol.vectors)

        # Compute exact residuals R[:, j] = H c_j - e_j S c_j with ZERO extra sparse matvecs!
        HC_cur = Matrix{T}(undef, n, k_ext)
        SC_cur = Matrix{T}(undef, n, k_ext)
        _bks_mul!(HC_cur, HVv, W_pol, one(T), zero(T))
        _bks_mul!(SC_cur, SVv, W_pol, one(T), zero(T))

        res_vec = Vector{Float64}(undef, k_ext)
        R_mat = Matrix{T}(undef, n, k_ext)
        for j in 1:k_ext
            @views R_mat[:, j] .= HC_cur[:, j] .- e_cur[j] .* SC_cur[:, j]
            res_vec[j] = norm(@view R_mat[:, j]) / max(norm(@view SC_cur[:, j]), eps())
        end
        max_res = maximum(res_vec)

        if max_res < best_res
            best_res = max_res
            best_e = copy(e_cur)
            best_c = Matrix{T}(undef, n, k_ext)
            _bks_mul!(best_c, Vv, W_pol, one(T), zero(T))
        end

        if max_res <= tol
            converged = true
            break
        end
        if (time() - t0) >= max_seconds
            break
        end

        # Select up to `b` unconverged residuals for preconditioned expansion
        unconv = [j for j in 1:k_ext if res_vec[j] > tol]
        sort!(unconv; by=j -> res_vec[j], rev=true)
        take = min(b, length(unconv))
        R_exp = R_mat[:, unconv[1:take]]

        # Apply O(nnz) preconditioner:
        # - For unpreconditioned (:none), use exact folded gradient A * S^{-1} * R_exp
        #   so expansion aligns monotonically with the folded Rayleigh quotient!
        # - For approximate inverses P_A^{-1} ≈ (H - sigma S)^{-1}, use T_new = P_A^{-1} R_exp.
        T_new = Matrix{T}(undef, n, take)
        if P_A isa IdentityMFPrec || P_A isa DiagMFPrec
            Zr = zeros(T, n, take)
            _, spmm_sr, _ = _mf_solve_s_pcg!(Zr, S, P_S, R_exp; tol=min(1e-6, s_pcg_tol * 1e2), max_iters=40)
            G_fold = _bks_spmul(A, Zr)
            n_spmm_H += take
            n_spmm_S += spmm_sr
            apply_mf_prec!(T_new, P_A, G_fold)
            !(P_A isa IdentityMFPrec) && (n_prec_cols += take)
        else
            apply_mf_prec!(T_new, P_A, R_exp)
            n_prec_cols += take
        end

        # Thick restart if adding `take` exceeds m_max
        if m + take > m_max
            p = min(m_max - take, max(nev + b, 2 * nev))
            p = min(p, m)
            E_keep = eigen(F_V)
            ord_keep = sortperm(real.(E_keep.values))
            U_keep = Matrix{T}(E_keep.vectors[:, ord_keep[1:p]])
            V_new = Matrix{T}(undef, n, p)
            HV_new = Matrix{T}(undef, n, p)
            SV_new = Matrix{T}(undef, n, p)
            ZAV_new = Matrix{T}(undef, n, p)
            _bks_mul!(V_new, Vv, U_keep, one(T), zero(T))
            _bks_mul!(HV_new, HVv, U_keep, one(T), zero(T))
            _bks_mul!(SV_new, SVv, U_keep, one(T), zero(T))
            _bks_mul!(ZAV_new, ZAVv, U_keep, one(T), zero(T))
            V[:, 1:p] .= V_new
            HV[:, 1:p] .= HV_new
            SV[:, 1:p] .= SV_new
            ZAV[:, 1:p] .= ZAV_new
            m = p
            Vv = @view V[:, 1:m]
            SVv = @view SV[:, 1:m]
        end

        # 2-pass S-orthogonalization of T_new against V[:, 1:m]
        for _ in 1:2
            G_ov = _bks_AtB(SVv, T_new)
            _bks_mul!(T_new, Vv, G_ov, -one(T), one(T))
        end
        keep_cols = Int[]
        for j in 1:take
            tj = @view T_new[:, j]
            if all(isfinite, tj) && norm(tj) > 1e-13
                push!(keep_cols, j)
            end
        end
        if isempty(keep_cols)
            T_clean = randn(rng, T, n, min(b, m_max - m))
            for _ in 1:2
                G_ov = _bks_AtB(SVv, T_clean)
                _bks_mul!(T_clean, Vv, G_ov, -one(T), one(T))
            end
        else
            T_clean = T_new[:, keep_cols]
        end
        Q_add, SQ_add, _ = _bks_s_qr2!(T_clean, S)
        k_add = size(Q_add, 2)
        idx = (m + 1):(m + k_add)
        V[:, idx] .= Q_add
        SV[:, idx] .= SQ_add
        HV[:, idx] .= _bks_spmul(H, Q_add)
        AV_add = @view(HV[:, idx]) .- T(sigma) .* @view(SV[:, idx])
        Z_add = zeros(T, n, k_add)
        _, spmm_s_add, _ = _mf_solve_s_pcg!(Z_add, S, P_S, AV_add; tol=s_pcg_tol)
        ZAV[:, idx] .= Z_add

        n_spmm_H += k_add
        n_spmm_S += k_add + spmm_s_add
        m += k_add
    end

    perm = sortperm(best_e)
    e_out = best_e[perm]
    c_out = Matrix{ComplexF64}(best_c[:, perm])
    eig_res, orth_err = evaluate_eigenpair_quality(H, S, e_out, best_c[:, perm])
    subspace_bytes = 4 * sizeof(T) * n * m_max
    mat_bytes = (nnz(H) + nnz(S)) * (sizeof(T) + sizeof(Int)) + 2 * (n + 1) * sizeof(Int)

    info = Dict{String,Any}(
        "method" => "harmonic_davidson",
        "extraction" => String(extraction),
        "preconditioner" => String(preconditioner),
        "is_real" => (T === Float64),
        "converged" => converged,
        "iters" => iters_done,
        "max_dim" => m_max,
        "n_spmm_H" => n_spmm_H,
        "n_spmm_S" => n_spmm_S,
        "n_prec_cols" => n_prec_cols,
        "t_prec_seconds" => t_prec,
        "total_seconds" => time() - t0,
        "eig_residual" => eig_res,
        "s_orth_err" => orth_err,
        "prec_bytes" => prec_bytes(P_A) + P_S.bytes,
        "subspace_bytes" => subspace_bytes,
        "matrix_bytes" => mat_bytes,
        "solver_ram_bytes" => prec_bytes(P_A) + P_S.bytes + subspace_bytes + mat_bytes,
        "peak_rss_bytes" => Int(Sys.maxrss()),
    )
    return e_out, c_out, info
end

# =============================================================================
# 5. Solver Family B: Chebyshev-Filtered Folded-Spectrum Subspace Iteration (CheFSI)
# =============================================================================

"""Estimate spectral radius rho = max |lambda(S^{-1} A)| via k-step S-Lanczos."""
function _mf_estimate_spectral_radius(
    A::SparseMatrixCSC{T,Int}, S::SparseMatrixCSC{T,Int}, P_S::AtomBlockSPrec{T};
    steps::Int=14,
) where {T<:Union{Float64,ComplexF64}}
    n = size(A, 1)
    rng = MersenneTwister(20261215)
    v = randn(rng, T, n, 1)
    sv = _bks_spmul(S, v)
    nrm = sqrt(max(real(dot(v, sv)), 1e-30))
    v ./= nrm
    sv ./= nrm
    v_prev = zeros(T, n, 1)
    beta = 0.0
    alphas = Float64[]
    betas = Float64[]
    spmm_s = 1
    spmm_a = 0
    z = zeros(T, n, 1)
    for k in 1:steps
        av = _bks_spmul(A, v)
        spmm_a += 1
        _, sc, _ = _mf_solve_s_pcg!(z, S, P_S, av; tol=1e-6, max_iters=50)
        spmm_s += sc
        alpha = real(dot(sv, z))
        push!(alphas, alpha)
        w = z .- alpha .* v .- beta .* v_prev
        sw = _bks_spmul(S, w)
        spmm_s += 1
        beta = sqrt(max(real(dot(w, sw)), 0.0))
        if beta < 1e-12
            break
        end
        k < steps && push!(betas, beta)
        v_prev = v
        v = w ./ beta
        sv = sw ./ beta
    end
    T_tri = SymTridiagonal(alphas, betas[1:max(0, length(alphas) - 1)])
    ev = eigvals(T_tri)
    rho = maximum(abs.(ev))
    return rho, spmm_a, spmm_s
end

"""Apply folded operator M(X) = (S^{-1} A)^2 X."""
function _mf_apply_folded!(
    Y::Matrix{T}, A::SparseMatrixCSC{T,Int}, S::SparseMatrixCSC{T,Int},
    P_S::AtomBlockSPrec{T}, X::AbstractMatrix{T};
    s_pcg_tol::Float64=1e-8,
) where {T<:Union{Float64,ComplexF64}}
    n, k = size(X)
    AX = _bks_spmul(A, X)
    Z1 = zeros(T, n, k)
    _, s1, _ = _mf_solve_s_pcg!(Z1, S, P_S, AX; tol=s_pcg_tol)
    AZ1 = _bks_spmul(A, Z1)
    _, s2, _ = _mf_solve_s_pcg!(Y, S, P_S, AZ1; tol=s_pcg_tol)
    return Y, 2 * k, s1 + s2
end

"""
    matrix_free_chebyshev_filter(H, S, sigma, nev; ...)

Chebyshev-Filtered Folded-Spectrum Subspace Iteration (CheFSI) targeting interior
eigenpairs near `sigma` via the SPD folded operator M = (S^{-1}(H - sigma S))^2.
Ideally suited for gapped insulators / mid-gap defect supercells where the gap Delta
around sigma yields rapid exponential damping ~ exp(-2 * deg * Delta / rho) with
strictly O(nnz(H) + N * n_sub) memory and ZERO sparse LU factorization.
"""
function matrix_free_chebyshev_filter(
    H::SparseMatrixCSC{T,Int}, S::SparseMatrixCSC{T,Int},
    sigma::Float64, nev::Int;
    atom_counts::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    cheb_degree::Int=24,
    subspace_extra::Int=0,
    tol::Float64=1e-8,
    max_iters::Int=30,
    max_seconds::Float64=300.0,
    s_pcg_tol::Float64=1e-9,
    gap_cutoff::Float64=0.0,
    V0::Union{Nothing,AbstractMatrix}=nothing,
) where {T<:Union{Float64,ComplexF64}}
    t0 = time()
    n = size(H, 1)
    A = H - T(sigma) * S
    ranges = _mf_infer_atom_ranges(n, atom_counts)

    t_prec0 = time()
    P_S = build_atom_block_s_prec(S, ranges)
    rho, sp_a0, sp_s0 = _mf_estimate_spectral_radius(A, S, P_S; steps=14)
    w_max = (1.06 * max(rho, 1.0))^2
    t_prec = time() - t_prec0

    extra = subspace_extra > 0 ? subspace_extra : max(8, nev ÷ 2)
    m_sub = min(n, nev + extra)
    rng = MersenneTwister(20261216)

    V_init = if !isnothing(V0) && size(V0, 1) == n && size(V0, 2) >= 1
        k0 = min(size(V0, 2), m_sub)
        W = Matrix{T}(undef, n, m_sub)
        W[:, 1:k0] .= (T === Float64 ? Float64.(real.(@view V0[:, 1:k0])) : ComplexF64.(@view V0[:, 1:k0]))
        if k0 < m_sub
            W[:, (k0 + 1):m_sub] .= randn(rng, T, n, m_sub - k0)
        end
        W
    else
        randn(rng, T, n, m_sub)
    end

    V, SV, _ = _bks_s_qr2!(V_init, S)
    n_spmm_A = sp_a0
    n_spmm_S = sp_s0 + m_sub

    best_e = Float64[]
    best_c = zeros(T, n, 0)
    best_res = Inf
    converged = false
    iters_done = 0

    a_cut = gap_cutoff > 0.0 ? min(0.5 * w_max, gap_cutoff^2) : 0.02 * w_max
    w_low = 0.0

    for it in 1:max_iters
        iters_done = it
        e_half = 0.5 * (w_max - a_cut)
        c_mid = 0.5 * (w_max + a_cut)
        sig1 = e_half / max(w_low - c_mid, -1e12)
        sig = sig1

        Y0 = copy(V)
        MY = Matrix{T}(undef, n, m_sub)
        _, sa, ss = _mf_apply_folded!(MY, A, S, P_S, Y0; s_pcg_tol=s_pcg_tol)
        n_spmm_A += sa; n_spmm_S += ss
        Y1 = (sig1 / e_half) .* (MY .- c_mid .* Y0)

        for _d in 2:cheb_degree
            sig_new = 1.0 / (2.0 / sig1 - sig)
            _, sa, ss = _mf_apply_folded!(MY, A, S, P_S, Y1; s_pcg_tol=s_pcg_tol)
            n_spmm_A += sa; n_spmm_S += ss
            Y_next = (2.0 * sig_new / e_half) .* (MY .- c_mid .* Y1) .- (sig * sig_new) .* Y0
            Y0 = Y1
            Y1 = Y_next
            sig = sig_new
        end

        V, SV, _ = _bks_s_qr2!(Y1, S)
        n_spmm_S += m_sub

        HV = _bks_spmul(H, V)
        n_spmm_A += m_sub
        H_proj = Hermitian(_bks_AtB(V, HV))
        E_rr = eigen(H_proj)
        e_all = Float64.(E_rr.values)
        U_rr = Matrix{T}(E_rr.vectors)

        dist = abs.(e_all .- sigma)
        ord = sortperm(dist)
        sel = ord[1:nev]
        e_sel = e_all[sel]
        U_sel = U_rr[:, sel]

        C_sel = Matrix{T}(undef, n, nev)
        HC_sel = Matrix{T}(undef, n, nev)
        SC_sel = Matrix{T}(undef, n, nev)
        _bks_mul!(C_sel, V, U_sel, one(T), zero(T))
        _bks_mul!(HC_sel, HV, U_sel, one(T), zero(T))
        _bks_mul!(SC_sel, SV, U_sel, one(T), zero(T))

        max_res = maximum(
            norm(@view(HC_sel[:, j]) .- e_sel[j] .* @view(SC_sel[:, j])) / max(norm(@view(SC_sel[:, j])), eps())
            for j in 1:nev
        )
        if max_res < best_res
            best_res = max_res
            best_e = copy(e_sel)
            best_c = copy(C_sel)
        end
        if max_res <= tol
            converged = true
            break
        end
        if (time() - t0) >= max_seconds
            break
        end

        V_rot = Matrix{T}(undef, n, m_sub)
        _bks_mul!(V_rot, V, U_rr[:, ord], one(T), zero(T))
        V = V_rot
        if gap_cutoff <= 0.0
            w_des_max = dist[ord[nev]]^2
            w_buf_max = dist[ord[m_sub]]^2
            a_cut = clamp(max(1.15 * w_des_max, 0.5 * (w_des_max + w_buf_max)), 1e-6 * w_max, 0.4 * w_max)
            w_low = 0.0
        end
    end

    perm = sortperm(best_e)
    e_out = best_e[perm]
    c_out = Matrix{ComplexF64}(best_c[:, perm])
    eig_res, orth_err = evaluate_eigenpair_quality(H, S, e_out, best_c[:, perm])
    subspace_bytes = 5 * sizeof(T) * n * m_sub
    mat_bytes = (nnz(H) + nnz(S)) * (sizeof(T) + sizeof(Int)) + 2 * (n + 1) * sizeof(Int)

    info = Dict{String,Any}(
        "method" => "chebyshev_filter",
        "preconditioner" => "atom_block_s_pcg",
        "is_real" => (T === Float64),
        "converged" => converged,
        "iters" => iters_done,
        "cheb_degree" => cheb_degree,
        "subspace_dim" => m_sub,
        "rho_est" => rho,
        "n_spmm_A" => n_spmm_A,
        "n_spmm_S" => n_spmm_S,
        "t_prec_seconds" => t_prec,
        "total_seconds" => time() - t0,
        "eig_residual" => eig_res,
        "s_orth_err" => orth_err,
        "prec_bytes" => P_S.bytes,
        "subspace_bytes" => subspace_bytes,
        "matrix_bytes" => mat_bytes,
        "solver_ram_bytes" => P_S.bytes + subspace_bytes + mat_bytes,
        "peak_rss_bytes" => Int(Sys.maxrss()),
    )
    return e_out, c_out, info
end

# =============================================================================
# 6. Solver Family C: Matrix-Free Rational-Contour FEAST with Iterative GMRES
# =============================================================================

"""Gauss-Legendre quadrature nodes and weights on [-1, 1] via Golub-Welsch."""
function _gauss_legendre(nq::Int)
    nq == 1 && return [0.0], [2.0]
    beta = [k / sqrt(4.0 * k^2 - 1.0) for k in 1:(nq - 1)]
    F = eigen(SymTridiagonal(zeros(nq), beta))
    x = Float64.(F.values)
    w = 2.0 .* (Float64.(F.vectors[1, :]) .^ 2)
    return x, w
end

"""Batched Right-Preconditioned Restarted GMRES(m) for complex shifted (z*S - H) X = B."""
function _mf_shifted_gmres!(
    X::Matrix{ComplexF64},
    H::SparseMatrixCSC{ComplexF64,Int}, S::SparseMatrixCSC{ComplexF64,Int}, z::ComplexF64,
    P::AbstractMFPreconditioner, B::Matrix{ComplexF64};
    tol::Float64=1e-6, restart::Int=20, max_restarts::Int=3,
)
    n, nrhs = size(B)
    fill!(X, zero(ComplexF64))
    bnorms = [max(norm(@view B[:, j]), eps()) for j in 1:nrhs]
    R = copy(B)
    active = [j for j in 1:nrhs if norm(@view R[:, j]) / bnorms[j] > tol]
    total_matvecs = 0

    for _cyc in 1:max_restarts
        isempty(active) && break
        na = length(active)
        betas = [norm(@view R[:, j]) for j in active]
        V = [zeros(ComplexF64, n, restart + 1) for _ in 1:na]
        Zbuf = [zeros(ComplexF64, n, restart) for _ in 1:na]
        Hhes = [zeros(ComplexF64, restart + 1, restart) for _ in 1:na]
        for (idx, j) in enumerate(active)
            V[idx][:, 1] .= @view(R[:, j]) ./ betas[idx]
        end

        still = collect(1:na)
        k_done = zeros(Int, na)
        for k in 1:restart
            isempty(still) && break
            ns = length(still)
            V_b = Matrix{ComplexF64}(undef, n, ns)
            for (s, idx) in enumerate(still)
                V_b[:, s] .= @view V[idx][:, k]
            end
            Z_b = Matrix{ComplexF64}(undef, n, ns)
            apply_mf_prec!(Z_b, P, V_b)
            W_b = z .* _bks_spmul(S, Z_b) .- _bks_spmul(H, Z_b)
            total_matvecs += ns

            next_still = Int[]
            for (s, idx) in enumerate(still)
                Zbuf[idx][:, k] .= @view Z_b[:, s]
                w = copy(@view W_b[:, s])
                for _ in 1:2
                    for i in 1:k
                        vi = @view V[idx][:, i]
                        hij = dot(vi, w)
                        Hhes[idx][i, k] += hij
                        axpy!(-hij, vi, w)
                    end
                end
                hn = norm(w)
                Hhes[idx][k + 1, k] = hn
                if hn > 1e-14
                    V[idx][:, k + 1] .= w ./ hn
                end
                k_done[idx] = k
                e1 = zeros(ComplexF64, k + 1)
                e1[1] = betas[idx]
                Hk = @view Hhes[idx][1:(k + 1), 1:k]
                y = Hk \ e1
                rel_est = norm(e1 - Hk * y) / bnorms[active[idx]]
                if !(rel_est <= tol || hn <= 1e-14)
                    push!(next_still, idx)
                end
            end
            still = next_still
        end

        next_active = Int[]
        for (idx, j) in enumerate(active)
            k = k_done[idx]
            k == 0 && continue
            e1 = zeros(ComplexF64, k + 1)
            e1[1] = betas[idx]
            Hk = @view Hhes[idx][1:(k + 1), 1:k]
            y = Hk \ e1
            X[:, j] .+= (@view Zbuf[idx][:, 1:k]) * y
        end
        X_act = X[:, active]
        R_act = B[:, active] .- (z .* _bks_spmul(S, X_act) .- _bks_spmul(H, X_act))
        total_matvecs += na
        for (idx, j) in enumerate(active)
            R[:, j] .= @view R_act[:, idx]
            if norm(@view R[:, j]) / bnorms[j] > tol
                push!(next_active, j)
            end
        end
        active = next_active
    end
    max_res = maximum(norm(@view R[:, j]) / bnorms[j] for j in 1:nrhs)
    return total_matvecs, max_res
end

"""
    matrix_free_feast_iterative(H, S, sigma, nev; ...)

Matrix-Free Rational-Contour FEAST interior eigensolver.
Replaces direct sparse LU at contour quadrature nodes `z_q = sigma + r * exp(i*theta_q)`
with batched right-preconditioned GMRES using strictly O(nnz) preconditioners
(`:atom_block_jacobi` or `:ilu0` built at each complex contour node `z_q`, where `Im(z_q) != 0`
keeps `(z_q S - H)` strictly nonsingular!).
"""
function matrix_free_feast_iterative(
    H_in::SparseMatrixCSC{T_in,Int}, S_in::SparseMatrixCSC{T_in,Int},
    sigma::Float64, nev::Int;
    radius::Float64=1.0,
    n_quad::Int=4,
    preconditioner::Symbol=:atom_block_jacobi,
    atom_counts::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    subspace_extra::Int=0,
    tol::Float64=1e-8,
    gmres_tol::Float64=1e-5,
    gmres_restart::Int=25,
    gmres_max_restarts::Int=3,
    ilu_max_deg::Int=48,
    max_iters::Int=12,
    max_seconds::Float64=300.0,
    V0::Union{Nothing,AbstractMatrix}=nothing,
) where {T_in<:Union{Float64,ComplexF64}}
    t0 = time()
    n = size(H_in, 1)
    is_real_hs = (T_in === Float64)
    H = is_real_hs ? SparseMatrixCSC{ComplexF64,Int}(H_in) : H_in
    S = is_real_hs ? SparseMatrixCSC{ComplexF64,Int}(S_in) : S_in
    ranges = _mf_infer_atom_ranges(n, atom_counts)

    gl_x, gl_w = _gauss_legendre(n_quad)
    thetas = 0.5 * π .* (gl_x .+ 1.0)
    dtheta_w = 0.5 * π .* gl_w

    nodes = ComplexF64[]
    weights = ComplexF64[]
    for q in 1:n_quad
        th = thetas[q]
        zq = ComplexF64(sigma + radius * cos(th), radius * sin(th))
        wq = ComplexF64(radius * cis(th) * dtheta_w[q] / (is_real_hs ? π : 2.0 * π))
        push!(nodes, zq)
        push!(weights, wq)
        if !is_real_hs
            push!(nodes, conj(zq))
            push!(weights, conj(wq))
        end
    end

    t_prec0 = time()
    precs = AbstractMFPreconditioner[]
    total_prec_bytes = 0
    for zq in nodes
        Az = zq * S - H
        P = if preconditioner == :none
            IdentityMFPrec()
        elseif preconditioner == :diag
            build_diag_prec(Az)
        elseif preconditioner == :atom_block_jacobi || preconditioner == :complex_atom_block
            build_atom_block_jacobi_prec(Az, S, ranges; reg_floor=1e-5, shift_imag=0.0)
        elseif preconditioner == :block_tridiag
            build_block_tridiag_prec(Az, ranges; reg_floor=1e-5)
        elseif preconditioner == :ilu0 || preconditioner == :complex_ilu0
            build_ilu0_prec(Az, S, ranges; shift_imag=0.0, max_deg=ilu_max_deg, piv_floor=1e-5)
        else
            error("Unsupported FEAST preconditioner: $preconditioner")
        end
        push!(precs, P)
        total_prec_bytes += prec_bytes(P)
    end
    t_prec = time() - t_prec0

    extra = subspace_extra > 0 ? subspace_extra : max(8, nev ÷ 2)
    m_sub = min(n, nev + extra)
    rng = MersenneTwister(20261217)
    V_init = if !isnothing(V0) && size(V0, 1) == n && size(V0, 2) >= 1
        k0 = min(size(V0, 2), m_sub)
        W = Matrix{ComplexF64}(undef, n, m_sub)
        W[:, 1:k0] .= ComplexF64.(@view V0[:, 1:k0])
        if k0 < m_sub
            W[:, (k0 + 1):m_sub] .= randn(rng, ComplexF64, n, m_sub - k0)
        end
        W
    else
        randn(rng, ComplexF64, n, m_sub)
    end
    V, SV, _ = _bks_s_qr2!(V_init, S)

    best_e = Float64[]
    best_c = zeros(ComplexF64, n, 0)
    best_res = Inf
    converged = false
    iters_done = 0
    total_gmres_matvecs = 0
    max_gmres_res = 0.0

    for it in 1:max_iters
        iters_done = it
        Q = zeros(ComplexF64, n, m_sub)
        Yq = Matrix{ComplexF64}(undef, n, m_sub)
        cur_gmres_tol = it == 1 ? max(gmres_tol, 1e-4) : min(gmres_tol, max(1e-10, 0.05 * best_res))
        for (q, zq) in enumerate(nodes)
            mv, gres = _mf_shifted_gmres!(
                Yq, H, S, zq, precs[q], SV;
                tol=cur_gmres_tol, restart=gmres_restart, max_restarts=gmres_max_restarts,
            )
            total_gmres_matvecs += mv
            max_gmres_res = max(max_gmres_res, gres)
            Q .+= weights[q] .* Yq
        end
        if is_real_hs
            Q .= ComplexF64.(real.(Q))
        end

        V, SV, _ = _bks_s_qr2!(Q, S)
        HV = _bks_spmul(H, V)
        H_proj = Hermitian(_bks_AtB(V, HV))
        E_rr = eigen(H_proj)
        e_all = Float64.(E_rr.values)
        U_rr = Matrix{ComplexF64}(E_rr.vectors)

        ord = sortperm(abs.(e_all .- sigma))
        sel = ord[1:nev]
        e_sel = e_all[sel]
        U_sel = U_rr[:, sel]

        C_sel = Matrix{ComplexF64}(undef, n, nev)
        HC_sel = Matrix{ComplexF64}(undef, n, nev)
        SC_sel = Matrix{ComplexF64}(undef, n, nev)
        _bks_mul!(C_sel, V, U_sel, one(ComplexF64), zero(ComplexF64))
        _bks_mul!(HC_sel, HV, U_sel, one(ComplexF64), zero(ComplexF64))
        _bks_mul!(SC_sel, SV, U_sel, one(ComplexF64), zero(ComplexF64))

        max_res = maximum(
            norm(@view(HC_sel[:, j]) .- e_sel[j] .* @view(SC_sel[:, j])) / max(norm(@view(SC_sel[:, j])), eps())
            for j in 1:nev
        )
        if max_res < best_res
            best_res = max_res
            best_e = copy(e_sel)
            best_c = copy(C_sel)
        end
        if max_res <= tol
            converged = true
            break
        end
        if (time() - t0) >= max_seconds
            break
        end
        V_rot = Matrix{ComplexF64}(undef, n, m_sub)
        SV_rot = Matrix{ComplexF64}(undef, n, m_sub)
        _bks_mul!(V_rot, V, U_rr[:, ord], one(ComplexF64), zero(ComplexF64))
        _bks_mul!(SV_rot, SV, U_rr[:, ord], one(ComplexF64), zero(ComplexF64))
        V, SV = V_rot, SV_rot
    end

    perm = sortperm(best_e)
    e_out = best_e[perm]
    c_out = best_c[:, perm]
    eig_res, orth_err = evaluate_eigenpair_quality(H, S, e_out, c_out)
    subspace_bytes = 5 * sizeof(ComplexF64) * n * m_sub
    mat_bytes = (nnz(H) + nnz(S)) * (sizeof(ComplexF64) + sizeof(Int)) + 2 * (n + 1) * sizeof(Int)

    info = Dict{String,Any}(
        "method" => "feast_iterative",
        "preconditioner" => String(preconditioner),
        "is_real" => is_real_hs,
        "radius" => radius,
        "n_contour_nodes" => length(nodes),
        "converged" => converged,
        "iters" => iters_done,
        "subspace_dim" => m_sub,
        "total_gmres_matvecs" => total_gmres_matvecs,
        "max_gmres_res" => max_gmres_res,
        "t_prec_seconds" => t_prec,
        "total_seconds" => time() - t0,
        "eig_residual" => eig_res,
        "s_orth_err" => orth_err,
        "prec_bytes" => total_prec_bytes,
        "subspace_bytes" => subspace_bytes,
        "matrix_bytes" => mat_bytes,
        "solver_ram_bytes" => total_prec_bytes + subspace_bytes + mat_bytes,
        "peak_rss_bytes" => Int(Sys.maxrss()),
    )
    return e_out, c_out, info
end


# =============================================================================
# 6b. Solver Family D: Matrix-Free Shift-Invert BKS via |A_atom|-Preconditioned MINRES
# =============================================================================

struct AbsAtomBlockPrec{T<:Union{Float64,ComplexF64}} <: AbstractMFPreconditioner
    ranges::Vector{UnitRange{Int}}
    inv_blocks::Vector{Matrix{T}}
    bytes::Int
end
prec_bytes(P::AbsAtomBlockPrec) = P.bytes

"""
Build strictly Hermitian Positive Definite (SPD) Polar Atom-Block Jacobi preconditioner:
for each atom diagonal block A_aa = Q Lambda Q^H, sets M_aa^{-1} = Q diag(1 / max(|Lambda|, floor)) Q^H.
Divides out high-energy antibonding (+200..+1500 eV) and deep core (-40 eV) intra-atomic
spectral width while remaining strictly HPD for exact unrestarted Preconditioned MINRES!
"""
function build_abs_atom_block_prec(
    A::SparseMatrixCSC{T,Int}, ranges::Vector{UnitRange{Int}};
    reg_floor::Float64=0.15,
) where {T<:Union{Float64,ComplexF64}}
    nb = length(ranges)
    inv_blocks = Vector{Matrix{T}}(undef, nb)
    Threads.@threads for b in 1:nb
        rng = ranges[b]
        B = _mf_extract_dense_block(A, rng, rng)
        B = 0.5 .* (B .+ B')
        E = eigen(Hermitian(B))
        vals = Float64.(E.values)
        inv_abs = [1.0 / max(abs(v), reg_floor) for v in vals]
        Q = Matrix{T}(E.vectors)
        inv_blocks[b] = Q * (Diagonal(inv_abs) * Q')
    end
    bytes = sum(sizeof(M) for M in inv_blocks)
    return AbsAtomBlockPrec{T}(ranges, inv_blocks, bytes)
end

function apply_mf_prec!(Y::AbstractMatrix{T}, P::AbsAtomBlockPrec{T}, X::AbstractMatrix{T}) where {T}
    nb = length(P.ranges)
    Threads.@threads for b in 1:nb
        rng = P.ranges[b]
        mul!(@view(Y[rng, :]), P.inv_blocks[b], @view(X[rng, :]))
    end
    return Y
end

"""
Batched Preconditioned MINRES (Paige & Saunders 1975) for Hermitian indefinite `A * X = B`
with strictly HPD preconditioner `P` (e.g. `AbsAtomBlockPrec` `|A_atom|^{-1}`).
- Strictly O(N * nrhs) workspace (5 vectors/RHS), ZERO restarts, ZERO S^{-1} inversions!
- Batches all active RHS into a single multi-column `_bks_spmul(A, Z_act)` per iteration.
Returns `(converged::Bool, iters_done::Int, total_spmv::Int, max_rel_res::Float64)`.
"""
function _mf_pminres!(
    X::Matrix{T}, A::SparseMatrixCSC{T,Int}, P::AbstractMFPreconditioner,
    B::AbstractMatrix{T};
    tol::Float64=1e-9, max_iters::Int=400,
) where {T<:Union{Float64,ComplexF64}}
    n, nrhs = size(B)
    fill!(X, zero(T))
    bnorms = [max(norm(@view B[:, j]), eps()) for j in 1:nrhs]

    V_prev = zeros(T, n, nrhs)
    V_cur = copy(B)
    Z_cur = Matrix{T}(undef, n, nrhs)
    apply_mf_prec!(Z_cur, P, V_cur)

    betas = zeros(Float64, nrhs)
    phis = zeros(Float64, nrhs)
    phi0 = zeros(Float64, nrhs)
    active = Int[]
    for j in 1:nrhs
        bz = real(dot(@view(V_cur[:, j]), @view(Z_cur[:, j])))
        b1 = sqrt(max(bz, 0.0))
        betas[j] = b1
        phis[j] = b1
        phi0[j] = max(b1, eps())
        if b1 > 1e-30 && norm(@view(B[:, j])) > 1e-30
            @views V_cur[:, j] ./= b1
            @views Z_cur[:, j] ./= b1
            push!(active, j)
        end
    end
    isempty(active) && return true, 0, 0, 0.0

    W_prev2 = zeros(T, n, nrhs)
    W_prev1 = zeros(T, n, nrhs)
    c_old = ones(Float64, nrhs)
    s_old = zeros(Float64, nrhs)
    c_cur = ones(Float64, nrhs)
    s_cur = zeros(Float64, nrhs)

    total_spmv = 0
    iters_done = 0

    for k in 1:max_iters
        isempty(active) && break
        iters_done = k
        na = length(active)

        Z_act = Z_cur[:, active]
        AZ_act = _bks_spmul(A, Z_act)
        total_spmv += na

        V_next_act = Matrix{T}(undef, n, na)
        alphas_act = Vector{Float64}(undef, na)
        for (idx, j) in enumerate(active)
            az = @view AZ_act[:, idx]
            zj = @view Z_act[:, idx]
            vj = @view V_cur[:, j]
            vprev = @view V_prev[:, j]
            p_vec = k == 1 ? copy(az) : (az .- betas[j] .* vprev)
            ak = real(dot(zj, p_vec))
            alphas_act[idx] = ak
            @views V_next_act[:, idx] .= p_vec .- ak .* vj
        end
        Z_next_act = Matrix{T}(undef, n, na)
        apply_mf_prec!(Z_next_act, P, V_next_act)

        next_active = Int[]
        for (idx, j) in enumerate(active)
            vn = @view V_next_act[:, idx]
            zn = @view Z_next_act[:, idx]
            beta_next = sqrt(max(real(dot(vn, zn)), 0.0))

            bk = k == 1 ? 0.0 : betas[j]
            ak = alphas_act[idx]
            eps_k = k >= 3 ? (s_old[j] * bk) : 0.0
            d1 = k >= 3 ? (c_old[j] * bk) : (k == 2 ? bk : 0.0)
            delta_k = k >= 2 ? (c_cur[j] * d1 + s_cur[j] * ak) : 0.0
            gam1 = k >= 2 ? (-s_cur[j] * d1 + c_cur[j] * ak) : ak
            gam = hypot(gam1, beta_next)
            if gam < 1e-30 || !isfinite(gam)
                continue
            end
            c_new = gam1 / gam
            s_new = beta_next / gam

            @views begin
                w_new = (Z_cur[:, j] .- delta_k .* W_prev1[:, j] .- eps_k .* W_prev2[:, j]) ./ gam
                X[:, j] .+= (c_new * phis[j]) .* w_new
                W_prev2[:, j] .= W_prev1[:, j]
                W_prev1[:, j] .= w_new
            end
            phis[j] = -s_new * phis[j]

            c_old[j] = c_cur[j]; s_old[j] = s_cur[j]
            c_cur[j] = c_new; s_cur[j] = s_new
            @views V_prev[:, j] .= V_cur[:, j]
            betas[j] = beta_next
            if beta_next > 1e-30
                @views V_cur[:, j] .= vn ./ beta_next
                @views Z_cur[:, j] .= zn ./ beta_next
            end

            rel_est = abs(phis[j]) / phi0[j]
            if rel_est > 0.5 * tol && beta_next > 1e-14
                push!(next_active, j)
            end
        end
        active = next_active
    end

    R_fin = B .- _bks_spmul(A, X)
    total_spmv += nrhs
    max_res = maximum(norm(@view R_fin[:, j]) / bnorms[j] for j in 1:nrhs)
    return (isfinite(max_res) && max_res <= max(tol * 5.0, 1e-7)), iters_done, total_spmv, max_res
end

"""
    matrix_free_minres_bks(H, S, sigma, nev; ...)

True Matrix-Free O(nnz)-RAM Shift-Invert Block Krylov-Schur solver using
Batched `|A_atom|`-Preconditioned MINRES for inner solves `(H - sigma S) Z = S W`.
- Zero sparse LU factorization (memory strictly O(nnz(H) + nnz(S) + N * md))!
- Zero S^{-1} inversions and zero GMRES restarts!
"""
function matrix_free_minres_bks(
    H::SparseMatrixCSC{T,Int}, S::SparseMatrixCSC{T,Int},
    sigma::Float64, nev::Int;
    preconditioner::Symbol=:abs_atom_block,
    atom_counts::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    block_size::Int=0,
    max_dim::Int=0,
    tol::Float64=1e-8,
    minres_tol::Float64=1e-9,
    minres_max_iters::Int=400,
    max_restarts::Int=6,
    max_seconds::Float64=300.0,
    reg_floor::Float64=0.15,
    V0::Union{Nothing,AbstractMatrix}=nothing,
) where {T<:Union{Float64,ComplexF64}}
    t0 = time()
    n = size(H, 1)
    A = H - T(sigma) * S
    ranges = _mf_infer_atom_ranges(n, atom_counts)

    t_prec0 = time()
    P_M = if preconditioner == :none
        IdentityMFPrec()
    elseif preconditioner == :diag
        build_diag_prec(A)
    else
        build_abs_atom_block_prec(A, ranges; reg_floor=reg_floor)
    end
    t_prec = time() - t_prec0

    bks_stats = Dict{String,Any}()
    total_spmv = Ref(0)
    total_minres_iters = Ref(0)
    max_lin_res = Ref(0.0)
    timed_out = Ref(false)

    function solve_fn!(Z, RHS)
        if (time() - t0) >= max_seconds
            timed_out[] = true
            fill!(Z, zero(T))
            return Z
        end
        _, it_m, spmv_m, lres = _mf_pminres!(Z, A, P_M, RHS; tol=minres_tol, max_iters=minres_max_iters)
        total_spmv[] += spmv_m
        total_minres_iters[] += it_m
        max_lin_res[] = max(max_lin_res[], lres)
        return Z
    end

    b_use = block_size > 0 ? block_size : min(12, max(4, nev))
    md_use = max_dim > 0 ? max_dim : max(3 * nev, nev + 5 * b_use)
    e_bks, c_bks, ok_bks, _ = block_krylov_schur_solve(
        H, S, solve_fn!, sigma, nev;
        block_size=b_use, max_dim=md_use,
        residual_tol=tol, max_restarts=max_restarts,
        V0=V0, stats=bks_stats, early_check=true,
    )
    e_out = Vector{Float64}(e_bks)
    c_out = Matrix{ComplexF64}(c_bks)
    eig_res, orth_err = isempty(e_out) ? (Inf, Inf) : evaluate_eigenpair_quality(H, S, e_out, c_bks)

    subspace_bytes = 3 * sizeof(T) * n * md_use + 6 * sizeof(T) * n * b_use
    mat_bytes = (nnz(H) + nnz(S)) * (sizeof(T) + sizeof(Int)) + 2 * (n + 1) * sizeof(Int)

    info = Dict{String,Any}(
        "method" => "minres_bks",
        "preconditioner" => String(preconditioner),
        "is_real" => (T === Float64),
        "converged" => (ok_bks && eig_res <= tol),
        "timed_out" => timed_out[],
        "iters" => get(bks_stats, "n_block_solves", 0),
        "total_minres_iters" => total_minres_iters[],
        "total_spmv" => total_spmv[],
        "max_linear_res" => max_lin_res[],
        "t_prec_seconds" => t_prec,
        "total_seconds" => time() - t0,
        "eig_residual" => eig_res,
        "s_orth_err" => orth_err,
        "prec_bytes" => prec_bytes(P_M),
        "subspace_bytes" => subspace_bytes,
        "matrix_bytes" => mat_bytes,
        "solver_ram_bytes" => prec_bytes(P_M) + subspace_bytes + mat_bytes,
        "peak_rss_bytes" => Int(Sys.maxrss()),
        "bks_stats" => bks_stats,
    )
    return e_out, c_out, info
end

# =============================================================================
# 7. Unified Opt-In Entrypoint: `near_fermi_matrix_free`
# =============================================================================

"""
    near_fermi_matrix_free(h, s, ef, nb; method=:harmonic_davidson, preconditioner=:atom_block_jacobi, ...)

Unified opt-in matrix-free O(nnz)-RAM interior eigensolver dispatcher.
Automatically selects real Float64 fast path at real-symmetric TRIM k-points.
Supported methods: `:harmonic_davidson`, `:chebyshev_filter`, `:feast_iterative`.
"""
function near_fermi_matrix_free(
    h, s, ef, nb;
    method::Symbol=:harmonic_davidson,
    preconditioner::Symbol=:atom_block_jacobi,
    atom_counts::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    tol::Float64=1e-8,
    kwargs...,
)
    real_sym = _nf_is_real_symmetric_hs(h, s)
    if real_sym
        H_use = _nf_to_real_sym(h)
        S_use = _nf_to_real_sym(s)
    else
        H_use = h isa SparseMatrixCSC{ComplexF64,Int} ? h : SparseMatrixCSC{ComplexF64,Int}(h)
        S_use = s isa SparseMatrixCSC{ComplexF64,Int} ? s : SparseMatrixCSC{ComplexF64,Int}(s)
    end
    if method == :harmonic_davidson
        return matrix_free_harmonic_davidson(
            H_use, S_use, Float64(ef), Int(nb);
            preconditioner=preconditioner, atom_counts=atom_counts, tol=tol, kwargs...,
        )
    elseif method == :chebyshev_filter
        return matrix_free_chebyshev_filter(
            H_use, S_use, Float64(ef), Int(nb);
            atom_counts=atom_counts, tol=tol, kwargs...,
        )
    elseif method == :feast_iterative
        return matrix_free_feast_iterative(
            H_use, S_use, Float64(ef), Int(nb);
            preconditioner=preconditioner, atom_counts=atom_counts, tol=tol, kwargs...,
        )
    elseif method == :minres_bks
        return matrix_free_minres_bks(
            H_use, S_use, Float64(ef), Int(nb);
            preconditioner=preconditioner, atom_counts=atom_counts, tol=tol, kwargs...,
        )
    else
        error("Unsupported matrix-free method: $method (expected :harmonic_davidson, :chebyshev_filter, :feast_iterative, or :minres_bks)")
    end
end
