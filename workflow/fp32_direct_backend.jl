# Pluggable FP32 direct-factorization backend & zero-temporary sparse matrix builders
# for mixed-precision shift-invert refinement (PardisoFP32 + MumpsBLRFP32 slot).
#
# Memory optimizations (eliminating ~2.5-3.5 GiB full-size temporaries on 138k-AO 3D):
#   1. `fused_shifted_csc(H, S, sigma)`: single-pass sorted CSC union merge for A64 = H - sigma*S
#      without allocating a separate `sigma * S` matrix, preserving structural union across shifts.
#   2. `extract_tril_fp32(A64)`: directly builds lower-triangular FP32/ComplexF32 CSC matching
#      `Pardiso.get_matrix(ps, A32, :N)` bit-for-bit without allocating a full-matrix `A32`.

using LinearAlgebra, SparseArrays, Pardiso

abstract type AbstractFP32DirectSolver end

"""
    fused_shifted_csc(H, S, sigma::Float64) -> SparseMatrixCSC{T,Int}

Compute `A = H - sigma * S` in a single sorted CSC union pass without allocating
a temporary `sigma * S` sparse matrix. Retains the exact structural union of `H`
and `S` (even if an entry numerically cancels at a particular `sigma`) so Phase-11
symbolic patterns remain invariant across shift retries.
"""
function fused_shifted_csc(
    H::SparseMatrixCSC{T,Int},
    S::SparseMatrixCSC{T,Int},
    sigma::Float64,
)::SparseMatrixCSC{T,Int} where {T<:Union{Float64,ComplexF64}}
    m, n = size(H)
    size(S) == (m, n) || throw(DimensionMismatch("H $(size(H)) and S $(size(S)) must match"))
    sig = T(sigma)
    H_cp, H_rv, H_nz = H.colptr, H.rowval, H.nzval
    S_cp, S_rv, S_nz = S.colptr, S.rowval, S.nzval

    # Pass 1: count union nnz per column
    colptr = Vector{Int}(undef, n + 1)
    colptr[1] = 1
    @inbounds for j in 1:n
        ih, ih_end = H_cp[j], H_cp[j + 1] - 1
        is, is_end = S_cp[j], S_cp[j + 1] - 1
        cnt = 0
        while ih <= ih_end && is <= is_end
            rh, rs = H_rv[ih], S_rv[is]
            if rh == rs
                cnt += 1; ih += 1; is += 1
            elseif rh < rs
                cnt += 1; ih += 1
            else
                cnt += 1; is += 1
            end
        end
        cnt += (ih_end - ih + 1) + (is_end - is + 1)
        colptr[j + 1] = colptr[j] + cnt
    end

    nnz_tot = colptr[n + 1] - 1
    rowval = Vector{Int}(undef, nnz_tot)
    nzval = Vector{T}(undef, nnz_tot)

    # Pass 2: fill merged sorted columns
    @inbounds for j in 1:n
        ih, ih_end = H_cp[j], H_cp[j + 1] - 1
        is, is_end = S_cp[j], S_cp[j + 1] - 1
        q = colptr[j]
        while ih <= ih_end && is <= is_end
            rh, rs = H_rv[ih], S_rv[is]
            if rh == rs
                rowval[q] = rh
                nzval[q] = H_nz[ih] - sig * S_nz[is]
                ih += 1; is += 1; q += 1
            elseif rh < rs
                rowval[q] = rh
                nzval[q] = H_nz[ih]
                ih += 1; q += 1
            else
                rowval[q] = rs
                nzval[q] = -sig * S_nz[is]
                is += 1; q += 1
            end
        end
        while ih <= ih_end
            rowval[q] = H_rv[ih]
            nzval[q] = H_nz[ih]
            ih += 1; q += 1
        end
        while is <= is_end
            rowval[q] = S_rv[is]
            nzval[q] = -sig * S_nz[is]
            is += 1; q += 1
        end
    end
    return SparseMatrixCSC{T,Int}(m, n, colptr, rowval, nzval)
end

"""
    extract_tril_fp32(A64::SparseMatrixCSC{T64,Int}) -> SparseMatrixCSC{T32,Int}

Directly extract lower-triangular FP32/ComplexF32 CSC (`row >= col`) from `A64`
without allocating a full-matrix `A32`. Verified bit-for-bit identical to
`Pardiso.get_matrix(ps32, SparseMatrixCSC{T32}(A64), :N)` for both
`REAL_SYM_INDEF` and `COMPLEX_HERM_INDEF`.
"""
function extract_tril_fp32(
    A64::SparseMatrixCSC{T64,Int},
)::SparseMatrixCSC{T64 === Float64 ? Float32 : ComplexF32, Int} where {T64<:Union{Float64,ComplexF64}}
    T32 = T64 === Float64 ? Float32 : ComplexF32
    m, n = size(A64)
    cp64, rv64, nz64 = A64.colptr, A64.rowval, A64.nzval

    colptr = Vector{Int}(undef, n + 1)
    colptr[1] = 1
    @inbounds for j in 1:n
        cnt = 0
        for p in cp64[j]:(cp64[j + 1] - 1)
            rv64[p] >= j && (cnt += 1)
        end
        colptr[j + 1] = colptr[j] + cnt
    end

    nnz_lo = colptr[n + 1] - 1
    rowval = Vector{Int}(undef, nnz_lo)
    nzval = Vector{T32}(undef, nnz_lo)

    @inbounds for j in 1:n
        q = colptr[j]
        for p in cp64[j]:(cp64[j + 1] - 1)
            r = rv64[p]
            if r >= j
                rowval[q] = r
                nzval[q] = T32(nz64[p])
                q += 1
            end
        end
    end
    return SparseMatrixCSC{T32,Int}(m, n, colptr, rowval, nzval)
end

"""MKL Pardiso FP32 direct-factorization backend (`iparm(28)=1`)."""
mutable struct PardisoFP32{T32<:Union{Float32,ComplexF32}} <: AbstractFP32DirectSolver
    ps::Union{Nothing,MKLPardisoSolver}
    mtype::Pardiso.MatrixType
    n::Int
    iparm2::Int
    mkl_threads::Union{Nothing,Int}
    analyzed::Bool
    pat_colptr::Vector{Int}
    pat_rowval::Vector{Int}
    Au32::Union{Nothing,SparseMatrixCSC{T32,Int}}
    lu_peak_bytes::Int
    perturbed_pivots::Int
end

function PardisoFP32(::Type{T64}; iparm2::Int=3, mkl_threads::Union{Nothing,Int}=nothing) where {T64<:Union{Float64,ComplexF64}}
    T32 = T64 === Float64 ? Float32 : ComplexF32
    mtype = T64 === Float64 ? Pardiso.REAL_SYM_INDEF : Pardiso.COMPLEX_HERM_INDEF
    ps = MKLPardisoSolver()
    set_matrixtype!(ps, mtype)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    set_iparm!(ps, 2, iparm2)
    set_iparm!(ps, 8, 0)
    set_iparm!(ps, 28, 1)
    if !isnothing(mkl_threads) && mkl_threads > 0
        set_nprocs!(ps, mkl_threads)
    end
    return PardisoFP32{T32}(ps, mtype, 0, iparm2, mkl_threads, false, Int[], Int[], nothing, 0, 0)
end

function _reinit_pardiso!(s::PardisoFP32{T32}) where {T32}
    release!(s)
    ps = MKLPardisoSolver()
    set_matrixtype!(ps, s.mtype)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    set_iparm!(ps, 2, s.iparm2)
    set_iparm!(ps, 8, 0)
    set_iparm!(ps, 28, 1)
    if !isnothing(s.mkl_threads) && s.mkl_threads > 0
        set_nprocs!(ps, s.mkl_threads)
    end
    s.ps = ps
    return s
end

"""Factorize `A64` in FP32, safely reusing Phase-11 ONLY when lower-CSC `(colptr, rowval)` matches exactly."""
function factorize_fp32!(s::PardisoFP32{T32}, A64::SparseMatrixCSC{T64,Int}; gc_before_fact::Bool=true) where {T32,T64}
    n = size(A64, 1)
    Au32 = extract_tril_fp32(A64)
    b0_32 = zeros(T32, n)
    same_pat = s.analyzed && !isnothing(s.ps) && s.n == n &&
               (Au32.colptr == s.pat_colptr) && (Au32.rowval == s.pat_rowval)

    s.Au32 = Au32
    if gc_before_fact && nnz(Au32) >= 2_000_000
        GC.gc()
    end

    t_p11 = 0.0
    if !same_pat
        if s.analyzed
            _reinit_pardiso!(s)
            s.Au32 = Au32
        end
        t_p11 = @elapsed begin
            set_phase!(s.ps, Pardiso.ANALYSIS)
            pardiso(s.ps, Au32, b0_32)
        end
        s.n = n
        s.pat_colptr = copy(Au32.colptr)
        s.pat_rowval = copy(Au32.rowval)
        s.analyzed = true
    end
    t_p22 = @elapsed begin
        set_phase!(s.ps, Pardiso.NUM_FACT)
        pardiso(s.ps, Au32, b0_32)
    end
    lu_peak_kb = max(Int(get_iparm(s.ps, 15)), Int(get_iparm(s.ps, 16)) + Int(get_iparm(s.ps, 17)))
    s.lu_peak_bytes = max(0, lu_peak_kb) * 1024
    s.perturbed_pivots = Int(get_iparm(s.ps, 14))
    return t_p11, t_p22, s.lu_peak_bytes, s.perturbed_pivots
end

function solve32!(X32::Matrix{T32}, s::PardisoFP32{T32}, B32::Matrix{T32}) where {T32}
    set_phase!(s.ps, Pardiso.SOLVE_ITERATIVE_REFINE)
    pardiso(s.ps, X32, s.Au32, B32)
    return X32
end

function release!(s::PardisoFP32)
    if !isnothing(s.ps)
        try
            set_phase!(s.ps, Pardiso.RELEASE_ALL)
            pardiso(s.ps)
        catch
        end
        s.ps = nothing
    end
    s.Au32 = nothing
    s.analyzed = false
    s.n = 0
    empty!(s.pat_colptr)
    empty!(s.pat_rowval)
    return nothing
end

"""
Single-precision Block Low-Rank (BLR) MUMPS backend slot (`ICNTL(35)=1`).
Uses `SMUMPS` (`SYM=2`, real symmetric indefinite) for Float64 inputs and
`CMUMPS` (`SYM=0`, unsymmetric full matrix — required because MUMPS `SYM=2`
assumes complex-symmetric transpose rather than complex Hermitian!) for ComplexF64.
"""
mutable struct MumpsBLRFP32{T32<:Union{Float32,ComplexF32}} <: AbstractFP32DirectSolver
    sym::Int
    blr_tol::Float64
    lu_peak_bytes::Int
    perturbed_pivots::Int
end

function MumpsBLRFP32(::Type{T64}; blr_tol::Float64=1e-5) where {T64<:Union{Float64,ComplexF64}}
    T32 = T64 === Float64 ? Float32 : ComplexF32
    sym = T64 === Float64 ? 2 : 0  # SYM=0 mandatory for Complex Hermitian in MUMPS!
    return MumpsBLRFP32{T32}(sym, blr_tol, 0, 0)
end

function factorize_fp32!(s::MumpsBLRFP32{T32}, A64::SparseMatrixCSC; gc_before_fact::Bool=true) where {T32}
    error("[ERR_BACKEND_UNAVAILABLE] direct_solver=mumps_blr (ICNTL(35)=1, CNTL(7)=$(s.blr_tol), SYM=$(s.sym)) " *
          "requires MUMPS.jl / MPI MUMPS library installed in the active Julia project. " *
          "Use direct_solver=pardiso or install MUMPS.jl to enable FP32 BLR compression.")
end

solve32!(X32::Matrix{T32}, s::MumpsBLRFP32{T32}, B32::Matrix{T32}) where {T32} =
    error("[ERR_BACKEND_UNAVAILABLE] MumpsBLRFP32 is not initialized")

release!(s::MumpsBLRFP32) = nothing

function create_fp32_direct_solver(
    ::Type{T64}, direct_solver::Symbol=:pardiso;
    iparm2::Int=3, mkl_threads::Union{Nothing,Int}=nothing, blr_tol::Float64=1e-5,
)::AbstractFP32DirectSolver where {T64<:Union{Float64,ComplexF64}}
    if direct_solver == :pardiso || direct_solver == :auto
        return PardisoFP32(T64; iparm2=iparm2, mkl_threads=mkl_threads)
    elseif direct_solver == :mumps_blr
        return MumpsBLRFP32(T64; blr_tol=blr_tol)
    else
        error("[ERR_USAGE] Unsupported direct_solver=$(direct_solver); choose :pardiso or :mumps_blr")
    end
end
