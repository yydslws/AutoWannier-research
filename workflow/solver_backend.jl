# Unified eigensolver backend interface (Stage 0 / Stage 2b / Phase A2).
# Supports:
#   - "auto"            : dense_interior for small cells (n <= 512) OR dense medium cells
#                         (n <= max_dense_n and Bloch sparsity density >= dense_density_threshold,
#                         e.g. TBG148 n=1924 at 54.4% density where LAPACK zhegvd is 3.3-3.7x
#                         faster than sparse Pardiso); sparse_interior otherwise.
#   - "dense_interior"  : LAPACK dense generalized Hermitian/symmetric eigenproblem (zhegvd/dsygvd)
#   - "sparse_interior" : MKL Pardiso shift-invert + Block Krylov-Schur / Arpack
#   - "petsc_slepc"     : external MPI subprocess slot (via AW_PETSC_SOLVER, file/JSON/HDF5
#                         protocol — keeps MIT core decoupled from GPL tools)

const SUPPORTED_EIGENSOLVER_BACKENDS = ("auto", "dense_interior", "sparse_interior", "petsc_slepc")
const DEFAULT_MAX_DENSE_N = 3072
const DEFAULT_DENSE_DENSITY_THRESHOLD = 0.20

"""
    estimate_bloch_density(H_R::AbstractDict, n::Int; max_check_n::Int=DEFAULT_MAX_DENSE_N) -> Float64

Estimate the nonzero density `nnz(H(k)) / n^2` of the Bloch matrix `H(k) = sum_R exp(i k.R) H_R`
without allocating a full dense or complex Bloch matrix. Returns `0.0` immediately when
`n > max_check_n` so large supercells incur zero overhead.
"""
function estimate_bloch_density(H_R::AbstractDict, n::Int; max_check_n::Int=DEFAULT_MAX_DENSE_N)
    (n <= 0 || n > max_check_n || isempty(H_R)) && return 0.0
    blocks = collect(values(H_R))
    # Count unique (row, col) entries across all R-blocks column-by-column in O(sum nnz) time and O(n) RAM.
    seen = zeros(Int, n)
    uniq_nnz = 0
    for col in 1:n
        for blk in blocks
            if blk isa SparseMatrixCSC
                @inbounds for ptr in blk.colptr[col]:(blk.colptr[col + 1] - 1)
                    r = blk.rowval[ptr]
                    if seen[r] != col
                        seen[r] = col
                        uniq_nnz += 1
                    end
                end
            else
                @inbounds for r in 1:n
                    if blk[r, col] != 0 && seen[r] != col
                        seen[r] = col
                        uniq_nnz += 1
                    end
                end
            end
        end
    end
    return uniq_nnz / Float64(n)^2
end

function resolve_eigensolver_backend(
    opts::AbstractDict, n::Int;
    dense_threshold::Int=512,
    max_dense_n::Int=DEFAULT_MAX_DENSE_N,
    dense_density_threshold::Float64=DEFAULT_DENSE_DENSITY_THRESHOLD,
    nnz_h::Union{Nothing,Int}=nothing,
    density::Union{Nothing,Float64}=nothing,
    H_R::Union{Nothing,AbstractDict}=nothing,
)
    req = String(get(opts, "eigensolver_backend", get(opts, "eigensolver", "auto")))
    req in SUPPORTED_EIGENSOLVER_BACKENDS ||
        error("[ERR_USAGE] Unsupported eigensolver_backend='$req'; choose one of $(join(SUPPORTED_EIGENSOLVER_BACKENDS, ", "))")
    if req == "auto"
        n <= dense_threshold && return "dense_interior"
        if n <= max_dense_n
            rho = if !isnothing(density)
                Float64(density)
            elseif !isnothing(nnz_h)
                Float64(nnz_h) / Float64(max(1, n))^2
            elseif !isnothing(H_R)
                estimate_bloch_density(H_R, n; max_check_n=max_dense_n)
            else
                0.0
            end
            rho >= dense_density_threshold && return "dense_interior"
        end
        return "sparse_interior"
    elseif req == "petsc_slepc"
        exe = get(ENV, "AW_PETSC_SOLVER", "")
        isempty(exe) && error(
            "[ERR_BACKEND_UNAVAILABLE] eigensolver_backend='petsc_slepc' requires AW_PETSC_SOLVER " *
            "pointing to an external slepc4py/PETSc CLI wrapper (stdin/file JSON -> HDF5 eigenpairs)"
        )
        isfile(exe) || error("[ERR_BACKEND_UNAVAILABLE] AW_PETSC_SOLVER='$exe' does not exist")
        return "petsc_slepc"
    end
    return req
end
