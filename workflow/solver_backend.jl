# Unified eigensolver backend interface (Stage 0 / Stage 2b / Phase A2 / Phase C).
# Delegates "auto" dense vs sparse selection to `PhysicalPredicates.use_dense_eigensolver`
# so dense crossover and Bloch sparsity density share one single source of truth.
# Supports:
#   - "auto"            : dense_interior when PhysicalPredicates.use_dense_eigensolver holds;
#                         sparse_interior otherwise.
#   - "dense_interior"  : LAPACK dense generalized Hermitian/symmetric eigenproblem (zhegvd/dsygvd)
#   - "sparse_interior" : MKL Pardiso shift-invert + Block Krylov-Schur / Arpack
#   - "petsc_slepc"     : external MPI subprocess slot (via AW_PETSC_SOLVER, file/JSON/HDF5
#                         protocol — keeps MIT core decoupled from GPL tools)

if !isdefined(@__MODULE__, :PhysicalPredicates)
    include(joinpath(@__DIR__, "physical_predicates.jl"))
end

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
    uniq_nnz = PhysicalPredicates.bloch_union_nnz(H_R, n; max_check_n=max_check_n)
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
        nnz_eff = if !isnothing(density)
            round(Int, clamp(Float64(density), 0.0, 1.0) * Float64(max(1, n))^2)
        elseif !isnothing(nnz_h)
            Int(nnz_h)
        elseif !isnothing(H_R) && n <= max_dense_n
            PhysicalPredicates.bloch_union_nnz(H_R, n; max_check_n=max_dense_n)
        else
            0
        end
        use_dense = PhysicalPredicates.use_dense_eigensolver(
            n, nnz_eff;
            density_threshold=dense_density_threshold,
            max_dense_n=max_dense_n,
            min_dense_n=dense_threshold,
        )
        return use_dense ? "dense_interior" : "sparse_interior"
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


const SUPPORTED_DIRECT_SOLVERS = ("auto", "pardiso", "mumps_blr")

function resolve_direct_solver(opts::AbstractDict)::Symbol
    req = lowercase(strip(String(get(opts, "direct_solver", get(ENV, "AW_DIRECT_SOLVER", "auto")))))
    req in SUPPORTED_DIRECT_SOLVERS ||
        error("[ERR_USAGE] Unsupported direct_solver='$req'; choose one of $(join(SUPPORTED_DIRECT_SOLVERS, ", "))")
    return req == "auto" ? :pardiso : Symbol(req)
end
