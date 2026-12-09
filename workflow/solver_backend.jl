# Unified eigensolver backend interface (Stage 0 / Stage 2b).
# Supports:
#   - "auto"            : dense_interior for n <= 512, sparse_interior for n > 512
#   - "dense_interior"  : LAPACK dense generalized Hermitian eigenproblem
#   - "sparse_interior" : MKL Pardiso shift-invert + Arpack Krylov-Schur
#   - "petsc_slepc"     : external MPI subprocess slot (via AW_PETSC_SOLVER, file/JSON/HDF5
#                         protocol — keeps MIT core decoupled from GPL tools)

const SUPPORTED_EIGENSOLVER_BACKENDS = ("auto", "dense_interior", "sparse_interior", "petsc_slepc")

function resolve_eigensolver_backend(opts::AbstractDict, n::Int; dense_threshold::Int=512)
    req = String(get(opts, "eigensolver_backend", get(opts, "eigensolver", "auto")))
    req in SUPPORTED_EIGENSOLVER_BACKENDS ||
        error("[ERR_USAGE] Unsupported eigensolver_backend='$req'; choose one of $(join(SUPPORTED_EIGENSOLVER_BACKENDS, ", "))")
    if req == "auto"
        return n <= dense_threshold ? "dense_interior" : "sparse_interior"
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
