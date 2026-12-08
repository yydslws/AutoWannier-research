using Pardiso, SparseArrays

function _is_effectively_real(a::SparseMatrixCSC; atol::Float64=1e-13)
    eltype(a) <: Real && return true
    return maximum(x -> abs(imag(x)), nonzeros(a); init=0.0) <= atol
end

function _is_effectively_real(a::AbstractMatrix; atol::Float64=1e-13)
    eltype(a) <: Real && return true
    return maximum(x -> abs(imag(x)), a; init=0.0) <= atol
end

function occupied_below(h, s, shift)
    a = h - shift * s
    # MKL reports inertia for real symmetric indefinite matrices.
    # At TRIM points (and any real-symmetric k-point), factor N×N real(a) directly
    # instead of doubling to a 2N×2N block matrix.
    real_only = _is_effectively_real(a)
    mat = if real_only
        real.(a)
    else
        r, i = real.(a), imag.(a)
        [r -i; i r]
    end
    ps = MKLPardisoSolver()
    set_matrixtype!(ps, Pardiso.REAL_SYM_INDEF)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    local below
    try
        set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
        pardiso(ps, get_matrix(ps, mat, :N), zeros(size(mat, 1)))
        neg = get_iparm(ps, 23)
        pos = get_iparm(ps, 22)
        if real_only
            neg + pos == size(mat, 1) || error("Inconsistent inertia")
            below = neg
        else
            neg + pos == size(mat, 1) && iseven(neg) || error("Inconsistent inertia")
            below = neg ÷ 2
        end
    finally
        set_phase!(ps, Pardiso.RELEASE_ALL)
        pardiso(ps)
    end
    return below
end
