using Pardiso

function occupied_below(h,s,shift)
    a = h-shift*s
    # MKL reports inertia for real symmetric indefinite matrices.
    r, i = real.(a), imag.(a)
    block = [r -i; i r]
    ps = MKLPardisoSolver()
    set_matrixtype!(ps,Pardiso.REAL_SYM_INDEF)
    pardisoinit(ps)
    fix_iparm!(ps,:N)
    local below
    try
        set_phase!(ps,Pardiso.ANALYSIS_NUM_FACT)
        pardiso(ps,get_matrix(ps,block,:N),zeros(size(block,1)))
        neg = get_iparm(ps,23)
        pos = get_iparm(ps,22)
        neg+pos==size(block,1) && iseven(neg) || error("Inconsistent inertia")
        below = neg÷2
    finally
        set_phase!(ps,Pardiso.RELEASE_ALL)
        pardiso(ps)
    end
    return below
end
