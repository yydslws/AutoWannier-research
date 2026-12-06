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

# Carbon supplies four electrons per atom, with two spins per eigenvalue.
# At the moiré K point identify the neutral pair by its absolute band index.
function neutral_energy(H, S, natoms)
    k = [1/3, 2/3, 0.]
    h, s = job.bloch_sparse(H,k), job.bloch_sparse(S,k)
    occupied = 2*natoms
    lo, hi = -30., 20.
    for step in 1:22
        shift = (lo+hi)/2
        below = occupied_below(h,s,shift)
        if abs(below-occupied)<8
            e,_ = job.near_fermi(h,s,shift,32)
            index = count(<(shift),e)+occupied-below
            if 1<=index<length(e)
                ef=(e[index]+e[index+1])/2
                open(f->JSON.print(f,(;ef,k,occupied,shift,below,pair=e[index:index+1])), "neutrality.json","w")
                return ef
            end
        end
        if below<occupied
            lo=shift
        else
            hi=shift
        end
    end
    error("Could not resolve neutral carbon filling")
end
