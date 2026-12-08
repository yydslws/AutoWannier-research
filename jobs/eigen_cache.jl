using SHA

function eigen_cache_directory(root, input)
    isnothing(root) && return nothing
    v1 = isfile(joinpath(input,"POSCAR")) && any(name->isfile(joinpath(input,name)), ("hamiltonian.h5","hamiltonian_pred.h5"))
    if v1
        h = isfile(joinpath(input,"hamiltonian_pred.h5")) ? "hamiltonian_pred.h5" : "hamiltonian.h5"
        files = [h,"info.json","POSCAR"]
        isfile(joinpath(input,"overlap.h5")) && push!(files,"overlap.h5")
    else
        h = isfile(joinpath(input,"hamiltonians_pred.h5")) ? "hamiltonians_pred.h5" : "hamiltonians.h5"
        files = [h,"overlaps.h5","orbital_types.dat"]
        isfile(joinpath(input,"info.json")) && push!(files,"info.json")
    end
    hashes = [name * "=" * bytes2hex(open(sha256,joinpath(input,name))) for name in files]
    return mkpath(joinpath(root,bytes2hex(sha256(join(hashes,"\n")))))
end

function cached_eigenpairs(solve, directory, k, ef, nb, dense)
    isnothing(directory) && return solve()
    key = join(("v1",bitstring(Float64(ef)),string(nb),string(dense),bitstring.(Float64.(k))...), "-")
    path = joinpath(directory,bytes2hex(sha256(key)) * ".h5")
    if isfile(path)
        return h5open(path,"r") do f
            read(f["energy"]),read(f["vectors"])
        end
    end
    e,c = solve()
    tmp,io = mktemp(directory)
    close(io)
    try
        h5open(tmp,"w") do f
            f["energy"] = e
            f["vectors"] = c
        end
        Base.Filesystem.rename(tmp,path)
    finally
        rm(tmp;force=true)
    end
    return e,c
end
