using SHA

# Hit/miss counters for the report (per process).
const CACHE_STATS = Dict{String,Int}("eigen_hits"=>0,"eigen_misses"=>0,"neighbor_hits"=>0,"neighbor_misses"=>0,"discarded"=>0)

# Solve cache shared by the interior eigensolver, neighbour overlaps and the
# validation reference spectra. One directory per input Hamiltonian.
#
# The directory name is the SHA-256 of the input files (unchanged from 5d202d0, so
# existing TBG caches stay valid). Hashing multi-GB inputs on every run is wasteful,
# so the digest of each file is memoised in <root>/fingerprints.json under
# (realpath, size, mtime): it is computed once per input file version.

function _input_files(input)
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
    return files
end

function _file_digest(root, path, memo)
    st = stat(path)
    key = string(realpath(path), "|", st.size, "|", st.mtime)
    haskey(memo, key) && return memo[key], false
    digest = bytes2hex(open(sha256, path))
    memo[key] = digest
    return digest, true
end

function eigen_cache_directory(root, input)
    isnothing(root) && return nothing
    mkpath(root)
    memo_path = joinpath(root,"fingerprints.json")
    memo = isfile(memo_path) ? Dict{String,String}(JSON.parsefile(memo_path)) : Dict{String,String}()
    files = _input_files(input)
    changed = false
    hashes = map(files) do name
        digest, fresh = _file_digest(root, joinpath(input,name), memo)
        changed |= fresh
        name * "=" * digest
    end
    if changed
        tmp = tempname(root)
        open(io->JSON.print(io,memo,1),tmp,"w")
        Base.Filesystem.rename(tmp,memo_path)
    end
    directory = mkpath(joinpath(root,bytes2hex(sha256(join(hashes,"\n")))))
    manifest = joinpath(directory,"input.json")
    isfile(manifest) || open(io->JSON.print(io,Dict("input"=>realpath(input),"files"=>hashes),1),manifest,"w")
    return directory
end

function _atomic_h5(write!, directory, path)
    tmp,io = mktemp(directory)
    close(io)
    try
        h5open(write!,tmp,"w")
        Base.Filesystem.rename(tmp,path)
    finally
        rm(tmp;force=true)
    end
end

# A cached entry that cannot be read or has the wrong shape is recomputed and
# overwritten, so a truncated file from a killed job never needs a separate audit.
function _read_valid(read!, path)
    isfile(path) || return nothing
    try
        return h5open(read!,path,"r")
    catch err
        @warn "Discarding unreadable cache entry" path exception=err
        CACHE_STATS["discarded"] += 1
        return nothing
    end
end

eigen_key(k, ef, nb, dense) = join(("v1",bitstring(Float64(ef)),string(nb),string(dense),bitstring.(Float64.(k))...), "-")

function cached_eigenpairs(solve, directory, k, ef, nb, dense)
    isnothing(directory) && return solve()
    path = joinpath(directory,bytes2hex(sha256(eigen_key(k,ef,nb,dense))) * ".h5")
    hit = _read_valid(path) do f
        e, c = read(f["energy"]), read(f["vectors"])
        length(e)==nb && size(c,2)==nb && all(isfinite,e) || return nothing
        (e,c)
    end
    isnothing(hit) || (CACHE_STATS["eigen_hits"] += 1; return hit)
    CACHE_STATS["eigen_misses"] += 1
    e,c = solve()
    _atomic_h5(directory,path) do f
        f["energy"] = e
        f["vectors"] = c
    end
    return e,c
end

"""Cache of the neighbour overlap matrices M(k,b). Keyed on everything that fixes the
eigenvectors (mesh, Ef, nb, solver), the overlap mode and a fingerprint of the
eigenvectors themselves: a re-solved k point has a new gauge, so its overlaps must be rebuilt."""
function cached_neighbors(build, directory, mesh, ef, nb, dense, mode, C)
    isnothing(directory) && return build()
    rows = [vec(c[1:min(4,size(c,1)),:]) for c in C]
    fingerprint = bytes2hex(sha256(reinterpret(UInt8,reduce(vcat,rows))))
    key = join(("nbr-v1",join(mesh,"x"),bitstring(Float64(ef)),string(nb),string(dense),mode,fingerprint),"-")
    path = joinpath(directory,"neighbors-" * bytes2hex(sha256(key))[1:24] * ".h5")
    hit = _read_valid(path) do f
        read(f["key"])==key || return nothing
        nk = read(f["nk"])
        map(1:nk) do ik
            g = f["k$ik"]
            jk, w, b, M = read(g["k_index"]), read(g["weight"]), read(g["b"]), read(g["overlap"])
            nbrs = [kmesh.Neighbor(jk[j], b[:,j], w[j], M[:,:,j]) for j in eachindex(jk)]
            kmesh.KPoint(ik, length(nbrs), nbrs)
        end
    end
    isnothing(hit) || (CACHE_STATS["neighbor_hits"] += 1; return hit)
    CACHE_STATS["neighbor_misses"] += 1
    K = build()
    _atomic_h5(directory,path) do f
        f["key"] = key
        f["nk"] = length(K)
        for (ik,p) in enumerate(K)
            g = create_group(f,"k$ik")
            g["k_index"] = [n.k_index for n in p.neighbors]
            g["weight"] = [n.weight for n in p.neighbors]
            g["b"] = reduce(hcat,[n.b_vector for n in p.neighbors])
            g["overlap"] = cat([n.overlap for n in p.neighbors]...;dims=3)
        end
    end
    return K
end
