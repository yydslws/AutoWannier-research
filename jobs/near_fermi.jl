using Arpack, Pardiso
using ..scdm_utils: construct_linear_map, s_orthonormal_eigenpairs

function bloch_sparse(blocks, k)
    a = sum(cis(2π * dot(k, r)) * v for (r, v) in blocks)
    return (a + a') / 2
end

function near_fermi(h, s, ef, nb; dense=false)
    1 <= nb < size(h, 1)-1 || error("Invalid number of interior eigenpairs")
    if dense
        f = eigen(Hermitian(Matrix(h)), Hermitian(Matrix(s)))
        ids = sort(partialsortperm(abs.(f.values .- ef), 1:nb))
        return f.values[ids], f.vectors[:, ids]
    end
    op, ps = construct_linear_map(h - ef*s, s)
    try
        d, x, nconv = eigs(op; nev=nb, which=:LM, tol=1e-11, maxiter=2000)
        nconv == nb || error("Only $nconv of $nb eigenpairs converged")
        e,c = s_orthonormal_eigenpairs(real.(inv.(d)) .+ ef, x, s)
        sc = s*c
        defect = h*c - sc*Diagonal(e)
        residual = maximum(norm(view(defect,:,i))/max(norm(view(sc,:,i)),eps()) for i in eachindex(e))
        residual < 1e-7 || error("Interior eigenpair residual $residual eV")
        return e,c
    finally
        set_phase!(ps, Pardiso.RELEASE_ALL)
        pardiso(ps)
    end
end

# A request directory is unique to one batch. Array workers read the same immutable request.
function shard_request(deeph,ks,ef,nb)
    return Dict("input"=>realpath(deeph),"points"=>collect(eachcol(ks)),"ef"=>ef,"nb"=>nb)
end

function local_shards(dir, request, workers, cpus)
    path = joinpath(dir,"request.json")
    open(io->JSON.print(io,request),path,"w")
    solver = joinpath(@__DIR__,"../experiments/sparse-m0/kworker.jl")
    threads = string(max(1,cpus÷workers))
    @sync for id in 1:workers
        indices = collect(id:workers:length(request["points"]))
        cmd = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) $solver $path $indices`
        @async Base.run(addenv(cmd,"MKL_NUM_THREADS"=>threads,"OPENBLAS_NUM_THREADS"=>threads,"OMP_NUM_THREADS"=>threads))
    end
end

function read_shards(dir,request)
    stored = read(joinpath(dir,"request.json"),String)
    JSON.parse(stored)==request || error("Shard request does not match the current solve")
    return map(eachindex(request["points"])) do idx
        h5open(joinpath(dir,"k-$idx.h5"),"r") do f
            read(f["request"])==stored && read(f["index"])==idx || error("Wrong k shard")
            return read(f["energy"]),read(f["vectors"]),read(f["peak_bytes"])
        end
    end
end

function prepare_interior(config,H_R,S_R,B,pos,deeph,ks,mesh,build_neighbors)
    ef = config["fermi_level"]
    nb = get(config,"num_band",32)
    dense = config["eigensolver"] == "dense_interior"
    E = Vector{Float64}[]
    C = Matrix{ComplexF64}[]
    S = SparseMatrixCSC{ComplexF64,Int}[]
    peaks = Int[]
    cpus = Int(get(config,"node_cpus",24))
    peak = get(config,"single_k_peak_bytes",nothing)
    budget = get(config,"node_memory_bytes",93*2^30)
    workers = isnothing(peak) ? 1 : min(cpus,get(config,"max_k_workers",cpus),size(ks,2),max(1,floor(Int,0.8*budget/peak)))
    shards = get(config,"k_shard_dir",get(ENV,"AW_K_SHARDS",nothing))
    n = size(first(values(H_R)),1)
    isdefined(Main,:RunTiming) && Main.RunTiming.phase!("k_solve")
    solve_seconds = @elapsed begin
        if !dense && (shards !== nothing || (n<=20000 && workers>1))
            request = shard_request(deeph,ks,ef,nb)
            results = if shards !== nothing
                read_shards(shards,request)
            else
                mktempdir() do dir
                    local_shards(dir,request,workers,cpus)
                    read_shards(dir,request)
                end
            end
            for (idx,(e,c,peak_bytes)) in enumerate(results)
                push!(E,e); push!(C,c); push!(peaks,peak_bytes)
                push!(S,bloch_sparse(S_R,ks[:,idx]))
            end
        else
            for k in eachcol(ks)
                h, s = bloch_sparse(H_R,k), bloch_sparse(S_R,k)
                e,c = near_fermi(h,s,ef,nb;dense)
                push!(E,e); push!(C,c); push!(S,s)
                push!(peaks,Sys.maxrss())
            end
        end
    end
    isdefined(Main,:RunTiming) && Main.RunTiming.phase!("neighbor_overlaps")
    overlap_seconds = @elapsed K = build_neighbors ? kmesh.get_kpoints(mesh,B,C,S_R,pos;config,deeph_dir=deeph) : nothing
    return (;E,C,S,K,ks,offset=0,full_E=E,worker_peak_bytes=peaks,solve_seconds,overlap_seconds)
end
