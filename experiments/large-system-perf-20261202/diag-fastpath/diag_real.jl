using Statistics, SpecialFunctions, LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, Optim
const ROOT = "/home/public/dftcourse3/liwensheng/autowannier-data/large-system-perf-20261202/new"
Threads.nthreads() > 1 && BLAS.set_num_threads(parse(Int, get(ENV, "AW_BLAS_THREADS", "1")))
println("=== diag_real: nthreads=", Threads.nthreads(), " blas=", BLAS.get_num_threads(), " ===")
for f in ["scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl"]
    include(joinpath(ROOT, f))
end

function run_diag(name, pre, cfgp)
    println("\n--- $name ---")
    cfg = JSON.parsefile(cfgp)
    spinful = isfile(joinpath(pre,"info.json")) ? Bool(get(JSON.parsefile(joinpath(pre,"info.json")),"isspinful",false)) : false
    types = [parse.(Int,split(l)) for l in readlines(joinpath(pre,"orbital_types.dat"))]
    counts = [sum(2l+1 for l in t)*(1+Int(spinful)) for t in types]; n = sum(counts); starts = cumsum(vcat(1,counts[1:end-1]))
    H = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}(); S = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
    for (filename,dest,expand_spin) in (("hamiltonians_pred.h5",H,false),("overlaps.h5",S,spinful))
        for (key,block) in scdm_utils._create_dict_h5(joinpath(pre,filename))
            a=key[1:3]; i,j=key[4:5]
            b = expand_spin ? vcat(hcat(block,zeros(eltype(block),size(block))),hcat(zeros(eltype(block),size(block)),block)) : block
            m = get!(dest,a) do; spzeros(ComplexF64,n,n); end
            m[starts[i]:starts[i]+counts[i]-1,starts[j]:starts[j]+counts[j]-1] = b
        end
    end
    B_lat = Matrix{Float64}(readdlm(joinpath(pre,"rlat.dat")))
    pos = scdm_utils.build_orbital_positions(Matrix{Float64}(readdlm(joinpath(pre,"site_positions.dat"))),counts)
    safe = copy(cfg)
    t0 = time()
    data = job_scdm_entanglement.prepare(safe, H, S, B_lat, pos, pre)
    println("prepare time: ", round(time()-t0, digits=2), "s")
    K = data.K; nk = length(K); nn = K[1].n_neighbors; nb_raw = size(K[1].neighbors[1].overlap, 1); nw = Int(cfg["num_wann"])
    println("nk=$nk nn=$nn nb_raw=$nb_raw nw=$nw")
    job_scdm_entanglement.resolve_frozen_bounds!(cfg,data.full_E)
    U_init,_ = scdm_entanglement.construct(data.E,data.C,cfg; overlaps=data.S,spinful=spinful,site_norbits=counts)
    KK = [kmesh.KPoint(i, K[i].n_neighbors, [kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, U_init[i]' * nb.overlap * U_init[nb.k_index]) for nb in K[i].neighbors]) for i in 1:nk]
    ws = spread_functional.build_spread_workspace(KK, nw, nw)
    println("ws.all_symmetric=", ws.all_symmetric, " nn=", ws.nn, " canon_edges=", length(ws.canon_edges))
    if !ws.all_symmetric
        # Diagnose why all_symmetric is false!
        zeros_rev = count(==(0), ws.rev_edge)
        println("rev_edge == 0 count: ", zeros_rev, " / ", length(ws.rev_edge))
        # Check max asymmetry on first k-point
        ik = 1
        for j in 1:nn
            ki = ws.k_idx[j, ik]
            Mf = @view ws.overlaps[:, :, j, ik]
            best_diff = Inf
            for jr in 1:nn
                ws.k_idx[jr, ki] == ik || continue
                Mr = @view ws.overlaps[:, :, jr, ki]
                d = maximum(abs.(Mr .- Mf'))
                best_diff = min(best_diff, d)
            end
            println("  edge (1,$j)->$ki max|Mr - Mf'| = ", best_diff, " b=", ws.b_vecs[:, j, ik])
        end
    end
    U = randn(MersenneTwister(1), ComplexF64, nw, nw, nk)
    G = similar(U)
    M = maximally_localized.FastPowerStiefel(nw, nw, nk)
    Optim.retract!(M, U)
    println("paired_directed=", count(!=(0),ws.rev_edge), "/",length(ws.rev_edge))
    for enabled in (true,false)
        values = map(fieldnames(typeof(ws))) do key
            key == :all_symmetric && return enabled && ws.all_symmetric
            key == :rev_edge && !enabled && return zero(ws.rev_edge)
            return getfield(ws,key)
        end
        work=typeof(ws)(values...)
        fg!() = spread_functional.omega_and_grad!(work,1.0,G,U;spread_form="log")
        fg!()
        times=[(@elapsed fg!()) for _ in 1:9]
        println("enabled=",enabled," active=",work.all_symmetric," fg_seconds=",times," median=",median(times))
    end
end

run_diag("InPd", "/home/public/dftcourse3/liwensheng/autowannier-data/bulk-literature-20261201/dft/InPd/preprocessed",
         "/home/public/dftcourse3/liwensheng/autowannier-data/thread-bench-20261201/inpd-config.json")
run_diag("TBG", "/home/public/dftcourse3/liwensheng/autowannier-data/tbg-13p17-20261201/preprocessed",
         "/home/public/dftcourse3/liwensheng/autowannier-data/thread-bench-20261201/tbg-config.json")
