using Statistics, SpecialFunctions, LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, Optim
const ROOT = "/home/public/dftcourse3/liwensheng/autowannier-data/large-system-perf-20261202/base"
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
    E=data.E
    config=cfg
    offset=data.offset
    pdwf=false
    sub_freeze_targets_extra=get(cfg,"subspace_opt_freeze_targets_when_extra",true)

 first_target_idx=get(config,"common_target_offset",offset)-offset+1
 target_cnt=get(config,"common_target_count",nw)
 frozen_ids_vec=pdwf ? pd_frozen : (get(config,"scdm_frozen",false) ? [sort!(union(collect(1:get(config,"scdm_frozen_prefix",0)),spinful ? first(scdm_entanglement.frozen_indices_soc(E[k],config)) : scdm_entanglement.frozen_indices(E[k],config))) for k in 1:nk] : [Int[] for _ in 1:nk])
 # PDWF disentangles without any knowledge of our target bands.
 target_ids_vec=pdwf ? [Int[] for _ in 1:nk] : [collect(first_target_idx:first_target_idx+target_cnt-1) for _ in 1:nk]
 sub_frozen_ids_vec=[begin
  u=sort!(union(frozen_ids_vec[k],target_ids_vec[k]))
  (sub_freeze_targets_extra && length(u)<nw) ? u : frozen_ids_vec[k]
 end for k in 1:nk]

    frozen_ids=sub_frozen_ids_vec
    target_ids=target_ids_vec
    energies=E
    outer_pad_eV=get(cfg,"subspace_opt_outer_pad_eV",25.0)
    nb=nb_raw
    outer_ids=nothing
    active_ids = Vector{Vector{Int}}(undef, nk)
    for k in 1:nk
        keep = Set{Int}(frozen_ids[k])
        union!(keep, target_ids[k])
        if outer_ids !== nothing
            # Explicit per-k outer manifold (e.g. projectability-selected states); ghosts still dropped.
            for b in outer_ids[k]
                ghost = any(norm(@view nei.overlap[b, :]) > 2.5 for nei in K[k].neighbors)
                (!ghost || b in frozen_ids[k]) && push!(keep, b)
            end
        elseif energies !== nothing
            Ek = energies[k]
            t_max = isempty(target_ids[k]) ? maximum(Ek) : maximum(Ek[b] for b in target_ids[k])
            e_cut = t_max + outer_pad_eV
            for b in 1:nb
                in_win = Ek[b] <= e_cut
                in_init = U_init !== nothing && norm(@view U_init[k][b, :]) > 1e-3
                if in_win || in_init
                    # Exclude extreme non-orthogonal ghost bands whose row norm explodes
                    ghost = false
                    for nei in K[k].neighbors
                        if norm(@view nei.overlap[b, :]) > 2.5
                            ghost = true; break
                        end
                    end
                    !ghost && push!(keep, b)
                end
            end
        else
            for b in 1:nb
                bad = false
                for nei in K[k].neighbors
                    if norm(@view nei.overlap[b, :]) > 2.0
                        bad = true; break
                    end
                end
                !bad && push!(keep, b)
            end
        end
        active_ids[k] = sort!(collect(keep))
    end


    retained=length.(active_ids)
    raw=sum(sizeof(edge.overlap) for k in K for edge in k.neighbors)
    compact=sum(16*retained[k]*retained[e.k_index] for k in 1:nk for e in K[k].neighbors)
    centers=scdm_entanglement.weight_centers(E,cfg)
    println("retained_per_k=",retained," min_mean_max=",(minimum(retained),mean(retained),maximum(retained)))
    println("M_raw_bytes=",raw," M_compact_bytes=",compact)
    for factor in (1.0,0.5)
        cutoff=centers .+ cfg["scdm_sigma"]*erfcinv(1e-8/factor)
        println("erfc_factor=",factor," threshold_abs_eV=",extrema(cutoff)," relative_Ef_eV=",extrema(cutoff .- cfg["fermi_level"]))
    end
    if name=="TBG"
        peak=19906740*1024
        sb=sum(sizeof,data.S); cb=sum(sizeof,data.C)
        parts=(M=raw,S=sb,C=cb,other=peak-raw-sb-cb)
        println("peak_bytes=",peak," input_manifold_C_bytes=",cb," full_spectrum_C_equivalent_bytes=",16*n*n*nk," parts_bytes=",parts," fractions=",map(v->v/peak,parts))
    end
end

run_diag("InPd", "/home/public/dftcourse3/liwensheng/autowannier-data/bulk-literature-20261201/dft/InPd/preprocessed",
         "/home/public/dftcourse3/liwensheng/autowannier-data/thread-bench-20261201/inpd-config.json")
run_diag("TBG", "/home/public/dftcourse3/liwensheng/autowannier-data/tbg-13p17-20261201/preprocessed",
         "/home/public/dftcourse3/liwensheng/autowannier-data/thread-bench-20261201/tbg-config.json")
