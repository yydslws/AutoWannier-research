using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, JLD
const ROOT=normpath(joinpath(@__DIR__,"../.."))
include(joinpath(ROOT,"runtime_timing.jl"))
RunTiming.start!(time_ns())
for f in ("scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl",
          "scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl","workflow/solver_inputs.jl")
    include(joinpath(ROOT,f))
end
const job=job_scdm_entanglement
include(joinpath(ROOT,"experiments/sparse-m1/neutrality.jl"))
function main(material,solver,basis)
    root=joinpath(ENV["AW_DATA"],"large-system-compare-20261202",material)
    fixed=haskey(ENV,"AW_FIXED_INPUT")
    pre=fixed ? ENV["AW_FIXED_INPUT"] : joinpath(JSON.parsefile(joinpath(root,"settings.json"))["source"],"preprocessed")
    info=JSON.parsefile(joinpath(pre,"info.json"))
    ef=get(info,"fermi_level",0.)
    cfg=Dict{String,Any}("fermi_level"=>ef,"kmesh"=>[4,4,1],"num_band"=>32,"eigensolver"=>solver,
        "scdm_basis"=>basis,"scdm_mu"=>ef,"scdm_sigma"=>2.,"scdm_entanglement"=>"gaussian",
        "scdm_frozen"=>true,"scdm_frozen_bounds"=>[-2.,2.],"scdm_frozen_policy"=>"nearest_fermi",
        "target_policy"=>"nearest_fermi","common_target_count"=>8,"common_target_offset"=>0,
        "methods"=>Dict("scdm_entanglement"=>true),"spread_form"=>"log","num_wann"=>8,
        "use_MLWF"=>false,"subspace_opt_mode"=>"joint_manifold","subspace_opt_iters"=>300,
        "subspace_opt_seconds"=>120.,"subspace_opt_post_mlwf_iters"=>300,"subspace_opt_post_mlwf_seconds"=>60.,
        "subspace_opt_keep_pre_joint"=>true)
    RunTiming.phase!("input_io_and_assembly")
    if haskey(ENV,"AW_SINGLE_K_PEAK")
        cfg["single_k_peak_bytes"]=parse(Int,ENV["AW_SINGLE_K_PEAK"])
        cfg["max_k_workers"]=4
        cfg["node_memory_bytes"]=64*2^30
    end
    read_s=@elapsed inputs=solver_inputs(pre)
    (;spinful,counts,n,H,S,B,pos)=inputs
    hw=parse(Float64,get(ENV,"AW_FIXED_HALFWIDTH","0.5"))
    nb_init=parse(Int,get(ENV,"AW_FIXED_NUM_BAND","32"))
    margin=parse(Int,get(ENV,"AW_FIXED_MARGIN","0"))
    step=parse(Int,get(ENV,"AW_FIXED_STEP","1"))
    skip_align=get(ENV,"AW_FIXED_SKIP_ALIGN","0")=="1"
    if fixed
        if material=="TBG1084"
            ef=isfile("neutrality.json") ? JSON.parsefile("neutrality.json")["ef"] : neutral_energy(H,S,length(counts))
        end
        cfg["fermi_level"]=cfg["scdm_mu"]=ef
        cfg["num_band"]=nb_init
        cfg["scdm_frozen_bounds"]=[-hw,hw]
        cfg["scdm_frozen_policy"]="window"
        cfg["target_policy"]="frozen_window"
        delete!(cfg,"common_target_count")
        mesh=parse(Int,ENV["AW_FIXED_MESH"])
        cfg["kmesh"]=[mesh,mesh,1]
    end
    Random.seed!(1206)
    if solver=="pilot"
        e,c=job.near_fermi(job.bloch_sparse(H,zeros(3)),job.bloch_sparse(S,zeros(3)),ef,32)
        write("pilot-rss.txt",string(Sys.maxrss()))
        return
    end
    if solver=="reference"
        points=JSON.parsefile(ARGS[4])
        score_hw=max(2.,hw)
        rows=map(points) do k
            h,s=job.bloch_sparse(H,k),job.bloch_sparse(S,k)
            nb=fixed ? nb_init : 32
            while true
                e,_=job.near_fermi(h,s,ef,nb)
                fixed || return e[scdm_entanglement.nearest_fermi_ids(e,cfg)]
                first(e)<ef-score_hw && last(e)>ef+score_hw && return e
                nb=min(2nb,n-2)
                nb< n-2 || error("Reference spectrum does not bracket the scoring window")
            end
        end
        open(f->JSON.print(f,rows),ARGS[5],"w")
        return
    end
    data=job.prepare(cfg,H,S,B,pos,pre)
    if basis=="lowdin"
        data=merge(data,(S=Matrix.(data.S),))
    end
    if fixed
        side=div(margin,2)
        while true
            nf=maximum(e->count(x->abs(x-ef)<=hw,e),data.E)
            cap=max(2nf,(!skip_align && material=="TBG76") ? 12 : 1)
            covered=all(e->first(e)<ef-hw && last(e)>ef+hw,data.E)
            has_margin=margin==0 || all(e->(length(e)-count(x->abs(x-ef)<=hw,e)>=margin) &&
                count(x->x<ef-hw,e)>=side && count(x->x>ef+hw,e)>=side,data.E)
            if cap<=cfg["num_band"] && covered && has_margin
                nf>0 || error("Empty frozen window over training mesh")
                break
            end
            cfg["num_band"]=cfg["num_band"]==64 ? 96 : min(n-2,max(2*cfg["num_band"],cap+margin))
            data=job.prepare(cfg,H,S,B,pos,pre)
        end
    end
    rows=Any[]
    nf=maximum(e->count(x->abs(x-ef)<=hw,e),data.E)
    if fixed
        candidates=collect(nf:step:2nf)
        if last(candidates)<2nf
            push!(candidates,2nf)
        end
        if !skip_align && material=="TBG76" && nf<=12
            candidates=sort!(union(candidates,[12]))
        end
    else
        candidates=get(ENV,"AW_M0_PAIR","0")=="1" ? [8] : material=="TBG76" ? [8,12] : collect(8:16)
    end
    elapsed=@elapsed for nw in candidates
        cfg["num_wann"]=nw
        out=joinpath(solver*"-"*basis,string(nw))
        cfg["pre_joint_out"]=joinpath(out,"scdm")
        args=Dict("deeph_dir"=>pre,"scdm_dir"=>out)
        t=@elapsed report=job.run(cfg,args,H,S,B,pos,counts,n,spinful;prepared=data)
        push!(rows,(;nw,total_s=t,scdm_s=report["scdm_seconds"],joint_s=report["subspace_opt_seconds"],mlwf_s=report["post_mlwf_seconds"]))
    end
    timing=(;read_s,data.solve_seconds,data.overlap_seconds,enumeration_s=elapsed,
            num_band=cfg["num_band"],frozen_halfwidth=hw,nf,candidates=rows,peak_rss_bytes=Sys.maxrss())
    open(f->JSON.print(f,timing,2),joinpath(solver*"-"*basis,"timing.json"),"w")
end
main(ARGS[1:3]...)
RunTiming.finish!("finished")
