using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, JLD
const ROOT=normpath(joinpath(@__DIR__,"../.."))
include(joinpath(ROOT,"runtime_timing.jl"))
RunTiming.start!(time_ns())
for f in ("scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl",
          "scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl","workflow/solver_inputs.jl")
    include(joinpath(ROOT,f))
end
const job=job_scdm_entanglement
function main(material,solver,basis)
    root=joinpath(ENV["AW_DATA"],"large-system-compare-20261202",material)
    pre=joinpath(JSON.parsefile(joinpath(root,"settings.json"))["source"],"preprocessed")
    ef=JSON.parsefile(joinpath(pre,"info.json"))["fermi_level"]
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
    Random.seed!(1206)
    if solver=="pilot"
        e,c=job.near_fermi(job.bloch_sparse(H,zeros(3)),job.bloch_sparse(S,zeros(3)),ef,32)
        write("pilot-rss.txt",string(Sys.maxrss()))
        return
    end
    if solver=="reference"
        points=JSON.parsefile(ARGS[4])
        rows=map(points) do k
            e,_=job.near_fermi(job.bloch_sparse(H,k),job.bloch_sparse(S,k),ef,32)
            e[scdm_entanglement.nearest_fermi_ids(e,cfg)]
        end
        open(f->JSON.print(f,rows),ARGS[5],"w")
        return
    end
    data=job.prepare(cfg,H,S,B,pos,pre)
    if basis=="lowdin"
        data=merge(data,(S=Matrix.(data.S),))
    end
    rows=Any[]
    elapsed=@elapsed for nw in (get(ENV,"AW_M0_PAIR","0")=="1" ? [8] : material=="TBG76" ? [8,12] : collect(8:16))
        cfg["num_wann"]=nw
        out=joinpath(solver*"-"*basis,string(nw))
        cfg["pre_joint_out"]=joinpath(out,"scdm")
        args=Dict("deeph_dir"=>pre,"scdm_dir"=>out)
        t=@elapsed report=job.run(cfg,args,H,S,B,pos,counts,n,spinful;prepared=data)
        push!(rows,(;nw,total_s=t,scdm_s=report["scdm_seconds"],joint_s=report["subspace_opt_seconds"],mlwf_s=report["post_mlwf_seconds"]))
    end
    timing=(;read_s,data.solve_seconds,data.overlap_seconds,enumeration_s=elapsed,candidates=rows,peak_rss_bytes=Sys.maxrss())
    open(f->JSON.print(f,timing,2),joinpath(solver*"-"*basis,"timing.json"),"w")
end
main(ARGS[1:3]...)
RunTiming.finish!("finished")
