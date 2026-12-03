# Registered log/standard solver. Never accesses development or holdout coordinates.
using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,Random,JLD
const ROOT=normpath(joinpath(@__DIR__,".."))
# With several Julia threads the solver parallelises over k points; nested BLAS threads would oversubscribe.
Threads.nthreads()>1 && BLAS.set_num_threads(parse(Int,get(ENV,"AW_BLAS_THREADS","1")))
for f in ["scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl"]
 include(joinpath(ROOT,f))
end
pre=ARGS[1];cfg=JSON.parsefile(ARGS[2])
include("solver_inputs.jl")
(;spinful,counts,n,H,S,B,pos)=solver_inputs(pre)
safe=copy(cfg);safe["scdm_frozen"]=false
data=job_scdm_entanglement.prepare(safe,H,S,B,pos,pre)
println(JSON.json(Dict("ready"=>true)));flush(stdout)
for line in eachline(stdin)
 request=JSON.parse(line);c=request["config"];out=request["out"];t=time()
 try
  c["spread_form"] in ("log","standard") || error("Unregistered spread form")
  c["kmesh"]==cfg["kmesh"] || error("Mesh changed within prepared solver")
  c["scdm_exclude_bands"]==data.offset || error("Excluded bands changed")
  ispath(out) && error("Refuse overwrite");mkpath(out)
  report=redirect_stdout(stderr) do
   job_scdm_entanglement.run(c,Dict("deeph_dir"=>pre,"scdm_dir"=>out),H,S,B,pos,counts,n,spinful;prepared=data)
  end
  println(JSON.json(Dict("success"=>true,"report"=>report,"seconds"=>time()-t)))
 catch ex
  println(JSON.json(Dict("success"=>false,"error"=>sprint(showerror,ex),"seconds"=>time()-t)))
 end
 flush(stdout)
end
