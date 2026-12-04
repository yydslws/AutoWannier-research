using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,Random,JLD
const ROOT=normpath(joinpath(@__DIR__,"../.."))
for file in ("scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl","workflow/solver_inputs.jl")
 include(joinpath(ROOT,file))
end
BLAS.set_num_threads(1)
function extract(name)
 base=joinpath(homedir(),"liwensheng/autowannier-data")
 dir=joinpath(base,"l7-dual-36mat-20261201/runs",name)
 isdir(dir)||(dir=joinpath(base,"large-system-compare-20261202",name,"ours"))
 run=JSON.parsefile(joinpath(dir,"run.json"));pre=run["inputs"]
 dirs=filter(p->occursin(r"^\d+$",basename(p)),sort(readdir(joinpath(dir,"screen");join=true)))
 cfg=JSON.parsefile(joinpath(first(dirs),"config.json"))
 (;H,S,B,pos)=solver_inputs(pre)
 data=job_scdm_entanglement.prepare(cfg,H,S,B,pos,pre)
 z=[scdm_entanglement.weighted_adjoint(c,ones(size(c,2));overlap=s,basis="lowdin") for (c,s) in zip(data.C,data.S)]
 firstband=1+run["target_offset"]-data.offset
 target=firstband:firstband+run["target_count"]-1
 for p in dirs
  model=joinpath(p,"model"); isfile(joinpath(model,"U_optimized.h5"))||continue
  # Re-express archived AO coefficients in the freshly diagonalized band gauge.
  w=h5read(joinpath(model,"W_AO.h5"),"W_AO")
  u=[data.C[k]'*(data.S[k]*view(w,:,:,k)) for k in eachindex(z)]
  sc=JSON.parsefile(joinpath(model,"disentangle-report.json"))["scdm"]
  cols=Int.(sc["selected"]["columns"])
  ao=[minimum(svdvals(u[k]'*z[k][:,cols])) for k in eachindex(z)]
  lk=[minimum(minimum(svdvals(u[j.k_index]'*j.overlap[target,:]')) for j in data.K[k].neighbors) for k in eachindex(z)]
  println(JSON.json((;name,tier=parse(Int,basename(p))+1,ao,link=lk)));flush(stdout)
 end
end
if abspath(PROGRAM_FILE)==@__FILE__
 for name in ARGS
  extract(name);GC.gc()
 end
end
