# Registered log/standard solver. Never accesses development or holdout coordinates.
using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,Random,JLD
const ROOT=normpath(joinpath(@__DIR__,".."))
# With several Julia threads the solver parallelises over k points; nested BLAS threads would oversubscribe.
Threads.nthreads()>1 && BLAS.set_num_threads(parse(Int,get(ENV,"AW_BLAS_THREADS","1")))
for f in ["scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl"]
 include(joinpath(ROOT,f))
end
pre=ARGS[1];cfg=JSON.parsefile(ARGS[2])
spinful=isfile(joinpath(pre,"info.json")) ? Bool(get(JSON.parsefile(joinpath(pre,"info.json")),"isspinful",false)) : false
types=[parse.(Int,split(l)) for l in readlines(joinpath(pre,"orbital_types.dat"))]
counts=[sum(2l+1 for l in t)*(1+Int(spinful)) for t in types];n=sum(counts);starts=cumsum(vcat(1,counts[1:end-1]))
H=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}();S=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
for (filename,dest,expand_spin) in (("hamiltonians_pred.h5",H,false),("overlaps.h5",S,spinful))
 for (key,block) in scdm_utils._create_dict_h5(joinpath(pre,filename))
  a=key[1:3];i,j=key[4:5]
  b=expand_spin ? vcat(hcat(block,zeros(eltype(block),size(block))),hcat(zeros(eltype(block),size(block)),block)) : block
  matrix=get!(dest,a) do;spzeros(ComplexF64,n,n);end
  matrix[starts[i]:starts[i]+counts[i]-1,starts[j]:starts[j]+counts[j]-1]=b
 end
end
B=Matrix{Float64}(readdlm(joinpath(pre,"rlat.dat")))
pos=scdm_utils.build_orbital_positions(Matrix{Float64}(readdlm(joinpath(pre,"site_positions.dat"))),counts)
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
