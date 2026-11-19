using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5
const ROOT=normpath(joinpath(@__DIR__,"../.."))
include(joinpath(ROOT,"scdm_utils.jl"));include(joinpath(ROOT,"kmesh.jl"))
include(joinpath(ROOT,"spread_functional.jl"));include(joinpath(ROOT,"maximally_localized.jl"))
include(joinpath(ROOT,"scdm_entanglement.jl"));include(joinpath(ROOT,"jobs/job_scdm_entanglement.jl"))
pre=ARGS[1];manifest=JSON.parsefile(ARGS[2]);out=ARGS[3];mkpath(out)
types=[parse.(Int,split(l)) for l in readlines(joinpath(pre,"orbital_types.dat"))]
counts=[sum(2l+1 for l in t) for t in types];n=sum(counts);starts=cumsum(vcat(1,counts[1:end-1]))
H_R=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}();S_R=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
for (filename,dest) in (("hamiltonians_pred.h5",H_R),("overlaps.h5",S_R))
 for (key,block) in scdm_utils._create_dict_h5(joinpath(pre,filename))
  r=key[1:3];i,j=key[4:5];matrix=get!(dest,r) do;spzeros(ComplexF64,n,n);end
  matrix[starts[i]:starts[i]+counts[i]-1,starts[j]:starts[j]+counts[j]-1]=block
 end
end
B=Matrix{Float64}(readdlm(joinpath(pre,"rlat.dat")))
pos=scdm_utils.build_orbital_positions(Matrix{Float64}(readdlm(joinpath(pre,"site_positions.dat"))),counts)
config=first(manifest)["config"];t=time()
data=job_scdm_entanglement.prepare(config,H_R,S_R,B,pos,pre)
shared_seconds=time()-t;receipts=Any[]
for item in manifest
 cfg=item["config"];dest=joinpath(out,item["id"]);ispath(dest) && error("Refuse overwrite");mkpath(dest)
 open(f->JSON.print(f,cfg,2),joinpath(dest,"config.json"),"w")
 t=time();receipt=Dict{String,Any}("id"=>item["id"])
 try
  job_scdm_entanglement.run(cfg,Dict("deeph_dir"=>pre,"scdm_dir"=>dest),H_R,S_R,B,pos,counts,n,false;prepared=data)
  receipt["success"]=true
 catch ex
  receipt["success"]=false;receipt["error"]=sprint(showerror,ex)
  println(stderr,"Candidate ",item["id"]," failed: ",receipt["error"])
 end
 receipt["seconds"]=time()-t;push!(receipts,receipt)
 open(f->JSON.print(f,Dict("shared_seconds"=>shared_seconds,"candidates"=>receipts),2),joinpath(out,"sweep-receipt.json"),"w")
end
