# Development-only paired solver and construction switch audit.
using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,Random,JLD
const ROOT=normpath(joinpath(@__DIR__,"../.."))
for f in ["scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","jobs/job_scdm_entanglement.jl"]
 include(joinpath(ROOT,f))
end
r=JSON.parsefile(ARGS[1])["materials"][ARGS[2]];pre=r["inputs"];cfg=r["config"]
types=[parse.(Int,split(l)) for l in readlines(joinpath(pre,"orbital_types.dat"))]
counts=[sum(2l+1 for l in t) for t in types];n=sum(counts);starts=cumsum(vcat(1,counts[1:end-1]))
H=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}();S=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
for (filename,dest) in (("hamiltonians_pred.h5",H),("overlaps.h5",S))
 for (key,block) in scdm_utils._create_dict_h5(joinpath(pre,filename))
  a=key[1:3];i,j=key[4:5]
  matrix=get!(dest,a) do;spzeros(ComplexF64,n,n);end
  matrix[starts[i]:starts[i]+counts[i]-1,starts[j]:starts[j]+counts[j]-1]=block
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
  c["spread_form"]=="log" || error("Only registered log objective permitted")
  c["kmesh"]==[16,16,1] || error("Mesh changed")
  c["scdm_exclude_bands"]==data.offset || error("Excluded bands changed")
  for k in axes(data.ks,2)
   h=sum(Matrix(v)*exp(2pi*im*dot(data.ks[:,k],a)) for (a,v) in H)
   s=sum(Matrix(v)*exp(2pi*im*dot(data.ks[:,k],a)) for (a,v) in S)
   e=eigvals(Hermitian((h+h')/2),Hermitian((s+s')/2))
   all(scdm_entanglement.frozen_indices(e,c["fermi_level"],c["scdm_frozen_bounds"]).>data.offset) || error("Frozen states excluded by fixed semicore offset")
  end
  if get(request,"construction_audit",false)
   a=copy(c);a["scdm_frozen_allow_rank_deficient_alignment"]=false
   b=copy(c);b["scdm_frozen_allow_rank_deficient_alignment"]=true
   Ua=nothing;aa=nothing;off_error=nothing
   try
    Ua,aa=redirect_stdout(stderr) do;scdm_entanglement.construct(data.E,data.C,a;overlaps=data.S);end
   catch ex;off_error=sprint(showerror,ex);end
   Ub,ab=redirect_stdout(stderr) do;scdm_entanglement.construct(data.E,data.C,b;overlaps=data.S);end
   repaired=[k for k in eachindex(ab["frozen"]) if get(ab["frozen"][k],"alignment_unitary_completion_used",false)]
   answer=Dict("success"=>true,"off_constructed"=>Ua!==nothing,"off_error"=>off_error,"on_constructed"=>true,"bitwise_equal"=>Ua===nothing ? nothing : all(Ua[k]==Ub[k] for k in eachindex(Ub)),"completion_k_indices"=>repaired,"completion_k_fractional"=>[data.ks[:,k] for k in repaired],"on_audit"=>ab)
   println(JSON.json(answer));flush(stdout);continue
  end
  ispath(out) && error("Refuse overwrite");mkpath(out)
  report=redirect_stdout(stderr) do
   job_scdm_entanglement.run(c,Dict("deeph_dir"=>pre,"scdm_dir"=>out),H,S,B,pos,counts,n,false;prepared=data)
  end
  println(JSON.json(Dict("success"=>true,"report"=>report,"seconds"=>time()-t)))
 catch ex
  println(JSON.json(Dict("success"=>false,"error"=>sprint(showerror,ex),"seconds"=>time()-t)))
 end
 flush(stdout)
end
