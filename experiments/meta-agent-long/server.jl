# Persistent, single-thread solver: shared preprocessing, no blind access.
using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,Random
const ROOT=normpath(joinpath(@__DIR__,"../.."))
include(joinpath(ROOT,"scdm_utils.jl"));include(joinpath(ROOT,"kmesh.jl"))
include(joinpath(ROOT,"spread_functional.jl"));include(joinpath(ROOT,"maximally_localized.jl"))
include(joinpath(ROOT,"scdm_entanglement.jl"));include(joinpath(ROOT,"jobs/job_scdm_entanglement.jl"))
registration=JSON.parsefile(ARGS[1]);cfg=registration["config"];pre=registration["inputs"]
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
t=time();data=job_scdm_entanglement.prepare(cfg,H_R,S_R,B,pos,pre)
# Development-only AO orbital projection on fixed target bands and input energies.
ks=JSON.parsefile(joinpath(@__DIR__,"../scdm-entanglement/configs/development-kpoints.json"))
offset=cfg["common_target_offset"];nt=cfg["common_target_count"]
projection=zeros(nt,n);semiproj=zeros(offset,n);semimin=fill(Inf,offset);semimax=fill(-Inf,offset)
for k in ks
 h=sum(Matrix(v)*exp(2pi*im*dot(k,r)) for (r,v) in H_R)
 s=sum(Matrix(v)*exp(2pi*im*dot(k,r)) for (r,v) in S_R)
 f=eigen(Hermitian((h+h')/2),Hermitian((s+s')/2));c=sqrt(Hermitian((s+s')/2))*f.vectors[:,offset+1:offset+nt]
 projection .+= transpose(abs2.(c))/length(ks)
 if offset>0
  core=sqrt(Hermitian((s+s')/2))*f.vectors[:,1:offset]
  semiproj .+= transpose(abs2.(core))/length(ks)
  semimin .= min.(semimin,f.values[1:offset]);semimax .= max.(semimax,f.values[1:offset])
 end
end
emin=minimum(minimum(e[1:nt]) for e in data.E);emax=maximum(maximum(e[1:nt]) for e in data.E)
println(JSON.json(Dict("ready"=>true,"shared_seconds"=>time()-t,"L"=>emin,"U"=>emax,"projection"=>[collect(projection[i,:]) for i in 1:nt],"training_energies"=>[collect(e) for e in data.E],"full_band_count"=>n,"semicore_projection"=>[collect(semiproj[i,:]) for i in 1:offset],"semicore_energy_min"=>semimin,"semicore_energy_max"=>semimax)));flush(stdout)
cache=Dict{Int,Any}(data.offset=>data)
for line in eachline(stdin)
 request=JSON.parse(line);c=request["config"];out=request["out"];t=time()
 try
  ispath(out) && error("Refuse overwrite");mkpath(out)
  open(f->JSON.print(f,c,2),joinpath(out,"config.json"),"w")
  offset=c["scdm_exclude_bands"]
  current=get!(cache,offset) do
   safe=copy(c);safe["scdm_frozen"]=false
   job_scdm_entanglement.prepare(safe,H_R,S_R,B,pos,pre)
  end
  # Check all physical input bands before using cached eigensystems.
  if get(c,"scdm_frozen",false)
   b=scdm_entanglement.frozen_bounds(c)
   for k in axes(data.ks,2)
    h=sum(Matrix(v)*exp(2pi*im*dot(data.ks[:,k],r)) for (r,v) in H_R)
    s=sum(Matrix(v)*exp(2pi*im*dot(data.ks[:,k],r)) for (r,v) in S_R)
    e=eigvals(Hermitian((h+h')/2),Hermitian((s+s')/2))
    all(scdm_entanglement.frozen_indices(e,c["fermi_level"],b).>current.offset) || error("Frozen states excluded by semicore offset")
   end
  end
  report=redirect_stdout(stderr) do
   job_scdm_entanglement.run(c,Dict("deeph_dir"=>pre,"scdm_dir"=>out),H_R,S_R,B,pos,counts,n,false;prepared=current)
  end
  println(JSON.json(Dict("success"=>true,"report"=>report,"seconds"=>time()-t)))
 catch ex
  println(JSON.json(Dict("success"=>false,"error"=>sprint(showerror,ex),"seconds"=>time()-t)))
 end
 flush(stdout)
end
