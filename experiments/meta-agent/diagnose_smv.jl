# Diagnostic-only instrumented copy of the production SMV; numerical updates unchanged.
using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,SHA,Statistics
const ROOT=normpath(joinpath(@__DIR__,"../.."))
include(joinpath(ROOT,"scdm_utils.jl"));include(joinpath(ROOT,"kmesh.jl"))
source=read(joinpath(ROOT,"disentangle.jl"),String)
source=replace(source,"module disentangle"=>"module traced_disentangle\nconst TRACE=Any[]\nconst PREVIOUS=Ref{Any}(nothing)")
needle="residual=maximum(projector_distance(Q[k],U[k]) for k in 1:nk);U=Q;it=iteration"
replacement="""
 distances=[projector_distance(Q[k],U[k]) for k in 1:nk]
 residual=maximum(distances)
 if iteration==1 || iteration%20==0
  push!(TRACE,Dict("iteration"=>iteration,"elapsed_seconds"=>time()-started,
   "max_residual"=>residual,"median_residual"=>median(distances),"worst_k_1based"=>argmax(distances),
   "two_step_residual"=>PREVIOUS[]===nothing ? nothing : maximum(projector_distance(Q[k],PREVIOUS[][k]) for k in 1:nk)))
 end
 PREVIOUS[]=U;U=Q;it=iteration
"""
occursin(needle,source) || error("SMV source changed; audit instrumentation")
source=replace(source,"include(\"spinor_rules.jl\")"=>"include("*repr(joinpath(ROOT,"spinor_rules.jl"))*")")
include_string(Main,replace(source,needle=>replacement),joinpath(ROOT,"disentangle.jl"))
cfg=JSON.parsefile(ARGS[1]);pre=ARGS[2];out=ARGS[3];mkpath(out)
mesh=Int.(cfg["kmesh"]);ks=kmesh.constructmeshkpts(mesh);nk=size(ks,2)
atomtypes=[parse.(Int,split(l)) for l in readlines(joinpath(pre,"orbital_types.dat"))]
counts=[sum(2l+1 for l in tt) for tt in atomtypes];n=sum(counts);starts=cumsum(vcat(1,counts[1:end-1]))
H_R=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}();S_R=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
for (filename,dest) in (("hamiltonians_pred.h5",H_R),("overlaps.h5",S_R))
 for (key,block) in scdm_utils._create_dict_h5(joinpath(pre,filename))
  r=key[1:3];i,j=key[4:5];matrix=get!(dest,r) do;spzeros(ComplexF64,n,n);end
  matrix[starts[i]:starts[i]+counts[i]-1,starts[j]:starts[j]+counts[j]-1]=block
 end
end
B=Matrix{Float64}(readdlm(joinpath(pre,"rlat.dat")))
pos=scdm_utils.build_orbital_positions(Matrix{Float64}(readdlm(joinpath(pre,"site_positions.dat"))),counts)
target=Int.(cfg["target_orbitals"]);nw=length(target);V=Matrix{ComplexF64}[];initial=Matrix{ComplexF64}[];E=zeros(n,nk);P=zeros(n,nk)
for k in 1:nk
 h=sum(Matrix(v)*exp(2pi*im*dot(ks[:,k],r)) for (r,v) in H_R)
 s=sum(Matrix(v)*exp(2pi*im*dot(ks[:,k],r)) for (r,v) in S_R)
 f=eigen(Hermitian((h+h')/2),Hermitian((s+s')/2));push!(V,f.vectors);E[:,k]=f.values
 lowdin=sqrt(Hermitian((s+s')/2))*f.vectors;a=Matrix(lowdin[target,:]');push!(initial,a);P[:,k]=vec(sum(abs2,a;dims=2))
end
active,frozen,P,windows=traced_disentangle.automatic_windows(E,P,cfg["fermi_level"],nw;semicore_min_bands=cfg["semicore_min_bands"])
for k in 1:nk;initial[k][E[:,k].<=windows["semicore_boundary_eV"],:].=0;end
K=kmesh.get_kpoints(mesh,B,V,S_R,pos;config=cfg)
U,report=traced_disentangle.smv(K,initial,active,frozen,nw;iterations=10^7,tol=1e-7,seconds=40.)
freeze_error=maximum(norm((I-U[k]*U[k]')[:,findall(frozen[:,k])]) for k in 1:nk)
sigma=maximum(opnorm(nb.overlap) for kp in K for nb in kp.neighbors)
result=Dict("source_sha256"=>bytes2hex(sha256(read(joinpath(ROOT,"disentangle.jl")))),"diagnostics"=>report,"trace"=>traced_disentangle.TRACE,
 "freeze_projector_error"=>freeze_error,"max_fullAO_overlap_sigma"=>sigma,
 "frozen_counts"=>[count(frozen[:,k]) for k in 1:nk],"active_counts"=>[count(active[:,k]) for k in 1:nk],
 "windows"=>windows,"note"=>"Diagnostic copy changes logging only; seeds in prior pilot randomize MLWF gauge after deterministic SMV")
open(f->JSON.print(f,result,2),joinpath(out,"smv-diagnosis.json"),"w")
