# Recompute finite-mesh per-Wannier spreads directly from saved AO Wannier coefficients.
using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,Random,JLD
const ROOT=joinpath(@__DIR__,"source")
for f in ["scdm_utils.jl","kmesh.jl","spread_functional.jl"]
 include(joinpath(ROOT,f))
end
pre,out,dest=ARGS;cfg=JSON.parsefile(joinpath(out,"scdm_config.json"));mesh=Int.(cfg["kmesh"])
types=[parse.(Int,split(l)) for l in readlines(joinpath(pre,"orbital_types.dat"))];counts=[sum(2l+1 for l in t) for t in types];starts=cumsum(vcat(1,counts[1:end-1]));n=sum(counts)
S=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
for (key,block) in scdm_utils._create_dict_h5(joinpath(pre,"overlaps.h5"))
 a=key[1:3];i,j=key[4:5];mat=get!(S,a) do;spzeros(ComplexF64,n,n);end
 mat[starts[i]:starts[i]+counts[i]-1,starts[j]:starts[j]+counts[j]-1]=block
end
B=Matrix{Float64}(readdlm(joinpath(pre,"rlat.dat")));pos=scdm_utils.build_orbital_positions(Matrix{Float64}(readdlm(joinpath(pre,"site_positions.dat"))),counts)
W=h5read(joinpath(out,"W_AO.h5"),"W_AO");nw=size(W,2);nk=size(W,3);@assert nk==prod(mesh)
K=kmesh.get_kpoints(mesh,B,[W[:,:,i] for i in 1:nk],S,pos;config=cfg,deeph_dir=pre)
center=zeros(length(K[1].neighbors[1].b_vector),nw);r2log=zeros(nw);r2std=zeros(nw)
for k in K,nb in k.neighbors,n in 1:nw
 z=nb.overlap[n,n];phase=angle(z);weight=nb.weight/nk
 center[:,n].-=weight*phase*nb.b_vector
 r2log[n]+=weight*(-log(abs2(z))+phase^2)
 r2std[n]+=weight*(1-abs2(z)+phase^2)
end
logspread=r2log-vec(sum(abs2,center;dims=1));stdspread=r2std-vec(sum(abs2,center;dims=1));ref=JSON.parsefile(joinpath(out,"disentangle-report.json"))
@assert abs(sum(logspread)-ref["Omega"])<1e-7
identity=[Matrix{ComplexF64}(I,nw,nw) for i in 1:nk]
result=Dict("mesh"=>mesh,"num_wann"=>nw,"units"=>"Angstrom^2","centers_A"=>center,"per_wannier_log_A2"=>logspread,"per_wannier_standard_A2"=>stdspread,"total_log_A2"=>sum(logspread),"total_standard_A2"=>sum(stdspread),"mean_log_A2"=>sum(logspread)/nw,"Omega_I_A2"=>spread_functional.get_Omega_I(K,identity),"saved_Omega_difference"=>abs(sum(logspread)-ref["Omega"]),"overlap_mode"=>"midpoint","finite_mesh"=>true)
open(f->JSON.print(f,result,2),dest,"w")
