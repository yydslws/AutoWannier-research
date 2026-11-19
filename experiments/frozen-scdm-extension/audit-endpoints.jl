using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5
const ROOT=normpath(joinpath(@__DIR__,"../.."))
include(joinpath(ROOT,"scdm_utils.jl"));include(joinpath(ROOT,"kmesh.jl"))
include(joinpath(ROOT,"spread_functional.jl"));include(joinpath(ROOT,"maximally_localized.jl"))
include(joinpath(ROOT,"scdm_entanglement.jl"));include(joinpath(ROOT,"jobs/job_scdm_entanglement.jl"))
request=JSON.parsefile(ARGS[1]);mode=ARGS[2];seed=parse(Int,ARGS[3]);out=ARGS[4]
ispath(out) && error("Refuse overwrite");mkpath(out)
pre=request["pre"];source=request["source"];config=JSON.parsefile(joinpath(source,"config.json"))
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
using Random,SHA
include(joinpath(@__DIR__,"exact-reference/exact_overlap.jl"))
# Build full S-orthonormal eigenbasis first: full-AO singular values have physical meaning.
offset=config["scdm_exclude_bands"];nw=config["num_wann"]
fullcfg=merge(config,Dict("scdm_exclude_bands"=>0))
data=job_scdm_entanglement.prepare(fullcfg,H_R,S_R,B,pos,pre)
(;E,C,S,K,ks)=data;nk=length(C)
readu(p,key)=h5read(p,key)
uarray=readu(joinpath(source,"U_optimized.h5"),"U_optimized")
U=[Matrix{ComplexF64}(uarray[:,:,k]) for k in 1:nk]
Csub=[c[:,offset+1:end] for c in C];Esub=[e[offset+1:end] for e in E]
wa=readu(joinpath(source,"W_AO.h5"),"W_AO")
reconstruction=maximum(norm(Csub[k]*U[k]-wa[:,:,k]) for k in 1:nk)
reconstruction<1e-8 || error("Stored model/eigenvector convention mismatch")
if mode=="exact"
 exact_overlap.apply_exact!(K,ks,B,C,request["exact"],pre)
elseif mode!="midpoint"
 error("Unsupported overlap")
end
function scan(K,U)
 results=Dict{String,Any}()
 for space in ["full_AO","after_semicore","frozen_subspace"]
  vals=Float64[];reverse=0.;worst=nothing
  for i in 1:nk,nb in K[i].neighbors
   j=nb.k_index;M=nb.overlap
   x=space=="full_AO" ? M : M[offset+1:end,offset+1:end]
   space=="frozen_subspace" && (x=U[i]'*x*U[j])
   v=maximum(svdvals(x));push!(vals,v)
   (worst===nothing || v>worst["value"]) && (worst=Dict("value"=>v,"k"=>ks[:,i],"b"=>nb.b_vector))
   matches=[r for r in K[j].neighbors if r.k_index==i && norm(r.b_vector+nb.b_vector)<1e-10]
   length(matches)==1 || error("Ambiguous reverse link")
   reverse=max(reverse,norm(M-only(matches).overlap'))
  end
  results[space]=Dict("max_singular"=>maximum(vals),"link_count"=>length(vals),
   "fraction_over_1_plus_1e_minus6"=>count(>(1+1e-6),vals)/length(vals),"worst"=>worst,"reverse_fro_max"=>reverse)
 end
 results
end
scanreport=scan(K,U)
open(f->JSON.print(f,scanreport,2),joinpath(out,"overlap-scan.json"),"w")
# Inspect the overlap diagonals that enter angle(N) and its 1/N derivative.
rows=Any[]
for directory in ARGS[5:end]
 isfile(joinpath(directory,"U_optimized.h5")) || continue
 a=h5read(joinpath(directory,"U_optimized.h5"),"U_optimized")
 V=[Matrix{ComplexF64}(a[:,:,k]) for k in 1:nk]
 magnitudes=Float64[];branchdist=Float64[];worst=nothing
 for i in 1:nk,nb in K[i].neighbors
  j=nb.k_index;N=V[i]'*nb.overlap[offset+1:end,offset+1:end]*V[j]
  for w in 1:nw
   d=N[w,w];push!(magnitudes,abs(d));push!(branchdist,pi-abs(angle(d)))
   (worst===nothing || abs(d)<worst["abs_diagonal"]) &&
    (worst=Dict("k"=>ks[:,i],"b"=>nb.b_vector,"wannier_index"=>w,"abs_diagonal"=>abs(d),"phase"=>angle(d)))
  end
 end
 push!(rows,Dict("output"=>directory,"min_abs_diagonal"=>minimum(magnitudes),
  "count_abs_diagonal_below_1e_minus6"=>count(<(1e-6),magnitudes),
  "min_distance_to_angle_branch_cut"=>minimum(branchdist),"worst"=>worst))
end
open(f->JSON.print(f,rows,2),joinpath(out,"endpoint-diagonals.json"),"w")
