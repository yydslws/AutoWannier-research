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
seed==0 && exit()
KK=[kmesh.KPoint(i,K[i].n_neighbors,[kmesh.Neighbor(nb.k_index,nb.b_vector,nb.weight,
 U[i]'*nb.overlap[offset+1:end,offset+1:end]*U[nb.k_index]) for nb in K[i].neighbors]) for i in 1:nk]
f=svd(randn(MersenneTwister(seed),ComplexF64,nw,nw));g0=[copy(f.U*f.Vt) for _ in 1:nk]
cfg=merge(config,Dict("use_MLWF"=>true,"mlwf_initial_global_seed"=>seed,"mlwf_seconds"=>600.,
 "mlwf_iterations"=>10000000,"mlwf_g_tol"=>1e-6,"mlwf_f_tol"=>0.,"mlwf_backend"=>"native"))
open(f->JSON.print(f,cfg,2),joinpath(out,"config.json"),"w")
digest(p)=bytes2hex(sha256(read(p)))
provenance=Dict("source"=>source,"overlap_mode"=>mode,"seed"=>seed,
 "source_sha256"=>Dict(name=>digest(joinpath(source,name)) for name in ["config.json","U_optimized.h5","W_AO.h5"]),
 "initial_gauge_sha256"=>bytes2hex(sha256(reinterpret(UInt8,vec(cat(g0...;dims=3))))),
 "AO_reconstruction_error"=>reconstruction)
mode=="exact" && (provenance["cache_sha256"]=digest(request["exact"]["exact_cache"]))
open(f->JSON.print(f,provenance,2),joinpath(out,"provenance.json"),"w")
t=time();g,result=maximally_localized.optimize_U_on_stiefel_manifold(KK,g0;maximally_localized.configuration(cfg;disentangled=true)...)
seconds=time()-t;gradient=maximally_localized.projected_gradient(KK,g)
V=[U[k]*g[k] for k in 1:nk]
projector=maximum(norm(V[k]*V[k]'-U[k]*U[k]') for k in 1:nk)
frozen=0.
for k in 1:nk
 ids=findall(abs.(Esub[k].-cfg["fermi_level"]).<=2.)
 F=Matrix{ComplexF64}(I,length(Esub[k]),length(Esub[k]))[:,ids]
 global frozen=max(frozen,norm(F-V[k]*(V[k]'*F)))
end
orth=maximum(norm(v'*v-I) for v in V)
projector<1e-8 && frozen<1e-8 && orth<1e-8 || error("Final subspace/frozen/orthogonality constraint failed")
report=Dict("overlap_mode"=>mode,"MLWF_seconds"=>seconds,"MLWF_projected_gradient_inf"=>gradient,
 "MLWF_converged"=>gradient<=1e-6,"Omega_initial"=>spread_functional.get_Omega(KK,g0),"Omega"=>spread_functional.get_Omega(KK,g),
 "subspace_change_after_MLWF"=>projector,"final_frozen_projector_error"=>frozen,"orthonormality_error"=>orth)
all(isfinite,[report["Omega"],gradient]) || error("Nonfinite optimization endpoint")
for (name,key,array) in [("H_k_wann.h5","H_k_wann",cat([V[k]'*Diagonal(Esub[k])*V[k] for k in 1:nk]...;dims=3)),
 ("W_AO.h5","W_AO",cat([Csub[k]*V[k] for k in 1:nk]...;dims=3)),("U_optimized.h5","U_optimized",cat(V...;dims=3))]
 h5open(joinpath(out,name),"w") do f;f[key]=array;end
end
open(f->JSON.print(f,report,2),joinpath(out,"disentangle-report.json"),"w")
