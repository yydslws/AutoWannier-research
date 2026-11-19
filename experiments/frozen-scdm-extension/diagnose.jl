using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5
const ROOT=normpath(joinpath(@__DIR__,"../.."))
include(joinpath(ROOT,"scdm_utils.jl"));include(joinpath(ROOT,"kmesh.jl"))
include(joinpath(ROOT,"spread_functional.jl"));include(joinpath(ROOT,"maximally_localized.jl"))
include(joinpath(ROOT,"scdm_entanglement.jl"));include(joinpath(ROOT,"jobs/job_scdm_entanglement.jl"))
pre=ARGS[1];config=JSON.parsefile(ARGS[2]);out=ARGS[3];mkpath(out)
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
using Random
data=job_scdm_entanglement.prepare(config,H_R,S_R,B,pos,pre)
(;E,C,S,ks)=data
U0,base=scdm_entanglement.construct(E,C,merge(config,Dict("scdm_frozen"=>false,"scdm_frozen_gauge"=>"legacy"));overlaps=S)
Uf,audit=scdm_entanglement.construct(E,C,merge(config,Dict("scdm_frozen"=>true));overlaps=S)
J=base["selected"]["columns"];nw=config["num_wann"]
W=[scdm_entanglement.weights(e,config["scdm_entanglement"],config["scdm_mu"],config["scdm_sigma"]) for e in E]
X=[scdm_entanglement.weighted_adjoint(C[k],W[k];basis="lowdin",overlap=S[k])[:,J] for k in eachindex(E)]
Xoriginal=deepcopy(X)
if get(config,"scdm_frozen_gauge","legacy")=="reselect"
 J=audit["gauge_reselection"]["selected"]["columns"]
 X=[scdm_entanglement.weighted_adjoint(C[k],ones(length(E[k]));basis="lowdin",overlap=S[k])[:,J] for k in eachindex(E)]
end
function save_model(U,path)
 mkpath(path)
 h5open(joinpath(path,"H_k_wann.h5"),"w") do f
  f["H_k_wann"]=cat([u'*Diagonal(e)*u for (u,e) in zip(U,E)]...;dims=3)
 end
end
save_model(Uf,joinpath(out,"baseline"))
rows=Any[]
for k in eachindex(E)
 ids=findall(abs.(E[k].-config["fermi_level"]).<=2)
 b=copy(U0[k]);b[ids,:].=0
 fac=svd(Uf[k]'*X[k]);weak=Uf[k]*fac.U[:,end]
 push!(rows,Dict("k_index"=>k,"k_fractional"=>ks[:,k],"gauge_singular_values"=>fac.S,
 "gauge_reference_X_singular_values"=>svdvals(X[k]),"projected_U0_singular_values"=>svdvals(b),
 "weak_direction_band_weights"=>abs2.(weak),"band_energies"=>E[k],"weights"=>W[k],
 "frozen_audit"=>audit["frozen"][k]))
end
perturbations=Any[]
for amplitude in [1e-14,1e-12,1e-10,1e-8], seed in 2026111931:2026111933
 rng=MersenneTwister(seed);Up=Matrix{ComplexF64}[];gchange=0.;pchange=0.;hchange=0.
 for k in eachindex(E)
  noise=randn(rng,ComplexF64,size(X[k]));noise*=amplitude*norm(X[k])/norm(noise)
  fac=svd(Uf[k]'*(X[k]+noise));u=Uf[k]*(fac.U*fac.Vt);push!(Up,u)
  gchange=max(gchange,norm(u-Uf[k]));pchange=max(pchange,norm(u*u'-Uf[k]*Uf[k]'))
  hchange=max(hchange,norm(u'*Diagonal(E[k])*u-Uf[k]'*Diagonal(E[k])*Uf[k]))
 end
 id="gauge-$(amplitude)-$(seed)";save_model(Up,joinpath(out,id))
 # Perturb selected weighted states upstream of polar/completion as well.
 rng=MersenneTwister(seed);upstream=Matrix{ComplexF64}[];upstream_pd=0.
 for k in eachindex(E)
  noise=randn(rng,ComplexF64,size(Xoriginal[k]));noise*=amplitude*norm(Xoriginal[k])/norm(noise)
  xp=Xoriginal[k]+noise;f=svd(xp);u0=f.U*f.Vt
  u,_=scdm_entanglement.frozen_complete(u0,xp,E[k],config["fermi_level"],2.,W[k];align=false)
  upstream_pd=max(upstream_pd,norm(u*u'-Uf[k]*Uf[k]'));push!(upstream,u)
 end
 upstream,_=scdm_entanglement.reselect_frozen_gauge(upstream,C;overlaps=S)
 save_model(upstream,joinpath(out,"upstream-$(amplitude)-$(seed)"))
 # Weight perturbation is separate: fixed original U0/X and fixed frozen mask.
 rng=MersenneTwister(seed);pd=0.;failures=String[]
 for k in eachindex(E)
  noise=randn(rng,length(W[k]));noise*=amplitude*norm(W[k])/norm(noise)
  wp=max.(0.,W[k]+noise)
  try
   u,_=scdm_entanglement.frozen_complete(U0[k],X[k],E[k],config["fermi_level"],2.,wp)
   pd=max(pd,norm(u*u'-Uf[k]*Uf[k]'))
  catch ex
   push!(failures,sprint(showerror,ex))
  end
 end
 push!(perturbations,Dict("id"=>id,"amplitude"=>amplitude,"seed"=>seed,
 "upstream_projector_change_max"=>upstream_pd,"gauge_fro_change_max"=>gchange,"projector_change_max"=>pchange,"H_fro_change_eV_max"=>hchange,
 "weight_perturbation_projector_change_max"=>pd,"weight_perturbation_failures"=>failures))
end
open(f->JSON.print(f,Dict("k_diagnostics"=>rows,"perturbations"=>perturbations),2),joinpath(out,"diagnosis.json"),"w")
