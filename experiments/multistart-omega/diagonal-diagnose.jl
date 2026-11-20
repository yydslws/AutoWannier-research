using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,JLD,Random
import Optim
const D=@__DIR__;const SOURCE=joinpath(dirname(D),"multistart-omega-dev-20261120");const ROOT=joinpath(SOURCE,"code")
for f in ["scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","jobs/job_scdm_entanglement.jl"];include(joinpath(ROOT,f));end
reg=JSON.parsefile(joinpath(SOURCE,"registration.json"));material=ARGS[1];mode=ARGS[2]
meta=reg["materials"][material];pre=meta["inputs"];cfg=meta["grids"]["16"]["B"]
H=load(joinpath(pre,"sparse_matrix.jld"),"H_R");S=load(joinpath(pre,"sparse_matrix.jld"),"S_R")
types=[parse.(Int,split(line)) for line in readlines(joinpath(pre,"orbital_types.dat"))];counts=[sum(2 .*t.+1) for t in types]
pos=scdm_utils.build_orbital_positions(readdlm(joinpath(pre,"site_positions.dat")),counts);B=readdlm(joinpath(pre,"rlat.dat"))
data=job_scdm_entanglement.prepare(cfg,H,S,B,pos,pre);(;E,C,K,ks)=data;nk=length(K);nw=cfg["num_wann"]
writejson(p,x)=open(f->JSON.print(f,x,2),p,"w")
readU(out)=let a=h5read(joinpath(out,"U_optimized.h5"),"U_optimized");[Matrix{ComplexF64}(a[:,:,k]) for k in 1:nk];end
function audit(U)
 rows=[Dict{String,Any}("wf"=>w,"min_abs_Nnn"=>Inf,"count_below_1e_minus6"=>0,"below_positions"=>Any[],"min_position"=>nothing) for w in 1:nw];links=0
 for i in 1:nk,(nbindex,nb) in enumerate(K[i].neighbors)
  j=nb.k_index;N=U[i]'*nb.overlap*U[j];links+=1
  for w in 1:nw
   d=N[w,w];v=abs(d);r=rows[w]
   location=Dict("k_index"=>i,"k"=>collect(ks[:,i]),"neighbor_index"=>nbindex,"target_k_index"=>j,"target_k"=>collect(ks[:,j]),"b"=>nb.b_vector,"abs_Nnn"=>v,"phase"=>angle(d))
   if v<r["min_abs_Nnn"];r["min_abs_Nnn"]=v;r["min_position"]=location;end
   if v<1e-6;r["count_below_1e_minus6"]+=1;push!(r["below_positions"],location);end
  end
 end
 Dict("per_WF"=>rows,"directed_link_count"=>links,"total_diagonal_count"=>links*nw,"global_min_abs_Nnn"=>minimum(r["min_abs_Nnn"] for r in rows),"total_count_below_1e_minus6"=>sum(r["count_below_1e_minus6"] for r in rows),"Omega"=>spread_functional.get_Omega(K,U),"orthonormality_error"=>maximum(norm(u'*u-I) for u in U))
end
if mode=="audit"
 allrows=Any[]
 for seed in reg["seeds"]
  source=joinpath(SOURCE,"runs",material*"-B16",string(seed));U=readU(source);wa=h5read(joinpath(source,"W_AO.h5"),"W_AO")
  reconstruction=maximum(norm(C[k]*U[k]-wa[:,:,k]) for k in 1:nk);reconstruction<1e-8 || error("Eigenbasis convention mismatch")
  r=audit(U);old=JSON.parsefile(joinpath(source,"receipt.json"));abs(r["Omega"]-old["Omega"])<1e-7 || error("Omega mismatch")
  merge!(r,Dict("material"=>material,"seed"=>seed,"source"=>source,"reconstruction_error"=>reconstruction,"stored_gradient"=>old["gradient"]));push!(allrows,r)
 end
 writejson(joinpath(D,material*"-endpoint-audit.json"),allrows)
elseif mode=="perturb"
 seed=parse(Int,ARGS[3]);seed in [2026112001,2026112002,2026112004] || error("Unexpected seed")
 source=joinpath(SOURCE,"runs",material*"-B16",string(seed));U=readU(source);out=joinpath(D,"restarts",string(seed));ispath(out) && error("Refuse overwrite");mkpath(out)
 rng=MersenneTwister(seed+1000);Z=randn(rng,ComplexF64,nw,nw);A=(Z-Z')/2;A./=opnorm(A);epsilon=1e-3;Q=exp(epsilon*A)
 perturbed=[u*Q for u in U];h5write(joinpath(out,"perturbation.h5"),"Q",Q)
 before=audit(U);after_perturb=audit(perturbed)
 KK=[kmesh.KPoint(i,K[i].n_neighbors,[kmesh.Neighbor(nb.k_index,nb.b_vector,nb.weight,U[i]'*nb.overlap*U[nb.k_index]) for nb in K[i].neighbors]) for i in 1:nk]
 gauge=[copy(Q) for _ in 1:nk];Ivec=[Matrix{ComplexF64}(I,nw,nw) for _ in 1:nk]
 baseline_gradient=maximally_localized.projected_gradient(KK,Ivec);perturbed_gradient=maximally_localized.projected_gradient(KK,gauge)
 writejson(joinpath(out,"start.json"),Dict("seed"=>seed,"epsilon"=>epsilon,"perturbation_seed"=>seed+1000,"generator_opnorm"=>opnorm(A),"Q_minus_I_opnorm"=>opnorm(Q-I),"before"=>before,"after_perturb"=>after_perturb,"baseline_gradient_endpoint_basis"=>baseline_gradient,"perturbed_gradient_endpoint_basis"=>perturbed_gradient))
 t=time();gauge,res=maximally_localized.optimize_U_on_stiefel_manifold(KK,gauge;maximally_localized.configuration(cfg;disentangled=true)...);elapsed=time()-t
 V=[U[k]*gauge[k] for k in 1:nk];final=audit(V);grad=maximally_localized.projected_gradient(KK,gauge)
 change=maximum(norm(V[k]*V[k]'-U[k]*U[k]') for k in 1:nk);change<1e-8 || error("Subspace changed")
 frozen_error=0.
 for k in 1:nk
  ids=scdm_entanglement.frozen_indices(E[k],cfg["fermi_level"],scdm_entanglement.frozen_bounds(cfg));F=Matrix{ComplexF64}(I,length(E[k]),length(E[k]))[:,ids];global frozen_error=max(frozen_error,norm(F-V[k]*(V[k]'*F)))
 end
 frozen_error<1e-8 || error("Frozen states lost")
 h5write(joinpath(out,"U_optimized.h5"),"U_optimized",cat(V...;dims=3));h5write(joinpath(out,"H_k_wann.h5"),"H_k_wann",cat([V[k]'*Diagonal(E[k])*V[k] for k in 1:nk]...;dims=3));h5write(joinpath(out,"W_AO.h5"),"W_AO",cat([C[k]*V[k] for k in 1:nk]...;dims=3))
 report=Dict("seed"=>seed,"material"=>material,"before"=>before,"after_perturb"=>after_perturb,"final"=>final,"gradient_endpoint_basis"=>grad,"converged"=>grad<=cfg["mlwf_g_tol"],"MLWF_seconds"=>elapsed,"iterations"=>Optim.iterations(res),"stop"=>Optim.converged(res) ? "optimizer_criterion" : (elapsed>=600 ? "time_limit" : "early_stop"),"subspace_change"=>change,"frozen_projector_error"=>frozen_error)
 writejson(joinpath(out,"report.json"),report)
else;error("Bad mode");end
