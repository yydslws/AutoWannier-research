using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,JLD,Random
import Optim
const D=@__DIR__;const SOURCE=joinpath(dirname(D),"multistart-omega-dev-20261120");const ROOT=joinpath(SOURCE,"code")
for f in ["scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","jobs/job_scdm_entanglement.jl"];include(joinpath(ROOT,f));end
reg=JSON.parsefile(joinpath(SOURCE,"registration.json"));material=ARGS[1];mode=ARGS[2]
meta=reg["materials"][material];pre=meta["inputs"];cfg=copy(meta["grids"]["16"]["B"]);pop!(cfg,"mlwf_initial_global_seed",nothing)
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


include(joinpath(D,"od.jl"))
seed=parse(Int,ARGS[3]);mode in ["direct","global","validate"] || error("Bad mode")
U,selection=scdm_entanglement.construct(E,C,cfg;overlaps=data.S)
selection["anchor_point"]=ks[:,selection["selected"]["anchor_index"]]
KK=[kmesh.KPoint(i,K[i].n_neighbors,[kmesh.Neighbor(nb.k_index,nb.b_vector,nb.weight,U[i]'*nb.overlap*U[nb.k_index]) for nb in K[i].neighbors]) for i in 1:nk]
Q=Matrix{ComplexF64}(I,nw,nw)
if mode=="global"
 fac=svd(randn(MersenneTwister(seed),ComplexF64,nw,nw));Q=fac.U*fac.Vt
end
gauge=[copy(Q) for _ in 1:nk]
validation=validate_od(KK,gauge)
if mode=="validate"
 writejson(joinpath(D,material*"-OD-preflight.json"),validation);exit()
end
name=mode=="direct" ? "direct" : "global-"*string(seed)
out=joinpath(D,"runs",material,name);ispath(out) && error("Refuse overwrite");mkpath(out)
writejson(joinpath(out,"config.json"),cfg);h5write(joinpath(out,"initial-gauge.h5"),"Q",Q)
function snapshot(gauge)
 V=[U[k]*gauge[k] for k in 1:nk];r=audit(V)
 r["Omega_OD"]=omega_od(KK,gauge);r["Omega_I"]=spread_functional.get_Omega_I(KK,gauge)
 r["Omega_D"]=r["Omega"]-r["Omega_OD"]-r["Omega_I"]
 r["full_gradient"]=maximally_localized.projected_gradient(KK,gauge)
 r["OD_gradient"]=project_norm(gradient_od(KK,gauge),gauge)
 r
end
initial=snapshot(gauge);writejson(joinpath(out,"start.json"),Dict("material"=>material,"mode"=>mode,"seed"=>seed,"initial"=>initial,"validation"=>validation,"scdm"=>selection))
t=time();gauge,odres=optimize_od(KK,gauge,cfg);seconds1=time()-t;stage1=snapshot(gauge)
V1=[U[k]*gauge[k] for k in 1:nk];h5write(joinpath(out,"U_stage1.h5"),"U_stage1",cat(V1...;dims=3))
writejson(joinpath(out,"stage1.json"),Dict("audit"=>stage1,"seconds"=>seconds1,"iterations"=>Optim.iterations(odres),"optimizer_converged"=>Optim.converged(odres),"stop"=>Optim.converged(odres) ? "optimizer_criterion" : (seconds1>=200 ? "time_limit" : "early_stop")))
t=time();gauge,res=maximally_localized.optimize_U_on_stiefel_manifold(KK,gauge;maximally_localized.configuration(cfg;disentangled=true)...);seconds2=time()-t
V=[U[k]*gauge[k] for k in 1:nk];final=snapshot(gauge)
change=maximum(norm(V[k]*V[k]'-U[k]*U[k]') for k in 1:nk);change<1e-8 || error("Subspace changed")
frozen_error=0.
for k in 1:nk
 ids=scdm_entanglement.frozen_indices(E[k],cfg["fermi_level"],scdm_entanglement.frozen_bounds(cfg));F=Matrix{ComplexF64}(I,length(E[k]),length(E[k]))[:,ids];global frozen_error=max(frozen_error,norm(F-V[k]*(V[k]'*F)))
end
frozen_error<1e-8 || error("Frozen states lost")
h5write(joinpath(out,"U_optimized.h5"),"U_optimized",cat(V...;dims=3));h5write(joinpath(out,"W_AO.h5"),"W_AO",cat([C[k]*V[k] for k in 1:nk]...;dims=3));h5write(joinpath(out,"H_k_wann.h5"),"H_k_wann",cat([V[k]'*Diagonal(E[k])*V[k] for k in 1:nk]...;dims=3))
report=Dict("material"=>material,"mode"=>mode,"seed"=>seed,"initial"=>initial,"stage1"=>stage1,"final"=>final,"validation"=>validation,"converged"=>final["full_gradient"]<=cfg["mlwf_g_tol"],"stage1_seconds"=>seconds1,"stage2_seconds"=>seconds2,"iterations"=>Optim.iterations(res),"stop"=>Optim.converged(res) ? "optimizer_criterion" : (seconds2>=600 ? "time_limit" : "early_stop"),"subspace_change"=>change,"frozen_projector_error"=>frozen_error,"scdm"=>selection)
writejson(joinpath(out,"report.json"),report)
