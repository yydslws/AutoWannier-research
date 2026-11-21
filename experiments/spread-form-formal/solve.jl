using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,JLD,Random
import Optim
const D=@__DIR__;const reg=JSON.parsefile(joinpath(D,"registration.json"));const key=ARGS[1];const job=reg["jobs"][key];const ROOT=reg["original_solver"]
for f in ["scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","jobs/job_scdm_entanglement.jl"];include(joinpath(ROOT,f));end
include(joinpath(D,"log-objective.jl"))
writejson(p,x)=open(f->JSON.print(f,x,2),p,"w")
function scan(K,U,ks)
 nw=size(U[1],2);rows=[Dict{String,Any}("wf"=>w,"min_abs_Nnn"=>Inf,"count_below_1e_minus6"=>0,"min_position"=>nothing,"below_positions"=>Any[]) for w in 1:nw]
 for i in eachindex(K),(bi,nb) in enumerate(K[i].neighbors)
  N=U[i]'*nb.overlap*U[nb.k_index]
  for w in 1:nw
   d=N[w,w];v=abs(d);r=rows[w]
   p=Dict("k_index"=>i,"k"=>ks[:,i],"neighbor_index"=>bi,"target_k_index"=>nb.k_index,"b"=>nb.b_vector,"abs_Nnn"=>v,"phase"=>angle(d))
   if v<r["min_abs_Nnn"];r["min_abs_Nnn"]=v;r["min_position"]=p;end
   if v<1e-6;r["count_below_1e_minus6"]+=1;push!(r["below_positions"],p);end
  end
 end
 Dict("per_WF"=>rows,"global_min_abs_Nnn"=>minimum(r["min_abs_Nnn"] for r in rows),"total_count_below_1e_minus6"=>sum(r["count_below_1e_minus6"] for r in rows),"Omega"=>spread_functional.get_Omega(K,U),"orthonormality_error"=>maximum(norm(u'*u-I) for u in U))
end
function main()
 out=joinpath(D,"runs",key);ispath(out) && error("Refuse overwrite");mkpath(out);cfg=job["config"];writejson(joinpath(out,"config.json"),cfg)
 report=Dict{String,Any}("key"=>key,"material"=>job["material"],"seed"=>job["seed"],"cohort"=>job["cohort"],"form"=>job["form"],"construction_success"=>false);ts=time()
 try
  meta=reg["materials"][job["material"]];pre=meta["inputs"]
  H=load(joinpath(pre,"sparse_matrix.jld"),"H_R");S=load(joinpath(pre,"sparse_matrix.jld"),"S_R")
  types=[parse.(Int,split(line)) for line in readlines(joinpath(pre,"orbital_types.dat"))];counts=[sum(2 .*t.+1) for t in types]
  pos=scdm_utils.build_orbital_positions(readdlm(joinpath(pre,"site_positions.dat")),counts);B=readdlm(joinpath(pre,"rlat.dat"))
  data=job_scdm_entanglement.prepare(cfg,H,S,B,pos,pre);(;E,C,K,ks)=data;nk=length(K);nw=cfg["num_wann"]
  U,selection=scdm_entanglement.construct(E,C,cfg;overlaps=data.S);selection["anchor_point"]=ks[:,selection["selected"]["anchor_index"]];report["construction_success"]=true;report["scdm"]=selection
  KK=[kmesh.KPoint(i,K[i].n_neighbors,[kmesh.Neighbor(nb.k_index,nb.b_vector,nb.weight,U[i]'*nb.overlap*U[nb.k_index]) for nb in K[i].neighbors]) for i in 1:nk]
  Q=Matrix{ComplexF64}(I,nw,nw)
  if job["seed"]!=0;f=svd(randn(MersenneTwister(job["seed"]),ComplexF64,nw,nw));Q=f.U*f.Vt;end
  h5write(joinpath(out,"initial-gauge.h5"),"Q",Q);gauge=[copy(Q) for _ in 1:nk]
  report["validation"]=validate_log(KK,gauge)
  function snapshot(gauge)
   V=[U[k]*gauge[k] for k in 1:nk];r=scan(K,V,ks)
   r["Omega_log"]=omega_log(KK,gauge);r["full_gradient"]=maximally_localized.projected_gradient(KK,gauge);r["log_gradient"]=maximally_localized.projected_gradient(KK,gauge;spread_form="log")
   abs(r["Omega_log"]-spread_functional.get_Omega(KK,gauge;spread_form="log"))<1e-8 || error("Integrated objective mismatch")
   isapprox(cat(gradient_log(KK,gauge)...;dims=3),cat(spread_functional.get_d_Omega_matrix(KK,gauge;spread_form="log")...;dims=3);atol=1e-8,rtol=1e-12) || error("Integrated gradient mismatch")
   r
  end
  report["initial"]=snapshot(gauge);writejson(joinpath(out,"start.json"),report)
  t=time();gauge,res=maximally_localized.optimize_U_on_stiefel_manifold(KK,gauge;maximally_localized.configuration(cfg;disentangled=true)...);elapsed=time()-t;V=[U[k]*gauge[k] for k in 1:nk]
  report["final"]=snapshot(gauge);report["converged"]=report["final"][job["form"]=="log" ? "log_gradient" : "full_gradient"]<=cfg["mlwf_g_tol"];report["seconds"]=elapsed;report["iterations"]=Optim.iterations(res)
  report["stop"]=Optim.converged(res) ? "optimizer_criterion" : (elapsed>=cfg["mlwf_seconds"] ? "time_limit" : "early_stop")
  change=maximum(norm(V[k]*V[k]'-U[k]*U[k]') for k in 1:nk);change<1e-8 || error("Subspace changed")
  frozen_error=0.
  for k in 1:nk
   ids=scdm_entanglement.frozen_indices(E[k],cfg["fermi_level"],scdm_entanglement.frozen_bounds(cfg));F=Matrix{ComplexF64}(I,length(E[k]),length(E[k]))[:,ids];frozen_error=max(frozen_error,norm(F-V[k]*(V[k]'*F)))
  end
  frozen_error<1e-8 || error("Frozen states lost")
  report["subspace_change"]=change;report["frozen_projector_error"]=frozen_error
  h5write(joinpath(out,"U_optimized.h5"),"U_optimized",cat(V...;dims=3));h5write(joinpath(out,"W_AO.h5"),"W_AO",cat([C[k]*V[k] for k in 1:nk]...;dims=3));h5write(joinpath(out,"H_k_wann.h5"),"H_k_wann",cat([V[k]'*Diagonal(E[k])*V[k] for k in 1:nk]...;dims=3))
  report["failed"]=false
 catch err
  err isa InterruptException && rethrow();report["failed"]=true;report["error"]=sprint(showerror,err,catch_backtrace())
 end
 report["process_seconds"]=time()-ts;writejson(joinpath(out,"report.json"),report)
end
main()
