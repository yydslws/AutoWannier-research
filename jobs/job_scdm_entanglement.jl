module job_scdm_entanglement
using LinearAlgebra,JSON,HDF5,Random
import Optim
using ..scdm_entanglement
using ..kmesh
using ..spread_functional
using ..maximally_localized

"""Orient a fixed target subspace with AO Bloch sums in the nonorthogonal S metric."""
function ao_seed_gauge(U,C,S,W)
 size(W)==(size(C,1),size(U,2)) || throw(DimensionMismatch("AO seed dimensions differ"))
 all(isfinite,W) || error("Nonfinite AO seed")
 A=U'*(C'*S*W);f=svd(A)
 minimum(f.S)>1e-10*max(1.,maximum(f.S)) || error("AO seed projection is rank deficient")
 V=U*(f.U*f.Vt)
 return V,minimum(f.S),norm(C*V-W)/max(norm(W),eps())
end

function resolve_frozen_bounds!(config, full_E)
 if get(config,"scdm_frozen",false) && !haskey(config,"scdm_frozen_bounds") && !haskey(config,"scdm_frozen_halfwidth")
  o=get(config,"common_target_offset",get(config,"scdm_exclude_bands",0))
  n=get(config,"common_target_count",config["num_wann"])
  L=minimum(minimum(e[o+1:o+n]) for e in full_E)
  config["scdm_frozen_bounds"]=[L-.1-config["fermi_level"],2.]
 end
end

function prepare(config,H_R,S_R,B,pos,deeph)
 mesh=Int.(config["kmesh"]);ks=kmesh.constructmeshkpts(mesh)
 offset=get(config,"scdm_exclude_bands",0);n=size(first(values(H_R)),1)
 lastband=get(config,"scdm_last_band",n)
 0<=offset<lastband<=n || throw(ArgumentError("Invalid SCDM input band manifold"))
 full_E=Vector{Float64}[];E=Vector{Float64}[];C=Matrix{ComplexF64}[];S=Matrix{ComplexF64}[]
 for k in axes(ks,2)
  h=sum(Matrix(v)*exp(2pi*im*dot(ks[:,k],r)) for (r,v) in H_R)
  s=sum(Matrix(v)*exp(2pi*im*dot(ks[:,k],r)) for (r,v) in S_R)
  f=eigen(Hermitian((h+h')/2),Hermitian((s+s')/2))
  push!(full_E,f.values)
  push!(E,f.values[offset+1:lastband]);push!(C,f.vectors[:,offset+1:lastband]);push!(S,s)
 end
 K=kmesh.get_kpoints(mesh,B,C,S_R,pos;config=config,deeph_dir=deeph)
 return (;E,C,S,K,ks,offset,full_E)
end

function run(config,args,H_R,S_R,B,pos,site_norbits,norbits,spinful;prepared=nothing)
 get(get(config,"methods",Dict()),"scdm_entanglement",false) || error("Explicit SCDM method switch required")
 data=prepared===nothing ? prepare(config,H_R,S_R,B,pos,args["deeph_dir"]) : prepared
 (;E,C,S,K,ks,offset)=data
 resolve_frozen_bounds!(config,data.full_E)
 if get(config,"scdm_frozen",false) && !get(config,"scdm_frozen_clip_to_manifold",false)
  lastband=get(config,"scdm_last_band",length(data.full_E[1]))
  for k in eachindex(E)
   ids=spinful ? first(scdm_entanglement.frozen_indices_soc(data.full_E[k],config;offset=0)) : scdm_entanglement.frozen_indices(data.full_E[k],config;offset=0)
   all(offset .< ids .<=lastband) || error("Frozen states excluded from input manifold at k=$k")
  end
 end
 isdefined(Main,:RunTiming) && Main.RunTiming.phase!("scdm_construction")
 U,audit=scdm_entanglement.construct(E,C,config;overlaps=S,spinful=spinful,site_norbits=site_norbits)
 nw=config["num_wann"];nk=length(U);out=args["scdm_dir"];mkpath(out)
 audit["anchor_point"]=ks[:,audit["selected"]["anchor_index"]]
 seed_audit=nothing
 if haskey(config,"mlwf_initial_ao_file")
  !haskey(config,"mlwf_initial_global_seed") || error("AO seed and random rotation are mutually exclusive")
  W=h5read(config["mlwf_initial_ao_file"],"W_AO_initial")
  size(W)==(size(C[1],1),nw,nk) || throw(DimensionMismatch("AO seed mesh/shape differs"))
  sig=Float64[];res=Float64[];change=0.
  for k in 1:nk
   V,v,r=ao_seed_gauge(U[k],C[k],S[k],W[:,:,k])
   change=max(change,norm(V*V'-U[k]*U[k]'));U[k]=V;push!(sig,v);push!(res,r)
  end
  change<1e-8 || error("AO seed changed target subspace")
  seed_audit=Dict("file"=>config["mlwf_initial_ao_file"],"minimum_projected_singular"=>minimum(sig),"max_relative_AO_residual"=>maximum(res),"subspace_change"=>change,"random_rotation"=>false)
 end
 initial=deepcopy(U);gradient=nothing;omega_initial=spread_functional.get_Omega(K,U;spread_form=get(config,"spread_form","log"))
 backend_audit=Any[]
 mlwf=get(config,"use_MLWF",false);mlwf_seconds=0.;mlwf_iterations_actual=nothing;mlwf_stop_reason=nothing
 if mlwf
  isdefined(Main,:RunTiming) && Main.RunTiming.phase!("mlwf_setup")
  # Square rotations preserve the SCDM subspace; rectangular MLWF would change it.
  KK=[kmesh.KPoint(i,K[i].n_neighbors,[kmesh.Neighbor(nb.k_index,nb.b_vector,nb.weight,U[i]'*nb.overlap*U[nb.k_index]) for nb in K[i].neighbors]) for i in 1:nk]
  gauge=[Matrix{ComplexF64}(I,nw,nw) for _ in 1:nk]
  if haskey(config,"mlwf_initial_global_seed")
   rng_s = MersenneTwister(config["mlwf_initial_global_seed"])
   if spinful
    # Symplectic unitary R in Sp(nw/2) preserving Kramers pairing (block [A -conj(B); B conj(A)])
    np = nw ÷ 2
    A_s = randn(rng_s, ComplexF64, np, np); B_s = randn(rng_s, ComplexF64, np, np)
    M_sp = vcat(hcat(A_s, -conj(B_s)), hcat(B_s, conj(A_s)))
    # Interleave to match (up, down) paired column order
    perm = reduce(vcat, [[i, np + i] for i in 1:np])
    f = svd(M_sp[perm, perm]); gauge = [copy(f.U * f.Vt) for _ in 1:nk]
   else
    f=svd(randn(rng_s,ComplexF64,nw,nw));gauge=[copy(f.U*f.Vt) for _ in 1:nk]
   end
  end
  isdefined(Main,:RunTiming) && Main.RunTiming.phase!("mlwf")
  t=time();gauge,mlwf_result=maximally_localized.optimize_U_on_stiefel_manifold(KK,gauge;maximally_localized.configuration(config;disentangled=true)...,audit=backend_audit,reciprocal_lattice=B,kpoints=ks)
  mlwf_seconds=time()-t
  isdefined(Main,:RunTiming) && Main.RunTiming.phase!("postprocessing")
  mlwf_iterations_actual=Optim.iterations(mlwf_result)
  mlwf_stop_reason=Optim.converged(mlwf_result) ? "optimizer_criterion" : (mlwf_seconds>=get(config,"mlwf_seconds",Inf) ? "time_limit" : (mlwf_iterations_actual>=get(config,"mlwf_iterations",12000) ? "iteration_limit" : "early_stop"))
  G=spread_functional.get_d_Omega_matrix(KK,gauge;spread_form=get(config,"spread_form","log"))
  gradient=maximum(maximum(abs.(g-u*((u'*g+g'*u)/2))) for (g,u) in zip(G,gauge))
  U=[initial[k]*gauge[k] for k in 1:nk]
 end
 final_frozen_error=0.
 if get(config,"scdm_frozen",false)
  for k in 1:nk
   ids_base = spinful ? first(scdm_entanglement.frozen_indices_soc(E[k],config)) : scdm_entanglement.frozen_indices(E[k],config)
   ids=sort!(union(collect(1:get(config,"scdm_frozen_prefix",0)),ids_base))
   F=Matrix{ComplexF64}(I,length(E[k]),length(E[k]))[:,ids]
   final_frozen_error=max(final_frozen_error,norm(F-U[k]*(U[k]'*F)))
  end
  final_frozen_error<=1e-8 || error("MLWF lost exact frozen states")
 end
 maximum(norm(U[k]*U[k]'-initial[k]*initial[k]') for k in 1:nk)<=1e-8 || error("MLWF changed fixed subspace")
 H=cat([U[k]'*Diagonal(E[k])*U[k] for k in 1:nk]...;dims=3)
 isdefined(Main,:RunTiming) && Main.RunTiming.phase!("output_io")
 h5open(joinpath(out,"H_k_wann.h5"),"w") do f;f["H_k_wann"]=H;end
 h5open(joinpath(out,"W_AO.h5"),"w") do f;f["W_AO"]=cat([C[k]*U[k] for k in 1:nk]...;dims=3);end
 h5open(joinpath(out,"U_optimized.h5"),"w") do f;f["U_optimized"]=cat(U...;dims=3);end
 isdefined(Main,:RunTiming) && Main.RunTiming.phase!("endpoint_diagnostics")
 # Near-Ef coverage measures lack of exact retention, separate from interpolated error.
 ef=config["fermi_level"];coverage=[sum(abs2,U[k];dims=2)[:] for k in 1:nk]
 first_target=get(config,"common_target_offset",offset)-offset+1
 target_count=get(config,"common_target_count",nw)
 1<=first_target && first_target+target_count-1<=length(E[1]) || error("Common target outside input bands")
 near=[coverage[k][i] for k in 1:nk for i in first_target:first_target+target_count-1 if abs(E[k][i]-ef)<=2]
 report=Dict("AO_seed"=>seed_audit,"method"=>"scdm_entanglement","spread_form"=>get(config,"spread_form","log"),"scdm"=>audit,"has_frozen_window"=>get(config,"scdm_frozen",false),
  "windows"=>Dict("semicore_bands"=>offset),"MLWF_performed"=>mlwf,"mlwf_backend"=>get(config,"mlwf_backend","native"),"backend_attempts"=>backend_audit,
  "MLWF_projected_gradient_inf"=>gradient,"MLWF_converged"=>mlwf ? gradient<=get(config,"mlwf_g_tol",1e-6) : nothing,
  "MLWF_seconds"=>mlwf_seconds,"MLWF_iterations_actual"=>mlwf_iterations_actual,"MLWF_stop_reason"=>mlwf_stop_reason,"final_frozen_projector_error"=>final_frozen_error,"Omega_initial"=>omega_initial,"Omega"=>spread_functional.get_Omega(K,U;spread_form=get(config,"spread_form","log")),
  "subspace_change_after_MLWF"=>maximum(norm(U[k]*U[k]'-initial[k]*initial[k]') for k in 1:nk),
  "near_Ef_training_projection_min"=>isempty(near) ? nothing : minimum(near),
  "near_Ef_training_not_exact_fraction"=>isempty(near) ? nothing : count(x->1-x>1e-8,near)/length(near),
  "near_Ef_training_projection_mean"=>isempty(near) ? nothing : sum(near)/length(near),
  "orthonormality_error"=>maximum(norm(u'*u-I) for u in U),
  "spinful"=>spinful,
  "frozen_counts_all_even"=>get(audit,"frozen_counts_all_even",true),
  "kramers_trim_max_splitting_meV"=>begin
   if !spinful
    nothing
   else
    max_split = 0.0
    for k in 1:nk
     kv = ks[:, k]
     if all(x -> abs(2x - round(2x)) < 1e-8, kv)
      ev = eigvals(Hermitian(0.5 .* (H[:, :, k] .+ H[:, :, k]')))
      nt = min(target_count, length(ev))
      for m in 1:2:(nt-1)
       max_split = max(max_split, 1000.0 * abs(ev[m+1] - ev[m]))
      end
     end
    end
    max_split
   end
  end)
 isdefined(Main,:RunTiming) && Main.RunTiming.phase!("output_report_io")
 open(f->JSON.print(f,report,2),joinpath(out,"disentangle-report.json"),"w")
 open(f->JSON.print(f,config,2),joinpath(out,"scdm_config.json"),"w")
 return report
end
end
