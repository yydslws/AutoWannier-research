module job_disentangle
using LinearAlgebra,DelimitedFiles,HDF5,JSON,SparseArrays,Optim,Random
using SHA
using ..window_search
include("window_search_driver.jl")
using ..kmesh
using ..disentangle
include("../reference_transport.jl")
include("../methods/reference_io.jl")
using ..maximally_localized
using ..spread_functional
"""B2 automatic full-valence target. Explicit target_orbitals overrides radial defaults.
Mo uses 5s (second radial) + first d; nonmetals first s+p. Extend species map for other systems.
"""
function targets(config,deeph_dir;spinful=false)
 haskey(config,"target_orbitals") && return Int.(config["target_orbitals"])
 types=[parse.(Int,split(l)) for l in readlines(joinpath(deeph_dir,"orbital_types.dat"))]
 atoms=vec(Int.(readdlm(joinpath(deeph_dir,"element.dat"))));out=Int[];start=1
 for (z,tt) in zip(atoms,types)
  seen=Dict{Int,Int}()
  atom_start=start; local_target=Int[]
  for l in tt
   radial=get(seen,l,0);want=(z==42 && l==0) ? 1 : 0
   if l in (z in (42,74) ? (0,2) : (0,1)) && radial==want;append!(local_target,start:start+2l);end
   seen[l]=radial+1;start+=2l+1
  end
  append!(out,local_target)
  if spinful
   n=sum(2l+1 for l in tt);append!(out,local_target.+n);start+=n
  end
 end
 return out
end
function run(config,args,H_R,S_R,B,pos,site_norbits,norbits,spinful)
 haskey(config,"window_search_mesh") && throw(ArgumentError("window_search_mesh (coarse-grid window search) was removed: the coarse winner is not the formal-grid winner (experiments/window-search). Search runs on kmesh."))
 mlwf_options=maximally_localized.configuration(config;disentangled=true)
 smv_options=maximally_localized.disentangle_configuration(config)
 init_gauge=mlwf_options.init_gauge
 init_gauge in ("single","multistart") || throw(ArgumentError("init_gauge must be single or multistart"))
 started=time();timings=Dict{String,Any}("evaluations"=>Any[])
 function record_timing()
  timings["elapsed_seconds"]=time()-started
  mkpath(args["scdm_dir"])
  open(f->JSON.print(f,timings,2),joinpath(args["scdm_dir"],"phase-timings.json"),"w")
 end
 phase=time()
 config=merge(config,Dict("spinful"=>spinful))
 deeph=args["deeph_dir"];out=args["scdm_dir"];mkpath(out);mesh=Int.(config["kmesh"]);ks=kmesh.constructmeshkpts(mesh);nk=size(ks,2)
 target=targets(config,deeph;spinful=spinful);nw=length(target);
 0<nw<=norbits && length(unique(target))==nw && all(1 .<=target.<=norbits) || error("Invalid target orbital indices");get(config,"num_wann",nw)==nw || error("num_wann differs from target orbitals")
 E=zeros(norbits,nk);P=zeros(norbits,nk);V=Matrix{ComplexF64}[];initial=Matrix{ComplexF64}[];seed_metric=Matrix{ComplexF64}[]
 for k in 1:nk
  H=sum(Matrix(h)*exp(2pi*im*dot(ks[:,k],r)) for (r,h) in H_R);S=sum(Matrix(s)*exp(2pi*im*dot(ks[:,k],r)) for (r,s) in S_R)
  F=eigen(Hermitian((H+H')/2),Hermitian((S+S')/2));c=sqrt(Hermitian((S+S')/2))*F.vectors;a=Matrix(c[target,:]')
  E[:,k]=F.values;P[:,k]=vec(sum(abs2,a;dims=2));push!(V,F.vectors);push!(initial,a)
  get(get(config,"methods",Dict()),"scdm_seed_smv",false) && push!(seed_metric,S)
 end
 timings["diagonalization_seconds"]=time()-phase;record_timing()
 # OpenMX PBE19 semicore counts: Mo4s/4p=4 bands; Te4d=5 per atom.
 atoms=vec(Int.(readdlm(joinpath(deeph,"element.dat"))));ncore=get(config,"semicore_min_bands",(1+spinful)*sum(get(Dict(42=>4,74=>3,52=>5),z,0) for z in atoms))
 active,frozen,P,windows=automatic_windows(E,P,config["fermi_level"],nw;semicore_min_bands=ncore,spinful=spinful)
 if haskey(config,"window_parameters")
  masks=window_search.candidate_windows(E,P,nw,windows,Float64.(config["window_parameters"]))
  masks===nothing && error("Fixed window is infeasible on this mesh; coarse success cannot substitute fine verification")
  active,frozen,windows=masks
 end
 if haskey(config,"transferred_window_path")
  relative=JSON.parsefile(config["transferred_window_path"])
  fixed=reference_transport.transfer_window(relative,config["fermi_level"])
  active,frozen,removed=reference_transport.fixed_masks(E,P,nw,fixed;spinful=spinful)
  windows=merge(windows,fixed,Dict("capacity_removed_1based"=>removed,"window_source"=>config["transferred_window_path"]))
 end
 seed_audit=nothing
 if get(get(config,"methods",Dict()),"scdm_seed_smv",false)
  spinful && error("SCDM-seeded SMV currently supports nonSOC only")
  seed_path=config["scdm_seed_ao_path"]
  isfile(seed_path) || error("Missing SCDM AO seed")
  checksum=bytes2hex(sha256(read(seed_path)))
  checksum==config["scdm_seed_ao_sha256"] || error("SCDM seed source changed")
  W=h5read(seed_path,"W_AO");size(W,2)==nw || error("SCDM seed Wannier dimension differs")
  initial,seed_audit=disentangle.scdm_initial(V,seed_metric,W)
  seed_audit["source_sha256"]=checksum
 end
 floor=windows["semicore_boundary_eV"]
 for k in 1:nk;initial[k][E[:,k].<=floor,:].=0;end
 phase=time()
 K=kmesh.get_kpoints(mesh,B,V,S_R,pos;config=config,deeph_dir=deeph)
 timings["overlap_seconds"]=time()-phase
 timings["overlap_mode"]=get(config,"overlap_mode","midpoint")
 timings["exact_integral_seconds"]=get(config,"overlap_mode","midpoint")=="exact" ? "included in overlap_seconds; see exact cache .json" : 0.
 record_timing()
 function solve(active,frozen,windows)
 evaluation=Dict{String,Any}()
 if seed_audit!==nothing
  constrained=[constrained_guess(initial[k],active[:,k],frozen[:,k],nw) for k in 1:nk]
  evaluation["seed_constraint_projector_distance"]=maximum(disentangle.projector_distance(constrained[k],initial[k]) for k in 1:nk)
 end
 push!(timings["evaluations"],evaluation);phase=time()
 if get(get(config,"methods",Dict()),"project_to_reference",false)
  reference,cross=reference_inputs(config,nk)
  p1_options=maximally_localized.disentangle_configuration(config;reference=true)
  U,diagnostics=reference_transport.p1(K,V,reference,cross,active,frozen,nw;tol=p1_options.tol,seconds=p1_options.seconds)
 else
 U,diagnostics=smv(K,initial,active,frozen,nw;smv_options...)
 end
 evaluation["SMV_seconds"]=time()-phase;record_timing();phase=time()
 KK=[kmesh.KPoint(i,K[i].n_neighbors,[kmesh.Neighbor(nb.k_index,nb.b_vector,nb.weight,U[i]'*nb.overlap*U[nb.k_index]) for nb in K[i].neighbors]) for i in 1:nk]
 gauge=[Matrix{ComplexF64}(I,nw,nw) for _ in 1:nk]
 if haskey(config,"mlwf_initial_global_seed")
  rng=MersenneTwister(Int(config["mlwf_initial_global_seed"]));f=svd(randn(rng,ComplexF64,nw,nw));q=f.U*f.Vt
  gauge=[u*q for u in gauge]
 end
 if haskey(config,"mlwf_initial_ao_path")
  spinful || error("Spin lifted initialization requires SOC")
  w=h5read(config["mlwf_initial_ao_path"],"W_AO")
  size(w,3)==nk && 2size(w,2)==nw || error("Spin lift mesh/target mismatch")
  counts=Int.(site_norbits).÷2;sum(counts)==size(w,1) || error("Spin lift AO basis mismatch")
  ss=[sum(Matrix(v)*exp(2pi*im*dot(ks[:,k],rr)) for (rr,v) in S_R) for k in 1:nk]
  gauge=disentangle.spinor_rules.lifted_gauge([V[k]*U[k] for k in 1:nk],ss,w,counts)
  evaluation["initialization"]="nonSOC converged MLWF tensor spin, AO-metric projection and polar"
 end
 omega_initial=spread_functional.get_Omega(KK,gauge;spread_form=get(config,"spread_form","standard"));optimizer_converged=nothing
 if get(config,"use_MLWF",true)
  backend_audit=Any[];res=nothing
  evaluation["backend_attempts"]=backend_audit
  try
  gauge,res=maximally_localized.optimize_U_on_stiefel_manifold(KK,gauge;mlwf_options...,audit=backend_audit,reciprocal_lattice=B,kpoints=ks)
  finally
   record_timing()
  end
  optimizer_converged=Optim.converged(res)
  # Optional continuation uses the same optimizer/objective and preserves its gauge.
  for restart in 1:(init_gauge=="single" && mlwf_options.backend=="native" ? get(config,"mlwf_restarts",0) : 0)
   gg=spread_functional.get_d_Omega_matrix(KK,gauge;spread_form=get(config,"spread_form","standard"))
   gn=maximum(maximum(abs.(g-u*((u'*g+g'*u)/2))) for (g,u) in zip(gg,gauge))
   gn<=mlwf_options.g_tol && break
   remaining=mlwf_options.seconds-(time()-phase)
   remaining<=0 && break
   gauge,res=maximally_localized.optimize_U_on_stiefel_manifold(KK,gauge;iterations=mlwf_options.iterations,g_tol=mlwf_options.g_tol,f_tol=0.,seconds=remaining,spread_form=mlwf_options.spread_form)
   optimizer_converged=Optim.converged(res)
  end
 end
 evaluation["MLWF_seconds"]=time()-phase;record_timing();phase=time()
 if get(get(config,"methods",Dict()),"align_to_reference_gauge",false)
  reference,cross=reference_inputs(config,nk)
  target=[V[k]*U[k]*gauge[k] for k in 1:nk]
  for k in 1:nk
   f=svd(reference[k]'*cross[k]*target[k]);gauge[k]=gauge[k]*(f.U*f.Vt)'
  end
 end
 final=[U[k]*gauge[k] for k in 1:nk];H=cat([final[k]'*Diagonal(E[:,k])*final[k] for k in 1:nk]...;dims=3)
 G=spread_functional.get_d_Omega_matrix(KK,gauge;spread_form=get(config,"spread_form","standard"))
 gradient=maximum(maximum(abs.(g-u*((u'*g+g'*u)/2))) for (g,u) in zip(G,gauge))
 freeze_error=maximum(norm((I-final[k]*final[k]')[:,findall(frozen[:,k])]) for k in 1:nk)
 evaluation["export_diagnostics_seconds"]=time()-phase;record_timing()
 return (;H,final,KK,gauge,diagnostics,omega_initial,optimizer_converged,gradient,freeze_error,active,frozen,windows)
 end
 mode=get(config,"window_search","default")
 mode in ("default","random","de") || throw(ArgumentError("window_search must be default, random or de"))
 chosen,search_report=mode=="default" ? (solve(active,frozen,windows),nothing) : search_windows(config,solve,active,frozen,windows,E,P,nw,mesh,ks,H_R,S_R,out)
 (;H,final,KK,gauge,diagnostics,omega_initial,optimizer_converged,gradient,freeze_error,active,frozen,windows)=chosen
 h5open(joinpath(out,"H_k_wann.h5"),"w") do f;f["H_k_wann"]=H;end
 h5open(joinpath(out,"S_k_wann.h5"),"w") do f;f["S_k_wann"]=repeat(reshape(Matrix{ComplexF64}(I,nw,nw),nw,nw,1),1,1,nk);end
 h5open(joinpath(out,"W_AO.h5"),"w") do f;f["W_AO"]=cat([V[k]*final[k] for k in 1:nk]...;dims=3);end
 h5open(joinpath(out,"U_optimized.h5"),"w") do f;f["U_optimized"]=cat(final...;dims=3);end
 report=Dict("scdm_seed"=>seed_audit,"active_mask_sha256"=>bytes2hex(sha256(vec(UInt8.(active)))),"frozen_mask_sha256"=>bytes2hex(sha256(vec(UInt8.(frozen)))),"MLWF_performed"=>get(config,"use_MLWF",true),"init_gauge"=>init_gauge,"mlwf_backend"=>mlwf_options.backend,"spread_form"=>mlwf_options.spread_form,"MLWF_projected_gradient_inf"=>gradient,"MLWF_converged"=>gradient<mlwf_options.g_tol,"optimizer_converged"=>optimizer_converged,"Omega_initial"=>omega_initial,"freeze_projector_error"=>freeze_error,"active_1based"=>[findall(active[:,k]) for k in 1:nk],"frozen_1based"=>[findall(frozen[:,k]) for k in 1:nk],"method"=>(get(get(config,"methods",Dict()),"project_to_reference",false) ? "P1" : "B2"),"window_search"=>mode,"window_search_result"=>search_report,"target_orbitals"=>target,"windows"=>windows,"disentangle"=>diagnostics,"Omega"=>spread_functional.get_Omega(KK,gauge;spread_form=get(config,"spread_form","standard")),"overlap_mode"=>get(config,"overlap_mode","midpoint"))
 open(f->JSON.print(f,reference_transport.relative_window(windows,config["fermi_level"]),2),joinpath(out,"relative-window.json"),"w")
 open(f->JSON.print(f,report,2),joinpath(out,"disentangle-report.json"),"w")
end
end
