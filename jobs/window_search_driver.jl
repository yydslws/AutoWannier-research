# Included inside job_disentangle; no input files or reference data are modified.
function search_windows(config,solve,active,frozen,windows,E,P,nw,mesh,ks,H_R,S_R,out)
 seed=get(config,"window_search_seed",202611083)
 function sample_points(key,count,offset)
  if haskey(config,key)
   pts=hcat((Float64.(q) for q in config[key])...)
   size(pts,1)==3 && size(pts,2)>0 && all(isfinite,pts) || throw(ArgumentError("Invalid k points: "*key))
   return pts
  end
  count>0 || throw(ArgumentError("Random k-point count must be positive"))
  pts=rand(MersenneTwister(seed+offset),3,count)
  for d in 1:3;mesh[d]==1 && (pts[d,:].=0);end
  return pts
 end
 train=sample_points("window_search_train_kpoints",get(config,"window_search_train_points",100),1)
 defer_test=get(config,"window_search_defer_test",false)
 test=defer_test ? zeros(3,0) : sample_points("window_search_test_kpoints",get(config,"window_search_test_points",200),2)
 any(maximum(abs.((train[:,i]-test[:,j]).-round.(train[:,i]-test[:,j])))<1e-10 for i in axes(train,2),j in axes(test,2)) && throw(ArgumentError("Training and test k points overlap"))
 function reference(points)
  energies=zeros(nw,size(points,2));offset=windows["semicore_bands"]
  for q in axes(points,2)
   h=sum(Matrix(v)*exp(2pi*im*dot(points[:,q],r)) for (r,v) in H_R)
   ss=sum(Matrix(v)*exp(2pi*im*dot(points[:,q],r)) for (r,v) in S_R)
   energies[:,q]=eigvals(Hermitian((h+h')/2),Hermitian((ss+ss')/2))[offset+1:offset+nw]
  end
  return energies
 end
 trainref=reference(train);weights=window_search.interpolation_weights(mesh,ks,train)
 objective=get(config,"window_search_objective","eta2")
 objective in ("eta2","common_target_rms") || throw(ArgumentError("Unknown window search objective"))
 if objective=="common_target_rms"
  windows["semicore_bands"]==config["registered_model_offset"] || throw(ArgumentError("Unregistered semicore mapping"))
 end
 cut=get(config,"window_search_energy_cut",windows["energy_reference_eV"]+2.)
 baseline=[2.,windows["outer"][2]-windows["energy_reference_eV"],.01]
 numerical=Any[];default_solution=nothing
 function evaluate(theta,is_default)
  masks=is_default ? (active,frozen,windows) : window_search.candidate_windows(E,P,nw,windows,theta)
  if masks===nothing;push!(numerical,Dict("valid"=>false,"reason"=>"infeasible_windows"));return Inf,nothing;end
  result=try
   solve(masks...)
  catch ex
   get(config,"window_search_continue_on_failure",false) || rethrow()
   push!(numerical,Dict("valid"=>false,"reason"=>sprint(showerror,ex)))
   # Finite default sentinel keeps the legacy optimizer contract; never exports a model.
   return is_default ? 1e100 : Inf,nothing
  end
  is_default && (default_solution=result)
  eta_start=time()
  prediction=window_search.predict(result.H,weights)
  train_eta=window_search.eta2(trainref,prediction,cut)
  mask=abs.(trainref.-config["fermi_level"]).<=2.
  any(mask) || error("No training energies within Ef +/-2 eV")
  train_max=1000maximum(abs.(trainref.-prediction)[mask])
  loss=train_eta
  common=nothing;guard_ok=true
  if objective=="common_target_rms"
   common=window_search.common_target_errors(trainref,prediction,windows["semicore_bands"],
     config["common_target_offset"],config["common_target_count"],config["fermi_level"])
   guard_ok=common.near_rms<=config["near_guard_meV"]
   loss=guard_ok ? common.all_rms : (is_default ? 1e100 : Inf)
  end
  eta_seconds=time()-eta_start
  push!(numerical,Dict("eta2_seconds"=>eta_seconds,"train_eta2_meV"=>train_eta,"train_max_error_meV"=>train_max,"train_objective_meV"=>isfinite(loss) ? loss : nothing,"near_guard_satisfied"=>guard_ok,"common_target_RMS_meV"=>common===nothing ? nothing : common.all_rms,"common_target_near_RMS_meV"=>common===nothing ? nothing : common.near_rms,"valid"=>true,"smv_residual"=>result.diagnostics["projector_residual"],"gradient_inf"=>(get(config,"use_MLWF",true) ? result.gradient : nothing),"MLWF_performed"=>get(config,"use_MLWF",true),
   "converged_within_10x"=>result.diagnostics["projector_residual"]<=10*get(config,"disentangle_tol",1e-7) && (!get(config,"use_MLWF",true) || result.gradient<=10*get(config,"mlwf_g_tol",1e-6))))
  return loss,guard_ok ? result : nothing
 end
 method=get(config,"window_search","random")
 optimizer=method=="de" ? window_search.optimize : window_search.random_optimize
 chosen,theta,history=optimizer(evaluate,baseline;
  evaluations=get(config,"window_search_evaluations",40),seed=seed,population=get(config,"window_search_population",10),
  bounds=get(config,"window_search_bounds",[[-1.,6.],[0.,25.],[-3.,-1.]]),
  initial_parameters=get(config,"window_search_initial_parameters",[]),
  max_seconds=get(config,"window_search_max_seconds",Inf),
  progress=h->open(f->JSON.print(f,Dict("history"=>h,"numerical_diagnostics"=>numerical,"test_used_for_selection"=>false),2),joinpath(out,"window-search-progress.json"),"w"))
 chosen===nothing && error("No successful window candidate; see window-search-progress.json")
 # Only after training selection, compute held-out references and both test metrics.
 testref=defer_test ? nothing : reference(test);testweights=defer_test ? nothing : window_search.interpolation_weights(mesh,ks,test)
 report=Dict("objective"=>get(config,"window_search_objective","eta2"),"loss_fields_note"=>"history train_eta2 fields contain the selected training objective; numerical_diagnostics contain separate eta2 and max", "method"=>method,"evaluations"=>length(history),"best_theta"=>theta,
  "parameter_order"=>["frozen_upper_relative_eV","outer_upper_relative_eV","p_min"],"default_theta"=>baseline,
  "default_train_eta2_meV"=>history[1]["train_eta2_meV"],"best_train_eta2_meV"=>history[end]["best_train_eta2_meV"],
  "test_deferred"=>defer_test,
  "default_test_eta2_meV"=>((defer_test || default_solution===nothing) ? nothing : window_search.eta2(testref,window_search.predict(default_solution.H,testweights),cut)),
  "best_test_eta2_meV"=>(defer_test ? nothing : window_search.eta2(testref,window_search.predict(chosen.H,testweights),cut)),
  "energy_cut_eV"=>cut,"seed"=>seed,"train_kpoints"=>[train[:,i] for i in axes(train,2)],"test_kpoints"=>[test[:,i] for i in axes(test,2)],
  "test_used_for_selection"=>false,"history"=>history,"numerical_diagnostics"=>numerical)
 open(f->JSON.print(f,report,2),joinpath(out,"window-search.json"),"w")
 open(joinpath(out,"window-search-curve.csv"),"w") do io
  println(io,"evaluation,train_eta2_meV,best_train_eta2_meV")
  for h in history;println(io,join([h["evaluation"],something(h["train_eta2_meV"],""),h["best_train_eta2_meV"]],","));end
 end
 values=[h["best_train_eta2_meV"] for h in history];lo=minimum(values);hi=maximum(values);scale=max(hi-lo,1e-12)
 points=join(["$(50+480*(i-1)/max(1,length(values)-1)),$(260-210*(v-lo)/scale)" for (i,v) in enumerate(values)]," ")
 open(joinpath(out,"window-search-curve.svg"),"w") do io
  write(io,"""<svg xmlns="http://www.w3.org/2000/svg" width="600" height="320"><rect width="600" height="320" fill="white"/><text x="30" y="25">Best training eta2 (meV): $(round(hi;digits=5)) to $(round(lo;digits=5))</text><path d="M50 45 V270 H550" fill="none" stroke="black"/><polyline points="$points" fill="none" stroke="blue" stroke-width="2"/><text x="220" y="305">Evaluations: 1 to $(length(values))</text></svg>""")
 end
 return chosen,report
end
