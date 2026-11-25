# Recompute every QR candidate on all 576 BZ points, including both K corners.
source=read(joinpath(@__DIR__,"..","workflow","solver.jl"),String)
prefix=first(split(source,"println(JSON.json(Dict(\"ready\"=>true)))"))
include_string(Main,prefix,joinpath(@__DIR__,"..","workflow","solver.jl"))
function audit()
 @assert cfg["kmesh"]==[24,24,1]
 K=[findfirst(k->maximum(abs.(data.ks[:,k]-q))<1e-12,axes(data.ks,2)) for q in ([1/3,1/3,0.],[2/3,2/3,0.])]
 @assert all(k->k!==nothing,K)
 K=Int.(K)
 centers=scdm_entanglement.weight_centers(data.E,cfg)
 X=[scdm_entanglement.weighted_adjoint(data.C[k],scdm_entanglement.weights(data.E[k],cfg["scdm_entanglement"],centers[k],cfg["scdm_sigma"]);basis=cfg["scdm_basis"],overlap=data.S[k]) for k in eachindex(data.E)]
 pool=cfg["scdm_column_pool"];nw=cfg["num_wann"]
 K=[findfirst(k->norm(data.ks[:,k]-v)<1e-12,axes(data.ks,2)) for v in ([1/3,1/3,0.],[2/3,2/3,0.])]
 @assert all(k->k!==nothing,K)
 candidates=Any[];sets=Dict{Tuple,Any}()
 for a in eachindex(X)
  cols=pool[Vector(qr(X[a][:,pool],Val(true)).p[1:nw])]
  # Use the ordered columns for exact agreement with the solver; retain set identity.
  vals=[minimum(eigvals(Hermitian(x[:,cols]'*x[:,cols]))) for x in X]
  sv=[minimum(svdvals(x[:,cols]))^2 for x in X]
  @assert maximum(abs.(vals-sv))<1e-12
  m,k=findmin(vals)
  row=Dict("anchor_index"=>a,"anchor_point"=>data.ks[:,a],"columns"=>cols,"min_eigenvalue"=>m,"svd_min_eigenvalue"=>minimum(sv),"worst_k_index"=>k,"worst_k"=>data.ks[:,k],"K_eigenvalues"=>vals[K])
  push!(candidates,row);key=Tuple(sort(cols))
  if !haskey(sets,key) || m>sets[key]["min_eigenvalue"];sets[key]=row;end
 end
 selected=candidates[argmax([r["min_eigenvalue"] for r in candidates])]
 original,_=scdm_entanglement.select_columns([x[:,pool] for x in X],nw)
 @assert selected["columns"]==pool[original["columns"]]
 result=Dict("development_only"=>true,"criterion"=>"max_columns min_k lambda_min(Xi(k)'Xi(k)); Xi=weighted Lowdin eigenstate adjoint restricted to candidate AO columns", "mesh"=>[24,24,1],"points"=>size(data.ks,2),"K_indices"=>K,"K_points"=>[data.ks[:,k] for k in K],"selected"=>selected,"distinct_sets"=>collect(values(sets)),"candidates"=>candidates,"matches_existing_solver"=>true)
 open(ARGS[3],"w") do io;JSON.print(io,result,2);end
end
audit()
