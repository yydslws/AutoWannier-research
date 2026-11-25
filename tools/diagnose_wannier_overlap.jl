# Reconstruct precisely the training overlap used by the solver; no spectral references.
# Reuse its preparation prefix, without entering its request loop.
source=read(joinpath(@__DIR__,"..","workflow","solver.jl"),String)
prefix=first(split(source,"println(JSON.json(Dict(\"ready\"=>true)))"))
include_string(Main,prefix,joinpath(@__DIR__,"..","workflow","solver.jl"))
function diagnose(folder)
 raw=h5read(joinpath(folder,"U_optimized.h5"),"U_optimized")
 U=[Matrix{ComplexF64}(raw[:,:,i]) for i in axes(raw,3)]
 values=Float64[];best=(Inf,0,0,0)
 for k in eachindex(U), (j,nb) in enumerate(data.K[k].neighbors)
  d=abs.(diag(U[k]'*nb.overlap*U[nb.k_index]))
  append!(values,d)
  v,n=findmin(d)
  if v<best[1];best=(v,k,j,n);end
 end
 sort!(values)
 output=Dict("model"=>folder,"minimum_abs_Mnn"=>best[1],"k_index_1based"=>best[2],"neighbor_1based"=>best[3],"wannier_1based"=>best[4],
  "count"=>length(values),"p01"=>values[max(1,ceil(Int,.01*length(values)))],"median"=>values[ceil(Int,.5*length(values))],
  "Omega_recomputed"=>spread_functional.get_Omega(data.K,U;spread_form=cfg["spread_form"]))
 println(JSON.json(output))
end

for folder in ARGS[3:end]
 diagnose(folder)
end
