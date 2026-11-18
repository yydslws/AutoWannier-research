# Scheduler/orchestration only: frozen E/V/K and unmodified fixed numerical kernels.
using LinearAlgebra, SparseArrays, Serialization, JSON, JLD, HDF5, Optim
source, prepared, cfgpath, out = ARGS
include(joinpath(source,"kmesh.jl"))
include(joinpath(source,"spread_functional.jl"))
include(joinpath(source,"maximally_localized.jl"))
BLAS.set_num_threads(1)
cfg=JSON.parsefile(cfgpath);mkpath(out)
E,V,K=deserialize(prepared)
pack(u)=cat(u...;dims=3)
grad(u)=maximum(maximum(abs.(g-q*((q'*g+g'*q)/2))) for (g,q) in zip(spread_functional.get_d_Omega_matrix(K,u),u))
cpu()=ccall(:clock,Clong,())/1e6
p=joinpath(out,"progress.json"); checkpoint=joinpath(out,"U_optimized.h5")
r=isfile(p) ? JSON.parsefile(p) : Dict{String,Any}("solve_cpu"=>0.,"iterations"=>0,"attempts"=>Any[])
U=if isfile(checkpoint)
 a=h5read(checkpoint,"U_optimized");[Matrix(a[:,:,k]) for k in axes(a,3)]
else
 spread_functional.gen_initial_guess_U(E,V,cfg,reshape(Int.(cfg["chosen_orbitals"]),:,1))
end
r["Omega_initial"]=get(r,"Omega_initial",spread_functional.get_Omega(K,U))
start=time()
while grad(U)>1e-5 && r["solve_cpu"]<9900 && time()-start<2800
 ENV["AW_SECONDS"]=string(min(9900-r["solve_cpu"],2800-(time()-start)))
 t=cpu()
 global U,res=maximally_localized.optimize_U_on_stiefel_manifold(K,U)
 r["solve_cpu"]+=cpu()-t;r["iterations"]+=Optim.iterations(res)
 push!(r["attempts"],Dict("iterations"=>Optim.iterations(res),"stop"=>string(res)))
 Optim.iterations(res)==0 && break
end
r["Omega"]=spread_functional.get_Omega(K,U);r["gradient_inf"]=grad(U)
r["state"]=r["gradient_inf"]<=1e-5 ? "converged" : r["solve_cpu"]>=9900 ? "budget_exhausted" : "budget_pending"
r["baseline"]="fixed";r["chosen_orbitals"]=cfg["chosen_orbitals"];r["unitarity_error"]=maximum(norm(q'*q-I) for q in U)
for (name,a) in [("U_optimized",pack(U)),("H_k_wann",pack([q'*Diagonal(e)*q for (q,e) in zip(U,E)])),("S_k_wann",pack([q'*q for q in U]))]
 h5open(joinpath(out,name*".h5"),"w") do f;f[name]=a;end
end
open(f->JSON.print(f,r,2),p,"w")
open(f->JSON.print(f,cfg,2),joinpath(out,"scdm_config.json"),"w")
println(JSON.json(r))
