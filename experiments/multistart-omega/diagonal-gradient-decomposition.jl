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

results=Any[]
for seed in reg["seeds"]
 source=joinpath(SOURCE,"runs",material*"-B16",string(seed));U=readU(source)
 KK=[kmesh.KPoint(i,K[i].n_neighbors,[kmesh.Neighbor(nb.k_index,nb.b_vector,nb.weight,U[i]'*nb.overlap*U[nb.k_index]) for nb in K[i].neighbors]) for i in 1:nk]
 identity=[Matrix{ComplexF64}(I,nw,nw) for _ in 1:nk]
 means=[zeros(Float64,length(KK[1].neighbors[1].b_vector)) for _ in 1:nw]
 for i in 1:nk,nb in KK[i].neighbors,w in 1:nw
  means[w].-=nb.weight*angle(nb.overlap[w,w])*nb.b_vector/nk
 end
 near=[zeros(ComplexF64,nw,nw) for _ in 1:nk];rest=deepcopy(near)
 for i in 1:nk,nb in KK[i].neighbors,w in 1:nw
  j=nb.k_index;N=nb.overlap;d=N[w,w]
  coeff=nb.weight*(-conj(d)-im*(angle(d)+dot(means[w],nb.b_vector))/d)
  G=abs(d)<1e-6 ? near : rest
  G[i][:,w].+=coeff*N[:,w]*(2/nk);G[j][:,w].+=conj(coeff)*(N')[:,w]*(2/nk)
 end
 expected=spread_functional.get_d_Omega_matrix(KK,identity)
 residual=maximum(norm(near[i]+rest[i]-expected[i]) for i in 1:nk)
 residual<1e-6 || error("Derivative decomposition mismatch")
 proj(G)=[(g-g')/2 for g in G]
 pn=proj(near);pr=proj(rest);pf=proj(expected)
 infnorm(G)=maximum(maximum(abs,g) for g in G)
 fronorm(G)=sqrt(sum(sum(abs2,g) for g in G))
 push!(results,Dict("material"=>material,"seed"=>seed,"threshold"=>1e-6,"full_projected_gradient_inf"=>infnorm(pf),"nearzero_projected_gradient_inf"=>infnorm(pn),"other_projected_gradient_inf"=>infnorm(pr),"full_projected_gradient_Fro"=>fronorm(pf),"nearzero_projected_gradient_Fro"=>fronorm(pn),"other_projected_gradient_Fro"=>fronorm(pr),"Euclidean_gradient_reconstruction_error"=>residual))
end
writejson(joinpath(D,material*"-gradient-decomposition.json"),results)
