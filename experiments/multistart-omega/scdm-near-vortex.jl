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
for (seed,wf) in [(2026112001,2),(2026112002,6),(2026112004,4)]
 source=joinpath(SOURCE,"runs","ZrS2-B16",string(seed));U=readU(source);W=h5read(joinpath(source,"W_AO.h5"),"W_AO")
 maximum(norm(C[k]*U[k]-W[:,:,k]) for k in 1:nk)<1e-8 || error("Basis mismatch")
 link=Dict{Tuple{Int,Int},Any}()
 for i in 1:nk,nb in K[i].neighbors
  j=nb.k_index;z=(U[i]'*nb.overlap*U[j])[wf,wf]
  link[(i,j)]=Dict("N"=>z,"b"=>nb.b_vector,"phase"=>angle(z),"abs_Nnn"=>abs(z))
 end
 worst=argmin(Dict(key=>v["abs_Nnn"] for (key,v) in link));a,b=worst
 near=Set([a,b]);union!(near,[nb.k_index for nb in K[a].neighbors]);union!(near,[nb.k_index for nb in K[b].neighbors])
 triangles=Any[];seen=Set{Tuple{Int,Int,Int}}()
 function looprecord(ids,kind)
  edges=[link[(ids[i],ids[mod1(i+1,length(ids))])] for i in eachindex(ids)]
  sumphase=sum(e["phase"] for e in edges);holonomy=angle(prod(cis(e["phase"]) for e in edges));integer=round(Int,(sumphase-holonomy)/(2pi))
  Dict("kind"=>kind,"indices"=>ids,"k"=>[collect(ks[:,i]) for i in ids],"edge_phases"=>[e["phase"] for e in edges],"edge_abs_Nnn"=>[e["abs_Nnn"] for e in edges],"b_vectors"=>[e["b"] for e in edges],"closure_error"=>norm(sum(e["b"] for e in edges)),"phase_sum_rad"=>sumphase,"phase_sum_over_2pi"=>sumphase/(2pi),"Wilson_principal_phase_rad"=>holonomy,"integer_branch"=>integer,"integer_residual"=>(sumphase-holonomy)/(2pi)-integer,"min_abs_Nnn"=>minimum(e["abs_Nnn"] for e in edges))
 end
 for i in sort!(collect(near)),nb in K[i].neighbors,nc in K[nb.k_index].neighbors
  j=nb.k_index;l=nc.k_index;l in near || continue;haskey(link,(l,i)) || continue
  key=Tuple(sort([i,j,l]));key in seen && continue
  b1=link[(i,j)]["b"];b2=link[(j,l)]["b"];b3=link[(l,i)]["b"]
  norm(b1+b2+b3)<1e-8 || continue
  ids=b1[1]*b2[2]-b1[2]*b2[1]>0 ? [i,j,l] : [i,l,j]
  push!(seen,key);kind=(a in ids && b in ids) ? "adjacent_problem_link" : "one_ring_triangle"
  push!(triangles,looprecord(ids,kind))
 end
 for center in [a,b]
  neighbors=sort(K[center].neighbors,by=nb->atan(nb.b_vector[2],nb.b_vector[1]));ids=[nb.k_index for nb in neighbors]
  all(haskey(link,(ids[i],ids[mod1(i+1,length(ids))])) for i in eachindex(ids)) || error("Broken hexagon")
  push!(triangles,merge(looprecord(ids,"hexagon_around_endpoint"),Dict("center"=>center)))
 end
 push!(results,Dict("seed"=>seed,"wf"=>wf,"problem_link"=>[a,b],"problem_k"=>[collect(ks[:,a]),collect(ks[:,b])],"loops"=>triangles,"orientation"=>"counterclockwise in Cartesian reciprocal plane","definition"=>"sum principal arg(Nnn) on directed loop; Wilson phase is principal arg(product); branch integer=(sum-Wilson phase)/2pi. Integer is gauge/branch dependent, not by itself a topological vortex."))
end
writejson(joinpath(D,"vortex-loops.json"),results)
