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


groups=JSON.parsefile(joinpath(D,"vortex-loops.json"));output=Any[]
for group in groups
 seed=group["seed"];wf=group["wf"];U=readU(joinpath(SOURCE,"runs","ZrS2-B16",string(seed)))
 a,b=group["problem_link"];problem=only([nb for nb in K[a].neighbors if nb.k_index==b]);bvec=problem.b_vector
 values=ComplexF64[]
 for i in 1:nk
  nb=only([nb for nb in K[i].neighbors if norm(nb.b_vector-bvec)<1e-10]);push!(values,(U[i]'*nb.overlap*U[nb.k_index])[wf,wf])
 end
 rows=Any[]
 for loop in group["loops"]
  ids=Int.(loop["indices"]);zs=values[ids];phases=angle.(zs)
  differences=[angle(zs[mod1(i+1,length(zs))]*conj(zs[i])) for i in eachindex(zs)]
  total=sum(differences);winding=round(Int,total/(2pi))
  push!(rows,Dict("kind"=>loop["kind"],"indices"=>ids,"k"=>loop["k"],"fixed_b"=>bvec,"field_values"=>[Dict("real"=>real(z),"imag"=>imag(z)) for z in zs],"field_abs"=>abs.(zs),"field_phases"=>phases,"wrapped_phase_differences"=>differences,"sum_rad"=>total,"winding"=>winding,"integer_residual"=>total/(2pi)-winding,"min_abs_on_loop"=>minimum(abs.(zs)),"max_abs_wrapped_difference"=>maximum(abs.(differences))))
 end
 push!(output,Dict("seed"=>seed,"wf"=>wf,"fixed_b"=>bvec,"problem_link"=>group["problem_link"],"loops"=>rows,"definition"=>"Fixed b scalar field f(k)=Nnn(k,b); sum Arg[f(k_next) conj(f(k))]/2pi around CCW loop; gauge-dependent discrete field winding, without interpolation at enclosed zero."))
end
writejson(joinpath(D,"scalar-winding.json"),output)
