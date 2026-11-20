using LinearAlgebra,SparseArrays,JSON,HDF5,JLD,DelimitedFiles
const D=@__DIR__;const ROOT=joinpath(D,"code")
for f in ["scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","jobs/job_scdm_entanglement.jl"];include(joinpath(ROOT,f));end
reg=JSON.parsefile(joinpath(D,"registration.json"));result=Dict()
for m in ["MoS2","MoTe2"],mesh in [12,16]
 meta=reg["materials"][m];pre=meta["inputs"];cfg=meta["grids"][string(mesh)]["B"]
 H=load(joinpath(pre,"sparse_matrix.jld"),"H_R");S=load(joinpath(pre,"sparse_matrix.jld"),"S_R")
 types=[parse.(Int,split(line)) for line in readlines(joinpath(pre,"orbital_types.dat"))];counts=[sum(2 .*t.+1) for t in types];pos=scdm_utils.build_orbital_positions(readdlm(joinpath(pre,"site_positions.dat")),counts);B=readdlm(joinpath(pre,"rlat.dat"))
 data=job_scdm_entanglement.prepare(cfg,H,S,B,pos,pre);E=data.E;C=data.C;ef=cfg["fermi_level"];nw=cfg["num_wann"]
 X=[scdm_entanglement.weighted_adjoint(C[k],scdm_entanglement.weights(E[k],cfg["scdm_entanglement"],cfg["scdm_mu"],cfg["scdm_sigma"]);basis="lowdin",overlap=data.S[k]) for k in eachindex(E)]
 pool=cfg["scdm_column_pool"];sel,_=scdm_entanglement.select_columns([x[:,pool] for x in X],nw;anchor=cfg["scdm_anchor"]);cols=pool[sel["columns"]];bad=[];mins=Float64[];deficiency=Int[]
 for k in eachindex(E)
  A=X[k][:,cols];fac=svd(A);U0=fac.U*fac.Vt;w=scdm_entanglement.weights(E[k],cfg["scdm_entanglement"],cfg["scdm_mu"],cfg["scdm_sigma"])
  frozen0=scdm_entanglement.frozen_indices(E[k],ef,cfg["scdm_frozen_bounds"])
  F=Matrix{ComplexF64}(I,length(E[k]),length(E[k]))[:,frozen0];P=copy(U0);P[frozen0,:].=0
  facP=svd(P);keep=findall(facP.S .> 1e-12*max(1.,maximum(facP.S)));nr=nw-length(frozen0)
  if nr>0
   R=facP.U[:,keep];g=eigen(Hermitian(R'*(w.^2 .*R)));free=R*g.vectors[:,end-nr+1:end];Q=hcat(F,free)
  else
   Q=F
  end
  T=Q'*A;f=svd(T);tol=1e-12*max(1.,maximum(f.S));null=findall(f.S.<=tol);push!(mins,minimum(f.S));push!(deficiency,length(null))
  isempty(null) && continue
  frozen=scdm_entanglement.frozen_indices(E[k],ef,cfg["scdm_frozen_bounds"]);low=sqrt(Hermitian((data.S[k]+data.S[k]')/2))*C[k];state_rows=[]
  for (j,b) in enumerate(frozen)
   participation=sum(abs2,f.U[j,null]);physical_participation=sum(abs2,(Q*f.U[:,null])[b,:]);shellweights=Dict(key=>sum(abs2,low[Int.(ids),b]) for (key,ids) in meta["shells"])
   push!(state_rows,Dict("retained_band_1based"=>b,"raw_AO_band_1based"=>b+cfg["scdm_exclude_bands"],"energy_relative_eV"=>E[k][b]-ef,"null_participation"=>participation,"physical_null_participation"=>physical_participation,"selected_row_norm"=>norm(A[b,:]),"retained_pool_weight"=>sum(abs2,low[Int.(pool),b]),"shell_weights"=>shellweights))
  end
  directions=[]
  for j in null
   v=Q*f.U[:,j];psi=low*v;weights=Dict(key=>sum(abs2,psi[Int.(ids)]) for (key,ids) in meta["shells"])
   push!(directions,Dict("singular_value"=>f.S[j],"frozen_fraction"=>sum(abs2,v[frozen]),"frozen_state_weights"=>[Dict("raw_AO_band_1based"=>b+cfg["scdm_exclude_bands"],"weight"=>abs2(v[b])) for b in frozen],"shell_weights"=>weights,"residual_norm"=>norm(v'*A)))
  end
  push!(bad,Dict("k_index_1based"=>k,"k"=>collect(data.ks[:,k]),"min_singular"=>minimum(f.S),"rank_deficiency"=>length(null),"threshold"=>tol,"Q_orthogonality_error"=>norm(Q'*Q-I),"frozen_selected_block_min_singular"=>minimum(svdvals(A[frozen,:])),"Q_frozen_projector_error"=>norm((I-Q*Q')*F),"frozen_states"=>state_rows,"null_directions"=>directions))
 end
 result["$m/$mesh"]=Dict("columns"=>cols,"anchor_index"=>sel["anchor_index"],"anchor_k"=>collect(data.ks[:,sel["anchor_index"]]),"bad_k_count"=>length(bad),"max_rank_deficiency"=>maximum(deficiency),"min_alignment_singular"=>minimum(mins),"per_k_min_singular"=>mins,"bad_points"=>bad)
 println(m," ",mesh," bad ",length(bad)," max null ",maximum(deficiency));flush(stdout)
end
open(joinpath(D,"rank-diagnosis.json"),"w") do f;JSON.print(f,result,2);end
