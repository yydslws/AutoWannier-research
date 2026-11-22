using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,JLD,Random
const reg=JSON.parsefile(ARGS[1])["GaSe"];const ROOT=reg["original_solver"]
for f in ["scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","jobs/job_scdm_entanglement.jl"];include(joinpath(ROOT,f));end
const se=scdm_entanglement
function spectrum(A)
 s=svdvals(A);tol=1e-12*max(1.,maximum(s))
 Dict("singular_values"=>s,"threshold"=>tol,"rank"=>count(>(tol),s),"minimum"=>minimum(s))
end
function diagnose(cfg,data)
 (;E,C,S,ks)=data;nw=cfg["num_wann"];pool=cfg["scdm_column_pool"]
 W=[se.weights(e,cfg["scdm_entanglement"],cfg["scdm_mu"],cfg["scdm_sigma"];mix=get(cfg,"scdm_weight_mix",0.5)) for e in E]
 X=[se.weighted_adjoint(C[k],W[k];basis=cfg["scdm_basis"],overlap=S[k]) for k in eachindex(C)]
 selected,candidates=se.select_columns([x[:,pool] for x in X],nw;anchor=cfg["scdm_anchor"]);columns=pool[selected["columns"]];rows=Any[]
 for k in eachindex(E)
  A=X[k][:,columns];raw=spectrum(A);fac=svd(A);U0=fac.U*fac.Vt
  ids=sort!(union(collect(1:get(cfg,"scdm_frozen_prefix",0)),se.frozen_indices(E[k],cfg["fermi_level"],se.frozen_bounds(cfg))));nf=length(ids)
  row=Dict{String,Any}("k_index"=>k,"k_fractional"=>ks[:,k],"frozen_count"=>nf,"num_wann"=>nw,"frozen_indices_relative"=>ids,"raw_selected_columns"=>raw,"failure"=>nothing)
  if nf>nw;row["failure"]="excess_frozen_count"
  elseif raw["rank"]<nw;row["failure"]="initial_selected_column_rank"
  elseif nf>0
   B=copy(U0);B[ids,:].=0;comp=spectrum(B);row["projected_completion"]=comp
   if comp["rank"]<nw-nf;row["failure"]="projected_completion_rank"
   else
    # Use the unchanged original completion routine. Disabling alignment yields Q,
    # solely for inspecting the exact polar matrix Q'*A that triggers rejection.
    Q,audit=se.frozen_complete(U0,A,E[k],cfg["fermi_level"],2.,W[k];align=false,bounds=se.frozen_bounds(cfg),prefix=get(cfg,"scdm_frozen_prefix",0))
    polar=spectrum(Q'*A);row["alignment"]=polar
    row["frozen_rows_selected_columns"]=spectrum(A[ids,:])
    if polar["rank"]<nw;row["failure"]="frozen_alignment_rank";end
    # Confirm the unmodified original function rejects exactly these k points.
    try
     se.frozen_complete(U0,A,E[k],cfg["fermi_level"],2.,W[k];align=true,bounds=se.frozen_bounds(cfg),prefix=get(cfg,"scdm_frozen_prefix",0));row["original_rejected"]=false
    catch ex;row["original_rejected"]=true;row["original_error"]=sprint(showerror,ex);end
   end
  end
  push!(rows,row)
 end
 Dict("bounds_relative"=>se.frozen_bounds(cfg),"selected_columns"=>columns,"anchor_index"=>selected["anchor_index"],"rows"=>rows,"failing_k_indices"=>[r["k_index"] for r in rows if r["failure"]!==nothing])
end
function main()
 pre=reg["inputs"];H=load(joinpath(pre,"sparse_matrix.jld"),"H_R");S=load(joinpath(pre,"sparse_matrix.jld"),"S_R")
 types=[parse.(Int,split(l)) for l in readlines(joinpath(pre,"orbital_types.dat"))];counts=[sum(2 .*t.+1) for t in types]
 pos=scdm_utils.build_orbital_positions(readdlm(joinpath(pre,"site_positions.dat")),counts);B=readdlm(joinpath(pre,"rlat.dat"))
 cfg=copy(reg["original_config"]);cfg["scdm_frozen"]=false
 data=job_scdm_entanglement.prepare(cfg,H,S,B,pos,pre)
 result=Dict("original_A"=>diagnose(reg["original_config"],data),"lower_extended_A"=>diagnose(reg["lower_changed_config"],data),"holdout_accessed"=>false,"repair_performed"=>false)
 open(f->JSON.print(f,result,2),ARGS[2],"w")
end
main()
