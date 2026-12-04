# Evaluate the same midpoint overlaps directly in the AO basis. Only
# target-band columns are needed, so no full band-to-band links are stored.
include(joinpath(@__DIR__,"t2_endpoint.jl"))
function extract_direct(name)
 base=joinpath(homedir(),"liwensheng/autowannier-data")
 dir=joinpath(base,"large-system-compare-20261202",name,"ours")
 if !isdir(dir)
  dir=joinpath(base,"l7-dual-36mat-20261201/runs",name)
 end
 run=JSON.parsefile(joinpath(dir,"run.json"))
 dirs=sort(filter(p->occursin(r"^\d+$",basename(p)) && isfile(joinpath(p,"model","W_AO.h5")),readdir(joinpath(dir,"screen");join=true)))
 cfg=JSON.parsefile(joinpath(first(dirs),"config.json"));pre=run["inputs"]
 (;H,S,B,pos)=solver_inputs(pre)
 data=job_scdm_entanglement.prepare(cfg,H,S,B,pos,pre;build_neighbors=false)
 mesh=Int.(cfg["kmesh"]);dim=mesh[3]==1 ? 2 : 3
 isorth=all(abs(dot(B[:,i],B[:,j]))<1e-10 for i in 1:dim for j in i+1:dim)
 bs,_=kmesh.get_w_b(mesh,B,isorth ? "orthogonal" : "non_orthogonal")
 target=(1:run["target_count"]).+run["target_offset"].-data.offset
 gauges=[h5read(joinpath(p,"model","W_AO.h5"),"W_AO") for p in dirs]
 cols=[Int.(JSON.parsefile(joinpath(p,"model","disentangle-report.json"))["scdm"]["selected"]["columns"]) for p in dirs]
 nk=length(data.C);nt=length(dirs)
 ao=zeros(nk,nt);links=fill(Inf,nk,nt)
 for k in 1:nk
  lowdin=sqrt(Hermitian((data.S[k]+data.S[k]')/2))
  for t in 1:nt
   ao[k,t]=minimum(svdvals(view(gauges[t],:,:,k)'*lowdin[:,cols[t]]))
  end
  for b in bs
   v=data.ks[:,k];delta=B[1:dim,1:dim]\b
   j=kmesh.get_k_index_from_k(data.ks,B[1:dim,1:dim]*v[1:dim]+b,B)
   mid=copy(v);mid[1:dim].+=delta/2
   smid=sum(exp(2pi*im*dot(mid,r))*m for (r,m) in S)
   phase=exp.(im.*vec(b'*pos[1:dim,:])./2)
   transported=phase.*(((smid+smid')/2)*(phase.*data.C[k][:,target]))
   for t in 1:nt
    links[k,t]=min(links[k,t],minimum(svdvals(view(gauges[t],:,:,j)'*transported)))
   end
  end
 end
 for t in 1:nt
  println(JSON.json((;name,tier=parse(Int,basename(dirs[t]))+1,ao=ao[:,t],link=links[:,t])));flush(stdout)
 end
end
BLAS.set_num_threads(4)
for name in ARGS
 extract_direct(name);GC.gc()
end
