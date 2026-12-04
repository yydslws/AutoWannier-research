using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,Random,JLD
const ROOT=normpath(joinpath(@__DIR__,"../.."))
for f in ("scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl","workflow/solver_inputs.jl")
 include(joinpath(ROOT,f))
end
function greedy(G,n)
 residual=hcat([real.(diag(g)) for g in G]...)
 l=[zeros(ComplexF64,size(g,1),n) for g in G]
 cols=Int[]
 for i in 1:n
  score=vec(minimum(residual,dims=2));score[cols].=-Inf
  j=argmax(score);push!(cols,j)
  for k in eachindex(G)
   prev=view(l[k],:,1:i-1)
   v=G[k][:,j]-prev*conj.(prev[j,:])
   denom=sqrt(max(residual[j,k],0))
   if denom>eps()
    v./=denom;l[k][:,i]=v;residual[:,k].-=abs2.(v)
   end
  end
 end
 cols
end
function assess(X,c)
 s=[svdvals(x[:,c]) for x in X]
 mins=last.(s)
 return (;worst=minimum(mins),weak=argmin(mins),rank_deficient=count(v->last(v)<=1e-12*max(1,first(v)),s))
end
# A replacement beats the incumbent iff the shifted Gram matrix is
# positive definite at every k. Test all replacements with one factorization per k.
function exchange(X,G,c)
 c=copy(c);s=assess(X,c)
 for _ in eachindex(c)
  F=svd(X[s.weak][:,c]);i=argmax(abs.(F.V[:,end]))
  keep=c[eachindex(c).!=i]; candidates=setdiff(axes(X[1],2),c)
  cutoff=(1.01*s.worst)^2
  for k in vcat(s.weak,setdiff(eachindex(G),[s.weak]))
   isempty(candidates) && break
   factor=cholesky(Hermitian(G[k][keep,keep]-cutoff*I);check=false)
   if !issuccess(factor)
    empty!(candidates);break
   end
   v=factor.L \ G[k][keep,candidates]
   margin=real.(diag(G[k])[candidates]).-cutoff.-vec(sum(abs2,v;dims=1))
   candidates=candidates[margin.>0]
  end
  changed=false
  for j in candidates
   trial=copy(c);trial[i]=j;t=assess(X,trial)
   if t.worst>1.01*s.worst
    c=trial;s=t;changed=true;break
   end
  end
  changed||break
 end
 c
end
function measure(name)
 base=joinpath(homedir(),"liwensheng/autowannier-data")
 dirs=[joinpath(base,"l7-dual-36mat-20261201/runs",name),joinpath(base,"large-system-compare-20261202",name,"ours"),joinpath(base,"large-system-perf-20261202/stage2/r16",name)]
 d=first(filter(isdir,dirs));e=joinpath(d,"screen",isdir(joinpath(d,"screen","00")) ? "00" : "0")
 cfg=JSON.parsefile(joinpath(e,"config.json"));run=JSON.parsefile(joinpath(d,"run.json"))
 pre=run["inputs"];(;spinful,H,S,B,pos)=solver_inputs(pre);@assert !spinful
 data=job_scdm_entanglement.prepare(cfg,H,S,B,pos,pre;build_neighbors=false)
 centers=scdm_entanglement.weight_centers(data.E,cfg);pool=Int.(cfg["scdm_column_pool"])
 X=[scdm_entanglement.weighted_adjoint(data.C[k],scdm_entanglement.weights(data.E[k],cfg["scdm_entanglement"],centers[k],cfg["scdm_sigma"]);overlap=data.S[k],basis="lowdin")[:,pool] for k in eachindex(centers)]
 data=nothing;GC.gc()
 cfg["num_wann"]==run["target_count"]||error("unexpected tier")
 n=cfg["num_wann"]
 r=JSON.parsefile(joinpath(e,"model/disentangle-report.json"))["scdm"]
 asindices(row)=[only(findall(==(i),pool)) for i in row["columns"]]
 G=[x'*x for x in X];c=greedy(G,n)
 choices=(gamma=asindices(first(r["candidates"])),anchor=asindices(r["selected"]),t1=c,exchange=exchange(X,G,c))
 rows=Dict(key=>(;cols=pool[v],assess(X,v)...) for (key,v) in pairs(choices))
 archived=minimum(sqrt(minimum(v)) for v in r["gram_eigenvalues"])
 isapprox(rows[:anchor].worst,archived;atol=1e-7,rtol=1e-5) || error("Archived anchor mismatch for $name")
 println(JSON.json((;name,rows)));flush(stdout)
end
for name in ARGS
 measure(name);GC.gc()
end
