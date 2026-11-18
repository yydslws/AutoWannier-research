module window_search
using LinearAlgebra, Random
include("spinor_rules.jl")
export optimize, candidate_windows, interpolation_weights, predict, eta2

"""Fixed ordered AO target, independent of model dimension; indices are zero based."""
function common_target_errors(reference,prediction,model_offset,target_offset,target_count,ef)
 start=target_offset-model_offset+1
 start>=1 && start+target_count-1<=size(prediction,1) || throw(ArgumentError("Model misses registered target bands"))
 size(reference)==size(prediction) || throw(DimensionMismatch("Reference/model dimensions differ"))
 ids=start:start+target_count-1
 ref=reference[ids,:];delta=1000 .* (prediction[ids,:].-ref)
 all(isfinite,delta) || throw(ArgumentError("Nonfinite target errors"))
 mask=abs.(ref.-ef).<=2
 any(mask) || throw(ArgumentError("No common target within Ef +/-2 eV"))
 return (all_rms=sqrt(sum(abs2,delta)/length(delta)),near_rms=sqrt(sum(abs2,delta[mask])/count(mask)))
end

"""DE/rand/1/bin with an exact evaluation budget and the unmodified B2 as member 1.
The evaluator returns (training loss, payload); held-out data never enter this function.
"""
function optimize(evaluate, baseline; evaluations=40, seed=202611083, population=10,
                  bounds=[[-1.,6.],[0.,25.],[-3.,-1.]], initial_parameters=[], max_seconds=Inf, progress=(history)->nothing)
 started=time()
 evaluations>=1 || throw(ArgumentError("window_search_evaluations must be positive"))
 population>=4 || throw(ArgumentError("window_search_population must be >=4"))
 length(bounds)==3 && all(length(b)==2 && b[1]<b[2] for b in bounds) || throw(ArgumentError("Invalid search bounds"))
 rng=MersenneTwister(seed);np=min(population,evaluations)
 pop=[i==1 ? [baseline[1],baseline[2],log10(baseline[3])] : [b[1]+rand(rng)*(b[2]-b[1]) for b in bounds] for i in 1:np]
 for (j,theta) in enumerate(initial_parameters)
  j+1>np && break
  length(theta)==3 && theta[3]>0 || throw(ArgumentError("Invalid initial window parameters"))
  x=[Float64(theta[1]),Float64(theta[2]),log10(Float64(theta[3]))]
  all(bounds[d][1]<=x[d]<=bounds[d][2] for d in 1:3) || throw(ArgumentError("Initial window parameters outside search bounds"))
  pop[j+1]=x
 end
 scores=fill(Inf,np);history=Any[];best=nothing;bestscore=Inf;besttheta=copy(baseline)
 function trial(x,is_default)
  theta=[x[1],x[2],10.0^x[3]];score,payload=evaluate(theta,is_default)
  is_default && !isfinite(score) && error("Default B2 evaluation must be finite")
  accepted=isfinite(score) && score<bestscore
  if accepted;bestscore=score;best=payload;besttheta=theta;end
  push!(history,Dict("evaluation"=>length(history)+1,"theta"=>theta,"is_default"=>is_default,
       "valid"=>isfinite(score),"train_eta2_meV"=>isfinite(score) ? score : nothing,
       "best_train_eta2_meV"=>bestscore,"new_best"=>accepted))
  progress(history)
  return score
 end
 for i in 1:np
  time()-started>=max_seconds && break
  scores[i]=trial(pop[i],i==1)
 end
 while length(history)<evaluations && time()-started<max_seconds
  for i in 1:np
   (length(history)>=evaluations || time()-started>=max_seconds) && break
   donors=shuffle(rng,filter(!=(i),collect(1:np)))[1:3]
   mutant=pop[donors[1]]+.8*(pop[donors[2]]-pop[donors[3]])
   forced=rand(rng,1:3);x=[j==forced || rand(rng)<.7 ? clamp(mutant[j],bounds[j]...) : pop[i][j] for j in 1:3]
   score=trial(x,false)
   if score<=scores[i];pop[i]=x;scores[i]=score;end
  end
 end
 return best,besttheta,history
end

function random_optimize(evaluate,baseline; evaluations=40,seed=202611083,population=10,bounds=[[-1.,6.],[0.,25.],[-3.,-1.]],initial_parameters=[],max_seconds=Inf,progress=h->nothing)
 started=time()
 rng=MersenneTwister(seed);history=Any[];best=nothing;bestscore=Inf;besttheta=copy(baseline)
 for i in 1:evaluations
  time()-started>=max_seconds && break
  x=[b[1]+rand(rng)*(b[2]-b[1]) for b in bounds];theta=[x[1],x[2],10.0^x[3]]
  score,payload=evaluate(theta,false);accept=isfinite(score)&&score<bestscore
  if accept;best=payload;bestscore=score;besttheta=theta;end
  push!(history,Dict("evaluation"=>i,"theta"=>theta,"is_default"=>false,"valid"=>isfinite(score),"train_eta2_meV"=>isfinite(score) ? score : nothing,"best_train_eta2_meV"=>isfinite(bestscore) ? bestscore : 1e100,"new_best"=>accept));progress(history)
 end
 return best,besttheta,history
end

"""B2-compatible envelope, explicit outer cap, and projection-ranked frozen capacity."""
function candidate_windows(E,P,nw,baseline,theta)
 fu,ou,pm=theta;ref=baseline["energy_reference_eV"];floor=baseline["semicore_boundary_eV"]
 0<pm<=1 && fu<ou || return nothing
 allowed=E.>floor;projected=allowed .& (P.>pm);any(projected) || return nothing
 upper=min(ref+ou,maximum(E[projected]));active=allowed .& (E.<=upper+1e-10)
 minimum(sum(active;dims=1))>=nw || return nothing
 frozen=active .& (E.<=ref+fu);removed=[Int[] for _ in axes(E,2)]
 for k in axes(E,2)
  ids=findall(frozen[:,k]);order=sort(ids;by=i->(P[i,k],i));removed[k]=order[1:max(0,length(ids)-nw)];if !get(baseline,"spinful",false);frozen[removed[k],k].=false;end
 end
 if get(baseline,"spinful",false);removed=spinor_rules.protect_frozen!(frozen,E,P,nw);end
 info=merge(copy(baseline),Dict("outer"=>[floor,upper],"frozen_upper_eV"=>ref+fu,"p_min"=>pm,"theta"=>theta,"capacity_removed_1based"=>removed))
 return active,frozen,info
end

"""Periodic Fourier interpolation, averaging all equivalent even-grid Nyquist images."""
function interpolation_weights(mesh,ks,queries)
 nk=size(ks,2);rr=collect(Iterators.product((collect(0:n-1).-fld(n,2) for n in mesh)...))
 forward=ComplexF64[exp(-2pi*im*dot(collect(r),ks[:,k]))/nk for r in rr[:],k in 1:nk]
 phase=zeros(ComplexF64,size(queries,2),nk)
 for (i,r) in enumerate(rr[:])
  images=collect(Iterators.product((iseven(mesh[d]) && r[d]==-mesh[d]÷2 ? [-r[d],r[d]] : [r[d]] for d in 1:3)...))
  for q in axes(queries,2);phase[q,i]=sum(exp(2pi*im*dot(queries[:,q],collect(image))) for image in images)/length(images);end
 end
 return phase*forward
end
function predict(H,weights)
 nw=size(H,1);out=zeros(nw,size(weights,1))
 for q in axes(weights,1)
  h=sum(weights[q,k]*H[:,:,k] for k in axes(H,3));out[:,q]=eigvals(Hermitian((h+h')/2))
 end
 return out
end
function eta2(reference,prediction,cut;smearing=.1)
 # sqrt(Fermi(reference)*Fermi(prediction)); logs avoid overflow at high energies.
 softplus(x)=max(x,0)+log1p(exp(-abs(x)))
 w=exp.(-.5 .* (softplus.((reference.-cut)./smearing).+softplus.((prediction.-cut)./smearing)))
 sum(w)>0 || error("Zero eta2 weight")
 return 1000sqrt(sum(w.*(reference.-prediction).^2)/sum(w))
end
end
