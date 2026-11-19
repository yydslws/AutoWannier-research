module disentangle
using LinearAlgebra,Statistics
include("spinor_rules.jl")
export automatic_windows, smv, constrained_guess
"""E,p have shape (bands,k). Semicore count is a lower search bound, not an energy cutoff.
Among positive global gaps above this bound and below the last two occupied bands,
choose the widest; no-sem icore systems keep all valence s bands.
"""
function automatic_windows(E,p,ef,nw;semicore_min_bands=0,spinful=false)
 size(E)==size(p) || throw(DimensionMismatch("E,p shapes differ"))
 nb,nk=size(E);floor=minimum(E)-1.;offset=0;gap=nothing;candidates=[]
 0<nw<=nb || throw(ArgumentError("num_wann must lie in 1:num_band"))
 0<=semicore_min_bands<nb || throw(ArgumentError("semicore_min_bands must lie in 0:num_band-1"))
 isfinite(ef) && all(isfinite,E) && all(isfinite,p) || throw(ArgumentError("E, projections and Fermi level must be finite"))
 all(diff(E;dims=1).>=0) || throw(ArgumentError("E must be sorted by band energy at every k"))
 if semicore_min_bands>0
  occupied=round(Int,median([count(E[:,i].<=ef) for i in 1:nk]))
  for j in semicore_min_bands:max(semicore_min_bands,occupied-2)
   lower=maximum(E[j,:]);upper=minimum(E[j+1,:])
   upper>lower && push!(candidates,Dict("bands_below"=>j,"lower"=>lower,"upper"=>upper,"gap_eV"=>upper-lower))
  end
  isempty(candidates) && error("No global semicore-valence gap: inspect DFT bands")
  gap=candidates[argmax([g["gap_eV"] for g in candidates])];floor=(gap["lower"]+gap["upper"])/2;offset=gap["bands_below"]
 end
 allowed=E.>floor;pp=copy(p);pp[.!allowed].=0
 below=E[E.<=ef];above=E[E.>ef];isempty(below) && error("No occupied state below Ef")
 vbm=maximum(below);cbm=isempty(above) ? Inf : minimum(above);ref=cbm-vbm>1e-3 ? vbm : ef
 projected=allowed .& (pp.>.01);any(projected) || error("No projected states")
 upper=maximum(E[projected]);outer=allowed .& (E.<=upper+1e-10);frozen=outer .& (E.<=ref+2.)
 removed=[Int[] for _ in 1:nk]
 for k in 1:nk
  ids=findall(frozen[:,k]);order=sort(ids;by=i->(pp[i,k],i));nremove=max(0,length(ids)-nw)
  if !spinful;removed[k]=order[1:nremove];frozen[removed[k],k].=false;end
  count(outer[:,k])>=nw || error("Fewer outer states than num_wann at k=$k")
 end
 if spinful;removed=spinor_rules.protect_frozen!(frozen,E,pp,nw);end
 info=Dict("spinful"=>spinful,"semicore_boundary_eV"=>floor,"semicore_bands"=>offset,"semicore_gap"=>gap,"gap_candidates"=>candidates,"outer"=>[floor,upper],"frozen_upper_eV"=>ref+2.,"energy_reference_eV"=>ref,"capacity_removed_1based"=>removed)
 return outer,frozen,pp,info
end
"""Map an actual AO SCDM model to the full S-orthonormal eigenbasis, without changing it."""
function scdm_initial(V,S,W;tol=1e-8)
 length(V)==length(S)==size(W,3) || throw(DimensionMismatch("SCDM seed mesh differs"))
 initial=Matrix{ComplexF64}[];orth=0.;mapping=0.
 for k in eachindex(V)
  w=W[:,:,k];s=S[k];v=V[k]
  size(w,1)==size(v,1) || throw(DimensionMismatch("SCDM AO seed basis differs"))
  orth=max(orth,norm(w'*s*w-I));a=v'*s*w
  mapping=max(mapping,norm(v*a-w)/max(1.,norm(w)))
  push!(initial,a)
 end
 orth<=tol && mapping<=tol || error("SCDM seed metric/mapping failure: orth=$orth mapping=$mapping")
 return initial,Dict{String,Any}("S_metric_orthonormality_error"=>orth,"AO_mapping_relative_error"=>mapping)
end

function constrained_guess(a,active,frozen,nw)
 all((.!frozen).|active) || throw(ArgumentError("Frozen states must be inside the active window"))
 nb=size(a,1);fi=findall(frozen);ci=findall(active .& .!frozen);nf=length(fi)
 nf<=nw && length(ci)>=nw-nf || error("Invalid frozen/outer capacity")
 q=zeros(ComplexF64,nb,nw)
 for (j,r) in enumerate(fi);q[r,j]=1;end
 nf<nw && (q[ci,nf+1:nw]=svd(a[ci,:];full=false).U[:,1:nw-nf])
 z=svd(q'*a);return q*z.U*z.Vt
end
"""Souza–Marzari–Vanderbilt fixed-point subspace optimization, mixing .5.
Frozen states are enforced exactly; convergence diagnostic never sets band success.
"""
function projector_distance(q,u)
 # Align the gauges, then evaluate Pq-Pu = D*q' + u*D' without subtracting O(nw) scalars.
 f=svd(u'*q);v=u*(f.U*f.Vt);d=q-v
 return norm(d*q'+v*d')
end
function smv(K,initial,active,frozen,nw;iterations=3000,tol=1e-7,seconds=Inf)
 nk=length(K);nb=size(initial[1],1);U=[constrained_guess(initial[k],active[:,k],frozen[:,k],nw) for k in 1:nk]
 # Masks and overlap slices are invariant throughout a fixed-window solve.
 frozen_ids=[findall(frozen[:,k]) for k in 1:nk]
 free_ids=[findall(active[:,k].&.!frozen[:,k]) for k in 1:nk]
 blocks=[[nei.overlap[free_ids[k],:] for nei in K[k].neighbors] for k in 1:nk]
 started=time();residual=Inf;it=0
 for iteration in 1:iterations
  Q=Matrix{ComplexF64}[]
  for k in 1:nk
   fi=frozen_ids[k];ci=free_ids[k];nf=length(fi);q=zeros(ComplexF64,nb,nw)
   for (j,r) in enumerate(fi);q[r,j]=1;end
   if nf<nw
    z=zeros(ComplexF64,length(ci),length(ci));wt=0.
    for (j,nei) in enumerate(K[k].neighbors)
     x=blocks[k][j]*U[nei.k_index];z.+=nei.weight*(x*x');wt+=nei.weight
    end
    wt>0 || error("Nonpositive stencil weight")
    z=.5z/wt+.5U[k][ci,:]*U[k][ci,:]';F=eigen(Hermitian((z+z')/2),length(ci)-(nw-nf)+1:length(ci));q[ci,nf+1:nw]=F.vectors
   end
   push!(Q,q)
  end
  residual=maximum(projector_distance(Q[k],U[k]) for k in 1:nk);U=Q;it=iteration
  (residual<tol || time()-started>=seconds) && break
 end
 for k in 1:nk;z=svd(U[k]'*initial[k]);U[k]=U[k]*z.U*z.Vt;end
 return U,Dict("iterations"=>it,"projector_residual"=>residual,"converged"=>residual<tol)
end
end
