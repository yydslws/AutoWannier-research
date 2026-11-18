module spinor_rules
using LinearAlgebra
export degeneracy_groups, protect_frozen!

"""Connected energy multiplets; never assume odd/even partners away from TRIM."""
function degeneracy_groups(e; tolerance=.001)
 groups=Vector{Int}[]
 for i in eachindex(e)
  if i==firstindex(e) || e[i]-e[i-1]>=tolerance
   push!(groups,[i])
  else
   push!(groups[end],i)
  end
 end
 return groups
end

"""Move cut multiplets below the frozen boundary; release low-projection groups whole."""
function protect_frozen!(frozen,E,P,nw; tolerance=.001)
 removed=[Int[] for _ in axes(E,2)]
 for k in axes(E,2)
  groups=degeneracy_groups(E[:,k];tolerance=tolerance)
  for ids in groups
   if any(frozen[ids,k]) && !all(frozen[ids,k])
    append!(removed[k],filter(i->frozen[i,k],ids));frozen[ids,k].=false
   end
  end
  eligible=filter(ids->all(frozen[ids,k]),groups)
  sort!(eligible;by=ids->(sum(P[ids,k])/length(ids),first(ids)))
  for ids in eligible
   count(frozen[:,k])<=nw && break
   append!(removed[k],ids);frozen[ids,k].=false
  end
 end
 return removed
end
"""Lift spinless AO Wannier functions in OpenMX's per-atom [up,down] ordering."""
function spin_double(w,counts)
 sum(counts)==size(w,1) || throw(DimensionMismatch("spatial AO counts"))
 nw=size(w,2);nk=size(w,3);lift=zeros(ComplexF64,2size(w,1),2nw,nk);off=0;soff=0
 for n in counts
  lift[soff+1:soff+n,1:nw,:]=w[off+1:off+n,:,:]
  lift[soff+n+1:soff+2n,nw+1:2nw,:]=w[off+1:off+n,:,:]
  off+=n;soff+=2n
 end
 lift
end
"""Metric projection followed by per-k polar decomposition (no gauge optimization)."""
function lifted_gauge(C,S,w,counts)
 lifted=spin_double(w,counts)
 length(C)==size(lifted,3) || throw(DimensionMismatch("spin lift mesh"))
 size(C[1],2)==size(lifted,2) || throw(DimensionMismatch("spin lift target"))
 [begin f=svd(C[k]'*S[k]*lifted[:,:,k]);f.U*f.Vt end for k in eachindex(C)]
end

end
