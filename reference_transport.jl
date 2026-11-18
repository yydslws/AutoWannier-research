module reference_transport
using LinearAlgebra
using ..disentangle
polar(a)=(f=svd(a);f.U*f.Vt)

"""Align every target k to ONE fixed reference using its physical cross-AO overlap.
Cross[k] is <AO_ref|AO_target>; the reference is preferably a low-symmetry structure.
The caller supplies the same reference to every target, independent of traversal order.
"""
function align(reference,cross,target)
 length(reference)==length(cross)==length(target) || throw(DimensionMismatch("reference mesh"))
 [target[k]*polar(reference[k]'*cross[k]*target[k])' for k in eachindex(target)]
end

"""P1: reference projection, frozen/outer constraints, 50 SMV steps, polar alignment.
No MLWF is applied after transport. The reference itself retains its independent G0 gauge.
"""
function p1(K,V,reference,cross,outer,frozen,nw;tol=1e-7,seconds=60.)
 a=[V[k]'*cross[k]'*reference[k] for k in eachindex(V)]
 u0=[disentangle.constrained_guess(a[k],outer[:,k],frozen[:,k],nw) for k in eachindex(V)]
 u,diagnostics=disentangle.smv(K,u0,outer,frozen,nw;iterations=50,tol=tol,seconds=seconds)
 final=[u[k]*polar(reference[k]'*cross[k]*V[k]*u[k])' for k in eachindex(V)]
 return final,diagnostics
end

"""Store actual energy edges relative to source Ef, not projectability parameters."""
function relative_window(windows,ef)
 Dict("outer_relative_Ef"=>windows["outer"].-ef,
      "frozen_upper_relative_Ef"=>windows["frozen_upper_eV"]-ef)
end
function transfer_window(relative,ef)
 lo,hi=relative["outer_relative_Ef"].+ef
 Dict("outer"=>[lo,hi],"frozen_upper_eV"=>relative["frozen_upper_relative_Ef"]+ef)
end
function fixed_masks(E,P,nw,window;spinful=false)
 lo,hi=window["outer"];fu=window["frozen_upper_eV"]
 a=(E.>lo).&(E.<=hi+1e-10);f=a .& (E.<=fu);removed=[Int[] for _ in axes(E,2)]
 minimum(sum(a;dims=1))>=nw || error("Transferred window has insufficient capacity")
 for k in axes(E,2)
  ids=findall(f[:,k]);order=sort(ids;by=i->(P[i,k],i));removed[k]=order[1:max(0,length(ids)-nw)]
  spinful || (f[removed[k],k].=false)
 end
 spinful && (removed=disentangle.spinor_rules.protect_frozen!(f,E,P,nw))
 a,f,removed
end
end
