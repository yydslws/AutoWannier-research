module reference_transport
using LinearAlgebra
polar(a)=(f=svd(a);f.U*f.Vt)

"""Align every target k to ONE fixed reference using its physical cross-AO overlap.
Cross[k] is <AO_ref|AO_target>; the reference is preferably a low-symmetry structure.
The caller supplies the same reference to every target, independent of traversal order.
"""
function align(reference,cross,target)
 length(reference)==length(cross)==length(target) || throw(DimensionMismatch("reference mesh"))
 [target[k]*polar(reference[k]'*cross[k]*target[k])' for k in eachindex(target)]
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
end
