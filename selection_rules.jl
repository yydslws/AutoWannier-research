module selection_rules
export select_candidate
"""C2: top five distinct unordered column sets by min-eig, overlap >= .1, lowest initial spread.
Scorer returns (Omega_initial, min_diagonal_overlap). Column order is preserved.
"""
function select_candidate(candidates, rule::String="min_eig"; scorer=nothing)
 rule in ("min_eig","c2") || throw(ArgumentError("selection_rule must be min_eig or c2"))
 isempty(candidates) && error("No anchor candidates")
 ranked=sort(candidates;by=r->(-r["min_eigenvalue"],r["anchor_index"]))
 rule=="min_eig" && return ranked[1],ranked[1:1]
 scorer===nothing && error("c2 requires an initial-spread scorer")
 top=Any[];seen=Set{Tuple}()
 for item in ranked
  key=Tuple(sort(item["columns"]))
  key in seen && continue
  push!(seen,key);r=copy(item);omega,diagonal=scorer(r)
  r["Omega_initial"]=omega;r["min_diagonal_overlap"]=diagonal;r["eligible"]=diagonal>=.1
  push!(top,r);length(top)==5 && break
 end
 good=filter(r->r["eligible"],top)
 isempty(good) && error("C2: no eligible candidate among top five distinct sets (min overlap .1)")
 return good[argmin([r["Omega_initial"] for r in good])],top
end
end
