"""Weighted SCDM-k in the PAO coefficient convention (Damle & Lin, Sec. 4.4).
The optional Lowdin-AO representation changes column selection, not the eigenproblem.
"""
module scdm_entanglement
using LinearAlgebra,SpecialFunctions
using ..kmesh: foreach_k
export weights, weighted_adjoint, construct, select_columns, select_columns_paired, frozen_indices_soc

function weights(energies,kind,mu,sigma;mix=0.5)
 kind in ("isolated","erfc","gaussian","mixture") || throw(ArgumentError("Unknown SCDM kernel: $kind"))
 isfinite(mu) && isfinite(sigma) && sigma>0 || throw(ArgumentError("SCDM mu must be finite and sigma positive (eV)"))
 all(isfinite,energies) || throw(ArgumentError("Nonfinite energies"))
 kind=="isolated" && return ones(length(energies))
 kind=="erfc" && return .5 .* erfc.((energies.-mu)./sigma)
 kind=="gaussian" && return exp.(-((energies.-mu)./sigma).^2)
 isfinite(mix) && 0<=mix<=1 || throw(ArgumentError("Invalid mixture coefficient"))
 return mix .* (.5 .* erfc.((energies.-mu)./sigma)) .+ (1-mix) .* exp.(-((energies.-mu)./sigma).^2)
end

struct _LazySMul{S}
 store::S
 k::Int
end
function Base.:*(op::_LazySMul, C::AbstractMatrix{ComplexF64})
 kv = @view op.store.ks[:, op.k]
 Y = zeros(ComplexF64, size(C))
 for (r, v) in op.store.S_R
  ph = cis(2π * (kv[1]*r[1] + kv[2]*r[2] + kv[3]*r[3]))
  mul!(Y, v, C, 0.5 * ph, one(ComplexF64))
  mul!(Y, adjoint(v), C, 0.5 * conj(ph), one(ComplexF64))
 end
 return Y
end
_overlap_for_k(overlaps, k::Int, basis::AbstractString) =
 (overlaps === nothing) ? nothing :
 (basis in ("dual", "mulliken") && hasproperty(overlaps, :S_R) && hasproperty(overlaps, :ks)) ?
 _LazySMul(overlaps, k) : overlaps[k]

function weighted_adjoint(C,w;overlap=nothing,basis="pao")
 size(C,2)==length(w) || throw(DimensionMismatch("Weights and eigenstates differ"))
 basis in ("pao","lowdin","dual","mulliken") || throw(ArgumentError("scdm_basis must be pao, dual or lowdin"))
 all(isfinite,w) && all(w.>=0) || throw(ArgumentError("Invalid SCDM weights"))
 basis=="lowdin" && size(C,1)>20000 && error("Dense Löwdin exceeds 20000 orbitals")
 # Preserve legacy column multiplication and adjoint order, including unit weights.
 V=basis=="pao" ? copy(C) : basis in ("dual","mulliken") ? overlap*C : sqrt(Hermitian(Matrix((overlap+overlap')/2)))*C
 for i in eachindex(w);V[:,i]*=w[i];end
 return V'
end

function select_columns(X,nw;anchor="optimal",fixed_anchor_index=nothing,fixed_columns=nothing)
 anchor in ("optimal","gamma") || throw(ArgumentError("scdm_anchor must be optimal or gamma"))
 !isempty(X) && 0<nw<=minimum(min(size(x)...) for x in X) || throw(ArgumentError("Invalid Wannier dimension"))
 if fixed_anchor_index!==nothing || fixed_columns!==nothing
  fixed_anchor_index isa Integer && 1<=fixed_anchor_index<=length(X) || throw(ArgumentError("Invalid fixed SCDM anchor index"))
  fixed_columns isa AbstractVector && length(fixed_columns)==nw && length(unique(fixed_columns))==nw &&
   all(c->c isa Integer && all(x->1<=c<=size(x,2),X),fixed_columns) || throw(ArgumentError("Invalid fixed SCDM columns"))
  columns=Int.(fixed_columns)
  score=minimum(minimum(eigvals(Hermitian(x[:,columns]'*x[:,columns]))) for x in X)
  row=Dict("anchor_index"=>fixed_anchor_index,"columns"=>columns,"min_eigenvalue"=>score,"fixed"=>true)
  return row,Any[row]
 end
 anchors = anchor=="gamma" ? [1] : collect(eachindex(X))
 col_list = Vector{Vector{Int}}(undef, length(anchors))
 foreach_k(length(anchors)) do ia, _
  col_list[ia] = Vector(qr(X[anchors[ia]], Val(true)).p[1:nw])
 end
 uniq_keys = Tuple[]; key_seen = Set{Tuple}()
 for c in col_list
  k = Tuple(c)
  if !(k in key_seen); push!(key_seen, k); push!(uniq_keys, k); end
 end
 uniq_scores = Vector{Float64}(undef, length(uniq_keys))
 foreach_k(length(uniq_keys)) do ik, _
  cols_u = collect(uniq_keys[ik])
  uniq_scores[ik] = minimum(minimum(eigvals(Hermitian(x[:,cols_u]'*x[:,cols_u]))) for x in X)
 end
 cache = Dict{Tuple,Float64}(uniq_keys[i] => uniq_scores[i] for i in eachindex(uniq_keys))
 rows=Any[];best=nothing
 for (ia, a) in enumerate(anchors)
  columns = col_list[ia]; score = cache[Tuple(columns)]
  row=Dict("anchor_index"=>a,"columns"=>columns,"min_eigenvalue"=>score)
  push!(rows,row)
  (best===nothing || score>best["min_eigenvalue"]) && (best=row)
 end
 return best,rows
end

"""Resolve the explicit relative window or the symmetric halfwidth fallback."""
function frozen_bounds(config)
 b=get(config,"scdm_frozen_bounds",nothing)
 if b===nothing
  h=get(config,"scdm_frozen_halfwidth",2.)
  isfinite(h) && h>0 || throw(ArgumentError("Frozen halfwidth must be positive"))
  return [-h,h]
 end
 length(b)==2 && all(isfinite,b) && b[1]<b[2] || throw(ArgumentError("Invalid relative frozen bounds"))
 return b
end
frozen_indices(e,ef,b)=findall((ef+b[1] .<= e) .& (e .<= ef+b[2]))

"""Use a fixed window by default, or freeze each target separated from the first upper nontarget."""
nearest_fermi_ids(e,config) = sort(partialsortperm(abs.(e .- config["fermi_level"]),1:config["common_target_count"]))
export nearest_fermi_ids
function frozen_indices(e, config; k=nothing, offset=get(config,"scdm_exclude_bands",0))
 if get(config,"scdm_frozen_policy","window")=="global_band_indices"
  return config["target_local_ids"][k]
 end
 if get(config,"scdm_frozen_policy","window")=="window"
  return frozen_indices(e,config["fermi_level"],frozen_bounds(config))
 end
 if get(config,"scdm_frozen_policy",nothing)=="nearest_fermi"
  return nearest_fermi_ids(e,config)
 end
 if get(config,"scdm_frozen_policy",nothing)=="target_bands"
  first=config["common_target_offset"]-offset+1
  last=first+config["common_target_count"]-1
  1<=first<=last<=length(e) || throw(ArgumentError("Target outside input manifold"))
  return collect(first:last)
 end
 get(config,"scdm_frozen_policy",nothing)=="target_gap" || throw(ArgumentError("Unknown frozen policy"))
 delta=config["scdm_frozen_gap_delta"]
 delta isa Real && !(delta isa Bool) && isfinite(delta) && delta>=0 || throw(ArgumentError("Invalid target gap delta"))
 first=get(config,"common_target_offset",offset)-offset+1
 last=first+config["common_target_count"]-1
 1<=first<=last<length(e) || throw(ArgumentError("Target gap requires an upper nontarget band"))
 return [i for i in first:last if e[last+1]-e[i]>delta]
end

"""Resolve the weight center independently at every k point when requested."""
function weight_centers(E, config)
 mode=get(config,"scdm_mu_policy","constant")
 mode=="constant" && return fill(config["scdm_mu"],length(E))
 mode=="target_top" || throw(ArgumentError("Unknown mu policy"))
 last=config["common_target_offset"]-get(config,"scdm_exclude_bands",0)+config["common_target_count"]
 all(e->1<=last<=length(e),E) || throw(ArgumentError("Target outside input manifold"))
 return [e[last] for e in E]
end

"""Keep specified eigenstates exact and complete the remaining weighted subspace."""
function frozen_complete(U0,X,energies,fermi,halfwidth,w;align=true,bounds=nothing,prefix=0,allow_rank_deficient_alignment=false,indices=nothing)
 allow_rank_deficient_alignment isa Bool || throw(ArgumentError("scdm_frozen_allow_rank_deficient_alignment must be boolean"))
 nw=size(U0,2);nb=size(U0,1)
 0<=prefix<=nb || throw(ArgumentError("Invalid mandatory semicore prefix"))
 window=bounds===nothing ? [-halfwidth,halfwidth] : bounds
 selected=indices===nothing ? frozen_indices(energies,fermi,window) : indices
 frozen=sort!(union(collect(1:prefix),selected));nf=length(frozen)
 nf<=nw || error("Frozen count $nf exceeds num_wann=$nw")
 nf==0 && return copy(U0),Dict("frozen_count"=>0,"freeze_projector_error"=>0.,"complement_rank"=>nw,
   "weight_cutoff_gap"=>nothing,"gauge_min_singular"=>minimum(svdvals(X)),"projector_distance"=>0.)
 F=Matrix{ComplexF64}(I,nb,nb)[:,frozen]
 unfrozen=setdiff(1:nb,frozen)
 nr=nw-nf
 # Restrict SVD strictly to unfrozen rows so LAPACK zgesdd cannot leak O(eps/sigma)
 # into frozen rows when B has small nonzero singular values (e.g. BP coarse16).
 B_sub=U0[unfrozen,:]
 keep=Int[]
 fac=nothing
 if !isempty(B_sub)
  fac=svd(B_sub; full=true)
  if !isempty(fac.S)
   keep=findall(fac.S .> 1e-12*max(1.,maximum(fac.S)))
  end
 end
 length(unfrozen)>=nr || error("Insufficient unfrozen bands: $(length(unfrozen)) < $nr")
 gap=nothing
 if nr>0
  w_sub=w[unfrozen]
  if length(keep)>=nr
   R_sub=fac.U[:,keep]
   M=Hermitian(R_sub'*(w_sub.^2 .*R_sub));g=eigen(M)
   if length(g.values)>nr;gap=g.values[end-nr+1]-g.values[end-nr];end
   free=zeros(ComplexF64,nb,nr)
   free[unfrozen,:]=R_sub*g.vectors[:,end-nr+1:end]
  else
   # Rank-deficient projection onto unfrozen rows (e.g. wide-gap insulator with narrow Gaussian):
   # keep all nonzero projected directions and complete from the orthogonal complement by weight.
   R_keep = isempty(keep) ? zeros(ComplexF64, length(unfrozen), 0) : fac.U[:, keep]
   comp_idx = setdiff(1:length(unfrozen), keep)
   R_comp = fac.U[:, comp_idx]
   need = nr - length(keep)
   M_c = Hermitian(R_comp' * (w_sub.^2 .* R_comp)); g_c = eigen(M_c)
   R_extra = R_comp * g_c.vectors[:, end-need+1:end]
   free = zeros(ComplexF64, nb, nr)
   free[unfrozen, :] = hcat(R_keep, R_extra)
  end
  Q=hcat(F,free)
 else
  Q=F
 end
 polar=svd(Q'*X)
 tolerance=1e-12*max(1.,maximum(polar.S));alignment_rank=count(>(tolerance),polar.S)
 # Full square SVD U*V' is unitary even for a singular Q'*X: the SVD
 # supplies an arbitrary orthonormal completion in its null directions.
 # Never form an inverse singular value or change the completed subspace Q.
 (!align || alignment_rank==nw || allow_rank_deficient_alignment) || error("Frozen SCDM gauge alignment is rank deficient")
 U=align ? Q*(polar.U*polar.Vt) : Q
 freeze_error=norm((I-U*U')*F);orth=norm(U'*U-I)
 freeze_error<=1e-8 && orth<=1e-8 || error("Frozen SCDM constraint/orthogonality failure")
 return U,Dict("frozen_count"=>nf,"freeze_projector_error"=>freeze_error,
  "complement_rank"=>length(keep),"weight_cutoff_gap"=>gap,
  "gauge_min_singular"=>minimum(polar.S),"alignment_rank"=>alignment_rank,"alignment_rank_threshold"=>tolerance,"alignment_unitary_completion_used"=>(align && alignment_rank<nw),"projector_distance"=>norm(U*U'-U0*U0'))
end

"""Choose common AO columns of the completed subspace, changing only its gauge."""
function reselect_frozen_gauge(U,C;overlaps,anchor="optimal",basis="lowdin")
 # Z[k] is the adjoint of the completed orthonormal-AO Wannier frame.
 Z=[U[k]'*weighted_adjoint(C[k],ones(size(C[k],2));basis=basis,overlap=_overlap_for_k(overlaps,k,basis)) for k in eachindex(U)]
 selected,candidates=select_columns(Z,size(U[1],2);anchor=anchor)
 result=Matrix{ComplexF64}[];singular=Float64[]
 for k in eachindex(U)
  f=svd(Z[k][:,selected["columns"]])
  minimum(f.S)>1e-12*max(1.,maximum(f.S)) || error("Completed-subspace AO gauge is rank deficient")
  push!(result,U[k]*(f.U*f.Vt));push!(singular,minimum(f.S))
 end
 change=maximum(norm(result[k]*result[k]'-U[k]*U[k]') for k in eachindex(U))
 change<=1e-8 || error("Gauge reselection changed the frozen subspace")
 return result,Dict("selected"=>selected,"candidates"=>candidates,"min_singular_values"=>singular,
  "projector_change_max"=>change,"basis"=>basis,"weight"=>"unit within completed subspace")
end


"""Build (up_col, down_col) 1-based pairs from column_pool under per-atom [up, down] spinor ordering."""
function paired_column_indices(pool::Vector{Int}, site_norbits::AbstractVector{<:Integer})
 pool_set = Set(pool)
 pairs = Tuple{Int,Int}[]
 off = 0
 for ntot in site_norbits
  iseven(ntot) || throw(ArgumentError("Spinful site_norbits must be even, got $ntot"))
  nsp = ntot ÷ 2
  for loc in 1:nsp
   u = off + loc
   d = off + nsp + loc
   has_u = u in pool_set
   has_d = d in pool_set
   has_u == has_d || throw(ArgumentError("Unpaired spin column in pool: ($u, $d)"))
   if has_u
    push!(pairs, (u, d))
   end
  end
  off += ntot
 end
 2 * length(pairs) == length(pool) || throw(ArgumentError("Spinful column pool length mismatch with site_norbits"))
 return pairs
end

"""Block-2 pivoted QR selecting nw/2 spatial orbitals as (up, down) Kramers pairs."""
function block2_pivoted_columns(Xa::AbstractMatrix{ComplexF64}, pairs::Vector{Tuple{Int,Int}}, npair::Int)
 nb = size(Xa, 1); m = length(pairs)
 m >= npair || throw(ArgumentError("Not enough spin pairs ($m) for npair=$npair"))
 # Copy pair columns into working residual matrix R (nb x 2m)
 R = Matrix{ComplexF64}(undef, nb, 2m)
 for (j, (u, d)) in enumerate(pairs)
  R[:, 2j-1] = @view Xa[:, u]
  R[:, 2j]   = @view Xa[:, d]
 end
 used = falses(m)
 chosen = Int[]
 sizehint!(chosen, 2 * npair)
 Q = Matrix{ComplexF64}(undef, nb, 0)
 for step in 1:npair
  best_j = 0; best_score = -1.0
  for j in 1:m
   used[j] && continue
   s = sum(abs2, @view R[:, 2j-1]) + sum(abs2, @view R[:, 2j])
   if s > best_score
    best_score = s; best_j = j
   end
  end
  best_j > 0 || error("Block-2 pivoted QR ran out of pairs")
  used[best_j] = true
  u, d = pairs[best_j]
  push!(chosen, u, d)
  B = hcat(R[:, 2best_j-1], R[:, 2best_j])
  # Orthonormalize selected 2-column block via thin SVD (robust even if nearly collinear)
  f = svd(B)
  keep = findall(f.S .> 1e-12 * max(1.0, maximum(f.S)))
  if !isempty(keep)
   Qstep = f.U[:, keep]
   # Project out Qstep from all remaining columns
   R .-= Qstep * (Qstep' * R)
  end
 end
 return chosen
end

function select_columns_paired(X, nw::Int, pairs::Vector{Tuple{Int,Int}}; anchor="optimal")
 anchor in ("optimal","gamma") || throw(ArgumentError("scdm_anchor must be optimal or gamma"))
 iseven(nw) && 0 < nw <= minimum(min(size(x)...) for x in X) || throw(ArgumentError("Spinful num_wann must be positive even <= min(size(X))"))
 npair = nw ÷ 2
 rows = Any[]; best = nothing; cache = Dict{Tuple,Float64}()
 for a in (anchor == "gamma" ? (1:1) : eachindex(X))
  columns = block2_pivoted_columns(X[a], pairs, npair)
  key = Tuple(columns)
  score = get!(cache, key) do
   minimum(minimum(eigvals(Hermitian(x[:, columns]' * x[:, columns]))) for x in X)
  end
  row = Dict("anchor_index" => a, "columns" => columns, "min_eigenvalue" => score, "paired" => true)
  push!(rows, row)
  (best === nothing || score > best["min_eigenvalue"]) && (best = row)
 end
 return best, rows
end

function _degeneracy_groups_soc(e; tolerance=0.005)
 groups = Vector{Int}[]
 for i in eachindex(e)
  if i == firstindex(e) || (e[i] - e[i-1]) >= tolerance
   push!(groups, [i])
  else
   push!(groups[end], i)
  end
 end
 return groups
end

"""Multiplet-safe even frozen band indices for non-magnetic SOC (matches Python capacity_soc)."""
function frozen_indices_soc(e, config; k=nothing, offset=get(config,"scdm_exclude_bands",0))
 tol = Float64(get(config, "soc_degeneracy_tol_eV", 0.005))
 raw = frozen_indices(e, config; k=k, offset=offset)
 raw_set = Set(raw)
 groups = _degeneracy_groups_soc(e; tolerance=tol)
 kept_groups = Vector{Int}[]
 protected = 0
 for g in groups
  if all(i -> i in raw_set, g)
   push!(kept_groups, g)
  elseif any(i -> i in raw_set, g)
   protected += 1
  end
 end
 kept = reduce(vcat, kept_groups; init=Int[])
 while isodd(length(kept)) && !isempty(kept_groups)
  pop!(kept_groups)
  protected += 1
  kept = reduce(vcat, kept_groups; init=Int[])
 end
 return kept, protected
end

function construct(E,C,config;overlaps=nothing,spinful::Bool=false,site_norbits=nothing)
 length(E)==length(C) || throw(DimensionMismatch("k point count differs"))
 # Distinguish non-magnetic SOC (Kramers TRS pairing) from non-collinear magnetic spinors (broken TRS)
 kramers_trs = spinful && Bool(get(config, "soc_kramers_trs", true))
 allow_rank_deficient_alignment=get(config,"scdm_frozen_allow_rank_deficient_alignment",true)
 allow_rank_deficient_alignment isa Bool || throw(ArgumentError("scdm_frozen_allow_rank_deficient_alignment must be boolean"))
 kind=get(config,"scdm_entanglement","erfc")
 basis=get(config,"scdm_basis",get(config,"eigensolver","dense")=="sparse_interior" ? "mulliken" : "pao")
 basis=="lowdin" && size(first(C),1)>20000 && error("Dense Löwdin exceeds 20000 orbitals; use scdm_basis=mulliken")
 mu=config["scdm_mu"];centers=weight_centers(E,config);sigma=config["scdm_sigma"];nw=config["num_wann"]
 basis!="pao" && (overlaps===nothing || length(overlaps)!=length(C)) && throw(ArgumentError("Lowdin-AO needs S(k)"))
 X=Vector{Matrix{ComplexF64}}(undef,length(C))
 mix_val=get(config,"scdm_weight_mix",0.5)
 foreach_k(length(C)) do k,_
  X[k]=weighted_adjoint(C[k],weights(E[k],kind,centers[k],sigma;mix=mix_val);basis=basis,
       overlap=_overlap_for_k(overlaps,k,basis))
 end
 pool=get(config,"scdm_column_pool",collect(1:size(X[1],2)))
 pool isa AbstractVector && all(x->x isa Integer,pool) && length(unique(pool))==length(pool) &&
  length(pool)>=nw && all(1 .<= pool .<= size(X[1],2)) || throw(ArgumentError("Invalid SCDM AO column pool"))
 fixed_columns=get(config,"scdm_fixed_columns",nothing)
 if fixed_columns!==nothing
  all(c->c in pool,fixed_columns) || throw(ArgumentError("Fixed SCDM column outside column pool"))
  fixed_columns=[findfirst(==(c),pool) for c in fixed_columns]
 end
 if kramers_trs
  iseven(nw) || throw(ArgumentError("Non-magnetic SOC requires even num_wann, got $nw"))
  site_norbits !== nothing || throw(ArgumentError("Spinful SCDM requires site_norbits"))
  pairs = paired_column_indices(Int.(pool), Int.(site_norbits))
  if fixed_columns !== nothing
   selected,anchor_audit=select_columns([x[:,pool] for x in X],nw;anchor=get(config,"scdm_anchor","optimal"),
    fixed_anchor_index=get(config,"scdm_fixed_anchor_index",nothing),fixed_columns=fixed_columns)
   for row in anchor_audit;row["columns"]=pool[row["columns"]];end
  else
   selected,anchor_audit=select_columns_paired(X,nw,pairs;anchor=get(config,"scdm_anchor","optimal"))
  end
 else
  selected,anchor_audit=select_columns([x[:,pool] for x in X],nw;anchor=get(config,"scdm_anchor","optimal"),
   fixed_anchor_index=get(config,"scdm_fixed_anchor_index",nothing),fixed_columns=fixed_columns)
  for row in anchor_audit;row["columns"]=pool[row["columns"]];end
 end
 U=Vector{Matrix{ComplexF64}}(undef,length(X));spectra=Vector{Any}(undef,length(X));ok_rank=trues(length(X))
 cols=selected["columns"]
 allow_rd_init = Bool(get(config, "scdm_allow_rank_deficient_init", false))
 foreach_k(length(X)) do k,_
  A=X[k][:,cols];f=svd(A)
  if minimum(f.S)>1e-12*max(1.,maximum(f.S)) || allow_rd_init
   U[k]=f.U*f.Vt;spectra[k]=collect(f.S).^2
  else
   ok_rank[k]=false
  end
 end
 all(ok_rank) || error("SCDM selected columns are numerically rank deficient")
 frozen_audit=nothing;gauge_audit=nothing
 gauge=get(config,"scdm_frozen_gauge","legacy")
 gauge in ("legacy","reselect") || throw(ArgumentError("Invalid frozen gauge"))
 gauge=="reselect" && !get(config,"scdm_frozen",false) && throw(ArgumentError("Gauge reselection requires frozen SCDM"))
 if get(config,"scdm_frozen",false)
  bounds=frozen_bounds(config);halfwidth=2.
  prefix=get(config,"scdm_frozen_prefix",0)
  frz_per_k = Vector{Vector{Int}}(undef, length(E))
  protected_total = 0
  for k in eachindex(E)
   if kramers_trs
    ids_k, prot_k = frozen_indices_soc(E[k], config)
    protected_total += prot_k
    frz_per_k[k] = ids_k
   else
    frz_per_k[k] = frozen_indices(E[k], config;k=k)
   end
  end
  counts=[length(union(collect(1:prefix),frz_per_k[k])) for k in eachindex(E)]
  excessive=findall(counts.>nw)
  isempty(excessive) || error("Frozen count exceeds num_wann at k indices $(excessive), counts $(counts[excessive]), num_wann=$nw")
  if kramers_trs
   all(iseven, counts) || error("Non-magnetic SOC frozen counts must be even at all k, got $(counts)")
  end
  frozen_audit=Any[]
  for k in eachindex(U)
   U[k],audit=frozen_complete(U[k],X[k][:,selected["columns"]],E[k],config["fermi_level"],halfwidth,
      weights(E[k],kind,centers[k],sigma;mix=get(config,"scdm_weight_mix",0.5));align=gauge=="legacy",bounds=bounds,prefix=prefix,allow_rank_deficient_alignment=allow_rank_deficient_alignment,indices=frz_per_k[k]);push!(frozen_audit,audit)
  end
  gauge_min=minimum(a["gauge_min_singular"] for a in frozen_audit)
  if gauge=="legacy" && gauge_min<1e-8
   @warn "Frozen SCDM gauge alignment is ill-conditioned; interpolation may be perturbation-sensitive" minimum_singular=gauge_min
  end
  if gauge=="reselect"
   overlaps===nothing && throw(ArgumentError("Frozen gauge reselection requires overlaps"))
   U,gauge_audit=reselect_frozen_gauge(U,C;overlaps=overlaps,basis=basis in ("mulliken","dual") ? basis : "lowdin",anchor=get(config,"scdm_anchor","optimal"))
  end
 end
 return U,Dict("spinful"=>spinful,"frozen_counts_all_even"=>(frozen_audit===nothing ? true : all(a->iseven(a["frozen_count"]),frozen_audit)),"frozen_allow_rank_deficient_alignment"=>allow_rank_deficient_alignment,"frozen_gauge"=>gauge,"gauge_reselection"=>gauge_audit,"frozen"=>frozen_audit,"selected"=>selected,"candidates"=>anchor_audit,"gram_eigenvalues"=>spectra,
  "frozen_policy"=>get(config,"scdm_frozen_policy","window"),"frozen_gap_delta_eV"=>get(config,"scdm_frozen_gap_delta",nothing),
  "frozen_clipped_to_manifold"=>get(config,"scdm_frozen_clip_to_manifold",false),
  "column_pool"=>collect(pool),"frozen_bounds_relative_eV"=>get(config,"scdm_frozen",false) ? frozen_bounds(config) : nothing,
  "basis"=>basis,"kernel"=>kind,"mu_eV"=>mu,"mu_policy"=>get(config,"scdm_mu_policy","constant"),"mu_per_k_eV"=>centers,"sigma_eV"=>sigma,
  "has_frozen_window"=>get(config,"scdm_frozen",false),"anchor_rule"=>get(config,"scdm_anchor","optimal"))
end
end
