"""Weighted SCDM-k in the PAO coefficient convention (Damle & Lin, Sec. 4.4).
The optional Lowdin-AO representation changes column selection, not the eigenproblem.
"""
module scdm_entanglement
using LinearAlgebra, SparseArrays, SpecialFunctions
using ..kmesh: foreach_k, k_chunks, constructmeshkpts, is_hermitian_R_dict, mul_adjoint_csc_sum!
export weights, weighted_adjoint, construct, select_columns, select_columns_paired, frozen_indices_soc, clear_cache!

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
 symR::Bool
end
_LazySMul(store::S, k::Int) where {S} = _LazySMul{S}(store, k, is_hermitian_R_dict(store.S_R))
function Base.:*(op::_LazySMul, C::AbstractMatrix{ComplexF64})
 kv = @view op.store.ks[:, op.k]
 k1, k2, k3 = kv[1], kv[2], kv[3]
 Y = zeros(ComplexF64, size(C))
 if op.symR
  for (r, v) in op.store.S_R
   ph = cis(2π * (k1*r[1] + k2*r[2] + k3*r[3]))
   mul!(Y, v, C, ph, one(ComplexF64))
  end
 else
  for (r, v) in op.store.S_R
   ph = cis(2π * (k1*r[1] + k2*r[2] + k3*r[3]))
   mul!(Y, v, C, 0.5 * ph, one(ComplexF64))
   mul!(Y, adjoint(v), C, 0.5 * conj(ph), one(ComplexF64))
  end
 end
 return Y
end
_overlap_for_k(overlaps, k::Int, basis::AbstractString; symR::Union{Nothing,Bool}=nothing) =
 (overlaps === nothing) ? nothing :
 (basis in ("dual", "mulliken") && hasproperty(overlaps, :S_R) && hasproperty(overlaps, :ks)) ?
 _LazySMul(overlaps, k, symR === nothing ? is_hermitian_R_dict(overlaps.S_R) : symR) : overlaps[k]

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
  score=minimum(begin; A = Matrix{ComplexF64}(@view(x[:,columns])); minimum(eigvals(Hermitian(A'*A))); end for x in X)
  row=Dict("anchor_index"=>fixed_anchor_index,"columns"=>columns,"min_eigenvalue"=>score,"fixed"=>true)
  return row,Any[row]
 end
 anchors = anchor=="gamma" ? [1] : collect(eachindex(X))
 col_list = Vector{Vector{Int}}(undef, length(anchors))
 foreach_k(length(anchors)) do ia, _
  Xa = Matrix{ComplexF64}(X[anchors[ia]])
  col_list[ia] = Vector{Int}(qr!(Xa, ColumnNorm()).p[1:nw])
 end
 uniq_keys = Tuple[]; key_seen = Set{Tuple}()
 for c in col_list
  k = Tuple(c)
  if !(k in key_seen); push!(key_seen, k); push!(uniq_keys, k); end
 end
 uniq_scores = Vector{Float64}(undef, length(uniq_keys))
 foreach_k(length(uniq_keys)) do ik, _
  local cols_u = collect(uniq_keys[ik])
  uniq_scores[ik] = minimum(begin; local A = Matrix{ComplexF64}(@view(x[:,cols_u])); minimum(eigvals(Hermitian(A'*A))); end for x in X)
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
 symR = (basis in ("dual", "mulliken") && hasproperty(overlaps, :S_R)) ? is_hermitian_R_dict(overlaps.S_R) : nothing
 # Z[k] is the adjoint of the completed orthonormal-AO Wannier frame.
 Z=[U[k]'*weighted_adjoint(C[k],ones(size(C[k],2));basis=basis,overlap=_overlap_for_k(overlaps,k,basis;symR=symR)) for k in eachindex(U)]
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
 anchors = anchor == "gamma" ? [1] : collect(eachindex(X))
 col_list = Vector{Vector{Int}}(undef, length(anchors))
 foreach_k(length(anchors)) do ia, _
  col_list[ia] = block2_pivoted_columns(X[anchors[ia]], pairs, npair)
 end
 uniq_keys = Tuple[]; key_seen = Set{Tuple}()
 for c in col_list
  k = Tuple(c)
  if !(k in key_seen); push!(key_seen, k); push!(uniq_keys, k); end
 end
 uniq_scores = Vector{Float64}(undef, length(uniq_keys))
 foreach_k(length(uniq_keys)) do ik, _
  local cols_u = collect(uniq_keys[ik])
  uniq_scores[ik] = minimum(begin; local A = @view(x[:, cols_u]); minimum(eigvals(Hermitian(A' * A))); end for x in X)
 end
 cache = Dict{Tuple,Float64}(uniq_keys[i] => uniq_scores[i] for i in eachindex(uniq_keys))
 rows = Any[]; best = nothing
 for (ia, a) in enumerate(anchors)
  columns = col_list[ia]; score = cache[Tuple(columns)]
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

# ==============================================================================
# Two-level SCDM cache (Level 1: unweighted basis B[k] = (S*C)' or (sqrt(S)*C)'
# with strictly verified TRS conjugate-pair folding; Level 2: full pivoted QR
# column permutations reused across candidate nw values)
# ==============================================================================
struct _BasisCacheEntry
 B_rep::Vector{Union{Nothing,Matrix{ComplexF64}}}
 partners::Vector{Int}                          # 0 => irreducible, rep > 0 => verified -k partner of rep
 exact_conj::BitVector                          # true iff C[k] == conj(C[rep]) directly
 unitaries::Vector{Union{Nothing,Matrix{ComplexF64}}} # Q with C[k] == conj(C[rep]) * Q when !exact_conj
 symR::Bool
end

const _CACHE_LOCK = ReentrantLock()
const _BASIS_CACHE = Vector{Pair{Any, _BasisCacheEntry}}()
const _BASIS_CACHE_MAX = 4
const _INFLIGHT_BASIS = Dict{Any, Base.Event}()
const _QR_CACHE = Vector{Pair{Any, Tuple{Int, Vector{Vector{Int}}}}}()
const _QR_CACHE_MAX = 4
const _INFLIGHT_QR = Dict{Any, Base.Event}()
const _PAIRED_QR_CACHE = Vector{Pair{Any, Tuple{Int, Vector{Vector{Int}}}}}()
const _PAIRED_QR_CACHE_MAX = 4
const _INFLIGHT_PAIRED_QR = Dict{Any, Base.Event}()

"""Release all cached SCDM unweighted basis matrices and pivoted QR permutations."""
function clear_cache!()
 lock(_CACHE_LOCK) do
  empty!(_BASIS_CACHE)
  empty!(_QR_CACHE)
  empty!(_PAIRED_QR_CACHE)
 end
 return nothing
end

# Exact lazy-verified read-only pivoted MGS (DGKS reorthogonalized) for wide m x n matrices (m << n).
# Produces identical pivots to LAPACK zgeqp3 while reading A contiguously without mutating or swapping columns,
# and only computing the first k_need pivots.
function _qrcp_mgs_pivots(A::AbstractMatrix{ComplexF64}, k_need::Int)
 m, n = size(A)
 k = min(k_need, m, n)
 d = Vector{Float64}(undef, n)
 d0 = Vector{Float64}(undef, n)
 @inbounds for j in 1:n
  s = 0.0
  for i in 1:m
   s += abs2(A[i, j])
  end
  d[j] = s
  d0[j] = s
 end
 piv = Vector{Int}(undef, k)
 used = falses(n)
 Q = Matrix{ComplexF64}(undef, m, k)
 v = Vector{ComplexF64}(undef, m)
 h = Vector{ComplexF64}(undef, k)
 r = Vector{ComplexF64}(undef, n)
 for s in 1:k
  best_j = 0
  best_val = -1.0
  @inbounds for j in 1:n
   if !used[j] && d[j] > best_val
    best_val = d[j]
    best_j = j
   end
  end
  # Lazy exact residual norm^2 verification when cancellation is possible on the leading candidate
  if best_j > 0 && s > 1 && d0[best_j] > 0.0 && d[best_j] < 1e-4 * d0[best_j]
   Qprev = @view Q[:, 1:s-1]
   lazy_tries = 0
   while best_j > 0 && d0[best_j] > 0.0 && d[best_j] < 1e-4 * d0[best_j] && lazy_tries < 64
    lazy_tries += 1
    @inbounds for i in 1:m; v[i] = A[i, best_j]; end
    mul!(@view(h[1:s-1]), Qprev', v)
    mul!(v, Qprev, @view(h[1:s-1]), -1.0, 1.0)
    nv = 0.0
    @inbounds for i in 1:m; nv += abs2(v[i]); end
    d[best_j] = nv
    d0[best_j] = nv
    # Re-scan for the true maximum
    new_j = 0; new_val = -1.0
    @inbounds for j in 1:n
     if !used[j] && d[j] > new_val
      new_val = d[j]
      new_j = j
     end
    end
    best_j = new_j; best_val = new_val
   end
   # Full sweep safeguard if >64 candidates hit severe cancellation
   if best_j > 0 && d0[best_j] > 0.0 && d[best_j] < 1e-4 * d0[best_j]
    @inbounds for j in 1:n
     if !used[j] && d0[j] > 0.0 && d[j] < 1e-4 * d0[j]
      for i in 1:m; v[i] = A[i, j]; end
      mul!(@view(h[1:s-1]), Qprev', v)
      mul!(v, Qprev, @view(h[1:s-1]), -1.0, 1.0)
      nv = 0.0
      for i in 1:m; nv += abs2(v[i]); end
      d[j] = nv
      d0[j] = nv
     end
    end
    best_j = 0; best_val = -1.0
    @inbounds for j in 1:n
     if !used[j] && d[j] > best_val
      best_val = d[j]
      best_j = j
     end
    end
   end
  end
  if best_j == 0
   for t in s:k
    for j in 1:n
     if !used[j]; piv[t] = j; used[j] = true; break; end
    end
   end
   break
  end
  piv[s] = best_j
  used[best_j] = true
  d[best_j] = -1.0
  @inbounds for i in 1:m; v[i] = A[i, best_j]; end
  if s > 1
   Qprev = @view Q[:, 1:s-1]
   for _ in 1:2
    mul!(@view(h[1:s-1]), Qprev', v)
    mul!(v, Qprev, @view(h[1:s-1]), -1.0, 1.0)
   end
  end
  nv = norm(v)
  if nv <= 1e-15
   for t in s+1:k
    for j in 1:n
     if !used[j]; piv[t] = j; used[j] = true; break; end
    end
   end
   break
  end
  inv_nv = 1.0 / nv
  qs = @view Q[:, s]
  @inbounds for i in 1:m; qs[i] = v[i] * inv_nv; end
  if s < k
   mul!(r, A', qs)
   @inbounds for j in 1:n
    if !used[j]
     val = d[j] - abs2(r[j])
     d[j] = val > 0.0 ? val : 0.0
    end
   end
  end
 end
 return piv
end

function _c_quick_sig(C)
 h = hash(length(C))
 for idx in (1, max(1, length(C) ÷ 2), length(C))
  M = C[idx]
  h = hash(size(M), h)
  len = length(M)
  len == 0 && continue
  for p in (1, max(1, len ÷ 3), max(1, (2 * len) ÷ 3), len)
   h = hash(M[p], h)
  end
 end
 return h
end

function _mat_is_conj(A::AbstractMatrix, B::AbstractMatrix, tol::Float64)
 size(A) == size(B) || return false
 if A isa SparseMatrixCSC && B isa SparseMatrixCSC
  A.colptr == B.colptr && A.rowval == B.rowval || return maximum(abs, A - conj.(B); init=0.0) <= tol
  nzA = nonzeros(A); nzB = nonzeros(B)
  @inbounds for i in eachindex(nzA)
   abs(nzA[i] - conj(nzB[i])) <= tol || return false
  end
  return true
 end
 @inbounds for i in eachindex(A)
  abs(A[i] - conj(B[i])) <= tol || return false
 end
 return true
end

function _s_blocks_are_real(S_R::AbstractDict; tol::Float64=1e-12)
 for v in values(S_R)
  eltype(v) <: Real && continue
  nz = v isa SparseMatrixCSC ? nonzeros(v) : v
  @inbounds for x in nz
   abs(imag(x)) <= tol || return false
  end
 end
 return true
end

function _find_minus_k_candidates(ks::AbstractMatrix{Float64})
 nk = size(ks, 2)
 cand = zeros(Int, nk)
 # Quantize fractional k to 1e-9 on [0,1) for O(nk) lookup
 scale = 1_000_000_000.0
 qmap = Dict{NTuple{3,Int64}, Int}()
 qk = Vector{NTuple{3,Int64}}(undef, nk)
 @inbounds for k in 1:nk
  t1 = mod(round(Int64, mod(ks[1, k], 1.0) * scale), Int64(1_000_000_000))
  t2 = mod(round(Int64, mod(ks[2, k], 1.0) * scale), Int64(1_000_000_000))
  t3 = mod(round(Int64, mod(ks[3, k], 1.0) * scale), Int64(1_000_000_000))
  key = (t1, t2, t3)
  qk[k] = key
  haskey(qmap, key) || (qmap[key] = k)
 end
 @inbounds for k in 1:nk
  t1, t2, t3 = qk[k]
  mk = (mod(-t1, Int64(1_000_000_000)), mod(-t2, Int64(1_000_000_000)), mod(-t3, Int64(1_000_000_000)))
  rep = get(qmap, mk, 0)
  if 1 <= rep < k
   # Verify exact wrap distance < 1e-8
   ok = true
   for d in 1:3
    s = mod(ks[d, rep] + ks[d, k], 1.0)
    if min(s, 1.0 - s) > 1e-8
     ok = false; break
    end
   end
   ok && (cand[k] = rep)
  end
 end
 return cand
end

function _lowdin_sqrt_mul(overlap, Ck::AbstractMatrix{ComplexF64})
 n = size(Ck, 1)
 Sd = Matrix{ComplexF64}(undef, n, n)
 if overlap isa SparseMatrixCSC
  fill!(Sd, zero(ComplexF64))
  rv = rowvals(overlap); nz = nonzeros(overlap)
  @inbounds for col in 1:n
   for p in nzrange(overlap, col)
    r = rv[p]
    v = ComplexF64(nz[p])
    Sd[r, col] += 0.5 * v
    Sd[col, r] += 0.5 * conj(v)
   end
  end
 else
  @inbounds for j in 1:n
   Sd[j, j] = ComplexF64(real(overlap[j, j]), 0.0)
   for i in 1:(j - 1)
    v = 0.5 * (ComplexF64(overlap[i, j]) + conj(ComplexF64(overlap[j, i])))
    Sd[i, j] = v
    Sd[j, i] = conj(v)
   end
  end
 end
 F = eigen!(Hermitian(Sd))
 V = F.vectors
 VtC = V' * Ck
 @inbounds for col in axes(VtC, 2), i in axes(VtC, 1)
  ev = F.values[i]
  VtC[i, col] *= (ev >= 0.0 ? sqrt(ev) : sqrt(ComplexF64(ev)))
 end
 return V * VtC
end

function _compute_unweighted_adjoint(Ck::AbstractMatrix{ComplexF64}, overlap, basis::AbstractString)
 if basis == "pao"
  return Matrix{ComplexF64}(Ck')
 elseif basis in ("dual", "mulliken")
  if overlap isa _LazySMul
   kv = @view overlap.store.ks[:, overlap.k]
   return mul_adjoint_csc_sum!(Matrix{ComplexF64}(Ck'), overlap.store.S_R,
                               Float64(kv[1]), Float64(kv[2]), Float64(kv[3]), overlap.symR)
  end
  return Matrix{ComplexF64}((overlap * Ck)')
 else
  # lowdin: O(N^2 nb) instead of O(N^3) dense sqrt(S) materialization, single dense buffer
  return Matrix{ComplexF64}(_lowdin_sqrt_mul(overlap, Ck)')
 end
end

function _get_or_build_basis_cache(E, C, overlaps, basis::AbstractString, spinful::Bool, config)
 nk = length(C)
 n_ao, nb = size(C[1])
 bkey = (objectid(C), objectid(overlaps), String(basis), spinful, nk, n_ao, nb, _c_quick_sig(C))
 my_ev = nothing
 while true
  hit = nothing
  wait_ev = nothing
  lock(_CACHE_LOCK) do
   for (k, v) in _BASIS_CACHE
    if k == bkey
     hit = v
     break
    end
   end
   if hit === nothing
    if haskey(_INFLIGHT_BASIS, bkey)
     wait_ev = _INFLIGHT_BASIS[bkey]
    else
     my_ev = Base.Event()
     _INFLIGHT_BASIS[bkey] = my_ev
    end
   end
  end
  hit !== nothing && return bkey, hit
  if wait_ev !== nothing
   wait(wait_ev)
   continue
  end
  break
 end
 try

 is_lazy = (overlaps !== nothing && hasproperty(overlaps, :S_R) && hasproperty(overlaps, :ks))
 symR = is_lazy ? is_hermitian_R_dict(overlaps.S_R) : false

 # Strictly guarded spinless TRS conjugate-pair detection:
 # NEVER enabled for spinful (SOC / noncollinear magnetic) inputs.
 partners = zeros(Int, nk)
 exact_conj = falses(nk)
 unitaries = Vector{Union{Nothing,Matrix{ComplexF64}}}(undef, nk)
 fill!(unitaries, nothing)
 cand_unitary = zeros(Int, nk)

 if !spinful && nk > 1
  ks_use = if is_lazy
   overlaps.ks
  elseif haskey(config, "kmesh")
   m = Int.(config["kmesh"])
   prod(m) == nk ? constructmeshkpts(m) : nothing
  else
   nothing
  end
  if ks_use !== nothing && size(ks_use, 1) >= 3 && size(ks_use, 2) == nk
   cand = _find_minus_k_candidates(ks_use)
   s_real_lazy = is_lazy ? _s_blocks_are_real(overlaps.S_R) : false
   for k in 1:nk
    rep = cand[k]
    rep == 0 && continue
    (length(E[k]) == length(E[rep]) && size(C[k]) == size(C[rep])) || continue
    maximum(abs, E[k] .- E[rep]; init=0.0) <= 1e-8 || continue
    s_ok = if basis == "pao"
     true
    elseif is_lazy
     s_real_lazy
    else
     _mat_is_conj(overlaps[k], overlaps[rep], 1e-11)
    end
    s_ok || continue
    if _mat_is_conj(C[k], C[rep], 1e-11)
     partners[k] = rep
     exact_conj[k] = true
    elseif basis != "pao"
     # Candidate for general unitary gauge relation C[k] = conj(C[rep]) * Q
     cand_unitary[k] = rep
    end
   end
  end
 end

 # Compute B_rep[k] for all irreducible k-points first (in parallel)
 B_rep = Vector{Union{Nothing,Matrix{ComplexF64}}}(undef, nk)
 fill!(B_rep, nothing)
 irred = [k for k in 1:nk if partners[k] == 0 && cand_unitary[k] == 0]
 foreach_k(length(irred)) do idx, _
  local kk = irred[idx]
  B_rep[kk] = _compute_unweighted_adjoint(C[kk], _overlap_for_k(overlaps, kk, basis; symR=symR), basis)
 end

 # Verify general unitary gauge relation C[k] = conj(C[rep]) * Q on remaining candidates in parallel;
 # any pair that fails strict unitarity + spectral commutation falls back to explicit computation.
 cand_ks = [k for k in 1:nk if cand_unitary[k] != 0]
 if !isempty(cand_ks)
  cand_ok = falses(length(cand_ks))
  cand_Q = Vector{Union{Nothing,Matrix{ComplexF64}}}(undef, length(cand_ks))
  fill!(cand_Q, nothing)
  foreach_k(length(cand_ks)) do idx, _
   local k = cand_ks[idx]
   local rep = cand_unitary[k]
   local Q = if basis in ("dual", "mulliken")
    conj(B_rep[rep]) * C[k]
   else
    local SC_rep = overlaps[rep] * C[rep]
    transpose(SC_rep) * C[k]
   end
   if norm(Q' * Q - I) <= 1e-10 && maximum(abs, Q' * Diagonal(E[rep]) * Q - Diagonal(E[k]); init=0.0) <= 1e-7
    cand_ok[idx] = true
    cand_Q[idx] = Q
   end
  end
  need_explicit = Int[]
  for idx in eachindex(cand_ks)
   k = cand_ks[idx]
   if cand_ok[idx]
    partners[k] = cand_unitary[k]
    exact_conj[k] = false
    unitaries[k] = cand_Q[idx]
   else
    push!(need_explicit, k)
   end
  end
  if !isempty(need_explicit)
   foreach_k(length(need_explicit)) do idx, _
    local kk = need_explicit[idx]
    B_rep[kk] = _compute_unweighted_adjoint(C[kk], _overlap_for_k(overlaps, kk, basis; symR=symR), basis)
   end
  end
 end

 entry = _BasisCacheEntry(B_rep, partners, exact_conj, unitaries, symR)
 lock(_CACHE_LOCK) do
  filter!(p -> p.first != bkey, _BASIS_CACHE)
  push!(_BASIS_CACHE, bkey => entry)
  while length(_BASIS_CACHE) > _BASIS_CACHE_MAX
   popfirst!(_BASIS_CACHE)
  end
 end
 return bkey, entry
 finally
  lock(_CACHE_LOCK) do
   if haskey(_INFLIGHT_BASIS, bkey) && _INFLIGHT_BASIS[bkey] === my_ev
    delete!(_INFLIGHT_BASIS, bkey)
   end
  end
  my_ev !== nothing && notify(my_ev)
 end
end

@inline function _get_X_cols(entry::_BasisCacheEntry, w_k::Vector{Float64}, k::Int, cols::AbstractVector{Int})
 rep = entry.partners[k]
 if rep == 0
  return w_k .* @view(entry.B_rep[k][:, cols])
 elseif entry.exact_conj[k]
  return w_k .* conj.(@view(entry.B_rep[rep][:, cols]))
 else
  Q = entry.unitaries[k]
  return w_k .* (Q' * conj.(@view(entry.B_rep[rep][:, cols])))
 end
end

function _fill_weighted_pool!(buf::Matrix{ComplexF64}, entry::_BasisCacheEntry, w_k::Vector{Float64}, k::Int, pool::Vector{Int}, is_full_pool::Bool)
 rep = entry.partners[k]
 nb, np = size(buf)
 if rep == 0
  B = entry.B_rep[k]
  if is_full_pool
   @inbounds for j in 1:np, i in 1:nb
    buf[i, j] = w_k[i] * B[i, j]
   end
  else
   @inbounds for j in 1:np
    col = pool[j]
    for i in 1:nb
     buf[i, j] = w_k[i] * B[i, col]
    end
   end
  end
 elseif entry.exact_conj[k]
  B = entry.B_rep[rep]
  if is_full_pool
   @inbounds for j in 1:np, i in 1:nb
    buf[i, j] = w_k[i] * conj(B[i, j])
   end
  else
   @inbounds for j in 1:np
    col = pool[j]
    for i in 1:nb
     buf[i, j] = w_k[i] * conj(B[i, col])
    end
   end
  end
 else
  Q = entry.unitaries[k]
  B = entry.B_rep[rep]
  sub = is_full_pool ? conj.(B) : conj.(B[:, pool])
  mul!(buf, Q', sub)
  @inbounds for j in 1:np, i in 1:nb
   buf[i, j] *= w_k[i]
  end
 end
 return buf
end

function _select_columns_cached(entry::_BasisCacheEntry, bkey, W::Vector{Vector{Float64}}, pool::Vector{Int},
                                nw::Int, kind::AbstractString, centers, sigma, mix_val;
                                anchor="optimal", fixed_anchor_index=nothing, fixed_columns=nothing)
 anchor in ("optimal","gamma") || throw(ArgumentError("scdm_anchor must be optimal or gamma"))
 nk = length(W)
 nb = length(W[1])
 np = length(pool)
 0 < nw <= min(nb, np) || throw(ArgumentError("Invalid Wannier dimension"))
 is_full_pool = (np == size(entry.B_rep[1], 2) && all(i -> pool[i] == i, 1:np))

 # Determine which k-points have identical Gram spectrum to their TRS partner (when weights match too)
 eq_partner = zeros(Int, nk)
 for k in 1:nk
  rep = entry.partners[k]
  if rep > 0 && length(W[k]) == length(W[rep]) && maximum(abs, W[k] .- W[rep]; init=0.0) <= 1e-11
   eq_partner[k] = rep
  end
 end
 k_eval = [k for k in 1:nk if eq_partner[k] == 0]

 if fixed_anchor_index !== nothing || fixed_columns !== nothing
  fixed_anchor_index isa Integer && 1 <= fixed_anchor_index <= nk || throw(ArgumentError("Invalid fixed SCDM anchor index"))
  fixed_columns isa AbstractVector && length(fixed_columns) == nw && length(unique(fixed_columns)) == nw &&
   all(c -> c isa Integer && 1 <= c <= np, fixed_columns) || throw(ArgumentError("Invalid fixed SCDM columns"))
  columns = Int.(fixed_columns)
  fixed_global_cols = pool[columns]
  score = minimum(begin; local A = _get_X_cols(entry, W[k], k, fixed_global_cols); minimum(eigvals(Hermitian(A' * A))); end for k in k_eval)
  row = Dict("anchor_index" => fixed_anchor_index, "columns" => columns, "min_eigenvalue" => score, "fixed" => true)
  return row, Any[row]
 end

 anchors = anchor == "gamma" ? [1] : collect(1:nk)
 qkey = (bkey, String(kind), Tuple(Float64.(centers)), Float64(sigma), Float64(mix_val), hash(pool), String(anchor))
 p_rank = min(nb, np)
 pivots = nothing
 prev_k_cached = 0
 my_qev = nothing
 while true
  wait_ev = nothing
  lock(_CACHE_LOCK) do
   for (k, v) in _QR_CACHE
    if k == qkey
     prev_k_cached = v[1]
     if prev_k_cached >= nw
      pivots = v[2]
     end
     break
    end
   end
   if pivots === nothing
    if haskey(_INFLIGHT_QR, qkey)
     wait_ev = _INFLIGHT_QR[qkey]
    else
     my_qev = Base.Event()
     _INFLIGHT_QR[qkey] = my_qev
    end
   end
  end
  pivots !== nothing && break
  if wait_ev !== nothing
   wait(wait_ev)
   continue
  end
  break
 end

 if pivots === nothing
  try
   # For very wide matrices (np >= 20000), compute only k_need = nw pivots on first call
   # (4.2x faster than full zgeqp3); if a subsequent larger nw misses, compute full p_rank.
   k_need = (prev_k_cached == 0 && np >= 20000) ? nw : p_rank
   use_mgs = (np >= 4 * nb && np >= 256)
   pivots = Vector{Vector{Int}}(undef, length(anchors))
   # Run QRCP only on irreducible anchors (skip TRS partners with matching weights)
   irred_ia = Int[]
   partner_ia = Tuple{Int,Int}[]
   anchor_pos = Dict{Int,Int}(anchors[ia] => ia for ia in eachindex(anchors))
   for (ia, a) in enumerate(anchors)
    rep = eq_partner[a]
    if rep > 0 && haskey(anchor_pos, rep)
     push!(partner_ia, (ia, anchor_pos[rep]))
    else
     push!(irred_ia, ia)
    end
   end
   nchunks = length(k_chunks(length(irred_ia)))
   qr_bufs = [Matrix{ComplexF64}(undef, nb, np) for _ in 1:nchunks]
   foreach_k(length(irred_ia)) do idx, c
    local ia = irred_ia[idx]
    local a = anchors[ia]
    local buf = qr_bufs[c]
    _fill_weighted_pool!(buf, entry, W[a], a, pool, is_full_pool)
    if use_mgs
     pivots[ia] = _qrcp_mgs_pivots(buf, k_need)
    else
     pivots[ia] = Vector{Int}(qr!(buf, ColumnNorm()).p[1:k_need])
    end
   end
   for (ia, rep_ia) in partner_ia
    pivots[ia] = pivots[rep_ia]
   end
   lock(_CACHE_LOCK) do
    filter!(p -> p.first != qkey, _QR_CACHE)
    push!(_QR_CACHE, qkey => (k_need, pivots))
    while length(_QR_CACHE) > _QR_CACHE_MAX
     popfirst!(_QR_CACHE)
    end
   end
  finally
   lock(_CACHE_LOCK) do
    if haskey(_INFLIGHT_QR, qkey) && _INFLIGHT_QR[qkey] === my_qev
     delete!(_INFLIGHT_QR, qkey)
    end
   end
   my_qev !== nothing && notify(my_qev)
  end
 end

 col_list = [pivots[ia][1:nw] for ia in eachindex(anchors)]
 uniq_keys = Tuple[]; key_seen = Set{Tuple}()
 for c in col_list
  k = Tuple(c)
  if !(k in key_seen); push!(key_seen, k); push!(uniq_keys, k); end
 end
 uniq_scores = Vector{Float64}(undef, length(uniq_keys))
 foreach_k(length(uniq_keys)) do ik, _
  local cols_ik = pool[collect(uniq_keys[ik])]
  local smin = Inf
  for k_idx in k_eval
   local A = _get_X_cols(entry, W[k_idx], k_idx, cols_ik)
   local ev = minimum(eigvals(Hermitian(A' * A)))
   ev < smin && (smin = ev)
  end
  uniq_scores[ik] = smin
 end
 cache = Dict{Tuple,Float64}(uniq_keys[i] => uniq_scores[i] for i in eachindex(uniq_keys))
 rows = Any[]; best = nothing
 for (ia, a) in enumerate(anchors)
  columns = col_list[ia]; score = cache[Tuple(columns)]
  row = Dict("anchor_index" => a, "columns" => columns, "min_eigenvalue" => score)
  push!(rows, row)
  (best === nothing || score > best["min_eigenvalue"]) && (best = row)
 end
 return best, rows
end

function construct(E,C,config;overlaps=nothing,spinful::Bool=false,site_norbits=nothing)
 length(E)==length(C) || throw(DimensionMismatch("k point count differs"))
 # Distinguish non-magnetic SOC (Kramers TRS pairing) from non-collinear magnetic spinors (broken TRS)
 kramers_trs = spinful && Bool(get(config, "soc_kramers_trs", true))
 allow_rank_deficient_alignment=get(config,"scdm_frozen_allow_rank_deficient_alignment",true)
 allow_rank_deficient_alignment isa Bool || throw(ArgumentError("scdm_frozen_allow_rank_deficient_alignment must be boolean"))
 kind=get(config,"scdm_entanglement","erfc")
 basis=get(config,"scdm_basis",get(config,"eigensolver","dense")=="sparse_interior" ? "mulliken" : "pao")
 basis in ("pao","lowdin","dual","mulliken") || throw(ArgumentError("scdm_basis must be pao, dual or lowdin"))
 basis=="lowdin" && size(first(C),1)>20000 && error("Dense Löwdin exceeds 20000 orbitals; use scdm_basis=mulliken")
 mu=config["scdm_mu"];centers=weight_centers(E,config);sigma=config["scdm_sigma"];nw=config["num_wann"]
 basis!="pao" && (overlaps===nothing || length(overlaps)!=length(C)) && throw(ArgumentError("Lowdin-AO needs S(k)"))
 mix_val=get(config,"scdm_weight_mix",0.5)
 W = [weights(E[k], kind, centers[k], sigma; mix=mix_val) for k in eachindex(E)]
 bkey, entry = _get_or_build_basis_cache(E, C, overlaps, basis, spinful, config)
 n_ao = size(C[1], 1)
 pool_raw = get(config,"scdm_column_pool",collect(1:n_ao))
 pool_raw isa AbstractVector && all(x->x isa Integer,pool_raw) && length(unique(pool_raw))==length(pool_raw) &&
  length(pool_raw)>=nw && all(1 .<= pool_raw .<= n_ao) || throw(ArgumentError("Invalid SCDM AO column pool"))
 pool = Int.(pool_raw)
 fixed_columns=get(config,"scdm_fixed_columns",nothing)
 if fixed_columns!==nothing
  all(c->c in pool,fixed_columns) || throw(ArgumentError("Fixed SCDM column outside column pool"))
  fixed_columns=[findfirst(==(c),pool) for c in fixed_columns]
 end
 if kramers_trs
  iseven(nw) || throw(ArgumentError("Non-magnetic SOC requires even num_wann, got $nw"))
  site_norbits !== nothing || throw(ArgumentError("Spinful SCDM requires site_norbits"))
  pairs = paired_column_indices(pool, Int.(site_norbits))
  if fixed_columns !== nothing
   selected,anchor_audit=_select_columns_cached(entry, bkey, W, pool, nw, kind, centers, sigma, mix_val;
    anchor=get(config,"scdm_anchor","optimal"),
    fixed_anchor_index=get(config,"scdm_fixed_anchor_index",nothing),fixed_columns=fixed_columns)
   for row in anchor_audit;row["columns"]=pool[row["columns"]];end
  else
   # Spinful SOC paired QR uses cached unweighted B_rep + single-flight paired pivot cache
   X_soc = [W[k] .* entry.B_rep[k] for k in eachindex(C)]
   anchor_mode = get(config,"scdm_anchor","optimal")
   pkey = (bkey, String(kind), Tuple(Float64.(centers)), Float64(sigma), Float64(mix_val), hash(pairs), String(anchor_mode))
   npair = nw ÷ 2
   anchors_soc = anchor_mode == "gamma" ? [1] : collect(eachindex(X_soc))
   cached_pcols = nothing
   my_pev = nothing
   while true
    wait_ev = nothing
    lock(_CACHE_LOCK) do
     for (k, v) in _PAIRED_QR_CACHE
      if k == pkey && v[1] >= npair
       cached_pcols = v[2]
       break
      end
     end
     if cached_pcols === nothing
      if haskey(_INFLIGHT_PAIRED_QR, pkey)
       wait_ev = _INFLIGHT_PAIRED_QR[pkey]
      else
       my_pev = Base.Event()
       _INFLIGHT_PAIRED_QR[pkey] = my_pev
      end
     end
    end
    cached_pcols !== nothing && break
    if wait_ev !== nothing
     wait(wait_ev)
     continue
    end
    break
   end
   if cached_pcols === nothing
    try
     max_npair = min(length(pairs), minimum(size(x, 1) for x in X_soc) ÷ 2)
     # Compute up to max(npair, min(max_npair, nw)) so larger parallel candidates share pivots
     npair_compute = min(max_npair, max(npair, min(max_npair, npair + 8)))
     pcols = Vector{Vector{Int}}(undef, length(anchors_soc))
     foreach_k(length(anchors_soc)) do ia, _
      pcols[ia] = block2_pivoted_columns(X_soc[anchors_soc[ia]], pairs, npair_compute)
     end
     cached_pcols = pcols
     lock(_CACHE_LOCK) do
      filter!(p -> p.first != pkey, _PAIRED_QR_CACHE)
      push!(_PAIRED_QR_CACHE, pkey => (npair_compute, pcols))
      while length(_PAIRED_QR_CACHE) > _PAIRED_QR_CACHE_MAX
       popfirst!(_PAIRED_QR_CACHE)
      end
     end
    finally
     lock(_CACHE_LOCK) do
      if haskey(_INFLIGHT_PAIRED_QR, pkey) && _INFLIGHT_PAIRED_QR[pkey] === my_pev
       delete!(_INFLIGHT_PAIRED_QR, pkey)
      end
     end
     my_pev !== nothing && notify(my_pev)
    end
   end
   col_list_soc = [cached_pcols[ia][1:nw] for ia in eachindex(anchors_soc)]
   ukeys = Tuple[]; useen = Set{Tuple}()
   for c in col_list_soc
    tk = Tuple(c)
    if !(tk in useen); push!(useen, tk); push!(ukeys, tk); end
   end
   uscores = Vector{Float64}(undef, length(ukeys))
   foreach_k(length(ukeys)) do ik, _
    local cols_u = collect(ukeys[ik])
    uscores[ik] = minimum(begin; local A = @view(x[:, cols_u]); minimum(eigvals(Hermitian(A' * A))); end for x in X_soc)
   end
   scache = Dict{Tuple,Float64}(ukeys[i] => uscores[i] for i in eachindex(ukeys))
   anchor_audit = Any[]; selected = nothing
   for (ia, a) in enumerate(anchors_soc)
    columns = col_list_soc[ia]; score = scache[Tuple(columns)]
    row = Dict("anchor_index" => a, "columns" => columns, "min_eigenvalue" => score, "paired" => true)
    push!(anchor_audit, row)
    (selected === nothing || score > selected["min_eigenvalue"]) && (selected = row)
   end
  end
 else
  selected,anchor_audit=_select_columns_cached(entry, bkey, W, pool, nw, kind, centers, sigma, mix_val;
   anchor=get(config,"scdm_anchor","optimal"),
   fixed_anchor_index=get(config,"scdm_fixed_anchor_index",nothing),fixed_columns=fixed_columns)
  for row in anchor_audit;row["columns"]=pool[row["columns"]];end
 end
 nk = length(C)
 U=Vector{Matrix{ComplexF64}}(undef,nk);spectra=Vector{Any}(undef,nk);ok_rank=trues(nk)
 cols=Int.(selected["columns"])
 allow_rd_init = Bool(get(config, "scdm_allow_rank_deficient_init", false))
 foreach_k(nk) do k,_
  local A=_get_X_cols(entry, W[k], k, cols); local f=svd(A)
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
    ids_k, prot_k = frozen_indices_soc(E[k], config; k=k)
    protected_total += prot_k
    frz_per_k[k] = ids_k
   else
    frz_per_k[k] = frozen_indices(E[k], config; k=k)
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
   Xk_cols = _get_X_cols(entry, W[k], k, cols)
   U[k],audit=frozen_complete(U[k],Xk_cols,E[k],config["fermi_level"],halfwidth,W[k];
      align=gauge=="legacy",bounds=bounds,prefix=prefix,allow_rank_deficient_alignment=allow_rank_deficient_alignment,indices=frz_per_k[k]);push!(frozen_audit,audit)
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
