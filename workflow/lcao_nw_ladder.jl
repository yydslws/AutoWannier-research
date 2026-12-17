# SVD effective-rank and minimum-complete-shell N_W ladder for LCAOProjectability.

function _window_svd_ranks(SC, A_ids::Vector{Int}, target_ids; energy_frac::Float64=0.99)
  (isnothing(SC) || isnothing(target_ids) || isempty(A_ids)) && return (0, 0)
  nk = length(SC); nk == 0 && return (0, 0)
  ks = nk <= 12 ? collect(1:nk) : unique(round.(Int, range(1, nk; length=12)))
  cols = [SC[k][A_ids, target_ids[k]] for k in ks if !isempty(target_ids[k])]
  isempty(cols) && return (0, 0)
  M = hcat(cols...); nr, nc = size(M)
  (nr == 0 || nc == 0) && return (0, 0)
  s2 = if nr > 4 * nc
    max.(0.0, sort(eigvals(Hermitian(Matrix{ComplexF64}(M' * M))); rev=true))
  elseif nc > 4 * nr
    max.(0.0, sort(eigvals(Hermitian(Matrix{ComplexF64}(M * M'))); rev=true))
  else
    svdvals(M) .^ 2
  end
  tot = sum(s2); tot <= 1e-30 && return (0, 0)
  pv = s2 ./ tot
  r_e = something(findfirst(>=(energy_frac), cumsum(pv)), length(pv))
  ent = -sum(x > 1e-15 ? x * log(x) : 0.0 for x in pv)
  return (r_e, clamp(ceil(Int, exp(ent)), 1, length(pv)))
end

function _min_complete_shell_dim(shell_info, SC, S, target_ids, counts, n_ao::Int; delta::Float64=0.05)
  (!hasproperty(shell_info, :shell_ladder) || isnothing(SC) || isnothing(S) || isnothing(target_ids)) && return (0, NaN)
  nk = length(SC); nk == 0 && return (0, NaN)
  ks = nk <= 8 ? collect(1:nk) : unique(round.(Int, range(1, nk; length=8)))
  SC_s = SC[ks]; S_s = S[ks]; tgt_s = [target_ids[k] for k in ks]
  all(isempty, tgt_s) && return (0, NaN)
  best_dim = 0; best_pmin = -Inf
  for s_orbs in sort(shell_info.shell_ladder; by=length)
    (isempty(s_orbs) || length(s_orbs) >= n_ao || length(s_orbs) > max(512, 2 * max(1, maximum(length, tgt_s)))) && continue
    p_s = compute_projectability(SC_s, S_s, Int.(s_orbs); need_A=false, counts=counts).p
    pmin = minimum(p_s[i][b] for i in eachindex(p_s) for b in tgt_s[i])
    if pmin > best_pmin; best_pmin = pmin; best_dim = length(s_orbs); end
    pmin >= 1.0 - delta && return (length(s_orbs), pmin)
  end
  return (best_dim, isfinite(best_pmin) ? best_pmin : NaN)
end

"""Build N_W ladder from window-projection (SC)_{A,W} SVD effective rank and min complete shell (min p >= 1-delta)."""
function recommend_shell_nw_ladder(shell_info, nw_init::Int, nb_avail::Int, n_atoms::Int;
                 is_metal::Bool=false, spinful::Bool=false, max_tiers::Int=4, nf_max::Int=1,
                 SC=nothing, S=nothing, target_ids=nothing, counts=nothing, proj_delta::Float64=0.05)
  rp(x) = spinful ? (iseven(x) ? x : x + 1) : x
  nw0 = rp(max(nw_init, nf_max))
  tiers = Int[nw0]
  cap_in_pool = max(nw0, floor(Int, 0.85 * nb_avail))
  A_ref = hasproperty(shell_info, :active_ids) ? Int.(shell_info.active_ids) : (hasproperty(shell_info, :A_ids) ? Int.(shell_info.A_ids) : Int[])
  r_svd, r_eff = _window_svd_ranks(SC, A_ref, target_ids)
  n_ao = (!isnothing(SC) && !isempty(SC)) ? size(SC[1], 1) : (isempty(A_ref) ? 0 : maximum(A_ref) + 1)
  c_dim, min_p = _min_complete_shell_dim(shell_info, SC, S, target_ids, counts, n_ao; delta=proj_delta)
  for raw in (r_eff, r_svd)
    raw <= 0 && continue
    d = rp(max(raw, nf_max))
    d > nw0 && d <= cap_in_pool && !(d in tiers) && push!(tiers, d)
  end
  c_dim_p = c_dim > 0 ? rp(max(c_dim, nf_max)) : 0
  c_dim_p > nw0 && c_dim_p <= nb_avail && !(c_dim_p in tiers) && push!(tiers, c_dim_p)
  shell_dims = Int[]
  if hasproperty(shell_info, :shell_ladder)
    for s_orbs in sort(shell_info.shell_ladder; by=length)
      d = rp(length(s_orbs)); push!(shell_dims, d)
      d > nw0 && d <= nb_avail && !(d in tiers) && push!(tiers, d)
    end
  end
  if length(tiers) < 2 && cap_in_pool > nw0
    d = min(rp(ceil(Int, 1.5 * nw0)), cap_in_pool)
    d > nw0 && !(d in tiers) && push!(tiers, d)
  end
  sort!(tiers)
  length(tiers) > max_tiers && (tiers = vcat(tiers[1:(max_tiers - 1)], tiers[end]))
  c_cap = min(256, max(4 * nw0, 2 * r_svd + 16))
  c_use = (c_dim_p > 0 && c_dim_p <= c_cap) ? c_dim_p : 0
  s_use = let f = filter(d -> nw0 <= d <= c_cap, shell_dims); isempty(f) ? 0 : first(f) end
  tgt = c_use > 0 ? c_use : (r_svd > 0 ? min(256, rp(max(r_svd, nw0))) : (s_use > 0 ? s_use : nw0))
  starved_outer = (nw0 >= floor(Int, 0.85 * nb_avail) || nf_max >= floor(Int, 0.85 * nb_avail)) && (nb_avail < 256)
  tgt_exp = starved_outer ? max(tgt, min(256, rp(ceil(Int, 1.45 * max(nw0, nf_max))))) : tgt
  return (; tiers, target_nw=tgt_exp, metal_target_nw=tgt_exp, svd_rank=r_svd, svd_eff_rank=r_eff,
          min_shell_p=min_p, needs_nb_expand=(tgt_exp > nb_avail || starved_outer))
end

