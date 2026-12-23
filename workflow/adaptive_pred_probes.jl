# Companion probe/P-evaluation helpers for AdaptivePreDSelect (Tasks 94/101).
function _eval_p_on_cached_probes(SC, DGS, EM, m, W, probe_cache, win::Tuple{Float64,Float64}, ef::Float64;
                  wout_thr::Float64=0.25)
  n_p = length(probe_cache)
  eps = Vector{Vector{Float64}}(undef, n_p)
  P_mats = Vector{Matrix{ComplexF64}}(undef, n_p)
  clean_flags = falses(n_p)
  max_whi = 0.0; max_wlo = 0.0; max_wunk = 0.0; min_smin = 1.0; up_sp = 0; lo_sp = 0
  buf = Matrix{ComplexF64}(undef, m.n_ao, m.nw)
  wlo, whi = win
  for (i, pc) in enumerate(probe_cache)
    f = SC.interp_weights(pc.k, m)
    Q = zeros(ComplexF64, m.n_ao, m.nw)
    for b in 1:m.nk
      abs(f[b]) < 1e-12 && continue
      @views Q .+= f[b] .* W[:, :, b]
    end
    mul!(buf, pc.Sk, Q)
    G = Hermitian(Q' * buf)
    eg = eigen(G)
    inv_s = 1.0 ./ sqrt.(max.(eg.values, 1e-14))
    Gih = (eg.vectors .* inv_s') * eg.vectors'
    Qt = Q * Gih
    mul!(buf, pc.Hk, Q)
    B = Hermitian(Q' * buf)
    P = Hermitian(Gih * B * Gih)
    P_mats[i] = Matrix{ComplexF64}(P)
    ep, vp = eigen(P)
    ep_f = Float64.(ep)
    eps[i] = ep_f
    rm = EM.match_with_edge_indexed(pc.e_ao, ep_f, wlo, whi; edge=0.015, max_in=0.050)
    spur_full = rm.spur_full
    clean_flags[i] = isempty(rm.miss_local) && isempty(rm.spur_local)
    dg_unm = DGS.diagnose_projection_intruder(ep_f, vp, Qt, pc.Sk, pc.e_ao, pc.c_ao, win;
                          wout_thr=wout_thr, unmatched_p_idxs=spur_full)
    dg_all = DGS.diagnose_projection_intruder(ep_f, vp, Qt, pc.Sk, pc.e_ao, pc.c_ao, win;
                          wout_thr=wout_thr, unmatched_p_idxs=nothing)
    max_whi = max(max_whi, dg_unm.max_wout_upper, dg_all.max_wout_upper)
    max_wlo = max(max_wlo, dg_unm.max_wout_lower, dg_all.max_wout_lower)
    max_wunk = max(max_wunk, dg_unm.max_wout_unknown, dg_all.max_wout_unknown)
    min_smin = min(min_smin, dg_all.min_sigma_inwin)
    up_sp += dg_unm.upper_spurious + (isempty(spur_full) && dg_all.max_wout_upper >= 0.35 && dg_all.max_wout_upper > dg_all.max_wout_lower ? 1 : 0)
    lo_sp += dg_unm.lower_spurious
  end
  return (; eps, P_mats, clean_flags, min_sigma_inwin=min_smin, max_wout_upper=max_whi,
        max_wout_lower=max_wlo, max_wout_unknown=max_wunk,
        upper_spurious=up_sp, lower_spurious=lo_sp)
end

function _pick_probe_kpoints(SP, SC, m_list, diag_mesh::Vector{Int}, ref::AbstractDict,
               win::Tuple{Float64,Float64}, ef::Float64;
               max_int_pts::Int=1, max_div_pts::Int=2, n_indep_ord::Int=1)
  ks_ref = [Float64.(k) for k in ref["points"]]
  ks_out = Vector{Vector{Float64}}()
  seen_key(kv) = (round(Int, mod(kv[1], 1.0)*1e4), round(Int, mod(kv[2], 1.0)*1e4), round(Int, mod(kv[3], 1.0)*1e4))
  seen = Set{NTuple{3,Int}}()
  function _add_k!(kv)
    kk = seen_key(kv)
    kk in seen && return false
    push!(seen, kk); push!(ks_out, Float64.(kv)); return true
  end

  op1 = SC.prepare_factored_operator(m_list[1], Any[]; keep_frac=1.0, win=win, compact=true)
  ev1_ref = SC.eval_corrected_kpoints(op1, ks_ref; alphas=(0.0, 0.0, 0.0))
  int_picked = Int[]
  if !isnothing(SP) && isdefined(SP, :select_probe_indices)
    spi = SP.select_probe_indices(ref, ev1_ref; mesh=diag_mesh, n_normal=1)
    int_picked = !isempty(spi.defect_idxs) ? spi.defect_idxs[1:min(max_int_pts, length(spi.defect_idxs))] :
                         spi.normal_idxs[1:min(1, length(spi.normal_idxs))]
  end
  for ik in int_picked; (1 <= ik <= length(ks_ref)) && _add_k!(ks_ref[ik]); end

  div_info = Dict{String,Any}("ran" => false, "n_divergent" => 0, "selector" => "none")
  DP_m = isdefined(@__MODULE__, :_pmod) ? _pmod(:DiscriminativeProbe) : nothing
  if length(m_list) >= 2 && !isnothing(DP_m) && isdefined(DP_m, :select_discriminative_offgrid_points) &&
     !isnothing(SP) && isdefined(SP, :sample_ordinary_kpoints)
    pool_ks = SP.sample_ordinary_kpoints(diag_mesh, 64, ks_ref; seed=20261222, min_frac=0.15)
    if !isempty(pool_ks)
      ev_by_m = Vector{Vector{Vector{Float64}}}(undef, length(m_list))
      ev_by_m[1] = SC.eval_corrected_kpoints(op1, pool_ks; alphas=(0.0, 0.0, 0.0))
      for mi in 2:length(m_list)
        opi = SC.prepare_factored_operator(m_list[mi], Any[]; keep_frac=1.0, win=win, compact=true)
        ev_by_m[mi] = SC.eval_corrected_kpoints(opi, pool_ks; alphas=(0.0, 0.0, 0.0))
      end
      dp_sel = DP_m.select_discriminative_offgrid_points(pool_ks, ev_by_m, win, ef;
                 n_div=max_div_pts, n_ord=0, min_sep=0.08)
      sc_by = Dict(r.idx => r for r in dp_sel.scores)
      pk_rows = [sc_by[i] for i in dp_sel.div_idxs if haskey(sc_by, i)]
      has_unm = any(r -> r.mult_diff > 0, pk_rows)
      has_near = any(r -> r.near_mult_diff > 0 || r.near_ediff_meV >= 10.0, pk_rows)
      has_prio = has_unm || has_near || any(r -> r.win_ediff_meV >= 5.0, pk_rows)
      div_info = Dict{String,Any}(
        "ran" => true, "selector" => "discriminative_edge_matched_multi_model",
        "n_models" => length(m_list), "n_scanned" => length(pool_ks),
        "n_divergent" => count(r -> r.mult_diff > 0 || r.win_ediff_meV >= 3.0, dp_sel.scores),
        "has_unmatched" => has_unm, "has_real_near_ef" => has_near, "used" => has_prio,
      )
      if has_prio
        for idx_p in dp_sel.div_idxs[1:min(max_div_pts, length(dp_sel.div_idxs))]; _add_k!(pool_ks[idx_p]); end
      end
    end
  elseif length(m_list) >= 2 && !isnothing(SP) && isdefined(SP, :find_divergent_kpoints)
    op2 = SC.prepare_factored_operator(m_list[2], Any[]; keep_frac=1.0, win=win, compact=true)
    dv = SP.find_divergent_kpoints(
      kl -> SC.eval_corrected_kpoints(op1, kl; alphas=(0.0, 0.0, 0.0)),
      kl -> SC.eval_corrected_kpoints(op2, kl; alphas=(0.0, 0.0, 0.0)),
      diag_mesh, ks_ref, win, ef; n_scan=64, n_pick=max_div_pts,
    )
    has_prio = dv.has_unmatched || dv.has_cluster_diff || dv.has_real_near_ef
    div_info = Dict{String,Any}(
      "ran" => true, "selector" => "shifted_probe_pair", "n_scanned" => dv.n_scanned, "n_divergent" => dv.n_divergent,
      "has_unmatched" => dv.has_unmatched, "has_cluster_diff" => dv.has_cluster_diff,
      "has_real_near_ef" => dv.has_real_near_ef, "used" => has_prio,
    )
    if has_prio
      for kv in dv.kpoints[1:min(max_div_pts, length(dv.kpoints))]; _add_k!(kv); end
    end
  end

  if !isnothing(SP) && isdefined(SP, :sample_ordinary_kpoints)
    n_need_ord = length(m_list) >= 2 ? n_indep_ord : max(2, n_indep_ord)
    ord_pts = SP.sample_ordinary_kpoints(diag_mesh, n_need_ord + 4, vcat(ks_ref, ks_out); seed=20261222, min_frac=0.15, min_sep=0.05)
    added = 0
    for kv in ord_pts
      added >= n_need_ord && break
      _add_k!(kv) && (added += 1)
    end
  end
  return ks_out, div_info
end


"""Task 107.1-107.3: Compute true-offset cluster-aware refinement proposals around `(nw_cur, bmin_cur)`."""
function _propose_cluster_refinements(
  NWSVD, E_vec, nw_cur::Int, bmin_cur::Int, nw_range, ef::Float64;
  has_up::Bool, has_lo::Bool, tested_nb::Set{Tuple{Int,Int}},
)
  step_cl = 8; cl_info = nothing; offs_w = nothing
  if !isnothing(NWSVD) && isdefined(NWSVD, :adjacent_cluster_info)
    edge_g = has_up ? (bmin_cur + nw_cur - 1) : bmin_cur
    if hasproperty(nw_range, :offsets) && !isnothing(nw_range.offsets) && length(nw_range.offsets) == length(E_vec)
      offs_w = Int.(nw_range.offsets)
    elseif isdefined(Main, :NWFeasible) && isdefined(Main.NWFeasible, :cached_offsets)
      offs_w = try Main.NWFeasible.cached_offsets(E_vec, ef) catch; nothing end
    end
    if !isnothing(offs_w) && length(offs_w) == length(E_vec)
      cl_info = NWSVD.adjacent_cluster_info(E_vec, offs_w, edge_g; side=(has_up ? :upper : :lower))
      step_cl = max(4, cl_info.step)
      @info @sprintf("AdaptivePreDSelect (Task 107 cluster): edge=%d side=%s step=%d (raw=%d trunc=%s exact_splits=%d clean_cuts=%d)",
                     edge_g, string(has_up ? :upper : :lower), step_cl, cl_info.raw_step, string(cl_info.truncated),
                     length(cl_info.exact_split_ks), length(cl_info.clean_cuts))
    end
  end
  props = !isnothing(NWSVD) ? collect(NamedTuple, NWSVD.propose_subspace_refinement(
    nw_cur, bmin_cur, nw_range; upper_intruder=has_up, lower_intruder=has_lo,
    step_cluster=step_cl, tested_identities=tested_nb)) : NamedTuple[]
  if has_up && !isnothing(cl_info) && !isempty(props) && bmin_cur > nw_range.A && !isnothing(offs_w) &&
     !isnothing(NWSVD) && isdefined(NWSVD, :adjacent_cluster_info)
    lo_cur = NWSVD.adjacent_cluster_info(E_vec, offs_w, bmin_cur; side=:lower, max_step=4)
    best_b = bmin_cur; best_ex = length(lo_cur.exact_split_ks)
    for b_try in max(nw_range.A, bmin_cur - 4):(bmin_cur - 1)
      li = NWSVD.adjacent_cluster_info(E_vec, offs_w, b_try; side=:lower, max_step=2)
      if length(li.exact_split_ks) < best_ex
        best_ex = length(li.exact_split_ks); best_b = b_try
      end
    end
    if best_b < bmin_cur && best_ex <= div(length(lo_cur.exact_split_ks), 2)
      hi_trim = first(props).bmin + first(props).nw - 1
      nw_alt = hi_trim - best_b + 1
      if nw_range.nw_lo <= nw_alt <= nw_range.nw_hi && !((nw_alt, best_b) in tested_nb)
        insert!(props, 1, (; action=:trim_upper_clean_lower, nw=nw_alt, bmin=best_b))
      end
    end
  end
  return (; props, step_cl, cl_info)
end
