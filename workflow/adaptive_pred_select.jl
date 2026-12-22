"""
  AdaptivePreDSelect

Tasks 90, 92, 94, 96 & 98: Pre-D multi-candidate base selection, defect-driven Split refinement,
and pre-D TRS gauge alignment + cost comparison.
- Task 94.1: Uses full candidate identity `(mesh, outer_nb, nw, eff_mode, B_min, B_max, init_tag)`
  so same-NW Split vs Joint and same-NW different bounds genuinely compete.
- Task 94.2: Uses in-memory H0 spectra + `ShiftedProbe.select_probe_indices` (fixing empty `per_k`)
  merged with 64-pt ordinary candidate divergence AND candidate-independent ordinary points.
- Task 94.3: Matches `P(k)` via `EdgeMatch.match_with_edge` first and inspects unmatched Ritz
  states + near-degenerate clusters, tracking `w_unknown` and zero-SV coverage guards.
- Task 96.4: Calls `AdaptiveNWSVD.propose_subspace_refinement` with explicit `B_min`.
- Task 98: Runs `TRSGaugeAlign.align_trs_gauge_if_compatible` on competitive clean-in-P bases
  before choosing the winner, factoring 96 vs 192 D-point cost + per-k query cost and reusing the
  winner's TRS check deltas inside `ShiftedAutoHook` (zero duplicate work).
"""
module AdaptivePreDSelect

using LinearAlgebra
using Printf

export candidate_identity, select_base_before_d!

function _pmod(sym::Symbol)
  pm = parentmodule(@__MODULE__)
  isdefined(pm, sym) ? getfield(pm, sym) : (isdefined(Main, sym) ? getfield(Main, sym) : nothing)
end

"""Task 94.1: Full physical candidate identity preventing same-NW Split/Joint or bound collisions."""
function candidate_identity(res::AbstractDict, mesh::AbstractVector{<:Integer}, cfg::AbstractDict)
  nw = Int(get(res, "num_wann", 0))
  nb = Int(get(res, "outer_nb", get(res, "effective_nb", 0)))
  mode = String(get(res, "subspace_opt_mode_effective", get(cfg, "subspace_opt_mode", "none")))
  sp = get(res, "split_plan", get(cfg, "subspace_opt_split_plan", nothing))
  bmin = isnothing(sp) ? 0 : Int(get(sp, "B_min", 0))
  bmax = isnothing(sp) ? 0 : (haskey(sp, "B_max") ? Int(sp["B_max"]) : (bmin > 0 ? bmin + nw - 1 : 0))
  init_m = String(get(cfg, "init_method", "scdm"))
  return (Tuple(Int.(mesh)), nb, nw, mode, bmin, bmax, init_m)
end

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
    pairs, a_s, w_s, ain, winm = EM.match_with_edge(pc.e_ao, ep_f, wlo, whi; edge=0.015, max_in=0.050)
    pa = Set(p[1] for p in pairs); pw = Set(p[2] for p in pairs)
    miss_k = [j for j in eachindex(a_s) if ain[j] && !(j in pa)]
    spur_k = [j for j in eachindex(w_s) if winm[j] && !(j in pw)]
    clean_flags[i] = isempty(miss_k) && isempty(spur_k)
    dg_unm = DGS.diagnose_projection_intruder(ep_f, vp, Qt, pc.Sk, pc.e_ao, pc.c_ao, win;
                          wout_thr=wout_thr, unmatched_p_idxs=spur_k)
    dg_all = DGS.diagnose_projection_intruder(ep_f, vp, Qt, pc.Sk, pc.e_ao, pc.c_ao, win;
                          wout_thr=wout_thr, unmatched_p_idxs=nothing)
    max_whi = max(max_whi, dg_unm.max_wout_upper, dg_all.max_wout_upper)
    max_wlo = max(max_wlo, dg_unm.max_wout_lower, dg_all.max_wout_lower)
    max_wunk = max(max_wunk, dg_unm.max_wout_unknown, dg_all.max_wout_unknown)
    min_smin = min(min_smin, dg_all.min_sigma_inwin)
    up_sp += dg_unm.upper_spurious + (isempty(spur_k) && dg_all.max_wout_upper >= 0.35 && dg_all.max_wout_upper > dg_all.max_wout_lower ? 1 : 0)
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

  div_info = Dict{String,Any}("ran" => false, "n_divergent" => 0)
  if length(m_list) >= 2 && !isnothing(SP) && isdefined(SP, :find_divergent_kpoints)
    op2 = SC.prepare_factored_operator(m_list[2], Any[]; keep_frac=1.0, win=win, compact=true)
    dv = SP.find_divergent_kpoints(
      kl -> SC.eval_corrected_kpoints(op1, kl; alphas=(0.0, 0.0, 0.0)),
      kl -> SC.eval_corrected_kpoints(op2, kl; alphas=(0.0, 0.0, 0.0)),
      diag_mesh, ks_ref, win, ef; n_scan=64, n_pick=max_div_pts,
    )
    has_prio = dv.has_unmatched || dv.has_cluster_diff || dv.has_real_near_ef
    div_info = Dict{String,Any}(
      "ran" => true, "n_scanned" => dv.n_scanned, "n_divergent" => dv.n_divergent,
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

function select_base_before_d!(;
  results::AbstractVector, cand_dirs::AbstractVector, cand_datas::AbstractVector,
  cand_meshes::AbstractVector, cand_cfgs::AbstractVector, diag_idx::Int, diag_mesh::Vector{Int},
  d_solver, bloch_sparse_fn, solve_ao_vecs_fn, load_u_fn,
  ref::AbstractDict, Rs::AbstractVector{NTuple{3,Int}}, degs::AbstractVector{<:Real},
  win::Tuple{Float64,Float64}, ef::Float64, tol_meV::Float64=10.0,
  nw_range=nothing, construct_trim_fn=nothing, wout_thr::Float64=0.25,
  spinful::Bool=false, Q_query::Union{Nothing,Float64}=nothing,
  d_max_threads::Int=min(12, max(1, Threads.nthreads())),
)
  t0 = time()
  SC = _pmod(:ShiftedCorrection); SP = _pmod(:ShiftedProbe)
  DGS = _pmod(:DefectGuidedSelect); TGA = _pmod(:TRSGaugeAlign)
  NWSVD = _pmod(:AdaptiveNWSVD); EM = _pmod(:EdgeMatch)
  if isnothing(EM)
    fl = _pmod(:FewbandLib)
    !isnothing(fl) && isdefined(fl, :EdgeMatch) && (EM = getfield(fl, :EdgeMatch))
  end
  empty_ret(reason) = (; winner_idx=diag_idx, switched=false, triggered_trim=false,
    probe_ks=Vector{Float64}[], probe_ao_eigs=Vector{Float64}[],
    winner_P_mats=Matrix{ComplexF64}[], winner_P_clean_flags=Bool[],
    winner_U_aligned=nothing, winner_trs_chk=nothing, elapsed_s=time() - t0,
    summary=Dict{String,Any}("ran" => false, "reason" => reason))
  any(isnothing, (SC, DGS, EM)) && return empty_ret("missing_modules")

  same_idxs = Int[]
  seen_ids = Set{Any}()
  for i in eachindex(results)
    (collect(Int.(cand_meshes[i])) == diag_mesh) || continue
    isfile(joinpath(cand_dirs[i], "U_optimized.h5")) || continue
    haskey(results[i], "edge_match") || continue
    cid = candidate_identity(results[i], cand_meshes[i], cand_cfgs[i])
    (i != diag_idx && cid in seen_ids) && continue
    push!(seen_ids, cid); push!(same_idxs, i)
  end
  !(diag_idx in same_idxs) && return empty_ret("diag_idx_unavailable")

  function _em_key(i)
    em = results[i]["edge_match"]
    return (Int(get(em, "near_ef_spurious", 0)) + Int(get(em, "near_ef_missing", 0)),
        Int(get(em, "true_spurious", 0)) + Int(get(em, "true_missing", 0)),
        Float64(something(get(em, "rms_meV", Inf), Inf)),
        -Int(get(results[i], "num_wann", 0)))
  end
  em_diag = results[diag_idx]["edge_match"]
  diag_tot = Int(get(em_diag, "true_spurious", 0)) + Int(get(em_diag, "true_missing", 0))
  diag_near = Int(get(em_diag, "near_ef_spurious", 0)) + Int(get(em_diag, "near_ef_missing", 0))
  diag_nw = Int(results[diag_idx]["num_wann"])
  diag_id = candidate_identity(results[diag_idx], cand_meshes[diag_idx], cand_cfgs[diag_idx])

  pool_idxs = Int[diag_idx]
  others = sort(filter(i -> begin
    i == diag_idx && return false
    cid_i = candidate_identity(results[i], cand_meshes[i], cand_cfgs[i])
    cid_i == diag_id && return false
    em_i = results[i]["edge_match"]
    tot_i = Int(get(em_i, "true_spurious", 0)) + Int(get(em_i, "true_missing", 0))
    near_i = Int(get(em_i, "near_ef_spurious", 0)) + Int(get(em_i, "near_ef_missing", 0))
    nw_i = Int(results[i]["num_wann"])
    same_nw = (nw_i == diag_nw)
    return same_nw || ((tot_i <= diag_tot + 3) && (near_i <= diag_near + 1) && (nw_i >= diag_nw - 16))
  end, same_idxs); by=_em_key)
  for oi in others[1:min(2, length(others))]; push!(pool_idxs, oi); end

  models = Dict{Int,Any}()
  Us = Dict{Int,Array{ComplexF64,3}}()
  for idx in pool_idxs
    U_i = Array{ComplexF64,3}(load_u_fn(joinpath(cand_dirs[idx], "U_optimized.h5")))
    m_i = SC.build_base_model_in_memory(U_i, cand_datas[idx].E, cand_datas[idx].ks, diag_mesh,
                      d_solver.n, Rs, degs; model_dir=cand_dirs[idx])
    W_i = SC.build_W_in_memory(U_i, cand_datas[idx].C)
    Us[idx] = U_i; models[idx] = (m_i, W_i)
  end

  ks_probe, div_info = _pick_probe_kpoints(SP, SC, [models[i][1] for i in pool_idxs], diag_mesh, ref, win, ef)
  isempty(ks_probe) && return empty_ret("no_probe_kpoints")

  t_ao = @elapsed begin
    probe_cache = NamedTuple[]
    for kv in ks_probe
      Sk = bloch_sparse_fn(d_solver.S, kv)
      Hk = bloch_sparse_fn(d_solver.H, kv)
      e_ao, c_ao = solve_ao_vecs_fn(kv, Hk, Sk)
      push!(probe_cache, (; k=kv, Sk, Hk, e_ao=Float64.(e_ao), c_ao=Matrix{ComplexF64}(c_ao)))
    end
  end
  ref_probe = Dict{String,Any}(
    "points" => ks_probe, "ref_full" => [pc.e_ao for pc in probe_cache],
    "window" => [win[1], win[2]], "ef" => ef, "true_ef" => ef,
  )

  summaries = Any[]
  p_mats_by_idx = Dict{Int,Vector{Matrix{ComplexF64}}}()
  p_clean_by_idx = Dict{Int,Vector{Bool}}()
  trs_by_idx = Dict{Int,Any}()
  cand_logs = Dict{String,Any}[]

  function _eval_and_record!(idx::Int)
    m_i, W_i = models[idx]
    nw_i = Int(results[idx]["num_wann"])
    rp = _eval_p_on_cached_probes(SC, DGS, EM, m_i, W_i, probe_cache, win, ef; wout_thr=wout_thr)
    em_p = EM.score_reference(ref_probe, rp.eps)
    p_mats_by_idx[idx] = rp.P_mats
    p_clean_by_idx[idx] = collect(Bool, rp.clean_flags)
    op_q = SC.prepare_factored_operator(m_i, Any[]; keep_frac=1.0, win=win, compact=true)
    SC.eval_corrected_kpoints(op_q, ks_probe[1:1]; alphas=(0.0, 0.0, 0.0))
    q_spk = (@elapsed SC.eval_corrected_kpoints(op_q, ks_probe; alphas=(0.0, 0.0, 0.0))) / max(1, length(ks_probe))
    push!(summaries, Dict{Symbol,Any}(
      :idx => idx, :nw => nw_i, :proj_em => em_p,
      :min_sigma_inwin => rp.min_sigma_inwin, :max_wout_upper => rp.max_wout_upper,
      :max_wout_lower => rp.max_wout_lower, :max_wout_unknown => rp.max_wout_unknown,
      :upper_spurious => rp.upper_spurious, :lower_spurious => rp.lower_spurious,
      :est_d_cost_s => 0.0, :query_s_per_k => q_spk, :trs_compatible => nothing,
    ))
    push!(cand_logs, Dict{String,Any}(
      "idx" => idx, "nw" => nw_i, "identity" => string(candidate_identity(results[idx], cand_meshes[idx], cand_cfgs[idx])),
      "candidate_id" => get(results[idx], "candidate_id", "idx_$(idx)"),
      "proj_rms_meV" => round(Float64(em_p["rms_meV"]); digits=2),
      "proj_sp" => Int(em_p["true_spurious"]), "proj_ms" => Int(em_p["true_missing"]),
      "min_sigma_inwin" => round(rp.min_sigma_inwin; digits=4),
      "max_wout_upper" => round(rp.max_wout_upper; digits=4),
      "max_wout_lower" => round(rp.max_wout_lower; digits=4),
      "max_wout_unknown" => round(rp.max_wout_unknown; digits=4),
      "upper_spurious" => rp.upper_spurious, "lower_spurious" => rp.lower_spurious,
      "query_ms_per_k" => round(1e3 * q_spk; digits=2),
    ))
    @info @sprintf("AdaptivePreDSelect: cand nw=%d on %d shared probe pts -> P rms=%.2f sp/ms=%d/%d | sigma_min=%.4f w_hi=%.3f w_lo=%.3f w_unk=%.3f up_sp=%d lo_sp=%d",
             nw_i, length(ks_probe), Float64(em_p["rms_meV"]), Int(em_p["true_spurious"]), Int(em_p["true_missing"]),
             rp.min_sigma_inwin, rp.max_wout_upper, rp.max_wout_lower, rp.max_wout_unknown, rp.upper_spurious, rp.lower_spurious)
  end

  for idx in pool_idxs; _eval_and_record!(idx); end

  _nt(d) = (; (k => v for (k, v) in d)...)
  rk0 = DGS.select_best_base_for_d([_nt(s) for s in summaries]; tol_meV=tol_meV, wout_thr=wout_thr, Q=Q_query)
  w0 = rk0.winner
  triggered_trim = false; trim_nw = nothing; t_trim = 0.0
  has_up = (w0.upper_spurious > 0 || (w0.max_wout_upper >= wout_thr && w0.max_wout_upper > w0.max_wout_lower)) &&
       w0.lower_spurious == 0 && w0.min_sigma_inwin >= 0.85
  has_lo = (w0.lower_spurious > 0 || (w0.max_wout_lower >= wout_thr && w0.max_wout_lower > w0.max_wout_upper)) &&
       w0.upper_spurious == 0 && w0.min_sigma_inwin >= 0.85
  if (has_up || has_lo) && !isnothing(construct_trim_fn) && !isnothing(nw_range) && nw_range.ok
    sp_w = get(results[w0.idx], "split_plan", get(cand_cfgs[w0.idx], "subspace_opt_split_plan", nothing))
    bmin_cur = isnothing(sp_w) ? nw_range.A : Int(get(sp_w, "B_min", nw_range.A))
    tested_nb = Set{Tuple{Int,Int}}()
    for i in same_idxs
      spi = get(results[i], "split_plan", get(cand_cfgs[i], "subspace_opt_split_plan", nothing))
      push!(tested_nb, (Int(results[i]["num_wann"]), isnothing(spi) ? nw_range.A : Int(get(spi, "B_min", nw_range.A))))
    end
    props = !isnothing(NWSVD) ? NWSVD.propose_subspace_refinement(
      w0.nw, bmin_cur, nw_range; upper_intruder=has_up, lower_intruder=has_lo,
      step_cluster=8, tested_identities=tested_nb) : NamedTuple[]
    if !isempty(props)
      pr = first(props)
      triggered_trim = true; trim_nw = pr.nw
      @info "AdaptivePreDSelect: $(pr.action) proposed from nw=$(w0.nw) B_min=$(bmin_cur) -> nw=$(pr.nw) explicit_B_min=$(pr.bmin)"
      t_trim = @elapsed new_idx = construct_trim_fn(pr.nw, pr.bmin)
      if !isnothing(new_idx) && isfile(joinpath(cand_dirs[new_idx], "U_optimized.h5"))
        U_n = Array{ComplexF64,3}(load_u_fn(joinpath(cand_dirs[new_idx], "U_optimized.h5")))
        m_n = SC.build_base_model_in_memory(U_n, cand_datas[new_idx].E, cand_datas[new_idx].ks, diag_mesh,
                          d_solver.n, Rs, degs; model_dir=cand_dirs[new_idx])
        W_n = SC.build_W_in_memory(U_n, cand_datas[new_idx].C)
        Us[new_idx] = U_n; models[new_idx] = (m_n, W_n)
        _eval_and_record!(new_idx)
      end
    end
  end

  rk_pre = DGS.select_best_base_for_d([_nt(s) for s in summaries]; tol_meV=tol_meV, wout_thr=wout_thr, Q=Q_query)
  ord_s = sortperm(rk_pre.rank_keys)
  n_trs_chk = min(2, length(ord_s))
  for k_i in 1:n_trs_chk
    s = summaries[ord_s[k_i]]
    if k_i > 1 && (s[:proj_em]["true_spurious"] + s[:proj_em]["true_missing"] > 0)
      continue
    end
    idx = s[:idx]
    t_tc = @elapsed trs_res = !isnothing(TGA) ? TGA.align_trs_gauge_if_compatible(
      SC, Us[idx], cand_datas[idx].E, cand_datas[idx].C, cand_datas[idx].ks, diag_mesh,
      d_solver, bloch_sparse_fn, Rs, degs; model_dir=cand_dirs[idx], spinful=spinful,
      n_pairs=3, max_threads=d_max_threads,
    ) : nothing
    if !isnothing(trs_res)
      trs_by_idx[idx] = trs_res
      n_pts_rem = trs_res.compatible ? (3 * div(length(cand_datas[idx].E), 2) - 6) : (3 * length(cand_datas[idx].E) - 6)
      est_d_s = (t_tc / 6.0) * Float64(max(0, n_pts_rem))
      s[:est_d_cost_s] = est_d_s
      s[:trs_compatible] = trs_res.compatible
      if trs_res.aligned
        Us[idx] = trs_res.U_out
        models[idx] = (trs_res.m_out, trs_res.W_out)
      end
      for cl in cand_logs
        cl["idx"] == idx && (cl["trs_compatible"] = trs_res.compatible; cl["trs_aligned"] = trs_res.aligned; cl["est_d_cost_s"] = round(est_d_s; digits=1))
      end
      @info @sprintf("AdaptivePreDSelect (Task 98 TRS): nw=%d compat=%s aligned=%s reason=%s est_D=%.0fs (chk=%.1fs)",
               s[:nw], string(trs_res.compatible), string(trs_res.aligned), trs_res.reason, est_d_s, t_tc)
    end
  end

  rk_fin = DGS.select_best_base_for_d([_nt(s) for s in summaries]; tol_meV=tol_meV, wout_thr=wout_thr, Q=Q_query)
  wf = rk_fin.winner
  switched = (wf.idx != diag_idx)
  win_trs = get(trs_by_idx, wf.idx, nothing)
  t_tot = time() - t0
  summary = Dict{String,Any}(
    "ran" => true, "diag_idx_before" => diag_idx, "nw_before" => Int(results[diag_idx]["num_wann"]),
    "winner_idx" => wf.idx, "winner_nw" => wf.nw, "switched" => switched,
    "triggered_local_upper_trim" => triggered_trim, "trim_nw" => trim_nw,
    "n_probe_points" => length(ks_probe), "probe_kpoints" => ks_probe,
    "divergence_scan" => div_info, "candidates" => cand_logs,
    "winner_trs_compatible" => isnothing(win_trs) ? nothing : win_trs.compatible,
    "winner_trs_aligned" => isnothing(win_trs) ? false : win_trs.aligned,
    "ao_probe_seconds" => round(t_ao; digits=2), "trim_build_seconds" => round(t_trim; digits=2),
    "total_seconds" => round(t_tot; digits=2),
  )
  @info "AdaptivePreDSelect: selected base nw=$(wf.nw) (before=$(results[diag_idx]["num_wann"]), switched=$(switched), trim=$(triggered_trim)) in $(round(t_tot; digits=1))s"
  return (; winner_idx=wf.idx, switched, triggered_trim, trim_nw,
        probe_ks=ks_probe, probe_ao_eigs=[pc.e_ao for pc in probe_cache],
        winner_P_mats=get(p_mats_by_idx, wf.idx, Matrix{ComplexF64}[]),
        winner_P_clean_flags=get(p_clean_by_idx, wf.idx, Bool[]),
        winner_U_aligned=(!isnothing(win_trs) && win_trs.aligned) ? win_trs.U_out : nothing,
        winner_trs_chk=isnothing(win_trs) ? nothing : win_trs.trs_chk,
        elapsed_s=t_tot, summary)
end

end # module AdaptivePreDSelect
