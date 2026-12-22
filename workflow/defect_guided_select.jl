module DefectGuidedSelect

using LinearAlgebra

export classify_defect_next_action, estimate_separated_costs,
       local_split_nw_candidates, compare_two_operators_staged,
       diagnose_projection_intruder, select_best_base_for_d,
       should_try_local_upper_trim

_gi(d::AbstractDict, k::AbstractString, def::Int=0) = Int(something(get(d, k, def), def))
_gf(d::AbstractDict, k::AbstractString, def::Float64=Inf) = Float64(something(get(d, k, def), def))

"""
    classify_defect_next_action(base_em; ...)

Task 80 defect-guided decision table: diagnose defect origin before spending compute.
Actions:
- `:deliver_base` — clean within tolerance
- `:expand_nb_from_cache_or_solve` — AO does not cover target cluster or no legal Split range
- `:run_shifted_correction` — direct projection P is complete while H0 misses and correction recovers
- `:trim_upper_split_keep_bmin` — upper-window intruder with sufficient deep-window coverage (keep B_min, trim upper edge in 4-dim local step)
- `:recover_lost_direction_adjacent` — deep-window target cluster weakest singular value drops
- `:deliver_edge_residual` / `:targeted_full_window_try` — near-E_F clean with edge-only residual
- `:fallback_search` — unresolved mixed defects
"""
function classify_defect_next_action(
    base_em::AbstractDict;
    tol_meV::Float64=10.0,
    ao_covers_target::Bool=true,
    has_legal_split::Bool=true,
    proj_em::Union{Nothing,AbstractDict}=nothing,
    min_sigma_inwin::Float64=1.0,
    max_wout_upper::Float64=0.0,
    max_wout_lower::Float64=0.0,
    upper_spurious::Int=0,
    lower_spurious::Int=0,
    already_corrected::Bool=false,
    purpose::AbstractString="path",
    sigma_loss_thr::Float64=0.85,
    wout_intruder_thr::Float64=0.25,
)
    b_sp = _gi(base_em, "true_spurious"); b_ms = _gi(base_em, "true_missing")
    b_near = _gi(base_em, "near_ef_spurious") + _gi(base_em, "near_ef_missing")
    b_deep = _gi(base_em, "deep_spurious") + _gi(base_em, "deep_missing")
    b_tot = b_sp + b_ms
    b_rms = _gf(base_em, "rms_meV")

    if b_tot == 0 && b_rms <= tol_meV
        return (; action=:deliver_base, reason="clean_within_tol")
    end
    if !ao_covers_target || !has_legal_split
        return (; action=:expand_nb_from_cache_or_solve, reason="ao_uncovered_or_no_legal_split")
    end
    if !isnothing(proj_em)
        p_sp = _gi(proj_em, "true_spurious"); p_ms = _gi(proj_em, "true_missing")
        p_near = _gi(proj_em, "near_ef_spurious") + _gi(proj_em, "near_ef_missing")
        p_deep_ms = _gi(proj_em, "deep_missing")
        p_rms = _gf(proj_em, "rms_meV")
        if !already_corrected && p_sp == 0 && p_ms == 0 && p_rms <= tol_meV && (b_ms > 0 || b_rms > tol_meV)
            return (; action=:run_shifted_correction, reason="P_complete_H0_misses_prefer_shift")
        end
        # Task 83.3: upper-edge trim requires explicit upper-side evidence (not mere P extra state or lower intruder)
        has_upper_evidence = (upper_spurious > 0 || (max_wout_upper >= wout_intruder_thr && max_wout_upper > max_wout_lower)) &&
                             lower_spurious == 0
        if has_upper_evidence && min_sigma_inwin >= sigma_loss_thr && p_deep_ms == 0 && p_near == 0
            return (; action=:trim_upper_split_keep_bmin, reason="upper_intruder_with_deep_coverage_trim_upper")
        end
        if min_sigma_inwin < sigma_loss_thr || p_deep_ms > 0
            return (; action=:recover_lost_direction_adjacent, reason="deep_cluster_sigma_drop_or_P_missing")
        end
        if already_corrected && b_tot > 0
            return (; action=:post_correction_residual_subspace, reason="already_corrected_avoid_rebuild_d")
        end
    end
    if b_near == 0 && b_deep == 0 && b_tot > 0 && b_rms <= tol_meV
        if lowercase(String(purpose)) == "full_window"
            return (; action=:targeted_full_window_try, reason="edge_only_residual_full_window_try")
        else
            return (; action=:deliver_edge_residual, reason="edge_only_residual_ef_clean_deliver")
        end
    end
    return (; action=:fallback_search, reason="mixed_or_unresolved_defect")
end

"""
    local_split_nw_candidates(nw_cur, nw_lo, nw_hi; direction=:trim_upper, step=4, max_steps=2)

Task 79/80: Generate local 4-dim Split NW candidates without snapping back to coarse 8-dim endpoints.
"""
function local_split_nw_candidates(
    nw_cur::Int, nw_lo::Int, nw_hi::Int;
    direction::Symbol=:trim_upper, step::Int=4, max_steps::Int=2,
)
    cands = Int[]
    sgn = direction == :trim_upper ? -1 : 1
    for k in 1:max_steps
        v = nw_cur + sgn * k * step
        (nw_lo <= v <= nw_hi) && push!(cands, v)
    end
    return cands
end

"""
    estimate_separated_costs(; ...)

Task 80: Separate (1) shifted-D build cost using measured concurrent batch throughput from the
TRS-check batch, (2) real AO miss time per k-point (never reusing projection single-k time),
(3) same-mesh adjacent candidate optimization time, and (4) next-mesh refinement cost (ONLY when
a next optional mesh actually exists; zero fake 63 missing points when no next mesh exists).
"""
function estimate_separated_costs(;
    d_already_cached::Bool=false,
    d_load_s::Float64=1.5,
    trs_batch_wall_s::Float64=0.0,
    n_trs_batch_pts::Int=0,
    n_remaining_d_pts::Int=0,
    d_parallel_scale::Float64=1.0,
    t_ao_miss_s_per_k::Float64=25.0,
    t_same_mesh_cand_s::Float64=360.0,
    has_next_mesh::Bool=false,
    n_uncached_next_pts::Int=0,
    t_next_mesh_opt_s::Float64=1200.0,
)
    d_rate_s_per_pt = (n_trs_batch_pts > 0 && trs_batch_wall_s > 0.0) ?
                      (trs_batch_wall_s / Float64(n_trs_batch_pts)) / max(1.0, d_parallel_scale) : 0.0
    corr_cost_s = d_already_cached ? Float64(d_load_s) :
                  d_rate_s_per_pt * Float64(max(0, n_remaining_d_pts))
    same_mesh_adj_s = Float64(max(0.0, t_same_mesh_cand_s))
    n_next = has_next_mesh ? max(0, n_uncached_next_pts) : 0
    refine_cost_s = has_next_mesh ?
        (Float64(n_next) * Float64(max(0.0, t_ao_miss_s_per_k)) + Float64(max(0.0, t_next_mesh_opt_s))) :
        Inf
    return (;
        corr_cost_s,
        same_mesh_adj_s,
        refine_cost_s,
        d_rate_s_per_pt,
        t_ao_miss_s_per_k=Float64(t_ao_miss_s_per_k),
        has_next_mesh,
        n_uncached_next_pts=n_next,
        corr_cheaper_than_refine=(corr_cost_s <= refine_cost_s),
        adj_cheaper_than_corr=(same_mesh_adj_s < corr_cost_s),
    )
end

"""
    compare_two_operators_staged(eval_a, eval_b, mesh_L, exclude_ks, ref, ao_ref_fn, rescore_fn, select_fn; ...)

Task 80: Apply the exact same zero-divergence filter + 2-stage AO tie-break (0 -> 2 -> max 4 pts)
directly to two existing base models or split-allocation candidates without building dedicated models.
"""
function compare_two_operators_staged(
    probe_mod,
    eval_a::Function, eval_b::Function,
    mesh_L::AbstractVector{<:Integer}, exclude_ks,
    ref::AbstractDict, ao_ref_fn::Function,
    rescore_fn::Function, select_fn::Function;
    id_a::AbstractString="cand_a", id_b::AbstractString="cand_b",
    n_scan::Int=128, n_pick::Int=4,
    expected_query_k::Float64=1000.0, query_save_s_per_k::Float64=0.0,
    ao_cost_per_pt_s::Float64=25.0,
)
    win = (Float64(ref["window"][1]), Float64(ref["window"][2]))
    ef = Float64(something(get(ref, "true_ef", nothing), ref["ef"]))
    ks = [Float64.(k) for k in ref["points"]]
    div_res = probe_mod.find_divergent_kpoints(
        eval_a, eval_b, collect(Int.(mesh_L)), exclude_ks, win, ef;
        n_scan=n_scan, n_pick=n_pick,
    )
    if div_res.n_divergent == 0
        return (; action=:no_divergence, n_ao_solved=0, stages_run=0,
                  picked_kpoints=Vector{Vector{Float64}}(), reason="zero_real_divergence",
                  div_res, tb=nothing)
    end
    tb = probe_mod.run_staged_divergence_tiebreak(
        div_res, ref, ks, ao_ref_fn, rescore_fn, select_fn;
        light_id=String(id_a), full_id=String(id_b),
        expected_query_k=expected_query_k, query_save_s_per_k=query_save_s_per_k,
        ao_cost_per_pt_s=ao_cost_per_pt_s,
    )
    return (; action=tb.action, n_ao_solved=tb.n_ao_solved, stages_run=tb.stages_run,
              picked_kpoints=tb.picked_kpoints, reason=tb.reason, div_res, tb)
end


"""
    diagnose_projection_intruder(ep, vp, Qt, Sk, e_ao, c_ao, win; wout_thr=0.25)

Task 83.3/83.4: Pure linear-algebra check on direct projection P = Qt' H Qt at a problem k-point.
Separates upper-window intruders (w_hi >= wout_thr && w_hi > w_lo) from lower-window intruders
and reports the weakest target-window singular value min_sigma_inwin.
"""
function diagnose_projection_intruder(
    ep::AbstractVector{<:Real}, vp::AbstractMatrix,
    Qt::AbstractMatrix, Sk, e_ao::AbstractVector{<:Real}, c_ao::AbstractMatrix,
    win::Tuple{Real,Real};
    wout_thr::Float64=0.25, unmatched_p_idxs::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    cluster_tol_eV::Float64=0.015,
)
    wlo, whi = Float64(win[1]), Float64(win[2])
    O = Qt' * (Sk * c_ao)
    in_ao = findall(x -> wlo <= x <= whi, e_ao)
    lo_ao = findall(x -> x < wlo, e_ao)
    hi_ao = findall(x -> x > whi, e_ao)
    min_sigma_inwin = if isempty(in_ao)
        1.0
    elseif length(in_ao) > size(Qt, 2)
        0.0
    else
        Float64(minimum(svdvals(O[:, in_ao])))
    end
    check_idxs = if isnothing(unmatched_p_idxs)
        findall(x -> wlo <= x <= whi, ep)
    elseif isempty(unmatched_p_idxs)
        Int[]
    else
        s_chk = Set{Int}()
        for uj in unmatched_p_idxs
            (1 <= uj <= length(ep)) || continue
            push!(s_chk, Int(uj))
            eu = Float64(ep[uj])
            for j in eachindex(ep)
                (wlo <= ep[j] <= whi && abs(Float64(ep[j]) - eu) <= cluster_tol_eV) && push!(s_chk, j)
            end
        end
        sort!(collect(s_chk))
    end
    max_wout_upper = 0.0; max_wout_lower = 0.0; max_wout_unknown = 0.0
    upper_spurious = 0; lower_spurious = 0
    for j in check_idxs
        cp = O' * view(vp, :, j)
        w_in = isempty(in_ao) ? 0.0 : Float64(sum(abs2, view(cp, in_ao)))
        w_hi = isempty(hi_ao) ? 0.0 : Float64(sum(abs2, view(cp, hi_ao)))
        w_lo = isempty(lo_ao) ? 0.0 : Float64(sum(abs2, view(cp, lo_ao)))
        w_unk = max(0.0, 1.0 - (w_in + w_lo + w_hi))
        w_hi > max_wout_upper && (max_wout_upper = w_hi)
        w_lo > max_wout_lower && (max_wout_lower = w_lo)
        w_unk > max_wout_unknown && (max_wout_unknown = w_unk)
        if w_hi >= wout_thr && w_hi > w_lo
            upper_spurious += 1
        elseif w_lo >= wout_thr && w_lo > w_hi
            lower_spurious += 1
        end
    end
    return (; min_sigma_inwin, max_wout_upper, max_wout_lower, max_wout_unknown,
              upper_spurious, lower_spurious, n_checked=length(check_idxs))
end

"""Task 105.1: Candidate quality-first / workload-cost-second ranking with explicit unknown-cost
representation (`cost_status in (:cached_d, :measured, :pending)` and `[cost_lo_s, cost_hi_s]`).
- Unmeasured `:pending` candidates NEVER win with a fake `0.0` cost: their ranking cost uses
  `cost_hi_s` (or `Inf`), and `pending_can_flip` lists every clean `:pending` candidate whose
  lower bound `cost_lo_s` could beat the current best measured/cached total cost so the caller
  knows to probe them before committing."""
function select_best_base_for_d(
    cand_summaries::AbstractVector;
    tol_meV::Float64=10.0, wout_thr::Float64=0.25, Q::Union{Nothing,Float64}=nothing,
)
    isempty(cand_summaries) && return nothing
    function _clean_and_cost(c)
        em = c.proj_em
        p_near = _gi(em, "near_ef_spurious") + _gi(em, "near_ef_missing")
        p_deep = _gi(em, "deep_spurious") + _gi(em, "deep_missing")
        p_tot = _gi(em, "true_spurious") + _gi(em, "true_missing")
        p_rms = _gf(em, "rms_meV")
        has_up = (get(c, :upper_spurious, 0) > 0 || Float64(get(c, :max_wout_upper, 0.0)) >= wout_thr) ? 1 : 0
        has_lo = (get(c, :lower_spurious, 0) > 0 || Float64(get(c, :max_wout_lower, 0.0)) >= wout_thr) ? 1 : 0
        smin_pen = Float64(get(c, :min_sigma_inwin, 1.0)) < 0.85 ? 1 : 0
        over_tol = p_rms > tol_meV ? 1 : 0
        is_clean = (p_near == 0 && p_deep == 0 && p_tot == 0 && has_up == 0 && has_lo == 0 && smin_pen == 0 && over_tol == 0)

        # Resolve cost status safely: backwards-compatible with legacy callers that only pass est_d_cost_s
        raw_status = get(c, :cost_status, nothing)
        raw_d = get(c, :est_d_cost_s, nothing)
        d_cached = Bool(get(c, :d_cached, false))
        status = if !isnothing(raw_status)
            Symbol(raw_status)
        elseif d_cached
            :cached_d
        elseif !isnothing(raw_d) && isfinite(Float64(raw_d))
            :measured
        else
            :pending
        end
        q_spk = Float64(get(c, :query_s_per_k, 0.0))
        q_term = isnothing(Q) ? 0.0 : Float64(Q) * q_spk
        if status == :cached_d
            c_lo = Float64(get(c, :cost_lo_s, 0.0)) + q_term
            c_hi = Float64(get(c, :cost_hi_s, 0.0)) + q_term
            c_rank = c_hi
        elseif status == :measured
            rem_d = Float64(raw_d)
            c_lo = rem_d + q_term
            c_hi = rem_d + q_term
            c_rank = rem_d + q_term
        else # :pending (never fake 0.0!)
            c_lo = Float64(get(c, :cost_lo_s, 0.0)) + q_term
            c_hi = Float64(get(c, :cost_hi_s, Inf)) + q_term
            c_rank = c_hi
        end
        cost_tier = is_clean ? (isfinite(c_rank) ? round(c_rank; digits=1) : Inf) : 0.0
        pending_flag = (is_clean && status == :pending) ? 1 : 0
        n_intr = Int(get(c, :upper_spurious, 0)) + Int(get(c, :lower_spurious, 0))
        w_out_pen = (has_up + has_lo > 0) ? round(max(Float64(get(c, :max_wout_upper, 0.0)), Float64(get(c, :max_wout_lower, 0.0))); digits=2) : 0.0
        key = (p_near, p_deep, p_tot, n_intr, has_up + has_lo, smin_pen, over_tol,
               pending_flag, cost_tier, w_out_pen, round(p_rms; digits=2), Int(c.nw))
        return (; key, is_clean, status, c_lo, c_hi, c_rank)
    end
    info = [_clean_and_cost(c) for c in cand_summaries]
    keys = [x.key for x in info]
    idx = argmin(keys)
    # Identify any clean :pending candidate whose lower bound could flip the winner
    best_clean_cost = minimum([x.c_rank for x in info if x.is_clean && x.status != :pending]; init=Inf)
    pending_can_flip = Int[i for i in eachindex(info) if info[i].is_clean && info[i].status == :pending && info[i].c_lo < best_clean_cost]
    return (; index=idx, winner=cand_summaries[idx], rank_keys=keys,
              pending_can_flip=pending_can_flip, winner_is_clean=info[idx].is_clean,
              winner_cost_status=info[idx].status)
end

"""
    should_try_local_upper_trim(base_em, proj_em, diag, nw_cur, nw_lo, nw_hi; ...)

Task 83.3/83.4: Decide from explicit upper-window P evidence whether to generate a local
-8/-4 Split upper-edge trim candidate (keeping B_min fixed) before building D.
"""
function should_try_local_upper_trim(
    base_em::AbstractDict, proj_em::AbstractDict, diag,
    nw_cur::Int, nw_lo::Int, nw_hi::Int;
    tol_meV::Float64=10.0, step::Int=8, max_steps::Int=1,
)
    dec = classify_defect_next_action(
        base_em; tol_meV=tol_meV, proj_em=proj_em,
        min_sigma_inwin=Float64(diag.min_sigma_inwin),
        max_wout_upper=Float64(diag.max_wout_upper),
        max_wout_lower=Float64(diag.max_wout_lower),
        upper_spurious=Int(diag.upper_spurious),
        lower_spurious=Int(diag.lower_spurious),
        already_corrected=false,
    )
    if dec.action == :trim_upper_split_keep_bmin
        cands = local_split_nw_candidates(nw_cur, nw_lo, nw_hi; direction=:trim_upper, step=step, max_steps=max_steps)
        return (; trigger=!isempty(cands), candidates=cands, decision=dec)
    end
    return (; trigger=false, candidates=Int[], decision=dec)
end

end # module DefectGuidedSelect
