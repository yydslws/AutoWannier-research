module DefectGuidedSelect

using LinearAlgebra

export classify_defect_next_action, estimate_separated_costs,
       local_split_nw_candidates, compare_two_operators_staged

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
    upper_spurious::Int=0,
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
        if p_sp == 0 && p_ms == 0 && p_rms <= tol_meV && (b_ms > 0 || b_rms > tol_meV)
            return (; action=:run_shifted_correction, reason="P_complete_H0_misses_prefer_shift")
        end
        if (upper_spurious > 0 || p_sp > 0 || max_wout_upper >= wout_intruder_thr) &&
           min_sigma_inwin >= sigma_loss_thr && p_deep_ms == 0 && p_near == 0
            return (; action=:trim_upper_split_keep_bmin, reason="upper_intruder_with_deep_coverage_trim_upper")
        end
        if min_sigma_inwin < sigma_loss_thr || p_deep_ms > 0
            return (; action=:recover_lost_direction_adjacent, reason="deep_cluster_sigma_drop_or_P_missing")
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

end # module DefectGuidedSelect
