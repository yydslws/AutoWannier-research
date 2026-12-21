# Included inside module DiagnosticRouter (workflow/diagnostic_router.jl).

"""
Task 37/39 metal branch (target window contains E_F; edge-buffered metrics present). Counts are true
in-window defects (window-edge crossings within the buffer are not defects). Order:
complete & within tol -> stop; near-E_F clean, within tol and <= 2 window defects -> stop with the
residue listed (task 44); otherwise near-E_F clean -> one NW-only step; a weak NW step -> mesh (task 42); true missing -> NW, then k-mesh if NW stalls, NB only while near-E_F defects remain
and NW is saturated; true spurious only -> change disentanglement; clean counts but RMS > tol ->
polish, then strategy switch.
Task 46, on a refined mesh (`search` = MetalSearch.search_state): any defect beyond one or two edge states
first tries one NW step DOWN; after that, one step up only if missing states remain, going down did not
help and the last step up did; otherwise the best candidate is returned with its residue.
"""
function _diagnose_metal(best_res, em; tol, nf, n_span, nw_saturated, next_mesh, can_expand_nb,
                         converged_opt, avail, stall, max_edge, stalls_dict, nw_step_weak::Bool=false,
                         on_refined::Bool=false, search=nothing)
    rms = Float64(em["rms_meV"]); ms = Int(em["true_missing"]); gh = Int(em["true_spurious"])
    near = Int(em["near_ef_missing"]) + Int(em["near_ef_spurious"])
    deep = Int(get(em, "deep_missing", 0)) + Int(get(em, "deep_spurious", 0))   # defects away from both window edges
    nw = Int(get(best_res, "num_wann", nf))
    nw_tried = get(stall, "escalate_nw", 0) >= 1
    diag, act, fam = if nw < max(nf, n_span) && avail("escalate_nw")
        ("capacity_insufficient", "escalate_nw", "escalate_nw")
    elseif ms == 0 && gh == 0 && rms <= tol
        ("metal_complete", "stop_report_boundary", "stop")
    elseif gh == 0 && near == 0 && rms <= tol && ms <= 2 && deep == 0
        # task 44: within tol, nothing near E_F, one or two window-EDGE states left -> return it, list residue
        ("metal_near_ef_clean_residual_listed", "stop_report_boundary", "stop")
    elseif on_refined && !isnothing(search) && !search.down_tried && ms + gh > 0 && avail("descend_nw")
        # task 46: on the denser mesh the first move is one NW step DOWN (interpolation no longer needs the
        # extra dimensions; Al5 5x5x5: 296 -> 264 removed the near-E_F defects)
        ("metal_refined_try_lower_nw", "descend_nw", "descend_nw")
    elseif on_refined && !isnothing(search) && search.down_tried && ms > 0 && !search.down_helped &&
           search.up_helped && !search.up_tried && !nw_saturated && avail("escalate_nw")
        ("metal_refined_one_step_up", "escalate_nw", "escalate_nw")
    elseif on_refined && !isnothing(search) && search.down_tried
        ("metal_refined_search_done", "stop_report_boundary", "stop")
    elseif gh == 0 && near == 0 && rms <= tol && deep > 0 && !isnothing(next_mesh) && avail("refine_kmesh")
        # task 42: missing states deep inside the window are not edge spill-over -> one denser mesh first
        ("metal_deep_window_missing_try_mesh", "refine_anisotropic_kmesh", "refine_kmesh")
    elseif gh == 0 && near == 0 && rms <= tol && (nw_tried || nw_saturated || !avail("escalate_nw"))
        ("metal_near_ef_clean_window_defects_only", "stop_report_boundary", "stop")
    elseif gh == 0 && near == 0 && rms <= tol
        ("metal_window_defects_try_nw_once", "escalate_nw", "escalate_nw")
    elseif ms > 0 && nw_step_weak && !isnothing(next_mesh) && avail("refine_kmesh")
        # task 42: the last same-mesh/same-NB NW step left near-E_F defects and removed < half of the
        # window defects -> offer the denser mesh before more NW
        ("metal_nw_step_weak_try_mesh", "refine_anisotropic_kmesh", "refine_kmesh")
    elseif ms > 0 && !nw_saturated && avail("escalate_nw")
        ("metal_true_missing", "escalate_nw", "escalate_nw")
    elseif ms > 0 && !isnothing(next_mesh) && avail("refine_kmesh")
        ("metal_true_missing_nw_stalled", "refine_anisotropic_kmesh", "refine_kmesh")
    elseif ms > 0 && nw_saturated && near > 0 && can_expand_nb && avail("expand_num_band")
        ("metal_true_missing_nw_saturated", "expand_num_band", "expand_num_band")
    elseif near == 0 && rms <= tol && (nw_tried || nw_saturated || !avail("escalate_nw")) &&
           (isnothing(next_mesh) || !avail("refine_kmesh"))
        # task 50: clean near E_F within tol, NW and mesh exhausted -> return it with the residue listed
        # (switching the disentanglement did not help metals, task 38; the run still reports quality_failed)
        ("metal_near_ef_clean_search_exhausted", "stop_report_boundary", "stop")
    elseif gh > 0 && avail("disentangle")
        ("metal_true_spurious", "switch_disentanglement_or_smooth_freeze", "disentangle")
    elseif rms > tol && !converged_opt && avail("polish_opt")
        ("optimizer_unconverged", "polish_optimizer_budget", "polish_opt")
    elseif rms > tol && ms == 0 && gh == 0 && avail("disentangle")
        ("metal_complete_rms_above_tol", "switch_disentanglement_or_smooth_freeze", "disentangle")
    else
        ("boundary_reached", "stop_report_boundary", "stop")
    end
    return Dict{String,Any}(
        "diagnosis" => diag, "recommended_action" => act, "action_family" => fam,
        "rms_meV" => rms, "ghosts" => gh, "missing" => ms, "near_ef_defects" => near, "num_wann" => nw,
        "m_min_sv" => get(best_res, "m_min_sv", nothing), "max_axis_edge_meV" => round(max_edge; digits=4),
        "next_mesh" => isnothing(next_mesh) ? nothing : collect(Int, next_mesh), "stalled_actions" => stalls_dict,
        "metal_rule" => true,
    )
end
