"""
    AdaptiveLoopBridge

Tasks 100 & 106 companion bridge for `workflow/fewband.jl`:
- Builds full executable loop proposals side-by-side (`shifted_correction`, `refine_anisotropic_kmesh`
  with true uncached irreducible k-point counts, direct `expand_num_band`, independent `switch_mode`
  and same-mesh NW/opt adjustments).
- Each proposal carries concrete executable parameters (`base_idx`, `spec_nb`, `mesh`, `mode`, `nw`,
  `bmin`, `missing_compute`, `exhaust_key`) so `AdaptiveSelector.execute_loop_action!` runs the
  winning proposal directly.
- Uses real `trial_v` ONLY from actual full-model evaluations on the same internal AO points; uses
  projection/interpolation diagnostics (`p_dirty` vs `p_clean`) to prioritize discriminative
  low-cost trials when gains are unknown.
- Tracks exhaustion per `(model_id, action)` so one base model's failed D never blocks D on a
  different base model on the same mesh.
"""
module AdaptiveLoopBridge

export build_loop_proposals_and_decide, estimate_real_loop_timings

function estimate_real_loop_timings(;
    diag_res, cand_data, n_ref_pts::Int, reference_seconds::Float64,
    fallback_ao_s::Float64=25.0, fallback_opt_s::Float64=180.0, fallback_ov_s::Float64=60.0,
)
    ref_per_pt = reference_seconds > 0.0 ? (reference_seconds / max(1, n_ref_pts)) : 0.0
    cand_sol = (!isnothing(diag_res) && !isnothing(cand_data) && hasproperty(cand_data, :solve_seconds)) ?
        (Float64(cand_data.solve_seconds) / max(1, div(length(cand_data.E), 2))) : 0.0
    t_ao = ref_per_pt >= 8.0 ? ref_per_pt : (cand_sol >= 8.0 ? cand_sol : max(ref_per_pt, cand_sol, fallback_ao_s))
    t_opt = (!isnothing(diag_res) && haskey(diag_res, "candidate_seconds")) ? Float64(diag_res["candidate_seconds"]) : fallback_opt_s
    t_ov = (!isnothing(diag_res) && !isnothing(cand_data) && hasproperty(cand_data, :overlap_seconds)) ? Float64(cand_data.overlap_seconds) : fallback_ov_s
    return (; t_ao, t_opt, t_ov)
end

function build_loop_proposals_and_decide(
    AS, diag_res, act_router::AbstractString, fam_router::AbstractString;
    tol_meV::Float64=10.0, purpose::AbstractString="full_window",
    diag_idx::Int=1, diag_mesh::Vector{Int}=Int[4,4,4],
    spec_nb::Int=0, cur_nw::Int=0, cur_mode::AbstractString="split_joint_manifold",
    cur_bmin::Int=0, base_id::AbstractString="",
    can_shifted::Bool=false, d_cached::Bool=false, nk_cur::Int=64,
    trs_verified::Union{Nothing,Bool}=nothing, nw_trs::Bool=true,
    n_reusable_d_reps::Int=0, d_batch_wall_s::Float64=0.0, d_batch_pts::Int=0,
    d_concurrency::Int=12,
    nm_cur=nothing, n_unc_ref::Int=0, k_workers::Int=1,
    can_expand_nb::Bool=false, nb_next::Union{Nothing,Int}=nothing, n_unc_nb::Int=0,
    can_switch_mode::Bool=false, alt_mode::AbstractString="joint_manifold",
    p_dirty::Union{Nothing,Bool}=nothing,
    t_ao::Float64=25.0, t_ov::Float64=60.0, t_opt::Float64=180.0,
    exhausted_actions::AbstractSet{String}=Set{String}(),
    exhausted_keys::AbstractSet{String}=Set{String}(),
    measured_trials::AbstractDict{String,Any}=Dict{String,Any}(),
)
    if isnothing(diag_res) || !haskey(diag_res, "edge_match") || isnothing(AS)
        dec = (; action=String(act_router), family=String(fam_router), source="router_fallback",
                 active_component=0, dv=(0,0,0,0.0), est_cost_s=0.0, gain_per_s=0.0,
                 params=Dict{String,Any}(), proposal=nothing, reason="no_edge_match")
        return dec, Dict{String,Any}("action"=>dec.action, "source"=>dec.source, "reason"=>dec.reason)
    end
    bid = isempty(base_id) ? String(get(diag_res, "candidate_id", "idx_$(diag_idx)")) : String(base_id)
    props = NamedTuple[]
    function _trial_of(act_name::String)
        mt = get(measured_trials, act_name, nothing)
        isnothing(mt) && return (nothing, false)
        tv = mt isa Tuple ? mt : (mt isa AbstractDict ? AS.defect_vector(mt; tol_meV=tol_meV, purpose=purpose).v : nothing)
        return (tv, !isnothing(tv))
    end
    # Diagnostic priority: if P is known dirty -> subspace/NB first (0) before D/mesh (1);
    # if P is known clean -> D/mesh first (0) before subspace/NB (1); if unknown -> equal (1).
    prio_sub = (p_dirty === true) ? 0 : 1
    prio_int = (p_dirty === false) ? 0 : 1

    # 1. Shifted-grid D correction (per-model exhaustion key so new base models can still try D!)
    sh_key = "$(bid)::shifted_correction"
    if can_shifted && !("shifted_correction" in exhausted_actions) && !(sh_key in exhausted_keys)
        # Only assume half-mesh TRS when verified compatible (real H/S is a possibility, not a guarantee)
        use_half = (trs_verified === true) || (isnothing(trs_verified) && nw_trs)
        n_tot_d = use_half ? div(3 * nk_cur, 2) : 3 * nk_cur
        n_miss_d = max(0, n_tot_d - max(0, n_reusable_d_reps))
        c_sh = AS.estimate_shifted_correction_cost_s(;
            d_cached=d_cached, n_missing_d_pts=n_miss_d,
            t_batch_wall_s=d_batch_wall_s, n_batch_pts=d_batch_pts,
            t_ao_per_k_s=t_ao, d_concurrency=d_concurrency, n_probe_pts=(isnothing(p_dirty) ? 3 : 0))
        tv, is_f = _trial_of("shifted_correction")
        push!(props, (; action="shifted_correction", family="shifted_correction",
            trial_v=tv, is_full_model_trial=is_f, est_cost_s=c_sh, diag_priority=prio_int,
            params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                "mesh"=>copy(diag_mesh), "mode"=>String(cur_mode), "nw"=>cur_nw, "bmin"=>cur_bmin,
                "d_cached"=>d_cached, "missing_compute"=>n_miss_d, "exhaust_key"=>sh_key)))
    end

    # 2. Directional / anisotropic k-mesh refinement using TRUE uncached irreducible point count
    if !isnothing(nm_cur) && !("refine_kmesh" in exhausted_actions)
        rf_key = "mesh_$(join(nm_cur, "x"))::refine_anisotropic_kmesh"
        if !(rf_key in exhausted_keys)
            c_rf = AS.estimate_mesh_refine_cost_s(;
                n_uncached_irr_pts=n_unc_ref, t_ao_per_k_s=t_ao,
                t_overlap_est_s=t_ov, t_opt_est_s=t_opt, k_workers=max(1, k_workers))
            tv, is_f = _trial_of("refine_anisotropic_kmesh")
            push!(props, (; action="refine_anisotropic_kmesh", family="refine_kmesh",
                trial_v=tv, is_full_model_trial=is_f, est_cost_s=c_rf, diag_priority=prio_int,
                params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                    "mesh"=>copy(diag_mesh), "next_mesh"=>copy(nm_cur), "mode"=>String(cur_mode),
                    "nw"=>cur_nw, "missing_compute"=>n_unc_ref, "exhaust_key"=>rf_key)))
        end
    end

    # 3. Direct same-mesh NB expansion (competes side-by-side instead of hidden behind router!)
    nb_key = "mesh_$(join(diag_mesh, "x"))_nb_$(something(nb_next, 0))::expand_num_band"
    if can_expand_nb && !isnothing(nb_next) && nb_next > spec_nb &&
       !("expand_num_band" in exhausted_actions) && !(nb_key in exhausted_keys)
        n_miss_nb = n_unc_nb > 0 ? n_unc_nb : div(nk_cur, 2)
        c_nb = AS.estimate_mesh_refine_cost_s(;
            n_uncached_irr_pts=n_miss_nb, t_ao_per_k_s=t_ao,
            t_overlap_est_s=0.15 * t_ov, t_opt_est_s=t_opt, k_workers=max(1, k_workers))
        tv, is_f = _trial_of("expand_num_band")
        push!(props, (; action="expand_num_band", family="expand_num_band",
            trial_v=tv, is_full_model_trial=is_f, est_cost_s=c_nb, diag_priority=prio_sub,
            params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                "nb_new"=>Int(nb_next), "mesh"=>copy(diag_mesh), "mode"=>String(cur_mode),
                "nw"=>cur_nw, "missing_compute"=>n_miss_nb, "exhaust_key"=>nb_key)))
    end

    # 4. Independent mode switch (Split <-> Joint) on same mesh & spectrum
    sw_key = "$(bid)::switch_mode::$(alt_mode)"
    if can_switch_mode && !("switch_mode" in exhausted_actions) && !(sw_key in exhausted_keys)
        tv, is_f = _trial_of("switch_mode")
        push!(props, (; action="switch_mode", family="switch_mode",
            trial_v=tv, is_full_model_trial=is_f, est_cost_s=t_opt, diag_priority=prio_sub,
            params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                "mesh"=>copy(diag_mesh), "mode"=>String(alt_mode), "nw"=>cur_nw,
                "missing_compute"=>0, "exhaust_key"=>sw_key)))
    end

    # 5. Same-mesh NW/opt router suggestion (advisory peer, no longer exclusive gatekeeper)
    if act_router in ("escalate_nw", "expand_nw_and_outer_nb", "descend_nw", "polish_optimizer_budget") &&
       !(String(fam_router) in exhausted_actions)
        rt_key = "$(bid)::$(act_router)"
        if !(rt_key in exhausted_keys)
            tv, is_f = _trial_of(String(act_router))
            push!(props, (; action=String(act_router), family=String(fam_router),
                trial_v=tv, is_full_model_trial=is_f, est_cost_s=t_opt, diag_priority=prio_sub,
                params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                    "mesh"=>copy(diag_mesh), "mode"=>String(cur_mode), "nw"=>cur_nw, "bmin"=>cur_bmin,
                    "missing_compute"=>0, "exhaust_key"=>rt_key)))
        end
    end

    dec = AS.choose_next_loop_action(diag_res["edge_match"], act_router, props;
                                     tol_meV=tol_meV, fallback_family=fam_router, purpose=purpose)
    diag_dict = Dict{String,Any}(
        "action" => dec.action, "family" => dec.family, "source" => dec.source,
        "router_action" => String(act_router), "overrode_router" => (dec.action != String(act_router)),
        "active_component" => dec.active_component,
        "est_cost_s" => isfinite(dec.est_cost_s) ? round(dec.est_cost_s; digits=1) : nothing,
        "reason" => dec.reason, "n_proposals" => length(props),
        "proposals" => [Dict{String,Any}("action"=>pr.action, "cost_s"=>round(pr.est_cost_s; digits=1),
            "measured"=>pr.is_full_model_trial, "diag_priority"=>pr.diag_priority,
            "missing_compute"=>get(pr.params, "missing_compute", 0)) for pr in props],
    )
    return dec, diag_dict
end

end # module AdaptiveLoopBridge
