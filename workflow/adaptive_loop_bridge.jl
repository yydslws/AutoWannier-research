"""
    AdaptiveLoopBridge

Task 100 companion bridge for `workflow/fewband.jl`:
- Builds real-cost executable loop proposals (`shifted_correction`, `refine_anisotropic_kmesh`,
  same-mesh router actions) from actual AO cache misses, concurrency, and measured opt/overlap
  timings (zero `1800 s` or `max(120, n/8)` placeholders).
- Runs `AdaptiveSelector.choose_next_loop_action` so the selector genuinely controls `act`, `fam`,
  `params`, and `exhausted_actions` instead of only writing a passive diagnostic field.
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
    tol_meV::Float64=10.0, diag_idx::Int=1, diag_mesh::Vector{Int}=Int[4,4,4],
    can_shifted::Bool=false, d_cached::Bool=false, nk_cur::Int=64, nw_trs::Bool=true,
    d_concurrency::Int=12, nm_cur=nothing, n_unc_ref::Int=0, k_workers::Int=1,
    t_ao::Float64=25.0, t_ov::Float64=60.0, t_opt::Float64=180.0,
    exhausted_actions::AbstractSet{String}=Set{String}(),
)
    if isnothing(diag_res) || !haskey(diag_res, "edge_match") || isnothing(AS)
        dec = (; action=String(act_router), family=String(fam_router), source="router_fallback",
                 active_component=0, dv=(0,0,0,0.0), est_cost_s=0.0, gain_per_s=0.0,
                 params=Dict{String,Any}(), proposal=nothing, reason="no_edge_match")
        return dec, Dict{String,Any}("action"=>dec.action, "source"=>dec.source, "reason"=>dec.reason)
    end
    props = NamedTuple[]
    if can_shifted && !("shifted_correction" in exhausted_actions)
        n_miss_d = nw_trs ? div(3 * nk_cur, 2) : 3 * nk_cur
        c_sh = AS.estimate_shifted_correction_cost_s(;
            d_cached=d_cached, n_missing_d_pts=n_miss_d,
            t_ao_per_k_s=t_ao, d_concurrency=d_concurrency, n_probe_pts=3)
        push!(props, (; action="shifted_correction", family="shifted_correction",
            trial_v=nothing, is_full_model_trial=false, est_cost_s=c_sh,
            params=Dict{String,Any}("base_idx"=>diag_idx, "mesh"=>copy(diag_mesh), "d_cached"=>d_cached)))
    end
    if !isnothing(nm_cur) && !("refine_kmesh" in exhausted_actions)
        c_rf = AS.estimate_mesh_refine_cost_s(;
            n_uncached_irr_pts=n_unc_ref, t_ao_per_k_s=t_ao,
            t_overlap_est_s=t_ov, t_opt_est_s=t_opt, k_workers=max(1, k_workers))
        push!(props, (; action="refine_anisotropic_kmesh", family="refine_kmesh",
            trial_v=nothing, is_full_model_trial=false, est_cost_s=c_rf,
            params=Dict{String,Any}("base_idx"=>diag_idx, "next_mesh"=>copy(nm_cur))))
    end
    if act_router in ("escalate_nw", "expand_nw_and_outer_nb", "descend_nw", "polish_optimizer_budget") &&
       !(String(fam_router) in exhausted_actions)
        push!(props, (; action=String(act_router), family=String(fam_router),
            trial_v=nothing, is_full_model_trial=false, est_cost_s=t_opt,
            params=Dict{String,Any}("base_idx"=>diag_idx, "mesh"=>copy(diag_mesh))))
    end
    dec = AS.choose_next_loop_action(diag_res["edge_match"], act_router, props;
                                     tol_meV=tol_meV, fallback_family=fam_router)
    diag_dict = Dict{String,Any}(
        "action" => dec.action, "family" => dec.family, "source" => dec.source,
        "router_action" => String(act_router), "overrode_router" => (dec.action != String(act_router)),
        "active_component" => dec.active_component,
        "est_cost_s" => isfinite(dec.est_cost_s) ? round(dec.est_cost_s; digits=1) : nothing,
        "reason" => dec.reason, "n_proposals" => length(props),
    )
    return dec, diag_dict
end

end # module AdaptiveLoopBridge
