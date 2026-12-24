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
- Tracks exhaustion per `(model_id, action)`.
"""
module AdaptiveLoopBridge

export build_loop_proposals_and_decide, estimate_real_loop_timings, exact_shifted_rep_count, proposal_trial_signature,
       canonical_ref_sig, build_candidate_cfg, select_cluster_shift_bound, trial_params_tag, record_best_trial!


function trial_params_tag(action::AbstractString; mesh=nothing, nb::Union{Nothing,Int}=nothing,
                          nw::Union{Nothing,Int}=nothing, mode::Union{Nothing,AbstractString}=nothing,
                          bmin::Union{Nothing,Int}=nothing)
    a = String(action)
    if a == "refine_anisotropic_kmesh"
        return isnothing(mesh) ? "mesh_any" : "mesh$(join(Int.(mesh), "x"))"
    elseif a == "expand_num_band"
        return isnothing(nb) ? "nb_any" : "nb$(Int(nb))"
    elseif a == "switch_mode"
        return "nw$(something(nw, 0))_$(something(mode, "any"))"
    elseif a == "shift_bound"
        return "nw$(something(nw, 0))_b$(something(bmin, 0))"
    elseif a == "shifted_correction"
        mstr = isnothing(mesh) ? "any" : join(Int.(mesh), "x")
        return "mesh$(mstr)_nw$(something(nw, 0))"
    elseif a == "expand_nw_and_outer_nb"
        return "nw$(something(nw, 0))_nb$(something(nb, 0))"
    elseif a == "dir_expand_nw"
        return "nw$(something(nw, 0))_dir"
    elseif a == "neighbor_prune_nw"
        return "nw$(something(nw, 0))_nprune"
    elseif a in ("escalate_nw", "descend_nw")
        return isnothing(nw) ? "nw_any" : "nw$(Int(nw))"
    end
    return "default"
end

function record_best_trial!(trials::AbstractDict, sig::AbstractString, em, AS;
                            tol_meV::Float64=10.0, purpose::AbstractString="full_window")
    if !haskey(trials, sig) || isnothing(AS)
        trials[sig] = em; return true
    end
    old_em = trials[sig]
    v_old = old_em isa Tuple ? old_em : (old_em isa AbstractDict ? AS.defect_vector(old_em; tol_meV=tol_meV, purpose=purpose).v : nothing)
    v_new = em isa Tuple ? em : (em isa AbstractDict ? AS.defect_vector(em; tol_meV=tol_meV, purpose=purpose).v : nothing)
    if !isnothing(v_new) && (isnothing(v_old) || v_new < v_old)
        trials[sig] = em; return true
    end
    return false
end

function canonical_ref_sig(points, win)
    ks = [ntuple(a -> round(Int, mod(Float64(kv[a]), 1.0) * 1e4), 3) for kv in vec(points)]
    sort!(ks)
    h = string(hash(ks), base=16)
    w_s = isnothing(win) ? "nowin" : "w$(round(Float64(win[1]); digits=3))_$(round(Float64(win[2]); digits=3))"
    return "n$(length(ks))_$(w_s)_$(h[1:min(10, length(h))])"
end

function build_candidate_cfg(cfg_base::AbstractDict, prop, opts::AbstractDict)
    cfg_run = deepcopy(cfg_base)
    isnothing(prop) && return cfg_run
    user_mode = haskey(opts, "subspace_opt_mode")
    user_bmin = haskey(opts, "subspace_opt_split_explicit_bmin")
    if !user_mode
        cfg_run["subspace_opt_mode"] = (prop.mode == :joint ? "joint_manifold" : "split_joint_manifold")
    end
    eff_mode = String(get(cfg_run, "subspace_opt_mode", "split_joint_manifold"))
    if eff_mode == "joint_manifold"
        for k in ("subspace_opt_split_explicit_bmin", "subspace_opt_split_plan", "subspace_opt_split_nrv", "subspace_opt_split_nrc")
            delete!(cfg_run, k)
        end
    elseif prop.mode == :split && prop.start_l > 0 && !user_bmin
        cfg_run["subspace_opt_split_explicit_bmin"] = Int(prop.start_l)
        for k in ("subspace_opt_split_plan", "subspace_opt_split_nrv", "subspace_opt_split_nrc")
            delete!(cfg_run, k)
        end
    end
    return cfg_run
end

function select_cluster_shift_bound(
    NWSVD, E_vec, offs, nw_cur::Int, bmin_cur::Int, r_range, bid::AbstractString, exhausted_keys::AbstractSet{String};
    spinful::Bool=false,
)
    (bmin_cur <= 0 || isnothing(r_range) || !r_range.ok) && return nothing
    bmax_cur = bmin_cur + nw_cur - 1
    l_lo = max(Int(r_range.A), Int(r_range.C) - nw_cur + 1)
    l_hi = min(Int(r_range.B), Int(r_range.D) - nw_cur + 1)
    l_lo > l_hi && return nothing
    cand_bs = Int[]
    if !isnothing(NWSVD) && isdefined(NWSVD, :adjacent_cluster_info) && !isnothing(offs) && length(offs) == length(E_vec)
        try
            ci_hi = NWSVD.adjacent_cluster_info(E_vec, Int.(offs), bmax_cur; deg_tol=2e-3)
            ci_lo = NWSVD.adjacent_cluster_info(E_vec, Int.(offs), bmin_cur; deg_tol=2e-3)
            d_up = max(1, Int(ci_hi.step_up)); d_dn = max(1, Int(ci_lo.step_dn))
            for cb in (bmin_cur - d_dn, bmin_cur + d_up, bmin_cur - max(2, d_dn + 1), bmin_cur + max(2, d_up + 1))
                l_lo <= cb <= l_hi && cb != bmin_cur && push!(cand_bs, cb)
            end
        catch; end
    end
    for db in (-2, 2, -4, 4)
        cb = bmin_cur + db
        l_lo <= cb <= l_hi && cb != bmin_cur && push!(cand_bs, cb)
    end
    for cb in unique(cand_bs)
        spinful && isodd(cb - bmin_cur) && continue
        !("$(bid)::shift_bound::b$(cb)" in exhausted_keys) && return cb
    end
    return nothing
end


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

"""Task 117.1: Exact shifted half-grid independent representative count for 3 axes (e.g. 5^3 -> 189 under TRS, NOT div(375,2)=187)."""
function exact_shifted_rep_count(mesh_L::AbstractVector{<:Integer}; trs_half::Bool=true)
    L1, L2, L3 = Int(mesh_L[1]), Int(mesh_L[2]), Int(mesh_L[3])
    nk = L1 * L2 * L3
    !trs_half && return 3 * nk
    tot = 0
    for ax in 1:3
        # Shifted half-grid TRS self-paired count along axis ax
        n_self = 1
        for b in 1:3
            Lb = (L1, L2, L3)[b]
            n_self *= (b == ax ? (isodd(Lb) ? 1 : 0) : (isodd(Lb) ? 1 : 2))
        end
        tot += n_self + div(nk - n_self, 2)
    end
    return tot
end

function proposal_trial_signature(base_id::AbstractString, action::AbstractString, param_tag::AbstractString,
                                  purpose::AbstractString, ref_sig::AbstractString="default")
    return "$(base_id)::$(action)::$(param_tag)::$(lowercase(String(purpose)))::$(ref_sig)"
end

function build_loop_proposals_and_decide(
    AS, diag_res, act_router::AbstractString, fam_router::AbstractString;
    tol_meV::Float64=10.0, purpose::AbstractString="full_window",
    ref_sig::AbstractString="default", Q_query::Union{Nothing,Float64}=nothing,
    diag_idx::Int=1, diag_mesh::Vector{Int}=Int[4,4,4],
    spec_nb::Int=0, cur_nw::Int=0, cur_mode::AbstractString="split_joint_manifold",
    cur_bmin::Int=0, base_id::AbstractString="",
    can_shifted::Bool=false, d_cached::Bool=false, nk_cur::Int=64,
    trs_verified::Union{Nothing,Bool}=nothing, nw_trs::Bool=true,
    n_reusable_d_reps::Int=0, d_batch_wall_s::Float64=0.0, d_batch_pts::Int=0,
    d_concurrency::Int=12,
    nm_cur=nothing, n_unc_ref::Int=0, k_workers::Int=1,
    can_expand_nb::Bool=false, nb_next::Union{Nothing,Int}=nothing, nb_gap_status::Symbol=:unknown,
    n_unc_nb::Union{Nothing,Int}=nothing, t_ov_nb::Union{Nothing,Float64}=nothing,
    req_lo_nb::Union{Nothing,Int}=nothing, req_hi_nb::Union{Nothing,Int}=nothing,
    can_switch_mode::Bool=false, alt_mode::AbstractString="joint_manifold",
    alt_bmin::Union{Nothing,Int}=nothing, esc_target_nw::Union{Nothing,Int}=nothing, desc_target_nw::Union{Nothing,Int}=nothing,
    dir_expand_r::Union{Nothing,Int}=nothing, prune_target_nw::Union{Nothing,Int}=nothing, require_risk_probe::Bool=false,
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
    function _trial_of(act_name::String, ptag::String="")
        sig = isempty(ptag) ? "" : proposal_trial_signature(bid, act_name, ptag, purpose, ref_sig)
        mt = (!isempty(sig) && haskey(measured_trials, sig)) ? measured_trials[sig] : get(measured_trials, act_name, nothing)
        isnothing(mt) && return (nothing, false)
        tv = mt isa Tuple ? mt : (mt isa AbstractDict ? AS.defect_vector(mt; tol_meV=tol_meV, purpose=purpose).v : nothing)
        return (tv, !isnothing(tv))
    end
    # Diagnostic priority: if P is known dirty -> subspace/NB first (0) before D/mesh (1);
    # if P is known clean -> D/mesh first (0) before subspace/NB (1); if unknown -> equal (1).
    _sh_done = ("$(bid)::shifted_correction" in exhausted_keys)
    prio_sub = (p_dirty === true) ? 0 : 1
    prio_st = _sh_done ? 0 : prio_sub; prio_tw = _sh_done ? 2 : prio_sub
    prio_int = (p_dirty === false) ? 0 : 1

    # Shifted +D correction stripped in slim-core: all models emit pure orthogonal Wannier HR.
    can_shifted = false
    sh_key = "$(bid)::shifted_correction"
    if can_shifted && !("shifted_correction" in exhausted_actions) && !(sh_key in exhausted_keys)
        use_half = (trs_verified === true) || (isnothing(trs_verified) && nw_trs)
        n_tot_d = length(diag_mesh) == 3 ? exact_shifted_rep_count(diag_mesh; trs_half=use_half) : (use_half ? cld(3 * nk_cur, 2) : 3 * nk_cur)
        n_miss_d = max(0, n_tot_d - max(0, n_reusable_d_reps))
        c_sh = AS.estimate_shifted_correction_cost_s(;
            d_cached=d_cached, n_missing_d_pts=n_miss_d,
            t_batch_wall_s=d_batch_wall_s, n_batch_pts=d_batch_pts,
            t_ao_per_k_s=t_ao, d_concurrency=d_concurrency, n_probe_pts=(isnothing(p_dirty) ? 3 : 0))
        tv, is_f = _trial_of("shifted_correction", "mesh$(join(diag_mesh,"x"))_nw$(cur_nw)")
        push!(props, (; action="shifted_correction", family="shifted_correction",
            trial_v=tv, is_full_model_trial=is_f, est_cost_s=c_sh, diag_priority=prio_int,
            params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                "mesh"=>copy(diag_mesh), "mode"=>String(cur_mode), "nw"=>cur_nw, "bmin"=>cur_bmin,
                "d_cached"=>d_cached, "missing_compute"=>n_miss_d, "exhaust_key"=>sh_key)))
    end

        if !isnothing(nm_cur) && !("refine_kmesh" in exhausted_actions)
        rf_key = "mesh_$(join(nm_cur, "x"))::refine_anisotropic_kmesh"
        if !(rf_key in exhausted_keys)
            c_rf = AS.estimate_mesh_refine_cost_s(;
                n_uncached_irr_pts=n_unc_ref, t_ao_per_k_s=t_ao,
                t_overlap_est_s=t_ov, t_opt_est_s=t_opt, k_workers=max(1, k_workers))
            tv, is_f = _trial_of("refine_anisotropic_kmesh", trial_params_tag("refine_anisotropic_kmesh"; mesh=nm_cur))
            push!(props, (; action="refine_anisotropic_kmesh", family="refine_kmesh",
                trial_v=tv, is_full_model_trial=is_f, est_cost_s=c_rf, diag_priority=prio_int,
                params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                    "mesh"=>copy(diag_mesh), "next_mesh"=>copy(nm_cur), "mode"=>String(cur_mode),
                    "nw"=>cur_nw, "missing_compute"=>n_unc_ref, "exhaust_key"=>rf_key)))
        end
    end

        nb_key = "mesh_$(join(diag_mesh, "x"))_nb_$(something(nb_next, 0))::expand_num_band"
    if can_expand_nb && nb_gap_status != :covered && !isnothing(nb_next) && nb_next > spec_nb &&
       !("expand_num_band" in exhausted_actions) && !(nb_key in exhausted_keys)
        nb_gap_known = !isnothing(n_unc_nb)
        n_miss_nb = nb_gap_known ? max(0, Int(n_unc_nb)) : cld(nk_cur, 2)
        ov_nb_s = !isnothing(t_ov_nb) ? max(0.0, Float64(t_ov_nb)) : (n_miss_nb == 0 ? 0.0 : t_ov)
        c_nb = AS.estimate_mesh_refine_cost_s(;
            n_uncached_irr_pts=n_miss_nb, t_ao_per_k_s=t_ao,
            t_overlap_est_s=ov_nb_s, t_opt_est_s=t_opt, k_workers=max(1, k_workers))
        tv, is_f = _trial_of("expand_num_band", "nb$(Int(nb_next))")
        push!(props, (; action="expand_num_band", family="expand_num_band",
            trial_v=tv, is_full_model_trial=is_f, est_cost_s=c_nb, diag_priority=prio_st,
            params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                "nb_new"=>Int(nb_next), "req_lo"=>req_lo_nb, "req_hi"=>req_hi_nb,
                "mesh"=>copy(diag_mesh), "mode"=>String(cur_mode), "nw"=>cur_nw,
                "missing_compute"=>n_miss_nb, "gap_known"=>nb_gap_known, "exhaust_key"=>nb_key)))
    end

        if !isnothing(alt_bmin) && Int(alt_bmin) > 0 && Int(alt_bmin) != cur_bmin
        sb_key = "$(bid)::shift_bound::b$(Int(alt_bmin))"
        if !(sb_key in exhausted_keys)
            tv, is_f = _trial_of("shift_bound", "nw$(cur_nw)_b$(Int(alt_bmin))")
            push!(props, (; action="shift_bound", family="shift_bound",
                trial_v=tv, is_full_model_trial=is_f, est_cost_s=t_opt, diag_priority=prio_tw,
                params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                    "mesh"=>copy(diag_mesh), "mode"=>"split_joint_manifold", "nw"=>cur_nw,
                    "bmin"=>Int(alt_bmin), "missing_compute"=>0, "exhaust_key"=>sb_key)))
        end
    end

        sw_key = "$(bid)::switch_mode::$(alt_mode)"
    if can_switch_mode && !("switch_mode" in exhausted_actions) && !(sw_key in exhausted_keys)
        tv, is_f = _trial_of("switch_mode", "nw$(cur_nw)_$(alt_mode)")
        push!(props, (; action="switch_mode", family="switch_mode",
            trial_v=tv, is_full_model_trial=is_f, est_cost_s=t_opt, diag_priority=prio_sub,
            params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                "mesh"=>copy(diag_mesh), "mode"=>String(alt_mode), "nw"=>cur_nw,
                "missing_compute"=>0, "exhaust_key"=>sw_key)))
    end

        if !isnothing(esc_target_nw) && Int(esc_target_nw) > cur_nw && !("escalate_nw" in exhausted_actions)
        ek2 = "$(bid)::escalate_nw::nw$(Int(esc_target_nw))"
        if !(ek2 in exhausted_keys)
            tv, is_f = _trial_of("escalate_nw", "nw$(Int(esc_target_nw))")
            push!(props, (; action="escalate_nw", family="escalate_nw",
                trial_v=tv, is_full_model_trial=is_f, est_cost_s=t_opt, diag_priority=prio_st,
                params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                    "mesh"=>copy(diag_mesh), "mode"=>String(cur_mode), "nw"=>cur_nw, "target_nw"=>Int(esc_target_nw),
                    "bmin"=>cur_bmin, "init"=>"standard", "missing_compute"=>0, "exhaust_key"=>ek2)))
        end
    end
        _esc_emitted = !isnothing(esc_target_nw) && Int(esc_target_nw) > cur_nw
    if act_router in ("escalate_nw", "expand_nw_and_outer_nb", "descend_nw", "polish_optimizer_budget") &&
       !(act_router == "escalate_nw" && _esc_emitted) && !(String(fam_router) in exhausted_actions)
        tgt_nw_rt = act_router == "descend_nw" ? desc_target_nw : esc_target_nw
        rt_key = "$(bid)::$(act_router)" * (isnothing(tgt_nw_rt) ? "" : "::nw$(tgt_nw_rt)")
        if !(rt_key in exhausted_keys)
            tv, is_f = _trial_of(String(act_router), trial_params_tag(String(act_router); nw=tgt_nw_rt, nb=(act_router == "expand_nw_and_outer_nb" ? nb_next : nothing)))
            push!(props, (; action=String(act_router), family=String(fam_router),
                trial_v=tv, is_full_model_trial=is_f, est_cost_s=t_opt, diag_priority=prio_sub,
                params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                    "mesh"=>copy(diag_mesh), "mode"=>String(cur_mode), "nw"=>cur_nw, "target_nw"=>tgt_nw_rt,
                    "bmin"=>cur_bmin, "init"=>"standard", "missing_compute"=>0, "exhaust_key"=>rt_key)))
        end
    end

    # 6. Task 133/134/136 peer candidates: directional uniform-NW expansion & neighbor-overlap pruning
    if !isnothing(dir_expand_r) && dir_expand_r > 0 && p_dirty === true
        de_nw = cur_nw + dir_expand_r
        de_key = "$(bid)::dir_expand_nw::nw$(de_nw)"
        if !(de_key in exhausted_keys)
            tv, is_f = _trial_of("dir_expand_nw", "nw$(de_nw)_dir")
            push!(props, (; action="dir_expand_nw", family="escalate_nw",
                trial_v=tv, is_full_model_trial=is_f, est_cost_s=t_opt, diag_priority=prio_sub,
                params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                    "mesh"=>copy(diag_mesh), "mode"=>String(cur_mode), "nw"=>cur_nw, "target_nw"=>de_nw,
                    "expand_r"=>dir_expand_r, "init"=>"dir_expand", "missing_compute"=>0, "exhaust_key"=>de_key)))
        end
    end
    if !isnothing(prune_target_nw) && 0 < prune_target_nw < cur_nw
        pr_key = "$(bid)::neighbor_prune_nw::nw$(prune_target_nw)"
        if !(pr_key in exhausted_keys)
            tv, is_f = _trial_of("neighbor_prune_nw", "nw$(prune_target_nw)_nprune")
            push!(props, (; action="neighbor_prune_nw", family="descend_nw",
                trial_v=tv, is_full_model_trial=is_f, est_cost_s=t_opt, diag_priority=prio_sub,
                params=Dict{String,Any}("base_idx"=>diag_idx, "base_id"=>bid, "spec_nb"=>spec_nb,
                    "mesh"=>copy(diag_mesh), "mode"=>String(cur_mode), "nw"=>cur_nw, "target_nw"=>prune_target_nw,
                    "init"=>"neighbor_prune", "missing_compute"=>0, "exhaust_key"=>pr_key)))
        end
    end

    dec = AS.choose_next_loop_action(diag_res["edge_match"], act_router, props;
                                     tol_meV=tol_meV, fallback_family=fam_router, purpose=purpose, require_risk_probe=require_risk_probe)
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
