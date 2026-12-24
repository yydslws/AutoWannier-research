"""
    AdaptiveSelector

Tasks 92, 99 & 100: Hierarchical defect-first / cost-second decision controller and unified
main-loop action executor.
- Never assigns arbitrary scalar weights between defects and meV.
- Compares full-model proposals on the same internal off-grid points (`delta_v[k*] / est_cost_s`)
  with zero degradation on higher-priority components; keeps SVD/local-P-only cues as exploratory
  (`trial_v = nothing`) rather than disguising them as measured full-model gains.
- Computes real cost estimates from missing independent D points / uncached irreducible mesh points
  and measured concurrency (no hardcoded 1800 s / n/8 placeholders).
- Executes the winning proposal (`stop_feasible`, `shifted_correction`, `refine_anisotropic_kmesh`,
  etc.) through a single unified dispatch entry where `act`, `family`, `params`, and exhaustion state
  all originate from the selected proposal.
"""
module AdaptiveSelector

export defect_vector, is_feasible_model, total_workload_cost, breakeven_query_count, breakeven_Q,
       select_best_model, rank_adaptive_actions, choose_next_loop_action,
       estimate_shifted_correction_cost_s, estimate_mesh_refine_cost_s,
       execute_loop_action!

_gi(d, k, def=0) = d isa AbstractDict ? Int(get(d, k, def)) : Int(getproperty(d, Symbol(k)))
_gf(d, k, def=Inf) = d isa AbstractDict ? Float64(something(get(d, k, def), def)) : Float64(getproperty(d, Symbol(k)))

"""Task 106.5: Mutually exclusive hierarchical defect vector without `total - near - deep`
undercounting (since near-E_F and deep regions can overlap!). Uses per-state exclusive counts
`(near_def, deep_only_def, edge_only_def)` when present, otherwise compares `(near_def, deep_def,
tot_def, rms_exc)` lexicographically."""
function defect_vector(em; tol_meV::Float64=10.0, purpose::AbstractString="full_window")
    near_def = _gi(em, "near_ef_spurious") + _gi(em, "near_ef_missing")
    deep_raw = _gi(em, "deep_spurious") + _gi(em, "deep_missing")
    tot_def = _gi(em, "true_spurious") + _gi(em, "true_missing")
    has_excl = (em isa AbstractDict) ? (haskey(em, "edge_only_missing") || haskey(em, "deep_only_missing")) :
               (hasproperty(em, :edge_only_missing) || hasproperty(em, :deep_only_missing))
    deep_only = has_excl ? (_gi(em, "deep_only_spurious") + _gi(em, "deep_only_missing")) : deep_raw
    edge_only = has_excl ? (_gi(em, "edge_only_spurious") + _gi(em, "edge_only_missing")) : max(0, tot_def - max(near_def, deep_raw))
    unbucketed = max(0, tot_def - (near_def + deep_only + edge_only))
    rms = _gf(em, "rms_meV")
    rms_exc = max(0.0, rms - tol_meV)
    p_low = lowercase(String(purpose))
    c3 = (p_low in ("full_window", "strict")) ? (has_excl ? (edge_only + unbucketed) : tot_def) : (max(0, edge_only - 2) + unbucketed)
    return (; v=(near_def, deep_only, c3, rms_exc),
              near_def, deep_def=deep_raw, deep_only_def=deep_only, edge_def=edge_only,
              tot_def, rms, rms_exc)
end

function is_feasible_model(em; tol_meV::Float64=10.0, purpose::AbstractString="full_window")
    dv = defect_vector(em; tol_meV=tol_meV, purpose=purpose)
    return dv.v[1] == 0 && dv.v[2] == 0 && dv.v[3] == 0 && dv.rms <= tol_meV
end

total_workload_cost(rem_build_s::Real, query_s_per_k::Real, Q::Real) =
    Float64(rem_build_s) + Float64(Q) * Float64(query_s_per_k)

"""Return break-even query count `Q* = (build_b - build_a) / (query_a - query_b)` when positive,
else `nothing` (meaning one model dominates for every `Q >= 0`)."""
function breakeven_query_count(build_a::Real, query_a::Real, build_b::Real, query_b::Real)
    dq = Float64(query_a) - Float64(query_b)
    abs(dq) <= 1e-15 && return nothing
    q_star = (Float64(build_b) - Float64(build_a)) / dq
    return q_star > 0.0 ? q_star : nothing
end
const breakeven_Q = breakeven_query_count

"""Select winning model on shared evaluation points:
- If >= 1 model is feasible (`v == (0,0,0,0.0)`), pick minimum remaining delivery + query cost
  (at given `Q`, or minimum remaining build time when `Q === nothing`).
- Otherwise pick lexicographically smallest `v` (tie-breaking on RMS then build time)."""
function select_best_model(models::AbstractVector; tol_meV::Float64=10.0, Q::Union{Nothing,Float64}=nothing)
    isempty(models) && return nothing
    scored = [(m=m, dv=defect_vector(m.em; tol_meV), ok=is_feasible_model(m.em; tol_meV)) for m in models]
    feas = filter(x -> x.ok, scored)
    if !isempty(feas)
        cost_of(x) = isnothing(Q) ? Float64(x.m.rem_build_s) :
                     total_workload_cost(x.m.rem_build_s, x.m.query_s_per_k, Q)
        best = feas[argmin([cost_of(x) for x in feas])]
        return (; winner=best.m, feasible=true, dv=best.dv, n_feasible=length(feas))
    end
    best = scored[argmin([(x.dv.v, x.dv.rms, Float64(x.m.rem_build_s)) for x in scored])]
    return (; winner=best.m, feasible=false, dv=best.dv, n_feasible=0)
end

"""Task 100.2: Estimate remaining shifted-correction wall time from actual missing independent D
points and measured batch concurrency rate (never hardcoded `max(120, n/8)`)."""
function estimate_shifted_correction_cost_s(;
    d_cached::Bool=false, n_missing_d_pts::Int=0,
    t_batch_wall_s::Float64=0.0, n_batch_pts::Int=0,
    t_ao_per_k_s::Float64=0.0, d_concurrency::Int=1,
    d_load_s::Float64=2.0, n_probe_pts::Int=0,
)
    d_cached && return max(0.1, d_load_s)
    rate_per_pt = if t_batch_wall_s > 0.0 && n_batch_pts > 0
        t_batch_wall_s / Float64(n_batch_pts)
    elseif t_ao_per_k_s > 0.0
        # Shifted D projection per point is cheaper than full AO eigensolve; conservative rate
        t_ao_per_k_s / Float64(max(1, d_concurrency))
    else
        NaN
    end
    if !isfinite(rate_per_pt)
        return NaN
    end
    probe_s = n_probe_pts > 0 && t_ao_per_k_s > 0.0 ? Float64(n_probe_pts) * t_ao_per_k_s : 0.0
    return max(0.1, rate_per_pt * Float64(max(0, n_missing_d_pts)) + probe_s)
end

"""Task 100.2: Estimate mesh refinement wall time from uncached irreducible k-points, overlap
update cost, and measured candidate optimization time (never hardcoded `1800 s`)."""
function estimate_mesh_refine_cost_s(;
    n_uncached_irr_pts::Int=0, t_ao_per_k_s::Float64=0.0,
    t_overlap_est_s::Float64=0.0, t_opt_est_s::Float64=0.0,
    k_workers::Int=1,
)
    if n_uncached_irr_pts > 0 && t_ao_per_k_s <= 0.0 && t_overlap_est_s <= 0.0 && t_opt_est_s <= 0.0
        return NaN
    end
    solve_s = (Float64(max(0, n_uncached_irr_pts)) * max(0.0, t_ao_per_k_s)) / Float64(max(1, k_workers))
    return max(0.1, solve_s + max(0.0, t_overlap_est_s) + max(0.0, t_opt_est_s))
end

"""Task 92/100 action ranking without arbitrary defect-to-meV weights:
Finds highest-priority unsatisfied component `k_star` of `cur_v`, filters out exhausted actions
and actions that degrade any component `j < k_star`, ranks actions with measured full-model
improvement by `delta_v[k_star] / est_cost_s`, and keeps unknown-gain (`trial_v === nothing`)
actions as exploratory cheapest-first trials."""
function rank_adaptive_actions(cur_v::Tuple{Int,Int,Int,Float64}, actions::AbstractVector)
    k_star = findfirst(i -> cur_v[i] > 0, 1:4)
    isnothing(k_star) && return (; active_component=0, ranked=Any[], exploratory=Any[])
    measured = Any[]
    exploratory = Any[]
    for act in actions
        Bool(get(act, :exhausted, false)) && continue
        raw_c = Float64(get(act, :est_cost_s, NaN))
        c_s = isfinite(raw_c) ? max(1e-3, raw_c) : Inf
        tv = get(act, :trial_v, nothing)
        is_full = Bool(get(act, :is_full_model_trial, true))
        if isnothing(tv) || !is_full
            push!(exploratory, (; act, cost_s=c_s, reason=(isnothing(tv) ? "unknown_gain_exploratory" : "cue_only_not_full_model")))
            continue
        end
        degraded_higher = any(j -> tv[j] > cur_v[j], 1:(k_star - 1))
        degraded_higher && continue
        gain = Float64(cur_v[k_star]) - Float64(tv[k_star])
        if gain > 0.0
            gps = isfinite(c_s) ? (gain / c_s) : 0.0
            push!(measured, (; act, gain, cost_s=c_s, gain_per_s=gps))
        elseif gain == 0.0 && Float64(get(act, :cluster_improve, 0.0)) > 0.0
            push!(exploratory, (; act, cost_s=c_s, reason="cluster_coverage_improve_tie"))
        end
    end
    sort!(measured; by=x -> (-x.gain_per_s, x.cost_s))
    sort!(exploratory; by=x -> (Int(get(x.act, :diag_priority, 1)), x.cost_s))
    return (; active_component=k_star, ranked=measured, exploratory)
end

function _default_family(action::AbstractString)
    action == "shifted_correction" && return "shifted_correction"
    action == "refine_anisotropic_kmesh" && return "refine_kmesh"
    action in ("expand_num_band", "expand_outer_buffer_and_reinit") && return "expand_num_band"
    action in ("escalate_nw", "expand_nw_and_outer_nb") && return "escalate_nw"
    action == "switch_disentanglement_or_smooth_freeze" && return "disentangle"
    action == "descend_nw" && return "descend_nw"
    action == "polish_optimizer_budget" && return "polish_opt"
    return "stop"
end

"""Task 99/100: Main-loop adaptive action controller returning the winning proposal (action,
family, concrete params, cost, gain_per_s). Old `fallback_action` is used ONLY when no live
executable proposal exists."""
function choose_next_loop_action(
    cur_em::AbstractDict, fallback_action::AbstractString, proposals::AbstractVector;
    tol_meV::Float64=10.0, fallback_family::AbstractString=_default_family(fallback_action),
    purpose::AbstractString="full_window", require_risk_probe::Bool=false,
)
    dv = defect_vector(cur_em; tol_meV=tol_meV, purpose=purpose)
    if is_feasible_model(cur_em; tol_meV=tol_meV, purpose=purpose)
        if require_risk_probe
            return (; action="risk_probe_verify", family="risk_probe", source="adaptive_selector",
                      active_component=0, dv=dv.v, est_cost_s=0.0, gain_per_s=0.0,
                      params=Dict{String,Any}(), proposal=nothing, reason="full_window_post_pass_risk_probe")
        end
        return (; action="stop_feasible", family="stop", source="adaptive_selector",
                  active_component=0, dv=dv.v, est_cost_s=0.0, gain_per_s=0.0,
                  params=Dict{String,Any}(), proposal=nothing, reason="feasible_within_tolerance")
    end
    rk = rank_adaptive_actions(dv.v, proposals)
    if !isempty(rk.ranked)
        top = first(rk.ranked)
        act_s = String(top.act.action)
        fam_s = String(get(top.act, :family, _default_family(act_s)))
        prms = get(top.act, :params, Dict{String,Any}())
        return (; action=act_s, family=fam_s, source="adaptive_selector_measured",
                  active_component=rk.active_component, dv=dv.v,
                  est_cost_s=top.cost_s, gain_per_s=top.gain_per_s,
                  params=prms, proposal=top.act, reason="highest_gain_per_sec")
    elseif !isempty(rk.exploratory)
        top = first(rk.exploratory)
        act_s = String(top.act.action)
        fam_s = String(get(top.act, :family, _default_family(act_s)))
        prms = get(top.act, :params, Dict{String,Any}())
        return (; action=act_s, family=fam_s, source="adaptive_selector_exploratory",
                  active_component=rk.active_component, dv=dv.v,
                  est_cost_s=top.cost_s, gain_per_s=0.0,
                  params=prms, proposal=top.act, reason=top.reason)
    end
    return (; action=String(fallback_action), family=String(fallback_family),
              source="router_fallback", active_component=rk.active_component, dv=dv.v,
              est_cost_s=0.0, gain_per_s=0.0, params=Dict{String,Any}(),
              proposal=nothing, reason="no_executable_proposals")
end

"""Task 100: Unified execution entry point for `choose_next_loop_action`.
Dispatches `decision.action` directly to `handlers[decision.action](decision.params)` so `act`,
`family`, concrete parameters, and `exhausted_actions` updates all come from the same proposal."""
function execute_loop_action!(
    decision, handlers::AbstractDict{String,<:Function};
    exhausted_actions::AbstractSet{String}=Set{String}(),
    exhausted_keys::AbstractSet{String}=Set{String}(),
)
    act = String(decision.action)
    fam = String(get(decision, :family, _default_family(act)))
    prms = get(decision, :params, Dict{String,Any}())
    if act == "stop_feasible" || act == "stop_report_boundary"
        return (; executed=act, family=fam, ran=false,
                  passed=(act == "stop_feasible"), stop=true,
                  exhausted=false, result=nothing)
    end
    if !haskey(handlers, act)
        push!(exhausted_actions, fam)
        return (; executed=act, family=fam, ran=false, passed=false,
                  stop=false, exhausted=true, result=nothing)
    end
    res = handlers[act](prms)
    ran = Bool(get(res, :ran, false))
    passed = Bool(get(res, :passed, false))
    stop = Bool(get(res, :stop, false))
    exh = Bool(get(res, :exhausted, !ran))
    ek = String(get(prms, "exhaust_key", ""))
    if exh
        isempty(ek) ? push!(exhausted_actions, fam) : push!(exhausted_keys, ek)
    end
    return (; executed=act, family=fam, ran, passed, stop, exhausted=exh,
              result=get(res, :result, res))
end

end # module AdaptiveSelector
