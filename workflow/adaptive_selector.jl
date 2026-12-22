"""
    AdaptiveSelector

Tasks 90 & 92: Interpretable constrained adaptive selection loop without arbitrary defect-to-meV
weights. Compares models on identical reference points via:
    v = (n_near, n_deep, n_all, max(0, RMS - tol_meV))
with separate spurious/missing bookkeeping, exact workload cost `T_build + Q * t_query` (and
break-even `Q` when `Q` is unspecified), and marginal defect-drop per second action ranking.
"""
module AdaptiveSelector

export defect_vector, is_feasible_model, total_workload_cost, breakeven_Q,
       select_best_model, rank_adaptive_actions, choose_next_loop_action

_gi(d::AbstractDict, k::AbstractString) = Int(something(get(d, k, 0), 0))
_gf(d::AbstractDict, k::AbstractString) = Float64(something(get(d, k, Inf), Inf))

"""Task 92 lexicographic defect vector `v = (n_near, n_deep, n_all, max(0, rms - tol))`
preserving separate `sp` and `ms` counts."""
function defect_vector(em::AbstractDict; tol_meV::Float64=10.0)
    near_sp = _gi(em, "near_ef_spurious"); near_ms = _gi(em, "near_ef_missing")
    deep_sp = _gi(em, "deep_spurious");    deep_ms = _gi(em, "deep_missing")
    sp = _gi(em, "true_spurious");         ms = _gi(em, "true_missing")
    rms = _gf(em, "rms_meV")
    v = (near_sp + near_ms, deep_sp + deep_ms, sp + ms, max(0.0, rms - tol_meV))
    return (; v, near_sp, near_ms, deep_sp, deep_ms, sp, ms, rms)
end

is_feasible_model(em::AbstractDict; tol_meV::Float64=10.0) =
    all(==(0), defect_vector(em; tol_meV).v[1:3]) && _gf(em, "rms_meV") <= tol_meV

total_workload_cost(rem_build_s::Real, query_s_per_k::Real, Q::Real) =
    Float64(rem_build_s) + Float64(Q) * Float64(query_s_per_k)

"""Exact query count Q* where two models have equal total cost (`nothing` if no positive crossing)."""
function breakeven_Q(build_a::Real, query_a::Real, build_b::Real, query_b::Real)
    dq = Float64(query_a) - Float64(query_b)
    abs(dq) <= 1e-15 && return nothing
    q_star = (Float64(build_b) - Float64(build_a)) / dq
    return q_star > 0.0 ? q_star : nothing
end

"""Select winning model on shared evaluation points:
- If >= 1 model is feasible (`v == (0,0,0,0.0)`), pick minimum remaining delivery + query cost
  (at given `Q`, or minimum remaining build time when `Q === nothing`, reporting break-even `Q*`).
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

"""Task 92 action ranking without arbitrary defect-to-meV weights:
Finds highest-priority unsatisfied component `k_star` of `cur_v`, filters out actions that degrade
any component `j < k_star`, ranks actions with measured improvement by `delta_v[k_star] / est_cost_s`,
and keeps actions with unknown (`nothing`) gain as exploratory cheapest-first trials."""
function rank_adaptive_actions(cur_v::Tuple{Int,Int,Int,Float64}, actions::AbstractVector)
    k_star = findfirst(i -> cur_v[i] > 0, 1:4)
    isnothing(k_star) && return (; active_component=0, ranked=Any[], exploratory=Any[])
    measured = Any[]
    exploratory = Any[]
    for act in actions
        c_s = max(1e-3, Float64(act.est_cost_s))
        if isnothing(act.trial_v)
            push!(exploratory, (; act, cost_s=c_s, reason="unknown_gain_exploratory"))
            continue
        end
        tv = act.trial_v
        degraded_higher = any(j -> tv[j] > cur_v[j], 1:(k_star - 1))
        degraded_higher && continue
        gain = Float64(cur_v[k_star]) - Float64(tv[k_star])
        if gain > 0.0
            push!(measured, (; act, gain, cost_s=c_s, gain_per_s=gain / c_s))
        elseif gain == 0.0 && get(act, :cluster_improve, 0.0) > 0.0
            push!(exploratory, (; act, cost_s=c_s, reason="cluster_coverage_improve_tie"))
        end
    end
    sort!(measured; by=x -> (-x.gain_per_s, x.cost_s))
    sort!(exploratory; by=x -> x.cost_s)
    return (; active_component=k_star, ranked=measured, exploratory)
end


"""Task 99: Main-loop adaptive action controller replacing hardcoded router order when candidate
action proposals with real measured/estimated costs are available."""
function choose_next_loop_action(
    cur_em::AbstractDict, fallback_action::AbstractString, proposals::AbstractVector;
    tol_meV::Float64=10.0,
)
    dv = defect_vector(cur_em; tol_meV=tol_meV)
    if is_feasible_model(cur_em; tol_meV=tol_meV)
        return (; action="stop_feasible", source="adaptive_selector", active_component=0,
                  dv=dv.v, reason="feasible_within_tolerance")
    end
    rk = rank_adaptive_actions(dv.v, proposals)
    if !isempty(rk.ranked)
        top = first(rk.ranked)
        return (; action=String(top.act.action), source="adaptive_selector_measured",
                  active_component=rk.active_component, dv=dv.v,
                  est_cost_s=top.cost_s, gain_per_s=top.gain_per_s, reason="highest_gain_per_sec")
    elseif !isempty(rk.exploratory)
        top = first(rk.exploratory)
        return (; action=String(top.act.action), source="adaptive_selector_exploratory",
                  active_component=rk.active_component, dv=dv.v,
                  est_cost_s=top.cost_s, gain_per_s=0.0, reason=top.reason)
    end
    return (; action=String(fallback_action), source="router_fallback",
              active_component=rk.active_component, dv=dv.v,
              est_cost_s=0.0, gain_per_s=0.0, reason="no_scored_proposals")
end

end # module AdaptiveSelector
