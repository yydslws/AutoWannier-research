module ShiftedSelect

export decide_correction_trigger, select_corrected_candidate, total_delivery_time,
       defect_tuple, estimate_remaining_costs, estimate_d_vs_refine_cost,
       complementary_midpoint_alpha

_gi(d::AbstractDict, k::AbstractString, def::Int=0) = Int(something(get(d, k, def), def))
_gf(d::AbstractDict, k::AbstractString, def::Float64=Inf) = Float64(something(get(d, k, def), def))

"""Structured defect tuple with SEPARATE near-E_F spurious and missing counts (Task 66.4)
so a near-E_F missing state can never cancel against a newly created near-E_F spurious state."""
function defect_tuple(em::AbstractDict)
    near_sp = _gi(em, "near_ef_spurious")
    near_ms = _gi(em, "near_ef_missing")
    near = near_sp + near_ms
    deep_sp = _gi(em, "deep_spurious")
    deep_ms = _gi(em, "deep_missing")
    deep = deep_sp + deep_ms
    sp = _gi(em, "true_spurious")
    ms = _gi(em, "true_missing")
    tot = sp + ms
    return (; near_sp, near_ms, near, deep_sp, deep_ms, deep, total=tot, sp, ms, rms=_gf(em, "rms_meV"))
end

"""Task 62/68: remaining end-to-end delivery time for a target query workload `Q`."""
function total_delivery_time(
    build_extra_s::Real,
    export_s::Real,
    load_s::Real,
    query_s_per_k::Real,
    expected_query_k::Union{Nothing,Real},
)
    q = isnothing(expected_query_k) ? 0.0 : Float64(expected_query_k)
    return Float64(build_extra_s) + Float64(export_s) + Float64(load_s) +
           Float64(query_s_per_k) * q
end

"""Task 68 remaining-cost accounting:
Only charges costs that have NOT yet been paid and WILL actually occur on this delivery route."""
function estimate_remaining_costs(;
    need_build_d::Bool=false,
    build_d_s::Float64=600.0,
    need_export_hr::Bool=false,
    cold_load::Bool=false,
    keep_frac::Float64=1.0,
    export_full_s::Float64=272.0,
    load_full_s::Float64=60.3,
)
    scale = 0.25 + 0.75 * clamp(Float64(keep_frac), 0.0, 1.0)
    return (;
        build_extra_s = need_build_d ? Float64(build_d_s) : 0.0,
        export_s = need_export_hr ? export_full_s * scale : 0.0,
        load_s = cold_load ? load_full_s * scale : 0.0,
    )
end

"""Task 74 pre-D cost model: compares real measured shifted-D remaining wall cost (from TRS-check
single-k time, actual concurrency, and remaining independent shifted points — or load-only if D
already exists) against 5^3 refinement cost (uncached 5^3 independent k-points + optimization)."""
function estimate_d_vs_refine_cost(;
    t_single_k_s::Float64,
    n_remaining_d_pts::Int,
    d_concurrency::Int,
    d_already_cached::Bool=false,
    d_load_s::Float64=1.5,
    n_uncached_555_pts::Int=0,
    t_ao_solve_per_k_s::Float64=25.0,
    t_555_opt_s::Float64=1200.0,
    efficiency::Float64=0.75,
)
    eff_conc = max(1.0, Float64(max(1, d_concurrency)) * efficiency)
    corr_cost_s = d_already_cached ? Float64(d_load_s) :
                  (Float64(t_single_k_s) * Float64(max(0, n_remaining_d_pts))) / eff_conc
    refine_cost_s = Float64(max(0, n_uncached_555_pts)) * Float64(t_ao_solve_per_k_s) + Float64(t_555_opt_s)
    return (; corr_cost_s, refine_cost_s, d_already_cached, t_single_k_s,
              n_remaining_d_pts, d_concurrency, n_uncached_555_pts,
              cheaper=(corr_cost_s <= refine_cost_s))
end

"""Task 74 complementary-alpha check: returns `a_mid` (default 0.60) ONLY when `a_lo` (0.50) and
`a_hi` (0.75) were both evaluated, neither is 0/0, and they exhibit complementary spur/miss."""
function complementary_midpoint_alpha(
    em_lo::AbstractDict,
    em_hi::AbstractDict;
    a_mid::Float64=0.60,
)
    dlo = defect_tuple(em_lo)
    dhi = defect_tuple(em_hi)
    (dlo.total == 0 || dhi.total == 0) && return nothing
    # Classic under/over-correction complementarity: lo has more miss, hi has more spur (or vice versa)
    comp1 = (dlo.ms > dhi.ms) && (dhi.sp > dlo.sp)
    comp2 = (dhi.ms > dlo.ms) && (dlo.sp > dhi.sp)
    return (comp1 || comp2) ? a_mid : nothing
end

"""Task 61/66/74 automatic action table on internal validation points."""
function decide_correction_trigger(
    base_em::AbstractDict;
    tol_meV::Float64=10.0,
    proj_em::Union{Nothing,AbstractDict}=nothing,
    half_em::Union{Nothing,AbstractDict}=nothing,
    probe_result=nothing,
    corr_cost_s::Float64=NaN,
    refine_cost_s::Float64=NaN,
    purpose::AbstractString="path",
)
    b = defect_tuple(base_em)
    if b.rms <= tol_meV && b.total == 0
        return (; action=:deliver_base, reason="internal_clean_within_tol")
    end
    allow_edge_early = !(lowercase(String(purpose)) in ("full_window", "strict"))
    if allow_edge_early && b.near == 0 && b.deep == 0 && b.total <= 2 && b.rms <= tol_meV
        return (; action=:keep_edge_residual, reason="edge_only_residual_ef_clean")
    end
    if !isnothing(probe_result)
        viable = probe_result isa AbstractDict ? Bool(get(probe_result, "viable", false)) :
                 hasproperty(probe_result, :viable) ? Bool(probe_result.viable) :
                 (hasproperty(probe_result, :action) && probe_result.action == :run_correction)
        if !viable
            return (; action=:adjust_nw_nb_mesh, reason="local_probe_no_benefit")
        end
        if isfinite(corr_cost_s) && isfinite(refine_cost_s) && corr_cost_s > refine_cost_s
            return (; action=:adjust_nw_nb_mesh, reason="mesh_refine_cheaper_than_correction")
        end
        return (; action=:run_correction, reason="local_probe_recovers_within_cost")
    end
    if isnothing(proj_em) && isnothing(half_em)
        return (; action=:probe_projection, reason="need_projection_probe")
    end
    function _helps(em)
        isnothing(em) && return false
        p = defect_tuple(em)
        rms_rec = (b.total == 0 && b.rms > tol_meV && p.total == 0 && p.rms <= tol_meV)
        def_rec = (p.near_sp <= b.near_sp) && (p.near_ms <= b.near_ms) &&
                  ((p.ms < b.ms) || (p.total < b.total) || (p.deep < b.deep)) &&
                  (p.rms <= tol_meV)
        return def_rec || rms_rec
    end
    if !(_helps(proj_em) || _helps(half_em))
        return (; action=:adjust_nw_nb_mesh, reason="projection_cannot_recover")
    end
    if isfinite(corr_cost_s) && isfinite(refine_cost_s) && corr_cost_s > refine_cost_s
        return (; action=:adjust_nw_nb_mesh, reason="mesh_refine_cheaper_than_correction")
    end
    return (; action=:run_correction, reason="projection_recovers_within_cost")
end

"""Task 61/66/68 candidate selector comparing the base model against in-memory shifted-correction
variants BEFORE writing `wannier90_hr.dat`."""
function select_corrected_candidate(
    base_em::AbstractDict,
    candidates::AbstractVector;
    tol_meV::Float64=10.0,
    expected_query_k::Union{Nothing,Real}=nothing,
)
    b = defect_tuple(base_em)
    base_clean = (b.rms <= tol_meV && b.total == 0)

    scored = Any[]
    rejected = Dict{String,String}[]
    for c in candidates
        cid = String(c[:id])
        is_base = Bool(get(c, :is_base, false))
        em = c[:edge_match]
        d = defect_tuple(em)
        if !is_base
            if base_clean && d.total > 0
                push!(rejected, Dict("id" => cid, "reason" => "breaks_clean_base_model"))
                continue
            end
            if d.near_sp > b.near_sp
                push!(rejected, Dict("id" => cid, "reason" => "new_near_ef_spurious"))
                continue
            end
            if d.near_ms > b.near_ms
                push!(rejected, Dict("id" => cid, "reason" => "new_near_ef_missing"))
                continue
            end
            if d.total > b.total
                push!(rejected, Dict("id" => cid, "reason" => "more_window_defects_than_base"))
                continue
            end
            if d.sp > b.sp && d.ms >= b.ms
                push!(rejected, Dict("id" => cid, "reason" => "spurious_added_without_miss_recovery"))
                continue
            end
        end
        t_tot = total_delivery_time(
            get(c, :build_extra_s, 0.0), get(c, :export_s, 0.0),
            get(c, :load_s, 0.0), get(c, :query_s_per_k, 0.0), expected_query_k,
        )
        key = (d.near_sp + d.near_ms, d.near_sp, d.near_ms, d.deep, d.total,
               d.rms > tol_meV ? 1 : 0, round(t_tot; digits=3), round(d.rms; digits=3))
        push!(scored, (key, t_tot, d, c))
    end
    sort!(scored; by=first)
    _, win_t, win_d, win_c = first(scored)
    status = (win_d.rms <= tol_meV && win_d.total == 0) ? "passed" :
             (win_d.rms <= tol_meV && win_d.near == 0 && win_d.deep == 0) ? "edge_residual" :
             (win_d.rms <= tol_meV && win_d.near == 0) ? "best_with_residual" : "incomplete"
    return (; winner=win_c, status, total_time_s=win_t, defects=win_d, rejected)
end

end # module ShiftedSelect
