module ShiftedSelect

export decide_correction_trigger, select_corrected_candidate, total_delivery_time, defect_tuple

_gi(d::AbstractDict, k::AbstractString, def::Int=0) = Int(something(get(d, k, def), def))
_gf(d::AbstractDict, k::AbstractString, def::Float64=Inf) = Float64(something(get(d, k, def), def))

"""Structured defect tuple `(near_ef, deep, total)` from an `edge_match` dict."""
function defect_tuple(em::AbstractDict)
    near = _gi(em, "near_ef_spurious") + _gi(em, "near_ef_missing")
    deep = _gi(em, "deep_spurious") + _gi(em, "deep_missing")
    tot  = _gi(em, "true_spurious") + _gi(em, "true_missing")
    return (; near, deep, total=tot,
              sp=_gi(em, "true_spurious"), ms=_gi(em, "true_missing"),
              rms=_gf(em, "rms_meV"))
end

"""Task 62: total end-to-end delivery time for a target query workload `Q`."""
function total_delivery_time(
    build_extra_s::Real,
    export_s::Real,
    load_s::Real,
    query_s_per_k::Real,
    expected_query_k::Real,
)
    return Float64(build_extra_s) + Float64(export_s) + Float64(load_s) +
           Float64(query_s_per_k) * Float64(expected_query_k)
end

"""Task 61 automatic action table on internal validation points.

Returns `(; action::Symbol, reason::String)` where `action` is one of:
  - `:deliver_base`       -- RMS <= tol and zero window defects (Cu6 NW264, Cu7 NW464, Cu4 NW192)
  - `:keep_edge_residual` -- 1-2 edge overflows, E_F clean, no deep defects, RMS <= tol
  - `:probe_projection`   -- E_F-near or deep miss present; probe AO projection P first
  - `:run_correction`     -- P recovers target defects and correction cost <= mesh-refine cost
  - `:adjust_nw_nb_mesh`  -- P does not recover defects, or mesh refine is cheaper
"""
function decide_correction_trigger(
    base_em::AbstractDict;
    tol_meV::Float64=10.0,
    proj_em::Union{Nothing,AbstractDict}=nothing,
    corr_cost_s::Float64=NaN,
    refine_cost_s::Float64=NaN,
)
    b = defect_tuple(base_em)
    # Row 1: already clean within tolerance -> deliver immediately
    if b.rms <= tol_meV && b.total == 0
        return (; action=:deliver_base, reason="internal_clean_within_tol")
    end
    # Row 2: only 1-2 edge overflows (zero near-E_F, zero deep) within tolerance -> keep residual
    if b.near == 0 && b.deep == 0 && b.total <= 2 && b.rms <= tol_meV
        return (; action=:keep_edge_residual, reason="edge_only_residual_ef_clean")
    end
    # Row 3: E_F-near or deep defect / missing states -> probe P before spending on full D
    if isnothing(proj_em)
        return (; action=:probe_projection, reason="need_projection_probe")
    end
    p = defect_tuple(proj_em)
    # Row 4: P must actually improve defects (not worsen near-E_F, and reduce total/deep misses)
    p_recovers = (p.near <= b.near) && ((p.ms < b.ms) || (p.total < b.total) || (p.deep < b.deep)) && (p.rms <= tol_meV)
    if !p_recovers
        return (; action=:adjust_nw_nb_mesh, reason="projection_cannot_recover")
    end
    if isfinite(corr_cost_s) && isfinite(refine_cost_s) && corr_cost_s > refine_cost_s
        return (; action=:adjust_nw_nb_mesh, reason="mesh_refine_cheaper_than_correction")
    end
    return (; action=:run_correction, reason="projection_recovers_within_cost")
end

"""Task 61 candidate selector comparing the base model against in-memory shifted-correction
variants (`alpha`, `keep_frac`, etc.) BEFORE writing `wannier90_hr.dat`.

Each candidate in `candidates` is a NamedTuple or Dict with keys:
  `id`, `edge_match`, `is_base` (Bool), `build_extra_s`, `export_s`, `load_s`, `query_s_per_k`.

Hard guards (Task 59 & 61):
  1. Never allow a lower RMS to offset newly introduced spurious bands or E_F-near defects.
  2. If the base model already passes (`RMS <= tol` and `total == 0`), reject any corrected
     candidate that introduces any defect (`total > 0`).
  3. Reject any corrected candidate that introduces new E_F-near defects (`near > base.near`)
     or increases total defects (`total > base.total`).
  4. Among surviving candidates, rank lexicographically by:
     `(near, deep, total, rms > tol, total_delivery_time_s, rms)` (never export losers!).
"""
function select_corrected_candidate(
    base_em::AbstractDict,
    candidates::AbstractVector;
    tol_meV::Float64=10.0,
    expected_query_k::Float64=1000.0,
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
            if d.near > b.near
                push!(rejected, Dict("id" => cid, "reason" => "new_near_ef_defect"))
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
        # Prefer zero-defect passing models; when defect tuples tie, compare pass status then total time & RMS
        key = (d.near, d.deep, d.total, d.rms > tol_meV ? 1 : 0, round(t_tot; digits=3), round(d.rms; digits=3))
        push!(scored, (key, t_tot, d, c))
    end
    sort!(scored; by=first)
    win_key, win_t, win_d, win_c = first(scored)
    status = (win_d.rms <= tol_meV && win_d.total == 0) ? "passed" :
             (win_d.rms <= tol_meV && win_d.near == 0) ? "best_with_residual" : "incomplete"
    return (; winner=win_c, status, total_time_s=win_t, defects=win_d, rejected)
end

end # module ShiftedSelect
