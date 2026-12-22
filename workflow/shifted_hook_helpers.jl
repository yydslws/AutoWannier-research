# Companion helpers for ShiftedAutoHook (Task 105.2):
# 1. Reuse already-computed pre-D P projections instead of duplicating probe_local_projection.
# 2. Separate precomputed TRS check timing from object-lookup time so D-cost is never 0.0 s.

function _reuse_pred_probe_result(
    probe_P_em, probe_P_clean_flags::AbstractVector{Bool},
    alphas_default::Vector{Float64}; tol_meV::Float64=10.0,
)
    isnothing(probe_P_em) && return nothing, nothing, alphas_default
    p_rms = Float64(get(probe_P_em, "rms_meV", Inf))
    p_sp = Int(get(probe_P_em, "true_spurious", 0))
    p_ms = Int(get(probe_P_em, "true_missing", 0))
    all_clean = !isempty(probe_P_clean_flags) && all(probe_P_clean_flags) && p_sp == 0 && p_ms == 0
    viable = (p_sp == 0 && p_ms == 0 && p_rms <= tol_meV)
    alphas_use = viable ? sort(copy(alphas_default); rev=true) : copy(alphas_default)
    probe_res = (;
        action=(viable ? :run_correction : :skip_correction),
        viable=viable,
        reason=(all_clean ? "reused_pred_clean_projection" : (viable ? "reused_pred_viable_projection" : "reused_pred_projection_not_viable")),
        alphas_try=alphas_use,
        p_rms_meV=p_rms, p_sp=p_sp, p_ms=p_ms,
        reused_from_pred=true,
    )
    probe_summary = Dict{String,Any}(
        "reused_from_pred" => true,
        "action" => String(probe_res.action),
        "viable" => viable,
        "reason" => probe_res.reason,
        "p_rms_meV" => round(p_rms; digits=2),
        "p_sp" => p_sp, "p_ms" => p_ms,
        "n_probe_pts" => length(probe_P_clean_flags),
    )
    return probe_res, probe_summary, alphas_use
end

"""Resolve true TRS check timing and concurrency without extrapolating 0.0 s lookup time."""
function _resolve_trs_timing(
    trs_chk, t_lookup_s::Float64, precomputed_trs_meta, d_max_threads::Int,
)
    n_pts = max(1, length(trs_chk.deltas))
    conc = if !isnothing(precomputed_trs_meta) && hasproperty(precomputed_trs_meta, :concurrent_workers)
        Int(precomputed_trs_meta.concurrent_workers)
    elseif hasproperty(trs_chk, :concurrent_workers)
        Int(trs_chk.concurrent_workers)
    else
        clamp(d_max_threads, 1, max(1, Threads.nthreads()))
    end
    t_real = if !isnothing(precomputed_trs_meta) && hasproperty(precomputed_trs_meta, :trs_check_s) &&
                Float64(precomputed_trs_meta.trs_check_s) > 0.0
        Float64(precomputed_trs_meta.trs_check_s)
    elseif hasproperty(trs_chk, :wall_s) && Float64(trs_chk.wall_s) > 0.0
        Float64(trs_chk.wall_s)
    else
        t_lookup_s
    end
    diag_s = (!isnothing(precomputed_trs_meta) && hasproperty(precomputed_trs_meta, :diag_s)) ? Float64(precomputed_trs_meta.diag_s) : 0.0
    align_s = (!isnothing(precomputed_trs_meta) && hasproperty(precomputed_trs_meta, :align_s)) ? Float64(precomputed_trs_meta.align_s) : 0.0
    return (; t_trs_real=t_real, n_trs_pts=n_pts, conc=conc, diag_s=diag_s, align_s=align_s)
end
