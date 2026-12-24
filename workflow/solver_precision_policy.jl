module SolverPrecisionPolicy

export detect_ram_quota_gb, memory_breakdown, decide_solver_precision, compare_precision_eta,
       compression_breakeven, metal_first_compress_nw

"""Read actual job/container memory quota (GiB), avoiding whole-host overestimation when capped."""
function detect_ram_quota_gb(opts::AbstractDict=Dict{String,Any}(); env::AbstractDict=ENV)
    # 1. Explicit option or environment override
    if haskey(opts, "ram_budget_gb") && !isnothing(opts["ram_budget_gb"])
        return max(1.0, Float64(opts["ram_budget_gb"])), "opts.ram_budget_gb"
    end
    for k in ("AW_RAM_BUDGET_GB",)
        s = strip(String(get(env, k, "")))
        if !isempty(s)
            v = tryparse(Float64, s)
            !isnothing(v) && v > 0 && return max(1.0, v), "env.$k"
        end
    end
    # 2. PBS/SLURM explicit job memory hints (bytes or MB/GB strings)
    for k in ("PBS_RESOURCE_MEM", "SLURM_MEM_PER_NODE")
        s = strip(String(get(env, k, "")))
        isempty(s) && continue
        sl = lowercase(s)
        m = match(r"^([0-9]+(?:\.[0-9]+)?)\s*([kmgt]i?b?)?$", sl)
        if !isnothing(m)
            val = parse(Float64, m.captures[1])
            unit = something(m.captures[2], k == "SLURM_MEM_PER_NODE" ? "mb" : "b")
            gb = if startswith(unit, "t")
                val * 1024.0
            elseif startswith(unit, "g")
                val
            elseif startswith(unit, "m")
                val / 1024.0
            elseif startswith(unit, "k")
                val / (1024.0^2)
            else
                val / (1024.0^3)
            end
            gb > 0 && return max(1.0, gb), "env.$k"
        end
    end
    # 3. Linux cgroup v2 / v1 memory limit
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")
        isfile(p) || continue
        s = try strip(read(p, String)) catch; "" end
        (isempty(s) || s == "max") && continue
        b = tryparse(Int128, s)
        if !isnothing(b) && b > 0 && b < Int128(1) << 50
            return max(1.0, Float64(b) / (1024.0^3)), "cgroup"
        end
    end
    # 4. Fallback: host total memory with 0.90 safety factor for OS/PBS headroom
    return max(8.0, 0.90 * Float64(Sys.total_memory()) / (1024.0^3)), "host.total_memory_90pct"
end

"""Split available RAM quota into resident data, per-concurrent-k LU+workspace, and headroom."""
function memory_breakdown(
    lu_mem_gb::Float64,
    ram_quota_gb::Float64;
    resident_gb::Float64=NaN,
    headroom_frac::Float64=0.12,
    headroom_min_gb::Float64=4.0,
    n_ao::Int=0,
    nb::Int=0,
    nnz_H::Int=0,
)
    # Resident data estimate: runtime + sparse d.H/d.S CSC storage + eigenvectors/basis buffers
    res = if isfinite(resident_gb) && resident_gb >= 0.0
        resident_gb
    else
        # Sparse H(R) + S(R) CSC storage (values + rowval + assembly buffers ~48 B/nnz) + colptr
        sparse_hs_gb = nnz_H > 0 ? ((48.0 * Float64(nnz_H) + 16.0 * Float64(max(0, n_ao))) / (1024.0^3)) : 0.0
        vec_gb = (n_ao > 0 && nb > 0) ? (Float64(n_ao) * Float64(nb) * 16.0 * 4.0 / (1024.0^3)) : 0.0
        max(2.0, 2.0 + sparse_hs_gb + vec_gb)
    end
    headroom = max(headroom_min_gb, headroom_frac * ram_quota_gb)
    per_k = max(0.0, lu_mem_gb)
    usable = max(0.0, ram_quota_gb - res - headroom)
    fp64_workers = per_k <= 1e-6 ? typemax(Int) : max(0, floor(Int, usable / per_k))
    single_fits = (per_k + res + headroom) <= ram_quota_gb
    return (; ram_quota_gb, resident_gb=res, headroom_gb=headroom, usable_gb=usable,
              per_k_lu_gb=per_k, fp64_workers, single_fits)
end

"""Compare projected wall-clock time for lowered-concurrency FP64 vs mixed-precision FP32."""
function compare_precision_eta(
    n_k_unique::Int,
    fp64_s_per_k::Float64,
    fp32_s_per_k::Float64,
    fp64_workers::Int,
    fp32_workers::Int,
)
    nk = max(1, n_k_unique)
    eta_fp64 = (fp64_workers >= 1 && isfinite(fp64_s_per_k) && fp64_s_per_k > 0) ?
               (cld(nk, fp64_workers) * fp64_s_per_k) : Inf
    eta_fp32 = (fp32_workers >= 1 && isfinite(fp32_s_per_k) && fp32_s_per_k > 0) ?
               (cld(nk, fp32_workers) * fp32_s_per_k) : Inf
    pick = eta_fp64 <= eta_fp32 ? :fp64 : :fp32_ir_gmres
    return (; pick, eta_fp64_s=eta_fp64, eta_fp32_s=eta_fp32)
end

"""Unified solver precision & concurrency decision (Task 54).

Respects explicit user requests (`fp64`, `fp32-ir`, `fp32-ir-gmres`).
For `auto-ram-relief`:
  1. Splits `ram_quota_gb` into resident data, per-k LU+workspace, and headroom.
  2. Prefers FP64 with lowered concurrency whenever a single FP64 factorization fits safely.
  3. Only flags `critical=true` (so caller may probe one real + one complex k and compare ETA)
     when `fp64_workers == 1` or estimated peak utilization exceeds `critical_frac`.
  4. Falls back to `:fp32_ir_gmres` automatically only when FP64 genuinely cannot fit or
     measured ETA favors mixed precision.
"""
function decide_solver_precision(
    req::AbstractString,
    backend::AbstractString,
    lu_mem_gb::Float64,
    ram_quota_gb::Float64;
    quota_source::AbstractString="unknown",
    resident_gb::Float64=NaN,
    n_ao::Int=0,
    nb::Int=0,
    nnz_H::Int=0,
    nthreads::Int=1,
    headroom_frac::Float64=0.12,
    headroom_min_gb::Float64=4.0,
    critical_frac::Float64=0.70,
    ram_relief_frac::Float64=0.75,
    lu_only_frac::Float64=0.50,
    probe_fp64_s::Float64=NaN,
    probe_fp32_s::Float64=NaN,
    probe_fp64_fits::Union{Nothing,Bool}=nothing,
    n_k_unique::Int=36,
    override_thr_gb::Union{Nothing,Float64}=nothing,
)
    mb = memory_breakdown(lu_mem_gb, ram_quota_gb; resident_gb, headroom_frac, headroom_min_gb, n_ao, nb, nnz_H)
    fp64_conc = mb.fp64_workers == typemax(Int) ? max(1, nthreads) : clamp(mb.fp64_workers, 0, max(1, nthreads))
    # Estimate FP32 LU footprint ~0.55x of FP64 LU
    fp32_per_k = 0.55 * mb.per_k_lu_gb
    fp32_conc = fp32_per_k <= 1e-6 ? max(1, nthreads) : clamp(floor(Int, mb.usable_gb / fp32_per_k), 1, max(1, nthreads))
    util_single = (mb.per_k_lu_gb + mb.resident_gb + mb.headroom_gb) / max(1e-6, mb.ram_quota_gb)
    critical = mb.single_fits && (fp64_conc <= 1 || util_single >= critical_frac)
    reason = ""
    eta_info = nothing

    eff = if backend != "sparse_interior"
        reason = "non_sparse_backend"
        :fp64
    elseif req == "fp64"
        reason = "explicit_user_fp64"
        :fp64
    elseif req == "fp32-ir"
        reason = "explicit_user_fp32_ir"
        :fp32_ir
    elseif req == "fp32-ir-gmres"
        reason = "explicit_user_fp32_ir_gmres"
        :fp32_ir_gmres
    elseif req == "auto-ram-relief"
        if !isnothing(override_thr_gb)
            reason = "env_threshold_override"
            mb.per_k_lu_gb >= override_thr_gb ? :fp32_ir_gmres : :fp64
        elseif probe_fp64_fits === false
            reason = "probe_fp64_oom"
            :fp32_ir_gmres
        elseif probe_fp64_fits === true && isfinite(probe_fp64_s) && isfinite(probe_fp32_s)
            eta_info = compare_precision_eta(n_k_unique, probe_fp64_s, probe_fp32_s, max(1, fp64_conc), fp32_conc)
            reason = "probe_eta_comparison"
            eta_info.pick
        elseif mb.single_fits &&
               (mb.per_k_lu_gb + mb.resident_gb + mb.headroom_gb) <= ram_relief_frac * max(1.0, mb.ram_quota_gb) &&
               mb.per_k_lu_gb <= lu_only_frac * max(1.0, mb.ram_quota_gb)
            reason = critical ? "fp64_fits_critical_lowered_concurrency" : "fp64_fits_comfortably"
            :fp64
        else
            reason = "fp64_exceeds_safe_ram_quota"
            :fp32_ir_gmres
        end
    else
        reason = "unknown_req_default_fp64"
        :fp64
    end

    rec_workers = eff == :fp64 ? max(1, fp64_conc) : max(1, fp32_conc)
    info = Dict{String,Any}(
        "requested" => String(req),
        "effective" => String(eff),
        "reason" => reason,
        "backend" => String(backend),
        "lu_mem_est_gb" => round(mb.per_k_lu_gb; digits=4),
        "resident_est_gb" => round(mb.resident_gb; digits=2),
        "headroom_gb" => round(mb.headroom_gb; digits=2),
        "usable_ram_gb" => round(mb.usable_gb; digits=2),
        "ram_quota_gb" => round(mb.ram_quota_gb; digits=2),
        "quota_source" => String(quota_source),
        "single_fp64_fits" => mb.single_fits,
        "critical_regime" => critical,
        "fp64_max_concurrency" => fp64_conc,
        "fp32_max_concurrency" => fp32_conc,
        "recommended_k_workers" => rec_workers,
        "kpoints_solved" => 0,
        "fallbacks_triggered" => 0,
        "fallback_reasons" => String[],
    )
    if !isnothing(eta_info)
        info["eta_fp64_s"] = round(eta_info.eta_fp64_s; digits=1)
        info["eta_fp32_s"] = round(eta_info.eta_fp32_s; digits=1)
    end
    return eff, info
end

"""Task 57: breakeven query count Q* = compress_time_s / saved_per_k_s.
Returns `Inf` if `saved_per_k_s <= 0` (compression does not speed up queries)."""
function compression_breakeven(compress_time_s::Real, saved_per_k_s::Real)
    s = Float64(saved_per_k_s)
    c = Float64(compress_time_s)
    (isfinite(s) && s > 0.0 && isfinite(c) && c >= 0.0) || return Inf
    return c / s
end

"""Task 57: conservative first compression target for metal models (e.g. 464 -> 432 on Cu7)."""
function metal_first_compress_nw(nw_hi::Int, nw_floor::Int; frac::Real=0.93, q::Int=8, spinful::Bool=false)
    raw = q * round(Int, frac * nw_hi / q)
    raw >= nw_hi && (raw = nw_hi - q)
    x = clamp(raw, nw_floor, max(nw_floor, nw_hi - 1))
    spinful && isodd(x) && (x = x + 1 < nw_hi ? x + 1 : max(nw_floor, x - 1))
    return x
end

end # module SolverPrecisionPolicy
