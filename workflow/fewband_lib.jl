# Pure decision logic of the few-band CLI: configuration, parameter control and
# the three-state outcome (process exit / files written / physical acceptance).
# Kept free of solver includes so tests/release/fewband_status.jl can load it alone.
module FewbandLib
using TOML, JSON
export parse_cli, load_options, target_spec, resolve_parameters, num_wann_candidates, choose_candidate, judge_quality, check_files

# Exit codes are part of the CLI contract; tests/cli/test_fewband_contract.py pins them.
const EXIT_PASSED = 0
const EXIT_FAILED = 1
const EXIT_USAGE = 2
const EXIT_QUALITY_FAILED = 3
const EXIT_FILES_INCOMPLETE = 4

const REQUIRED_FILES = ("wannier90_hr.dat", "wannier90_tb.dat", "wannier90_centres.xyz", "reference.json", "metrics.json")

const DEFAULTS = Dict{String,Any}(
    "kmesh" => [4, 4, 1],
    "scdm_entanglement_kernel" => "gaussian",
    "scdm_sigma" => 2.0,
    "tolerance_meV" => 1.0,
    "max_ghost_states" => 0,
    "subspace_opt_mode" => "split_joint_manifold",
    "subspace_opt_optimizer" => "cg",
    "subspace_opt_prox" => 0.0,
    "subspace_opt_iters" => 1500, "subspace_opt_seconds" => 180.0,
    "subspace_opt_post_mlwf_iters" => 500, "subspace_opt_post_mlwf_seconds" => 60.0,
)

"""Parse `<deeph_dir> <out_dir> [--auto-target]`."""
function parse_cli(args)
    flags = filter(a -> startswith(a, "--"), args)
    paths = filter(a -> !startswith(a, "--"), args)
    length(paths) == 2 || throw(ArgumentError("Usage: fewband.jl <deeph_dir> <out_dir> [--auto-target]"))
    unknown = setdiff(flags, ["--auto-target"])
    isempty(unknown) || throw(ArgumentError("Unknown option(s): $(join(unknown, ' '))"))
    return (pre=abspath(paths[1]), out=abspath(paths[2]), auto_target="--auto-target" in flags)
end

"""Read AW_CONFIG if set (it must exist), else `<pre>/wannier.toml` if present."""
function load_options(pre; env=ENV)
    if haskey(env, "AW_CONFIG")
        path = env["AW_CONFIG"]
        isfile(path) || error("Missing configuration: $path")
        return TOML.parsefile(path), abspath(path), "AW_CONFIG"
    end
    path = joinpath(pre, "wannier.toml")
    isfile(path) && return TOML.parsefile(path), path, "wannier.toml"
    return Dict{String,Any}(), nothing, "none"
end

"""Validate the target specification. Without one the run fails unless auto-target is on."""
function target_spec(opts; auto_target=false)
    auto = auto_target || get(opts, "auto_target", false) == true
    hw = get(opts, "target_halfwidth_eV", nothing)
    raw_win = get(opts, "target_window_eV", nothing)
    has_cnt = haskey(opts, "target_count")
    n_modes = Int(!isnothing(hw)) + Int(!isnothing(raw_win)) + Int(has_cnt)
    n_modes > 1 && error("Choose only one of target_count, target_halfwidth_eV, or target_window_eV")
    if !isnothing(hw)
        hw isa Real && hw > 0 || error("target_halfwidth_eV must be positive")
    end
    win = nothing
    if !isnothing(raw_win)
        (raw_win isa AbstractVector && length(raw_win) == 2 && all(x -> x isa Real, raw_win)) ||
            error("target_window_eV must be a 2-element numeric array [emin, emax]")
        lo, hi = Float64(raw_win[1]), Float64(raw_win[2])
        lo < hi || error("target_window_eV requires emin < emax")
        win = (lo, hi)
    end
    if n_modes == 0 && !auto
        error("Specify target_count, target_halfwidth_eV, or target_window_eV (or pass --auto-target)")
    end
    if has_cnt
        nf = opts["target_count"]
        nf isa Integer && iseven(nf) && nf > 0 || error("target_count must be a positive even integer")
    end
    return (halfwidth=hw, window=win, auto=auto && n_modes == 0)
end

"""
Resolve the solver parameters. Every value carries its source (`default`, `config`
or `controller`) so the report can count manual parameters.
`n` is the AO dimension; `target_hint` the requested target count if known.
"""
function resolve_parameters(opts, n; target_hint=nothing)
    params = Dict{String,Any}()
    sources = Dict{String,String}()
    pick(key) = haskey(opts, key) ? (opts[key], "config") : (DEFAULTS[key], "default")
    for key in keys(DEFAULTS)
        params[key], sources[key] = pick(key)
    end
    tol = params["tolerance_meV"]
    tol isa Real && isfinite(tol) && tol > 0 || error("Expected positive tolerance_meV")
    mesh = params["kmesh"]
    mesh isa AbstractVector && length(mesh) == 3 && all(m -> m isa Integer && m >= 1, mesh) ||
        error("kmesh must be three positive integers")
    params["kmesh"] = Int.(mesh)
    params["scdm_entanglement_kernel"] in ("gaussian", "erfc") ||
        error("scdm_entanglement_kernel must be gaussian or erfc")
    # Outer manifold: enough states for the target plus disentanglement room and the
    # +-8 boundary-gap scan of auto-target. Users may still pin it.
    if haskey(opts, "num_band")
        params["num_band"] = opts["num_band"]; sources["num_band"] = "config"
    else
        need = isnothing(target_hint) ? 32 : max(16, 4 * target_hint + 2)
        params["num_band"] = max(need, 32); sources["num_band"] = "controller"
    end
    params["num_band"] = min(n - 2, params["num_band"])
    params["num_band"] >= 2 || error("Input dimension $n is too small")
    if haskey(opts, "num_wann_candidates")
        c = opts["num_wann_candidates"]
        c isa AbstractVector && !isempty(c) && all(x -> x isa Integer && x > 0, c) ||
            error("num_wann_candidates must be a nonempty list of positive integers")
        params["num_wann_candidates"] = Int.(c); sources["num_wann_candidates"] = "config"
    end
    manual = sort!([k for (k, s) in sources if s == "config"])
    return params, sources, manual
end

"""Candidate Wannier counts for the controller: explicit num_wann wins, else a short scan."""
function num_wann_candidates(opts, params, nf)
    nb = params["num_band"]
    haskey(opts, "num_wann") && return [opts["num_wann"]]
    haskey(params, "num_wann_candidates") && return filter(w -> nf <= w <= nb, params["num_wann_candidates"])
    return [min(2nf, nb)]
end

"""Pick the best candidate: fewest ghost/unmatched states, then lowest RMS, then smaller nw."""
function choose_candidate(results)
    ok = filter(r -> !isnothing(get(r, "target_rms_meV", nothing)), results)
    isempty(ok) && return nothing
    key(r) = (something(get(r, "unmatched_targets", 0), 0) + ghost_count(r), r["target_rms_meV"], r["num_wann"])
    return argmin(key, ok)
end

ghost_count(m) = something(get(m, "excess_window_states", nothing), 0) +
                 something(get(m, "unmatched_inside_target_span", nothing), 0)

"""Physical acceptance from metrics. Returns (status, reasons)."""
function judge_quality(metrics, params)
    reasons = String[]
    rms = get(metrics, "target_rms_meV", nothing)
    if isnothing(rms)
        push!(reasons, "no RMS (unmatched target states)")
    elseif rms > params["tolerance_meV"]
        push!(reasons, "target RMS $(round(rms; sigdigits=4)) meV > tolerance $(params["tolerance_meV"]) meV")
    end
    something(get(metrics, "unmatched_targets", 0), 0) > 0 && push!(reasons, "$(metrics["unmatched_targets"]) unmatched target states")
    g = ghost_count(metrics)
    g > params["max_ghost_states"] && push!(reasons, "$g ghost states > allowed $(params["max_ghost_states"])")
    return isempty(reasons) ? "passed" : "failed", reasons
end

"""Check the deliverable files: present and non-empty."""
function check_files(dir)
    missing = [f for f in REQUIRED_FILES if !(isfile(joinpath(dir, f)) && filesize(joinpath(dir, f)) > 0)]
    return isempty(missing) ? "complete" : "incomplete", missing
end

"""
Fill the three states into `report` and return the exit code.
`error` is `nothing` when the build ran to completion.
"""
function classify_error_code(status, err)
    status == "passed" && return "OK"
    status == "quality_failed" && return "ERR_QUALITY_FAILED"
    status == "files_incomplete" && return "ERR_FILES_INCOMPLETE"
    msg = isnothing(err) ? "" : string(err)
    for tag in ("ERR_NON_HERMITIAN", "ERR_S_NOT_PD", "ERR_INPUT_FORMAT", "ERR_INPUT_INVALID")
        occursin(tag, msg) && return tag
    end
    occursin("Missing configuration", msg) && return "ERR_CONFIG_MISSING"
    occursin("Empty target window", msg) && return "ERR_EMPTY_WINDOW"
    occursin("Specify target_count", msg) && return "ERR_USAGE"
    occursin("ERR_BACKEND_UNAVAILABLE", msg) && return "ERR_BACKEND_UNAVAILABLE"
    occursin("[ERR_USAGE]", msg) && return "ERR_USAGE"
    return "ERR_RUNTIME"
end

function finalize!(report, dir, params; error=nothing)
    files, missing = check_files(dir)
    report["files"] = Dict("status" => files, "missing" => missing, "required" => collect(REQUIRED_FILES))
    if !isnothing(error)
        report["process"] = Dict("status" => "error", "reason" => error)
        report["quality"] = Dict("status" => "not_evaluated", "reasons" => ["build did not complete"])
        report["status"] = "failed"
        rc = EXIT_FAILED
    elseif files != "complete"
        report["process"] = Dict("status" => "completed")
        report["quality"] = Dict("status" => "not_evaluated", "reasons" => ["missing files: $(join(missing, ", "))"])
        report["status"] = "files_incomplete"
        rc = EXIT_FILES_INCOMPLETE
    else
        report["process"] = Dict("status" => "completed")
        q, reasons = judge_quality(report, params)
        report["quality"] = Dict("status" => q, "reasons" => reasons,
            "tolerance_meV" => params["tolerance_meV"], "max_ghost_states" => params["max_ghost_states"])
        report["status"] = q == "passed" ? "passed" : "quality_failed"
        rc = q == "passed" ? EXIT_PASSED : EXIT_QUALITY_FAILED
    end
    report["error_code"] = classify_error_code(report["status"], error)
    isnothing(params) || (report["tolerance_meV"] = params["tolerance_meV"])
    report["exit_code"] = rc
    open(f -> JSON.print(f, report, 2), joinpath(dir, "report.json"), "w")
    return rc
end

end
