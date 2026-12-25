# Pure decision logic of the few-band CLI: configuration, parameter control and
# the three-state outcome (process exit / files written / physical acceptance).
# Kept free of solver includes so tests/release/fewband_status.jl can load it alone.
module FewbandLib
using TOML, JSON
include(joinpath(@__DIR__, "edge_match.jl"))   # tasks 35/36/39: metal edge-buffered metrics and selection
using LinearAlgebra: svdvals
export SUBSPACE_DISCONTINUITY_SV_MIN, compute_subspace_overlap_sv, continuous_outer_rank, snap_target_bands_to_gap, select_gap_isolated_count_bands, detect_spectral_multiplet_step, snap_nw_to_spectral_gap, EXECUTION_MODES, DEFAULT_EXECUTION_MODE, SOLVER_PRECISIONS, DEFAULT_SOLVER_PRECISION, DISTRIBUTED_SOLVERS, parse_cli, load_options, target_spec, resolve_parameters, recommend_large_supercell_defaults!, audit_manual_parameters, is_hexagonal_plane, recommend_kmesh, refine_kmesh, points_disjoint_from_mesh, holdout_points, holdout_mesh_for, HOLDOUT_SHIFT, high_symmetry_kpath, VALIDATION_MODES, DEFAULT_VALIDATION_MODE, recommend_sigma, constant_shift_band_error, num_wann_candidates, auto_adapt_num_wann_candidates, choose_candidate, ghost_count, judge_quality, check_files, resolve_deterministic_budget, budget_t_iter, compute_stage_iters_cap, apply_calibration_fixed_iters!, apply_deterministic_budget!, finalize_iteration_budget!, deterministic_budget_constants_dict, OUTPUT_POLICIES, DEFAULT_OUTPUT_POLICY, resolve_output_policy, output_policy_to_dict, detect_software_version, measure_disk_usage, build_candidates_summary, apply_output_policy!

# Exit codes are part of the CLI contract; tests/cli/test_fewband_contract.py pins them.
const EXIT_PASSED = 0
const EXIT_FAILED = 1
const EXIT_USAGE = 2
const EXIT_QUALITY_FAILED = 3
const EXIT_FILES_INCOMPLETE = 4

const REQUIRED_FILES = ("wannier90_hr.dat", "wannier90_tb.dat", "wannier90_centres.xyz", "reference.json", "metrics.json")
const OUTPUT_POLICIES = ("minimal", "research", "debug")
const DEFAULT_OUTPUT_POLICY = "research"
const VALIDATION_MODES = ("kpath", "legacy_split", "unsupervised")
const DEFAULT_VALIDATION_MODE = "kpath"
const EXECUTION_MODES = ("auto", "wannier", "primitive-unfold", "defect-extract")
const DEFAULT_EXECUTION_MODE = "wannier"
const SOLVER_PRECISIONS = ("fp64", "fp32-ir", "fp32-ir-gmres", "auto-ram-relief")
const DEFAULT_SOLVER_PRECISION = "fp64"
const DISTRIBUTED_SOLVERS = ("mumps", "superlu_dist", "petsc")
const AUTOWANNIER_VERSION = "0.1.0"

const DEFAULTS = Dict{String,Any}(
    "kmesh" => [4, 4, 1],
    "scdm_entanglement_kernel" => "gaussian",
    "scdm_sigma" => 2.0,
    "tolerance_meV" => 5.0,
    "max_ghost_states" => 0,
    "subspace_opt_mode" => "split_joint_manifold",
    "subspace_opt_optimizer" => "cg",
    "subspace_opt_prox" => 0.0,
    "subspace_opt_iters" => 1500, "subspace_opt_seconds" => 180.0,
    "subspace_opt_post_mlwf_iters" => 500, "subspace_opt_post_mlwf_seconds" => 60.0,
)

const TARGET_MANUAL_KEYS = (
    "target_window_relative_eV",
    "target_window_eV",
    "target_halfwidth_eV",
    "target_count",
    "target_bands",
)

const EXTRA_SOLVER_MANUAL_KEYS = (
    "num_wann",
    "scdm_basis",
    "scdm_mu",
    "scdm_allow_rank_deficient_init",
    "mlwf_iterations",
    "mlwf_seconds",
    "mlwf_g_tol",
    "mlwf_optimizer",
    "deterministic_budget",
    "fixed_orbital_columns",
    "soc_degeneracy_tol_eV",
    "eigensolver_backend",
    "virtual_norm2_threshold",
    "contract_overlaps",
)

const INPUT_OVERRIDE_KEYS = (
    "fermi_energy_eV",
    "n_valence",
    "spin_channel",
)

function _parse_target_flag(spec::AbstractString, overrides::Dict{String,Any})
    s = strip(spec)
    if s == "auto"
        overrides["auto_target"] = true
        overrides["auto_target_mode"] = "smart"
        return
    elseif s == "auto:fermi"
        overrides["auto_target"] = true
        overrides["auto_target_mode"] = "fermi"
        return
    elseif s == "auto:valence"
        overrides["auto_target"] = true
        overrides["auto_target_mode"] = "valence"
        return
    elseif s == "defect"
        overrides["target_defect"] = true
        return
    elseif startswith(s, "window:")
        parts = split(s[8:end], ",")
        length(parts) == 2 || throw(ArgumentError("--target window:a,b expects two numbers"))
        lo, hi = parse(Float64, strip(parts[1])), parse(Float64, strip(parts[2]))
        lo < hi || throw(ArgumentError("--target window:a,b requires a < b"))
        overrides["target_window_relative_eV"] = [lo, hi]
        return
    elseif startswith(s, "abs-window:")
        parts = split(s[12:end], ",")
        length(parts) == 2 || throw(ArgumentError("--target abs-window:a,b expects two numbers"))
        lo, hi = parse(Float64, strip(parts[1])), parse(Float64, strip(parts[2]))
        lo < hi || throw(ArgumentError("--target abs-window:a,b requires a < b"))
        overrides["target_window_eV"] = [lo, hi]
        return
    elseif startswith(s, "halfwidth:")
        hw = parse(Float64, strip(s[11:end]))
        hw > 0 || throw(ArgumentError("--target halfwidth:x requires x > 0"))
        overrides["target_halfwidth_eV"] = hw
        return
    elseif startswith(s, "count:")
        cnt = parse(Int, strip(s[7:end]))
        overrides["target_count"] = cnt
        return
    elseif startswith(s, "bands:")
        bspec = strip(s[7:end])
        m = match(r"^(\d+)\s*(?:\.\.|:|-)\s*(\d+)$", bspec)
        isnothing(m) && throw(ArgumentError("--target bands:a..b expects two 1-based band indices (a..b or a:b)"))
        lo, hi = parse(Int, m.captures[1]), parse(Int, m.captures[2])
        (1 <= lo <= hi) || throw(ArgumentError("--target bands:a..b requires 1 <= a <= b"))
        overrides["target_bands"] = [lo, hi]
        return
    end
    throw(ArgumentError("Invalid --target '$spec'; expected window:a,b, abs-window:a,b, halfwidth:x, count:N, bands:a..b, defect, auto, auto:fermi, or auto:valence"))
end

"""Parse CLI arguments. Supports both:
  - legacy: `<deeph_dir> <out_dir> [--auto-target]`
  - full:   `<deeph_dir> -o <out_dir> [--target ...] [--tolerance-meV ...] [--kmesh ...] [--spin-channel ...] [--config ...] [--backend ...] [--from-dft ...]`"""
function parse_cli(args)
    positionals = String[]
    out = nothing
    auto_target = false
    config_path = nothing
    from_dft = nothing
    reference_dft = nothing
    output_policy = nothing
    keep_cache = nothing
    keep_temp = nothing
    save_w_ao = nothing
    benchmark_external = nothing
    mode = nothing
    solver_precision = nothing
    adaptive_k_audit = nothing
    distributed_nodes = nothing
    distributed_ranks_per_node = nothing
    distributed_solver = nothing
    unfold_tol_H = nothing
    overrides = Dict{String,Any}()
    i = 1
    n = length(args)
    while i <= n
        a = args[i]
        if a == "-o" || a == "--output"
            i < n || throw(ArgumentError("Missing value for $a"))
            out = args[i + 1]; i += 2
        elseif startswith(a, "--output=")
            out = split(a, "=", limit=2)[2]; i += 1
        elseif a == "--auto-target"
            auto_target = true; i += 1
        elseif a == "--target"
            i < n || throw(ArgumentError("Missing value for --target"))
            _parse_target_flag(args[i + 1], overrides)
            get(overrides, "auto_target", false) && (auto_target = true)
            i += 2
        elseif startswith(a, "--target=")
            _parse_target_flag(split(a, "=", limit=2)[2], overrides)
            get(overrides, "auto_target", false) && (auto_target = true)
            i += 1
        elseif a == "--tolerance-meV"
            i < n || throw(ArgumentError("Missing value for --tolerance-meV"))
            overrides["tolerance_meV"] = parse(Float64, args[i + 1]); i += 2
        elseif startswith(a, "--tolerance-meV=")
            overrides["tolerance_meV"] = parse(Float64, split(a, "=", limit=2)[2]); i += 1
        elseif a == "--purpose"
            i < n || throw(ArgumentError("Missing value for --purpose"))
            pv = lowercase(strip(args[i + 1]))
            pv in ("path", "full_window", "full-window", "strict") || throw(ArgumentError("Invalid --purpose '$pv'; expected path or full_window"))
            pv == "full-window" && (pv = "full_window")
            overrides["purpose"] = pv; overrides["compress_purpose"] = pv; i += 2
        elseif startswith(a, "--purpose=")
            pv = lowercase(strip(split(a, "=", limit=2)[2]))
            pv in ("path", "full_window", "full-window", "strict") || throw(ArgumentError("Invalid --purpose '$pv'; expected path or full_window"))
            pv == "full-window" && (pv = "full_window")
            overrides["purpose"] = pv; overrides["compress_purpose"] = pv; i += 1
        elseif a == "--expected-query-k" || a == "--query-count"
            i < n || throw(ArgumentError("Missing value for $a"))
            overrides["expected_query_k"] = parse(Float64, args[i + 1]); i += 2
        elseif startswith(a, "--expected-query-k=") || startswith(a, "--query-count=")
            overrides["expected_query_k"] = parse(Float64, split(a, "=", limit=2)[2]); i += 1
        elseif a == "--kmesh"
            i < n || throw(ArgumentError("Missing value for --kmesh"))
            parts = split(args[i + 1], ",")
            length(parts) == 3 || throw(ArgumentError("--kmesh expects nx,ny,nz"))
            overrides["kmesh"] = [parse(Int, strip(x)) for x in parts]; i += 2
        elseif startswith(a, "--kmesh=")
            parts = split(split(a, "=", limit=2)[2], ",")
            length(parts) == 3 || throw(ArgumentError("--kmesh expects nx,ny,nz"))
            overrides["kmesh"] = [parse(Int, strip(x)) for x in parts]; i += 1
        elseif a == "--spin-channel" || a == "--spin"
            i < n || throw(ArgumentError("Missing value for $a"))
            v = lowercase(strip(args[i + 1]))
            v == "down" && (v = "dn")
            v in ("up", "dn", "both") || throw(ArgumentError("Invalid $a '$v'; expected up, dn, or both"))
            overrides["spin_channel"] = v; i += 2
        elseif startswith(a, "--spin-channel=") || startswith(a, "--spin=")
            v = lowercase(strip(split(a, "=", limit=2)[2]))
            v == "down" && (v = "dn")
            v in ("up", "dn", "both") || throw(ArgumentError("Invalid spin option '$v'; expected up, dn, or both"))
            overrides["spin_channel"] = v; i += 1
        elseif a == "--ef" || a == "--fermi-energy"
            i < n || throw(ArgumentError("Missing value for $a"))
            overrides["fermi_energy_eV"] = parse(Float64, args[i + 1]); i += 2
        elseif startswith(a, "--ef=") || startswith(a, "--fermi-energy=")
            overrides["fermi_energy_eV"] = parse(Float64, split(a, "=", limit=2)[2]); i += 1
        elseif a == "--electron-count"
            i < n || throw(ArgumentError("Missing value for --electron-count"))
            overrides["electron_count"] = parse(Float64, args[i + 1]); i += 2
        elseif startswith(a, "--electron-count=")
            overrides["electron_count"] = parse(Float64, split(a, "=", limit=2)[2]); i += 1
        elseif a == "--charge"
            i < n || throw(ArgumentError("Missing value for --charge"))
            overrides["charge"] = parse(Float64, args[i + 1]); i += 2
        elseif startswith(a, "--charge=")
            overrides["charge"] = parse(Float64, split(a, "=", limit=2)[2]); i += 1
        elseif a == "--smearing-K"
            i < n || throw(ArgumentError("Missing value for --smearing-K"))
            overrides["smearing_K"] = parse(Float64, args[i + 1]); i += 2
        elseif startswith(a, "--smearing-K=")
            overrides["smearing_K"] = parse(Float64, split(a, "=", limit=2)[2]); i += 1
        elseif a == "--gated-mdr"
            overrides["gated_mdr"] = true; i += 1
        elseif a == "--no-gated-mdr"
            overrides["gated_mdr"] = false; i += 1
        elseif a == "--backend"
            i < n || throw(ArgumentError("Missing value for --backend"))
            overrides["eigensolver_backend"] = args[i + 1]; i += 2
        elseif startswith(a, "--backend=")
            overrides["eigensolver_backend"] = split(a, "=", limit=2)[2]; i += 1
        elseif a == "--config"
            i < n || throw(ArgumentError("Missing value for --config"))
            config_path = args[i + 1]; i += 2
        elseif startswith(a, "--config=")
            config_path = split(a, "=", limit=2)[2]; i += 1
        elseif a == "--from-dft"
            i < n || throw(ArgumentError("Missing value for --from-dft"))
            from_dft = lowercase(strip(args[i + 1])); i += 2
        elseif startswith(a, "--from-dft=")
            from_dft = lowercase(strip(split(a, "=", limit=2)[2])); i += 1
        elseif a == "--reference-dft"
            i < n || throw(ArgumentError("Missing value for --reference-dft"))
            reference_dft = args[i + 1]; i += 2
        elseif startswith(a, "--reference-dft=")
            reference_dft = split(a, "=", limit=2)[2]; i += 1
        elseif a == "--output-policy"
            i < n || throw(ArgumentError("Missing value for --output-policy"))
            val = lowercase(strip(args[i + 1]))
            val in OUTPUT_POLICIES || throw(ArgumentError("Invalid --output-policy '$val'; expected minimal, research, or debug"))
            output_policy = val; i += 2
        elseif startswith(a, "--output-policy=")
            val = lowercase(strip(split(a, "=", limit=2)[2]))
            val in OUTPUT_POLICIES || throw(ArgumentError("Invalid --output-policy '$val'; expected minimal, research, or debug"))
            output_policy = val; i += 1
        elseif a == "--validation-mode"
            i < n || throw(ArgumentError("Missing value for --validation-mode"))
            val = replace(lowercase(strip(args[i + 1])), "-" => "_")
            val == "none" && (val = "unsupervised")
            val in VALIDATION_MODES || throw(ArgumentError("Invalid --validation-mode '$val'; expected kpath, legacy_split, or unsupervised"))
            overrides["validation_mode"] = val; i += 2
        elseif startswith(a, "--validation-mode=")
            val = replace(lowercase(strip(split(a, "=", limit=2)[2])), "-" => "_")
            val == "none" && (val = "unsupervised")
            val in VALIDATION_MODES || throw(ArgumentError("Invalid --validation-mode '$val'; expected kpath, legacy_split, or unsupervised"))
            overrides["validation_mode"] = val; i += 1
        elseif a == "--pdwf-auto-loop"
            overrides["pdwf_auto_loop"] = true; i += 1
        elseif a == "--no-pdwf-auto-loop"
            overrides["pdwf_auto_loop"] = false; i += 1
        elseif a == "--keep-cache"
            keep_cache = true; i += 1
        elseif a == "--no-keep-cache"
            keep_cache = false; i += 1
        elseif a == "--keep-temp"
            keep_temp = true; i += 1
        elseif a == "--no-keep-temp"
            keep_temp = false; i += 1
        elseif a == "--save-w-ao"
            save_w_ao = true; i += 1
        elseif a == "--no-save-w-ao"
            save_w_ao = false; i += 1
        elseif a == "--benchmark-external"
            benchmark_external = true; i += 1
        elseif a == "--no-benchmark-external"
            benchmark_external = false; i += 1
        elseif a == "--no-snap-degeneracy"
            overrides["snap_degenerate_target"] = false; i += 1
        elseif a == "--snap-degeneracy"
            overrides["snap_degenerate_target"] = true; i += 1
        elseif a == "--auto-adapt"
            overrides["auto_adapt"] = true; i += 1
        elseif a == "--no-auto-adapt"
            overrides["auto_adapt"] = false; i += 1
        elseif a == "--mode"
            i < n || throw(ArgumentError("Missing value for --mode"))
            val = lowercase(strip(args[i + 1]))
            val in EXECUTION_MODES || throw(ArgumentError("Invalid --mode '$val'; expected auto, wannier, primitive-unfold, or defect-extract"))
            mode = val; i += 2
        elseif startswith(a, "--mode=")
            val = lowercase(strip(split(a, "=", limit=2)[2]))
            val in EXECUTION_MODES || throw(ArgumentError("Invalid --mode '$val'; expected auto, wannier, primitive-unfold, or defect-extract"))
            mode = val; i += 1
        elseif a == "--solver-precision"
            i < n || throw(ArgumentError("Missing value for --solver-precision"))
            val = replace(lowercase(strip(args[i + 1])), "_" => "-")
            val in SOLVER_PRECISIONS || throw(ArgumentError("Invalid --solver-precision '$val'; expected fp64, fp32-ir, fp32-ir-gmres, or auto-ram-relief"))
            solver_precision = val; i += 2
        elseif startswith(a, "--solver-precision=")
            val = replace(lowercase(strip(split(a, "=", limit=2)[2])), "_" => "-")
            val in SOLVER_PRECISIONS || throw(ArgumentError("Invalid --solver-precision '$val'; expected fp64, fp32-ir, fp32-ir-gmres, or auto-ram-relief"))
            solver_precision = val; i += 1
        elseif a == "--adaptive-k-audit"
            adaptive_k_audit = true; i += 1
        elseif a == "--no-adaptive-k-audit"
            adaptive_k_audit = false; i += 1
        elseif a == "--distributed-nodes"
            i < n || throw(ArgumentError("Missing value for --distributed-nodes"))
            dn = parse(Int, strip(args[i + 1]))
            dn >= 1 || throw(ArgumentError("--distributed-nodes must be >= 1"))
            distributed_nodes = dn; i += 2
        elseif startswith(a, "--distributed-nodes=")
            dn = parse(Int, strip(split(a, "=", limit=2)[2]))
            dn >= 1 || throw(ArgumentError("--distributed-nodes must be >= 1"))
            distributed_nodes = dn; i += 1
        elseif a == "--distributed-ranks-per-node"
            i < n || throw(ArgumentError("Missing value for --distributed-ranks-per-node"))
            dr = parse(Int, strip(args[i + 1]))
            dr >= 1 || throw(ArgumentError("--distributed-ranks-per-node must be >= 1"))
            distributed_ranks_per_node = dr; i += 2
        elseif startswith(a, "--distributed-ranks-per-node=")
            dr = parse(Int, strip(split(a, "=", limit=2)[2]))
            dr >= 1 || throw(ArgumentError("--distributed-ranks-per-node must be >= 1"))
            distributed_ranks_per_node = dr; i += 1
        elseif a == "--distributed-solver"
            i < n || throw(ArgumentError("Missing value for --distributed-solver"))
            val = lowercase(strip(args[i + 1]))
            val in DISTRIBUTED_SOLVERS || throw(ArgumentError("Invalid --distributed-solver '$val'; expected mumps, superlu_dist, or petsc"))
            distributed_solver = val; i += 2
        elseif startswith(a, "--distributed-solver=")
            val = lowercase(strip(split(a, "=", limit=2)[2]))
            val in DISTRIBUTED_SOLVERS || throw(ArgumentError("Invalid --distributed-solver '$val'; expected mumps, superlu_dist, or petsc"))
            distributed_solver = val; i += 1
        elseif a == "--unfold-tol-H"
            i < n || throw(ArgumentError("Missing value for --unfold-tol-H"))
            th = parse(Float64, strip(args[i + 1]))
            th > 0.0 || throw(ArgumentError("--unfold-tol-H must be > 0"))
            unfold_tol_H = th; i += 2
        elseif startswith(a, "--unfold-tol-H=")
            th = parse(Float64, strip(split(a, "=", limit=2)[2]))
            th > 0.0 || throw(ArgumentError("--unfold-tol-H must be > 0"))
            unfold_tol_H = th; i += 1
        elseif a == "--export-corrected-hr"
            overrides["export_corrected_hr"] = true; i += 1
        elseif a == "--no-export-corrected-hr"
            overrides["export_corrected_hr"] = false; i += 1
        elseif a == "--no-shifted-correction"
            overrides["shifted_correction"] = false; i += 1
        elseif startswith(a, "-")
            throw(ArgumentError("Unknown option(s): $a"))
        else
            push!(positionals, a); i += 1
        end
    end
    if isnothing(out)
        length(positionals) == 2 || throw(ArgumentError("Usage: autowannier <deeph_dir> -o <out_dir> [--target ...] [--tolerance-meV ...]"))
        pre, out_dir = positionals[1], positionals[2]
    else
        length(positionals) == 1 || throw(ArgumentError("Usage: autowannier <deeph_dir> -o <out_dir> [--target ...] [--tolerance-meV ...]"))
        pre, out_dir = positionals[1], out
    end
    return (pre=abspath(pre), out=abspath(out_dir), auto_target=auto_target,
            config_path=config_path, from_dft=from_dft,
            reference_dft=isnothing(reference_dft) ? nothing : abspath(reference_dft),
            output_policy=output_policy, keep_cache=keep_cache, keep_temp=keep_temp,
            save_w_ao=save_w_ao, benchmark_external=benchmark_external,
            mode=mode,
            solver_precision=solver_precision,
            adaptive_k_audit=adaptive_k_audit,
            distributed_nodes=distributed_nodes,
            distributed_ranks_per_node=distributed_ranks_per_node,
            distributed_solver=distributed_solver,
            unfold_tol_H=unfold_tol_H,
            overrides=overrides)
end

"""Read explicit config_path, else AW_CONFIG if set (must exist), else `<pre>/wannier.toml` if present."""
function load_options(pre; env=ENV, config_path=nothing)
    if !isnothing(config_path)
        isfile(config_path) || error("Missing configuration: $config_path")
        return TOML.parsefile(config_path), abspath(config_path), "cli:--config"
    end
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
function target_spec(opts; auto_target=false, spinful::Bool=false)
    auto = auto_target || get(opts, "auto_target", false) == true
    hw = get(opts, "target_halfwidth_eV", nothing)
    raw_win = get(opts, "target_window_eV", nothing)
    raw_rwin = get(opts, "target_window_relative_eV", nothing)
    raw_bands = get(opts, "target_bands", nothing)
    has_cnt = haskey(opts, "target_count")
    n_modes = Int(!isnothing(hw)) + Int(!isnothing(raw_win)) + Int(!isnothing(raw_rwin)) + Int(!isnothing(raw_bands)) + Int(has_cnt)
    n_modes > 1 && error("Choose only one of target_count, target_bands, target_halfwidth_eV, target_window_eV, or target_window_relative_eV")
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
    rel_win = nothing
    if !isnothing(raw_rwin)
        (raw_rwin isa AbstractVector && length(raw_rwin) == 2 && all(x -> x isa Real, raw_rwin)) ||
            error("target_window_relative_eV must be a 2-element numeric array [emin_rel, emax_rel]")
        lo, hi = Float64(raw_rwin[1]), Float64(raw_rwin[2])
        lo < hi || error("target_window_relative_eV requires emin_rel < emax_rel")
        rel_win = (lo, hi)
    end
    tbands = nothing
    if !isnothing(raw_bands)
        (raw_bands isa AbstractVector && length(raw_bands) == 2 && all(x -> x isa Integer, raw_bands)) ||
            error("target_bands must be a 2-element integer array [b_min, b_max]")
        lo, hi = Int(raw_bands[1]), Int(raw_bands[2])
        (1 <= lo <= hi) || error("target_bands requires 1 <= b_min <= b_max")
        tbands = (lo, hi)
    end
    if n_modes == 0 && !auto
        error("Specify target_count or target_halfwidth_eV (or target_bands / target_window_eV / --target window:a,b) (or pass --auto-target)")
    end
    if has_cnt
        nf = opts["target_count"]
        nf isa Integer && nf > 0 || error("target_count must be a positive integer")
        spinful && !iseven(nf) && error("target_count must be even for spinful inputs")
    end
    auto_mode = String(get(opts, "auto_target_mode", "smart"))
    auto_mode in ("smart", "fermi", "valence") ||
        error("auto_target_mode must be smart, fermi, or valence")
    return (halfwidth=hw, window=win, rel_window=rel_win, bands=tbands, auto=auto && n_modes == 0, auto_mode=auto_mode)
end

"""
Audit all user-supplied manual parameters across target specification, solver knobs,
and physics/channel input overrides so report.json never undercounts --target windows
or explicit num_wann / spin_channel / fermi_energy_eV settings.
"""
function audit_manual_parameters(opts::AbstractDict, solver_manual::AbstractVector{<:AbstractString})
    target_m = sort!([k for k in TARGET_MANUAL_KEYS if haskey(opts, k)])
    extra_s = [k for k in EXTRA_SOLVER_MANUAL_KEYS if haskey(opts, k)]
    solver_m = sort!(unique(vcat(String.(solver_manual), extra_s)))
    input_m = sort!([k for k in INPUT_OVERRIDE_KEYS if haskey(opts, k)])
    all_m = sort!(unique(vcat(target_m, solver_m, input_m)))
    return (
        all=all_m,
        target=target_m,
        solver=solver_m,
        input_overrides=input_m,
        count=length(all_m),
        target_count=length(target_m),
        solver_count=length(solver_m),
        input_override_count=length(input_m),
    )
end

"""
Resolve the solver parameters. Every value carries its source (`default`, `config`
or `controller`) so the report can count manual parameters.
`n` is the AO dimension; `target_hint` the requested target count if known.
"""
function resolve_parameters(opts, n; target_hint=nothing, spinful::Bool=false)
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
    if haskey(opts, "num_band")
        params["num_band"] = opts["num_band"]; sources["num_band"] = "config"
    else
        base_nb = spinful ? 80 : 32
        need = isnothing(target_hint) ? base_nb : max(16, 4 * target_hint + 2)
        params["num_band"] = max(need, base_nb); sources["num_band"] = "controller"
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

"""Apply controller-side solver defaults for ultra-large supercells (n > 50_000, e.g. TBG11164)
without overriding any user-supplied option or inflating manual parameter counts."""
function recommend_large_supercell_defaults!(params::Dict{String,Any}, sources::Dict{String,String}, opts::AbstractDict, n::Int)
    n > 50_000 || return params
    if !haskey(opts, "num_band")
        params["num_band"] = min(n - 2, max(Int(params["num_band"]), 60))
        sources["num_band"] = "controller"
    end
    if !haskey(opts, "subspace_opt_optimizer")
        params["subspace_opt_optimizer"] = "lbfgs"
        sources["subspace_opt_optimizer"] = "controller"
    end
    if !haskey(opts, "subspace_opt_iters")
        params["subspace_opt_iters"] = max(Int(params["subspace_opt_iters"]), 8000)
        sources["subspace_opt_iters"] = "controller"
    end
    if !haskey(opts, "subspace_opt_seconds")
        params["subspace_opt_seconds"] = max(Float64(params["subspace_opt_seconds"]), 900.0)
        sources["subspace_opt_seconds"] = "controller"
    end
    if !haskey(opts, "subspace_opt_post_mlwf_iters")
        params["subspace_opt_post_mlwf_iters"] = max(Int(params["subspace_opt_post_mlwf_iters"]), 2000)
        sources["subspace_opt_post_mlwf_iters"] = "controller"
    end
    if !haskey(opts, "subspace_opt_post_mlwf_seconds")
        params["subspace_opt_post_mlwf_seconds"] = max(Float64(params["subspace_opt_post_mlwf_seconds"]), 300.0)
        sources["subspace_opt_post_mlwf_seconds"] = "controller"
    end
    return params
end

"""Return true iff the two periodic in-plane reciprocal axes form a hexagonal (60° or 120°) lattice."""
function is_hexagonal_plane(B::AbstractMatrix{<:Real}, periodic_axes)
    per = findall(x -> Bool(x), periodic_axes)
    length(per) >= 2 || return false
    a, b = per[1], per[2]
    b1 = Float64[B[1, a], B[2, a], B[3, a]]
    b2 = Float64[B[1, b], B[2, b], B[3, b]]
    n1 = sqrt(sum(abs2, b1)); n2 = sqrt(sum(abs2, b2))
    (n1 > 1e-12 && n2 > 1e-12) || return false
    cos12 = sum(b1 .* b2) / (n1 * n2)
    return abs(abs(cos12) - 0.5) < 0.02 && abs(n1 - n2) / max(n1, n2) < 0.02
end

"""Choose a physics-based default k-mesh from detected periodic axes, reciprocal lengths |b_i| (1/A), and AO size n.
For hexagonal planes (e.g. graphene, hBN, MoS2, twisted bilayer graphene), in-plane meshes are snapped
to multiples of 6 (or 3 for ultra-large 3D cells) so both M=(1/2,0) and Dirac K=(2/3,1/3) lie on-grid."""
function recommend_kmesh(periodic_axes, B::AbstractMatrix{<:Real}, n::Int=0;
                         xi_angstrom::Union{Nothing,Real,AbstractVector{<:Real},Tuple}=nothing,
                         tol_eV::Float64=0.005,
                         bandwidth_eV::Float64=4.0,
                         lattice::Union{Nothing,AbstractMatrix{<:Real}}=nothing)
    active = [Bool(periodic_axes[i]) for i in 1:3]
    ndim = count(active)
    ndim == 0 && return [1, 1, 1]
    # Direct lattice vector lengths L_a (Angstrom) from A = 2*pi * inv(B)'
    A_lat = if !isnothing(lattice)
        Matrix{Float64}(lattice)
    else
        2π * inv(Matrix{Float64}(B))'
    end
    L_norms = [max(1e-6, sqrt(sum(abs2, @view(A_lat[:, i])))) for i in 1:3]
    # Continuous Nyquist decay law: N_{k,a} = ceil(c(tol, W) * xi_a / L_a)
    # No artificial 20 A upper cap so emergent moire scales (20-40 A on >100 A cells) are faithfully resolved.
    xi_vec = if isnothing(xi_angstrom)
        [3.5, 3.5, 3.5]
    elseif xi_angstrom isa Real
        v = max(1.0, Float64(xi_angstrom))
        [v, v, v]
    else
        [max(1.0, Float64(xi_angstrom[min(i, length(xi_angstrom))])) for i in 1:3]
    end
    c_nyq = clamp(2.0 * log(max(Float64(bandwidth_eV) / max(Float64(tol_eV), 1e-5), exp(1.0))), 4.0, 12.0)
    hex = is_hexagonal_plane(B, active)
    per_h = (hex && ndim >= 2) ? findall(active)[1:2] : Int[]
    max_k = ndim == 1 ? 16 : 12

    mesh = Int[1, 1, 1]
    for i in 1:3
        active[i] || continue
        raw = ceil(Int, (c_nyq * xi_vec[i]) / L_norms[i])
        if raw <= 1
            mesh[i] = 1
        elseif i in per_h
            # Hexagonal plane: keep Gamma-only at raw==1; align to 3 or 6 when raw >= 3 to preserve Dirac K
            if raw <= 3
                mesh[i] = 3
            else
                mesh[i] = clamp(6 * cld(raw, 6), 6, max_k)
            end
        else
            mesh[i] = clamp(raw <= 2 ? raw : 2 * cld(raw, 2), 2, max_k)
        end
    end
    return mesh
end

"""Compare two band spectra (e.g. UMM predicted H vs DFT H) at identical validation k-points
after removing the optimal global constant energy shift Delta_E0 = mean(E_in - E_ref),
and separately report the fundamental band-gap difference around ef_in / ef_ref.
When `E_in_full` and `E_ref_full` are provided, band gaps are computed on the full spectra
while aligned RMS matches target states `E_in` 1-to-1 against `E_ref` near `ef_in - ef_ref`."""
function constant_shift_band_error(E_in::Vector{Vector{Float64}}, E_ref::Vector{Vector{Float64}};
                                   ef_in::Real=0.0, ef_ref::Real=0.0,
                                   E_in_full::Union{Nothing,Vector{Vector{Float64}}}=nothing,
                                   E_ref_full::Union{Nothing,Vector{Vector{Float64}}}=nothing)
    diffs = Float64[]
    src_in = isnothing(E_in_full) ? E_in : E_in_full
    src_rf = isnothing(E_ref_full) ? E_ref : E_ref_full
    vbm_in = -Inf; cbm_in = Inf
    vbm_rf = -Inf; cbm_rf = Inf
    for (ei, er) in zip(src_in, src_rf)
        for x in ei
            x <= ef_in && (vbm_in = max(vbm_in, x))
            x > ef_in && (cbm_in = min(cbm_in, x))
        end
        for x in er
            x <= ef_ref && (vbm_rf = max(vbm_rf, x))
            x > ef_ref && (cbm_rf = min(cbm_rf, x))
        end
    end
    # Use rough alignment shift (VBM shift if insulator, else Fermi shift) for 1-to-1 band matching
    rough_shift = (isfinite(vbm_in) && isfinite(vbm_rf) && isfinite(cbm_in) && isfinite(cbm_rf) &&
                   (cbm_in - vbm_in) > 0.05 && (cbm_rf - vbm_rf) > 0.05) ?
                  (vbm_in - vbm_rf) : Float64(ef_in - ef_ref)
    for (ei, er) in zip(E_in, E_ref)
        (isempty(ei) || isempty(er)) && continue
        if length(ei) == length(er) && isnothing(E_ref_full)
            for j in eachindex(ei)
                push!(diffs, ei[j] - er[j])
            end
        else
            # 1-to-1 greedy nearest matching in rough-aligned energy (robust to differing semicore/virtual counts)
            used = falses(length(er))
            for x in ei
                best_j = 0
                best_d = Inf
                for j in eachindex(er)
                    used[j] && continue
                    d = abs((x - rough_shift) - er[j])
                    if d < best_d
                        best_d = d
                        best_j = j
                    end
                end
                if best_j > 0
                    used[best_j] = true
                    push!(diffs, x - er[best_j])
                end
            end
        end
    end
    isempty(diffs) && return Dict{String,Any}("aligned_rms_meV" => nothing, "constant_shift_eV" => nothing, "band_gap_diff_meV" => nothing)
    shift = sum(diffs) / length(diffs)
    res = [d - shift for d in diffs]
    rms_meV = sqrt(sum(abs2, res) / length(res)) * 1000.0
    max_meV = maximum(abs, res) * 1000.0
    gap_in = (isfinite(vbm_in) && isfinite(cbm_in)) ? max(0.0, cbm_in - vbm_in) : nothing
    gap_rf = (isfinite(vbm_rf) && isfinite(cbm_rf)) ? max(0.0, cbm_rf - vbm_rf) : nothing
    gap_diff_meV = (!isnothing(gap_in) && !isnothing(gap_rf)) ? (gap_in - gap_rf) * 1000.0 : nothing
    return Dict{String,Any}(
        "aligned_rms_meV" => rms_meV,
        "aligned_max_meV" => max_meV,
        "constant_shift_eV" => shift,
        "input_band_gap_eV" => gap_in,
        "dft_band_gap_eV" => gap_rf,
        "band_gap_diff_meV" => gap_diff_meV,
        "matched_states" => length(diffs),
    )
end

"""Adaptive Gaussian/erfc SCDM width from the target energy span (eV).
Preserves legacy 2.0 eV for narrow targets (<= 4 eV) while preventing numerical underflow on wide windows."""
function recommend_sigma(target_span_eV::Real)
    return clamp(max(2.0, 0.5 * Float64(target_span_eV)), 2.0, 6.0)
end

"""Generate a standard condensed-matter high-symmetry k-path from reciprocal lattice `B` (columns are b1,b2,b3)
and `periodic_axes` (`[px, py, pz]`). Used as the default Wannier band-interpolation evaluation path
(replacing non-standard ML selection/holdout grid splitting)."""
function high_symmetry_kpath(B::AbstractMatrix{<:Real}, periodic_axes; n_ao::Int=64,
                             points_per_segment::Union{Nothing,Int}=nothing)
    active = [Bool(periodic_axes[i]) for i in 1:3]
    ndim = count(active)
    Bmat = Float64.(Matrix(B))
    _norm(v) = sqrt(sum(abs2, v))

    # Build canonical nodes (label, fractional k-coord) in active periodic subspace
    nodes = Tuple{String,Vector{Float64}}[]
    path_name = "gamma_only"
    if ndim == 0
        nodes = [("G", [0.0, 0.0, 0.0])]
        path_name = "0D_gamma"
    elseif ndim == 1
        ax = findfirst(active)
        kX = zeros(Float64, 3); kX[ax] = 0.5
        nodes = [("G", [0.0, 0.0, 0.0]), ("X", kX)]
        path_name = "1D_G-X"
    elseif ndim == 2
        axes2 = findall(active)
        a1, a2 = axes2[1], axes2[2]
        b1, b2 = @view(Bmat[:, a1]), @view(Bmat[:, a2])
        cos12 = sum(b1 .* b2) / max(_norm(b1) * _norm(b2), 1e-12)
        ratio12 = _norm(b1) / max(_norm(b2), 1e-12)
        is_hex = (abs(ratio12 - 1.0) < 0.05) && (abs(abs(cos12) - 0.5) < 0.08)
        if is_hex
            kG = [0.0, 0.0, 0.0]
            kM = zeros(Float64, 3); kM[a1] = 0.5
            kK = zeros(Float64, 3)
            # First-BZ right triangle G-M-K-G:
            # angle(b1,b2)=60 deg (cos12 > 0) => M=(1/2,0), K=(1/3,1/3)
            # angle(b1,b2)=120 deg (cos12 < 0) => M=(1/2,0), K=(2/3,1/3)
            if cos12 >= 0
                kK[a1] = 1.0 / 3.0; kK[a2] = 1.0 / 3.0
            else
                kK[a1] = 2.0 / 3.0; kK[a2] = 1.0 / 3.0
            end
            nodes = [("G", kG), ("M", kM), ("K", kK), ("G", kG)]
            path_name = "2D_hex_G-M-K-G"
        else
            kG = [0.0, 0.0, 0.0]
            kX = zeros(Float64, 3); kX[a1] = 0.5
            kM = zeros(Float64, 3); kM[a1] = 0.5; kM[a2] = 0.5
            kY = zeros(Float64, 3); kY[a2] = 0.5
            nodes = [("G", kG), ("X", kX), ("M", kM), ("Y", kY), ("G", kG)]
            path_name = "2D_rect_G-X-M-Y-G"
        end
    else
        # 3D: check hexagonal basal plane vs general cubic/orthorhombic
        b1, b2, b3 = @view(Bmat[:, 1]), @view(Bmat[:, 2]), @view(Bmat[:, 3])
        cos12 = sum(b1 .* b2) / max(_norm(b1) * _norm(b2), 1e-12)
        cos13 = sum(b1 .* b3) / max(_norm(b1) * _norm(b3), 1e-12)
        cos23 = sum(b2 .* b3) / max(_norm(b2) * _norm(b3), 1e-12)
        ratio12 = _norm(b1) / max(_norm(b2), 1e-12)
        is_hex3d = (abs(ratio12 - 1.0) < 0.05) && (abs(abs(cos12) - 0.5) < 0.08) && (abs(cos13) < 0.05) && (abs(cos23) < 0.05)
        if is_hex3d
            kK = cos12 >= 0 ? [1.0/3.0, 1.0/3.0, 0.0] : [2.0/3.0, 1.0/3.0, 0.0]
            kH = [kK[1], kK[2], 0.5]
            nodes = [
                ("G", [0.0, 0.0, 0.0]),
                ("M", [0.5, 0.0, 0.0]),
                ("K", kK),
                ("G", [0.0, 0.0, 0.0]),
                ("A", [0.0, 0.0, 0.5]),
                ("L", [0.5, 0.0, 0.5]),
                ("H", kH),
                ("A", [0.0, 0.0, 0.5]),
            ]
            path_name = "3D_hex_G-M-K-G-A-L-H-A"
        else
            nodes = [
                ("G", [0.0, 0.0, 0.0]),
                ("X", [0.5, 0.0, 0.0]),
                ("M", [0.5, 0.5, 0.0]),
                ("G", [0.0, 0.0, 0.0]),
                ("Z", [0.0, 0.0, 0.5]),
                ("R", [0.5, 0.0, 0.5]),
                ("A", [0.5, 0.5, 0.5]),
                ("G", [0.0, 0.0, 0.0]),
            ]
            path_name = "3D_G-X-M-G-Z-R-A-G"
        end
    end

    if length(nodes) == 1
        return (; kpoints=[nodes[1][2]], s_dist=[0.0], tick_positions=[0.0], tick_labels=[nodes[1][1]], path_name)
    end

    n_segs = length(nodes) - 1
    kpoints = Vector{Vector{Float64}}()
    s_dist = Float64[]
    tick_positions = Float64[0.0]
    tick_labels = String[nodes[1][1]]
    s_acc = 0.0
    if isnothing(points_per_segment) && n_ao > 1000
        # Large supercells: compact high-symmetry path with irrational/coprime interior fractions
        # so selection points stay disjoint from refined [4,4,*], [6,6,*], [9,9,*], [12,12,*] meshes.
        t_grid = n_segs == 3 ? (0.0, 0.37, 0.71) : (n_segs > 3 ? (0.0, 0.41) : (0.0, 0.23, 0.47, 0.73))
        for si in 1:n_segs
            k0 = nodes[si][2]
            k1 = nodes[si + 1][2]
            dk_cart = _norm(Bmat * (k1 - k0))
            for t in t_grid
                push!(kpoints, (1.0 - t) .* k0 .+ t .* k1)
                push!(s_dist, s_acc + t * dk_cart)
            end
            if si == n_segs
                push!(kpoints, copy(k1))
                push!(s_dist, s_acc + dk_cart)
            end
            s_acc += dk_cart
            push!(tick_positions, s_acc)
            push!(tick_labels, nodes[si + 1][1])
        end
    else
        seg_counts = if !isnothing(points_per_segment)
            fill(max(Int(points_per_segment), 2), n_segs)
        elseif n_ao > 256
            fill(8, n_segs)
        else
            ndim == 1 ? [40] : (ndim == 2 ? fill(24, n_segs) : fill(16, n_segs))
        end

        for si in 1:n_segs
            k0 = nodes[si][2]
            k1 = nodes[si + 1][2]
            ns = seg_counts[si]
            dk_cart = _norm(Bmat * (k1 - k0))
            last_j = (si == n_segs) ? ns : (ns - 1)
            for j in 0:last_j
                t = j / ns
                push!(kpoints, (1.0 - t) .* k0 .+ t .* k1)
                push!(s_dist, s_acc + t * dk_cart)
            end
            s_acc += dk_cart
            push!(tick_positions, s_acc)
            push!(tick_labels, nodes[si + 1][1])
        end
    end
    return (; kpoints, s_dist, tick_positions, tick_labels, path_name)
end

"""Irrational offset of the hold-out set. Differs irrationally from the selection-set offset
(sqrt(2)/100 or 0), so the hold-out points never coincide with the selection points or with any
rational Gamma-centred training / refined k-mesh."""
const HOLDOUT_SHIFT = (sqrt(5.0) - 1.0) / 100.0

"""Hold-out validation points: the half-grid of `mesh` shifted by `HOLDOUT_SHIFT` along periodic
axes (non-periodic axes, mesh == 1, stay at 0). Used only to score the finally chosen model; never
for candidate selection, early stopping or k-mesh refinement."""
function holdout_points(mesh::AbstractVector{<:Integer})
    m = Int.(collect(mesh))
    pts = Vector{Vector{Float64}}()
    for I in CartesianIndices(Tuple(m))
        k = (collect(I.I) .- 0.5) ./ m
        for ax in 1:3
            k[ax] = m[ax] > 1 ? mod(k[ax] + HOLDOUT_SHIFT, 1.0) : 0.0
        end
        push!(pts, k)
    end
    return pts
end

"""Hold-out mesh: for small cells (n_ao <= 256, cheap dense solves) scale the periodic axes of `mesh`
until it has at least `min_points` points, because metal RMS estimated from ~10^3 points varies by
tens of percent between point sets; medium supercells keep `mesh`; ultra-large supercells
(n_ao > 50_000, e.g. TBG11164) cap periodic axes to <= 3 so independent hold-out scoring stays
within ~10-15 min instead of exceeding the build runtime itself."""
function holdout_mesh_for(mesh::AbstractVector{<:Integer}, n_ao::Integer; min_points::Integer=4000)
    m = Int.(collect(mesh))
    if n_ao > 50_000
        return [m[ax] > 1 ? min(m[ax], 3) : 1 for ax in 1:3]
    end
    n_ao > 256 && return m
    per = findall(>(1), m)
    isempty(per) && return m
    s = (min_points / prod(m))^(1 / length(per))
    s <= 1 && return m
    out = [ax in per ? ceil(Int, m[ax] * s - 1e-9) : m[ax] for ax in 1:3]
    while prod(out) < min_points
        out[per[argmin(out[per])]] += 1
    end
    return out
end

"""Return true iff none of the fractional k-points in `pts` coincide with the rational Gamma-centered `mesh`."""
function points_disjoint_from_mesh(pts, mesh::AbstractVector{<:Integer}; tol::Float64=1e-9)
    for k in pts
        on_grid = true
        for d in 1:3
            m = Int(mesh[d])
            m <= 1 && continue
            v = Float64(k[d]) * m
            if abs(v - round(v)) > tol
                on_grid = false
                break
            end
        end
        on_grid && return false
    end
    return true
end

"""Anisotropically refine a small-cell k-mesh by one step while enforcing an analytic memory budget.
Returns `nothing` if the mesh is already at cap or refining would exceed `max_bytes`."""
function refine_kmesh(mesh::AbstractVector{<:Integer}, periodic_axes, B::AbstractMatrix{<:Real},
                      n::Int, nb::Int; max_bytes::Int=4 * 1024^3, tol_meV::Float64=5.0)
    active = [Bool(periodic_axes[i]) for i in 1:3]
    ndim = count(active)
    ndim == 0 && return nothing
    cap = if ndim == 1
        24
    elseif ndim == 2
        tol_meV <= 1.5 ? 20 : 16
    else
        n <= 64 ? (tol_meV <= 1.5 ? 16 : 14) : 12
    end
    b_norms = [sqrt(sum(abs2, @view(B[:, i]))) for i in 1:3]
    # Current coarsest dk across periodic axes; scale down by 0.80 while guaranteeing >= +2 on active axes
    dks = [active[i] ? b_norms[i] / max(Int(mesh[i]), 1) : 0.0 for i in 1:3]
    target_dk = 0.80 * maximum(dks)
    next_mesh = Int[Int(mesh[i]) for i in 1:3]
    hex_plane = is_hexagonal_plane(B, active)
    hex_axes = hex_plane ? findall(active)[1:2] : Int[]
    even_up(v) = 2 * cld(Int(v), 2)
    hex_up(v) = 6 * cld(Int(v), 6)
    for i in 1:3
        active[i] || continue
        cur = Int(mesh[i])
        cur >= cap && continue
        if i in hex_axes
            # Hexagonal lattices require multiples of 3 (and 6 for both M and K) to avoid splitting Dirac K-points.
            prop = target_dk > 0 ? hex_up(ceil(Int, b_norms[i] / target_dk)) : hex_up(cur + 1)
            step = max(hex_up(cur + 1), prop)
            next_mesh[i] = clamp(step, cur, 6 * fld(cap, 6) > cur ? 6 * fld(cap, 6) : cap)
        else
            prop = target_dk > 0 ? even_up(ceil(Int, b_norms[i] / target_dk)) : (cur + 2)
            next_mesh[i] = clamp(max(cur + 2, prop), cur, cap)
        end
    end
    next_mesh == Int.(mesh) && return nothing
    # Analytic memory estimate: eigenvectors (n*nb) + neighbor overlaps (~14*nb^2) + workspace (~32 B/complex entry)
    nk_next = prod(next_mesh)
    est_bytes = nk_next * (n * nb + 14 * nb * nb) * 32
    est_bytes <= max_bytes || return nothing
    return next_mesh
end

_round_even_up(x::Int, hi::Int) = iseven(x) ? x : (x + 1 <= hi ? x + 1 : max(2, x - 1))

"""Detect intrinsic spectral multiplet parity/step from eigenvalue clusters across sampled k-points.
Returns 2 for spinful Kramers-TRS systems OR spinless systems whose near-Ef bands exhibit
predominant even-fold (valley/sublattice/bilayer) degeneracies (preventing odd NW cuts like 21 or 97
that split degenerate multiplets in half); returns 1 otherwise."""
function detect_spectral_multiplet_step(E_list; spinful::Bool=false,
                                        deg_tol_eV::Float64=0.003,
                                        ef::Union{Nothing,Real}=nothing)::Int
    spinful && return 2
    (isnothing(E_list) || isempty(E_list)) && return 1
    even_bands = 0
    total_bands = 0
    multi_bands = 0
    for e_raw in E_list
        e = Float64.(e_raw)
        length(e) < 4 && continue
        sub = if !isnothing(ef)
            f = filter(x -> abs(x - Float64(ef)) <= 1.5, e)
            length(f) >= 4 ? f : e
        else
            e
        end
        i = 1
        while i <= length(sub)
            j = i
            while j < length(sub) && (sub[j + 1] - sub[j]) < deg_tol_eV
                j += 1
            end
            sz = j - i + 1
            total_bands += sz
            sz >= 2 && (multi_bands += sz)
            (sz >= 2 && iseven(sz)) && (even_bands += sz)
            i = j + 1
        end
    end
    (total_bands >= 8 && multi_bands >= 4 && (even_bands / total_bands) >= 0.50) && return 2
    return 1
end

"""Snap a candidate Wannier count `nw_raw` cleanly to a spectral gap boundary and multiplet parity
`mult_step` within `[min_nw, max_nw]`, avoiding cuts that split degenerate eigenvalue clusters."""
function snap_nw_to_spectral_gap(nw_raw::Int, E_list;
                                 min_nw::Int, max_nw::Int,
                                 mult_step::Int=1,
                                 deg_tol_eV::Float64=0.003,
                                 anchor_lo::Union{Nothing,Int}=nothing,
                                 anchor_hi::Union{Nothing,Int}=nothing)::Int
    lo_lim = max(1, min_nw)
    hi_lim = max(lo_lim, max_nw)
    step = max(1, mult_step)
    function _align_step(w::Int)
        w0 = clamp(w, lo_lim, hi_lim)
        step == 1 && return w0
        rem = mod(w0, step)
        rem == 0 && return w0
        up = w0 + (step - rem)
        up <= hi_lim && return up
        dn = w0 - rem
        dn >= lo_lim && return dn
        return w0
    end
    w_base = _align_step(nw_raw)
    (isnothing(E_list) || isempty(E_list)) && return w_base
    nb = minimum(length, E_list)
    nb <= 1 && return w_base

    function _boundary_gap(w::Int)
        if !isnothing(anchor_lo) && !isnothing(anchor_hi) && 1 <= anchor_lo <= anchor_hi <= nb
            nf_a = anchor_hi - anchor_lo + 1
            extra = max(0, w - nf_a)
            d_lo = min(anchor_lo - 1, div(extra, 2))
            d_hi = min(nb - anchor_hi, extra - d_lo)
            rem_e = extra - d_lo - d_hi
            if rem_e > 0
                add_lo = min(anchor_lo - 1 - d_lo, rem_e)
                d_lo += add_lo; rem_e -= add_lo
                d_hi += min(nb - anchor_hi - d_hi, rem_e)
            end
            i1 = anchor_lo - d_lo
            i2 = anchor_hi + d_hi
            g1 = i1 > 1 ? minimum(e -> Float64(e[i1]) - Float64(e[i1 - 1]), E_list) : Inf
            g2 = i2 < nb ? minimum(e -> Float64(e[i2 + 1]) - Float64(e[i2]), E_list) : Inf
            return min(g1, g2)
        else
            w >= nb && return Inf
            return minimum(e -> Float64(e[w + 1]) - Float64(e[w]), E_list)
        end
    end

    g0 = _boundary_gap(w_base)
    g0 >= deg_tol_eV && return w_base

    # Search nearby multiplet-aligned counts (preferring slight upward snap to enclose full multiplet)
    best_w = w_base
    best_g = g0
    for delta in (step, -step, 2 * step, -2 * step, 3 * step, -3 * step, 4 * step, -4 * step)
        wc = w_base + delta
        (lo_lim <= wc <= hi_lim) || continue
        (step > 1 && mod(wc, step) != 0) && continue
        gc = _boundary_gap(wc)
        if gc >= deg_tol_eV
            return wc
        elseif gc > best_g + 1e-6
            best_g = gc
            best_w = wc
        end
    end
    return best_w
end

"""Candidate Wannier counts for the controller: explicit num_wann wins, else a short scan."""
function num_wann_candidates(opts, params, nf; auto_escalate::Bool=false, spinful::Bool=false,
                             min_nw::Int=nf, isolated_nws::Vector{Int}=Int[], n_ao::Int=0,
                             metal_3d::Bool=false, is_extended_moire::Bool=false,
                             mult_step::Int=1, E_list=nothing,
                             anchor_lo::Union{Nothing,Int}=nothing,
                             anchor_hi::Union{Nothing,Int}=nothing)
    nb = params["num_band"]
    if haskey(opts, "num_wann")
        return [opts["num_wann"]]
    end
    if haskey(params, "num_wann_candidates")
        c = filter(w -> nf <= w <= nb && (!spinful || iseven(w)), params["num_wann_candidates"])
        return c
    end
    eff_step = spinful ? max(2, mult_step) : max(1, mult_step)
    floor_nw = clamp(max(nf, min_nw), nf, nb)
    (eff_step == 2) && (floor_nw = _round_even_up(floor_nw, nb))
    if !isnothing(E_list) && min_nw > nf
        floor_nw = snap_nw_to_spectral_gap(floor_nw, E_list; min_nw=max(nf, min_nw), max_nw=nb,
                                           mult_step=eff_step, anchor_lo=anchor_lo, anchor_hi=anchor_hi)
    end
    if !auto_escalate && isempty(isolated_nws) && min_nw <= nf
        w = min(2nf, nb)
        (eff_step == 2) && (w = _round_even_up(max(nf, w), nb))
        if !isnothing(E_list)
            w = snap_nw_to_spectral_gap(w, E_list; min_nw=floor_nw, max_nw=nb, mult_step=eff_step,
                                        anchor_lo=anchor_lo, anchor_hi=anchor_hi)
        end
        return [w]
    end
    # Extended moire flat-band superlattices (fragile/obstructed topology: TBG1084, TBG11164, etc.):
    # start at multiplet-aligned remote cluster counts [6*nf, 8*nf] (e.g. [24, 32] for nf=4),
    # and let guarded downward compression safely reduce NW only if RMS & spread stay well-localized.
    if auto_escalate && (is_extended_moire || n_ao > 50_000) && !spinful && min_nw <= nf && isempty(isolated_nws) && nf <= 8 && nb >= 6 * nf
        raw_m2 = Int[clamp(6 * nf, floor_nw, nb), clamp(8 * nf, floor_nw, nb)]
        if !isnothing(E_list) || eff_step > 1
            raw_m2 = [snap_nw_to_spectral_gap(w, E_list; min_nw=floor_nw, max_nw=nb, mult_step=eff_step,
                                              anchor_lo=anchor_lo, anchor_hi=anchor_hi) for w in raw_m2]
        end
        return unique(raw_m2)
    end
    if metal_3d && auto_escalate && n_ao > 512 && isempty(isolated_nws)
        # 3D gapless entangled metallic supercells: size initial NW from target count & span
        # with disentanglement headroom strictly below nb so search avoids starting too small.
        nb_headroom = max(floor_nw, min(nb - 4, floor(Int, 0.80 * nb)))
        nw_init_m = clamp(max(ceil(Int, 2.0 * nf), ceil(Int, 1.35 * max(min_nw, nf))), 64, max(64, min(224, nb - 32)))
        c_hi = min(nb_headroom, max(nw_init_m + 48, 3 * nf + 32, 192))
        raw_m = Int[
            clamp(nw_init_m, floor_nw, nb_headroom),
            clamp(max(nw_init_m + 32, 3 * nf), floor_nw, nb_headroom),
            clamp(c_hi, floor_nw, max(floor_nw, nb - 2)),
        ]
        if eff_step == 2
            raw_m = [_round_even_up(w, nb) for w in raw_m]
            raw_m = filter(w -> w >= floor_nw && w <= nb && iseven(w), raw_m)
        end
        return unique(raw_m)
    end
    iso = filter(w -> floor_nw <= w <= nb && (eff_step == 1 || mod(w, eff_step) == 0), isolated_nws)
    if min_nw > nf
        step = spinful ? 4 : max(2, eff_step)
        raw = vcat(iso, Int[
            clamp(floor_nw, floor_nw, nb),
            clamp(floor_nw + step, floor_nw, nb),
            clamp(floor_nw + 2 * step, floor_nw, nb),
            clamp(floor_nw + 3 * step, floor_nw, nb),
        ])
    else
        extra = (2 * nf >= nb) ? Int[
            clamp(floor_nw + 2, floor_nw, nb),
            clamp(floor_nw + 4, floor_nw, nb),
        ] : Int[]
        raw = vcat(iso, extra, Int[
            clamp(2 * nf, floor_nw, nb),
            clamp(max(2 * nf + 4, 3 * nf), floor_nw, nb),
            clamp(max(2 * nf + 8, 4 * nf), floor_nw, nb),
        ])
    end
    if !isnothing(E_list) || eff_step > 1
        raw = [snap_nw_to_spectral_gap(w, E_list; min_nw=floor_nw, max_nw=nb, mult_step=eff_step,
                                       anchor_lo=anchor_lo, anchor_hi=anchor_hi) for w in raw]
    end
    if spinful
        raw = [_round_even_up(w, nb) for w in raw]
        raw = filter(w -> w >= floor_nw && w <= nb && iseven(w), raw)
    end
    out = unique(raw)
    return length(out) > 4 ? out[1:4] : out
end

"""Auto-adapt user-requested num_wann_candidates when nf exceeds all requested values
while still fitting inside the solved outer band count nb. Returns (candidates, adapted::Bool)."""
function auto_adapt_num_wann_candidates(requested, nf::Int, nb::Int; spinful::Bool=false)
    req_vec = Int[Int(w) for w in requested]
    valid = filter(w -> nf <= w <= nb && (!spinful || iseven(w)), req_vec)
    if !isempty(valid)
        return unique(valid), false
    end
    min_legal = spinful ? _round_even_up(nf, nb) : nf
    if min_legal > nb || (spinful && !iseven(min_legal))
        return Int[], false
    end
    raw = Int[
        min_legal,
        clamp(ceil(Int, 1.35 * nf), min_legal, nb),
        clamp(ceil(Int, 1.75 * nf), min_legal, nb),
        clamp(2 * nf, min_legal, nb),
    ]
    if spinful
        raw = Int[_round_even_up(w, nb) for w in raw]
        raw = filter(w -> min_legal <= w <= nb && iseven(w), raw)
    end
    adapted = unique(raw)
    length(adapted) > 3 && (adapted = adapted[1:3])
    return adapted, true
end

const SUBSPACE_DISCONTINUITY_SV_MIN = 0.1

"""Compute minimum and maximum singular values of cross-k Wannier subspace overlaps
M_sub(k, b) = U(k)' M(k, b) U(k + b). A near-zero sigma_min (< 0.1) signals a subspace jump."""
function compute_subspace_overlap_sv(K, U::AbstractArray{<:Number,3})
    m_min = Inf
    m_max = 0.0
    for i in eachindex(K)
        Ui = @view U[:, :, i]
        for nb in K[i].neighbors
            sv = svdvals(Ui' * nb.overlap * @view(U[:, :, nb.k_index]))
            isempty(sv) && continue
            m_min = min(m_min, minimum(sv))
            m_max = max(m_max, maximum(sv))
        end
    end
    return isfinite(m_min) ? (m_min, m_max) : (nothing, nothing)
end

"""Protect a band-count target range `bands` from slicing through a near-degenerate multiplet
(e.g. TBG11164's +22.6 meV 4-fold remote cluster with 0.03 meV internal splitting).
When either boundary has minimum k-space gap < `min_gap_eV`, expands that boundary across the
near-degenerate cluster (up to `max_expand` total added bands) to the nearest spectral gap."""
function snap_target_bands_to_gap(E_list, offsets, bands::UnitRange{Int};
                                  min_gap_eV::Float64=0.002, max_expand::Int=8)
    lo = first(bands)
    hi = last(bands)
    function boundary_gaps(l::Int, h::Int)
        lg = Inf
        hg = Inf
        for (e, off) in zip(E_list, offsets)
            li = l - off
            hi_i = h - off
            if li > 1 && li <= length(e)
                lg = min(lg, e[li] - e[li - 1])
            end
            if hi_i >= 1 && hi_i < length(e)
                hg = min(hg, e[hi_i + 1] - e[hi_i])
            end
        end
        return lg, hg
    end
    lo_before, hi_before = boundary_gaps(lo, hi)
    lo_cur, hi_cur = lo_before, hi_before
    added = 0
    while added < max_expand && min(lo_cur, hi_cur) < min_gap_eV
        can_lo = all(((e, off),) -> (lo - 1 - off) >= 1, zip(E_list, offsets))
        can_hi = all(((e, off),) -> (hi + 1 - off) <= length(e), zip(E_list, offsets))
        if lo_cur <= hi_cur && lo_cur < min_gap_eV && can_lo
            lo -= 1
            added += 1
        elseif hi_cur < min_gap_eV && can_hi
            hi += 1
            added += 1
        elseif lo_cur < min_gap_eV && can_lo
            lo -= 1
            added += 1
        else
            break
        end
        lo_cur, hi_cur = boundary_gaps(lo, hi)
    end
    snapped = (lo != first(bands) || hi != last(bands))
    return (; bands=lo:hi, snapped,
              lo_gap_before=lo_before, hi_gap_before=hi_before,
              lo_gap_after=lo_cur, hi_gap_after=hi_cur)
end

"""Select the most gap-isolated `nf`-band contiguous range containing `occ` when centered
`occ - cld(nf, 2) + 1 : occ + fld(nf, 2)` overflows the eigenpool or splits a `< 1 meV` cluster."""
function select_gap_isolated_count_bands(E_list, offsets, occ::Int, nf::Int, ef::Real)
    c_lo = occ - cld(nf, 2) + 1
    c_hi = occ + fld(nf, 2)
    centered = c_lo:c_hi
    (isempty(E_list) || nf <= 0) && return centered
    ef_f = Float64(ef)

    function eval_window(lo::Int, hi::Int)
        lgs = Float64[]
        hgs = Float64[]
        for (e, off) in zip(E_list, offsets)
            li = lo - off
            hi_i = hi - off
            (1 <= li && hi_i <= length(e)) || return (valid=false, min_gap=-Inf, sum_gap=-Inf)
            lg = li > 1 ? (e[li] - e[li - 1]) : max(0.0, e[li] - (ef_f - abs(last(e) - ef_f)))
            hg = hi_i < length(e) ? (e[hi_i + 1] - e[hi_i]) : max(0.0, (ef_f + abs(ef_f - first(e))) - e[hi_i])
            push!(lgs, lg)
            push!(hgs, hg)
        end
        ml = minimum(lgs)
        mh = minimum(hgs)
        return (valid=true, min_gap=min(ml, mh), sum_gap=ml + mh)
    end

    c_res = eval_window(c_lo, c_hi)
    if c_res.valid && c_res.min_gap >= 0.001
        return centered
    end

    best_lo, best_hi = c_lo, c_hi
    best_res = c_res
    for lo in max(1, occ - nf + 1):occ
        hi = lo + nf - 1
        res = eval_window(lo, hi)
        res.valid || continue
        better = !best_res.valid ||
                 (res.min_gap > best_res.min_gap + 1e-9) ||
                 (abs(res.min_gap - best_res.min_gap) <= 1e-9 &&
                  (res.sum_gap > best_res.sum_gap + 1e-9 ||
                   (abs(res.sum_gap - best_res.sum_gap) <= 1e-9 && abs(lo - c_lo) < abs(best_lo - c_lo))))
        if better
            best_lo, best_hi, best_res = lo, hi, res
        end
    end
    best_res.valid || return centered
    if !c_res.valid || best_res.min_gap >= max(0.002, 5.0 * max(0.0, c_res.min_gap))
        return best_lo:best_hi
    end
    return centered
end

"""Return the minimum number of raw outer-manifold overlap singular values >= `sv_min`
across all BZ neighbor edges. Any subspace with nw > continuous_outer_rank(K) is forced
by interlacing to inherit an outer-boundary discontinuity."""
function continuous_outer_rank(K; sv_min::Float64=0.5)
    ranks = Int[]
    for i in eachindex(K)
        for nb in K[i].neighbors
            sv = svdvals(nb.overlap)
            isempty(sv) && continue
            push!(ranks, count(>=(sv_min), sv))
        end
    end
    return isempty(ranks) ? nothing : minimum(ranks)
end

"""Unified acceptance check for downward N_W compression trials and final selector.
Task 57: for metal candidates carrying `edge_match`, reuse the same target window and
edge-buffered pairing as the main workflow (`EdgeMatch.metal_passed`). The continuity
signal (`m_min_sv`) is kept as a diagnostic warning rather than overriding buffered metal
acceptance on Split pools."""
function is_compression_feasible(r, tol_meV::Real; safety_margin::Float64=0.80, max_ratio::Float64=2.5,
                                 ref_winner=nothing, max_spread_ratio::Float64=1.35, max_rms_ratio::Float64=2.0)::Bool
    em = get(r, "edge_match", nothing)
    if !isnothing(em)
        return EdgeMatch.metal_passed(r, Float64(tol_meV))
    end
    rms = get(r, "target_rms_meV", nothing)
    isnothing(rms) && return false
    rms_f = Float64(rms)
    isfinite(rms_f) || return false
    bad_cnt = something(get(r, "unmatched_targets", 0), 0) + ghost_count(r)
    bad_cnt == 0 || return false
    sv = get(r, "m_min_sv", nothing)
    if !isnothing(sv) && Float64(sv) < SUBSPACE_DISCONTINUITY_SV_MIN
        return false
    end
    tol = Float64(tol_meV)
    rms_f <= safety_margin * tol || return false
    mx = get(r, "target_max_meV", nothing)
    if !isnothing(mx) && isfinite(Float64(mx)) && Float64(mx) > max_ratio * tol
        return false
    end
    if !isnothing(ref_winner)
        sp_ref = get(ref_winner, "spread_mean", nothing)
        sp_new = get(r, "spread_mean", nothing)
        if sp_ref isa Real && sp_new isa Real && isfinite(Float64(sp_ref)) && Float64(sp_ref) > 0.0 && isfinite(Float64(sp_new))
            Float64(sp_new) <= max_spread_ratio * Float64(sp_ref) || return false
        end
        rms_ref = get(ref_winner, "target_rms_meV", nothing)
        if rms_ref isa Real && isfinite(Float64(rms_ref))
            rms_f <= max(0.5, max_rms_ratio * max(0.25, Float64(rms_ref))) || return false
        end
    end
    return true
end

"""Pick the best candidate. When `tol_meV` is given and feasible candidates exist
(zero ghost/unmatched states, continuous subspace, RMS <= tol_meV), minimize `num_wann`
(breaking ties by lowest RMS). Rejected compression trials are never re-selected.
Otherwise rank by fewest defects, subspace continuity, lowest RMS, then smaller `num_wann`."""
function choose_candidate(results; tol_meV=nothing, purpose::AbstractString="full_window",
                          Q_query::Union{Nothing,Real}=nothing, preferred_winner=nothing)
    ok = filter(r -> !isnothing(get(r, "target_rms_meV", nothing)) &&
                     !(get(r, "compression_trial", false) == true && get(r, "compression_accepted", false) != true),
                results)
    isempty(ok) && return nothing
    # Metal windows (E_F inside, edge-buffered metrics present on every candidate): task-36/111 rule
    if all(r -> !isnothing(get(r, "edge_match", nothing)), ok)
        tol_m = something(tol_meV, get(first(ok)["edge_match"], "tol_meV", nothing), 10.0)
        return EdgeMatch.choose_metal(ok, Float64(tol_m); purpose=purpose, Q_query=Q_query, preferred_winner=preferred_winner)
    end
    function discont(r)
        sv = get(r, "m_min_sv", nothing)
        return (!isnothing(sv) && Float64(sv) < SUBSPACE_DISCONTINUITY_SV_MIN) ? 1 : 0
    end
    bad_count(r) = something(get(r, "unmatched_targets", 0), 0) + ghost_count(r)
    if !isnothing(tol_meV)
        tol = Float64(tol_meV)
        feasible = filter(r -> bad_count(r) == 0 && discont(r) == 0 && Float64(r["target_rms_meV"]) <= tol, ok)
        isempty(feasible) || return argmin(r -> (Int(r["num_wann"]), Float64(r["target_rms_meV"])), feasible)
    end
    key(r) = (bad_count(r) > 0 ? 1 : 0,
              discont(r),
              bad_count(r),
              r["target_rms_meV"],
              r["num_wann"])
    return argmin(key, ok)
end

ghost_count(m) = something(get(m, "excess_window_states", nothing), 0) +
                 something(get(m, "unmatched_inside_target_span", nothing), 0)

"""Physical acceptance from metrics. Returns (status, reasons)."""
function judge_quality(metrics, params)
    em = get(metrics, "edge_match", nothing)
    if !isnothing(em)
        # Metal window: small crossings of the window edge are allowed; true in-window defects are not
        reasons_m = String[]
        tol_m = Float64(params["tolerance_meV"])
        em["rms_meV"] > tol_m && push!(reasons_m, "edge-matched RMS $(round(em["rms_meV"]; sigdigits=4)) meV > tolerance $(tol_m) meV")
        em["true_missing"] > 0 && push!(reasons_m, "$(em["true_missing"]) true missing in-window states")
        em["true_spurious"] > 0 && push!(reasons_m, "$(em["true_spurious"]) true spurious in-window states")
        return isempty(reasons_m) ? "passed" : "failed", reasons_m
    end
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
function check_files(dir; required=REQUIRED_FILES)
    missing = [f for f in required if !(isfile(joinpath(dir, f)) && filesize(joinpath(dir, f)) > 0)]
    return isempty(missing) ? "complete" : "incomplete", missing
end

function classify_error_code(status, err)
    status == "passed" && return "OK"
    status == "quality_failed" && return "ERR_QUALITY_FAILED"
    status == "files_incomplete" && return "ERR_FILES_INCOMPLETE"
    msg = isnothing(err) ? "" : string(err)
    for tag in ("ERR_NON_HERMITIAN", "ERR_S_NOT_PD", "ERR_INPUT_FORMAT", "ERR_LEGACY_FORMAT", "ERR_INPUT_INVALID", "ERR_DOCK_UNAVAILABLE", "ERR_MISSING_PHYSICS_INPUTS", "ERR_INCONSISTENT_PHYSICS_INPUTS", "ERR_SYMMETRY_BROKEN", "ERR_NO_DEFECT_STATES", "ERR_INCREMENTAL_REF", "ERR_DISTRIBUTED_SOLVE")
        occursin(tag, msg) && return tag
    end
    occursin("Missing configuration", msg) && return "ERR_CONFIG_MISSING"
    occursin("Empty target window", msg) && return "ERR_EMPTY_WINDOW"
    occursin("Specify target_count", msg) && return "ERR_USAGE"
    occursin("ERR_BACKEND_UNAVAILABLE", msg) && return "ERR_BACKEND_UNAVAILABLE"
    occursin("[ERR_USAGE]", msg) && return "ERR_USAGE"
    return "ERR_RUNTIME"
end

"""Diagnose likely root causes and actionable next steps when quality acceptance fails."""
function diagnose_quality_failure(report, params)
    diag = String[]
    recs = String[]
    rms = get(report, "target_rms_meV", nothing)
    mx = get(report, "target_max_meV", nothing)
    g = ghost_count(report)
    if g > get(params, "max_ghost_states", 0)
        push!(diag, "Spurious ghost states ($g) entered the target energy window/span.")
        push!(recs, "Tighten the target window away from strongly entangled bands, or increase num_wann/outer num_band.")
    end
    if haskey(report, "cross_gap_occ_warning")
        push!(diag, "Occupied band count #(E < Ef) varies across training k-points, causing Fourier interpolation to pull bands across the gap.")
        push!(recs, "Model isolated valence and defect/conduction manifolds separately, or expand the window to enclose the full isolated valence cluster.")
    end
    stages = get(report, "convergence_stages", nothing)
    if stages isa AbstractDict
        unconv = String[]
        for st_name in ("subspace_opt", "pre_mlwf", "post_mlwf")
            st = get(stages, st_name, nothing)
            if st isa AbstractDict && get(st, "performed", false) == true && get(st, "converged", true) == false
                sr = get(st, "stop_reason", "unknown")
                gn = get(st, "projected_gradient_inf", nothing)
                gtxt = isnothing(gn) ? "" : " (grad_inf=$(round(Float64(gn); sigdigits=2)))"
                push!(unconv, "$st_name hit $sr$gtxt")
            end
        end
        if !isempty(unconv)
            push!(diag, "Optimization did not reach convergence: $(join(unconv, "; ")).")
            push!(recs, "Increase subspace_opt_iters/subspace_opt_seconds or mlwf_iterations, or switch optimizer to lbfgs.")
        end
    end
    if !isnothing(rms) && !isnothing(mx) && rms > 0 && (mx / rms) >= 5.0 && mx >= 30.0
        push!(diag, "Error is highly localized (Max=$(round(mx; sigdigits=4)) meV, Max/RMS=$(round(mx / rms; sigdigits=3))x), indicating a specific entangled/hybridized band lacks an atomic orbital shell.")
        push!(recs, "Lower the upper target cutoff to exclude high-energy free-electron/conduction entanglement, or increase num_wann and outer num_band.")
    end
    nw = get(report, "num_wann", nothing)
    nb = get(params, "num_band", nothing)
    if !isnothing(nw) && !isnothing(nb) && nw >= nb - 2
        push!(diag, "Wannier dimension (num_wann=$nw) is tight against active outer bands (num_band=$nb), leaving insufficient disentanglement room.")
        push!(recs, "Increase num_band in config to provide more outer bands above num_wann.")
    end
    ctrl = get(report, "controller", nothing)
    if ctrl isa AbstractDict
        res = get(ctrl, "results", nothing)
        if res isa AbstractVector
            ref_r = filter(r -> startswith(string(get(r, "phase", "")), "refined_kmesh") && !isnothing(get(r, "target_rms_meV", nothing)), res)
            base_r = filter(r -> !startswith(string(get(r, "phase", "")), "refined_kmesh") && !isnothing(get(r, "target_rms_meV", nothing)), res)
            if !isempty(ref_r) && !isempty(base_r)
                b_rms = minimum(r -> Float64(r["target_rms_meV"]), base_r)
                f_rms = minimum(r -> Float64(r["target_rms_meV"]), ref_r)
                if f_rms < 0.85 * b_rms
                    push!(diag, "Interpolation error is still decreasing with finer k-mesh ($(round(b_rms; sigdigits=4)) -> $(round(f_rms; sigdigits=4)) meV).")
                    push!(recs, "Test a denser explicit --kmesh to converge Fourier interpolation.")
                end
            end
        end
    end
    if isempty(diag)
        push!(diag, "Wannier subspace spread/interpolation accuracy did not reach the $(get(params, "tolerance_meV", DEFAULTS["tolerance_meV"])) meV threshold under automatic settings.")
        push!(recs, "Try refining --kmesh, adjusting --target bounds to avoid band-crossing cuts, or setting explicit num_wann_candidates.")
    end
    return diag, unique(recs)
end

function finalize!(report, dir, params; error=nothing, policy_cfg=nothing,
                   external_cache_dir=nothing, explicit_export_w90::Bool=false)
    req_files = haskey(report, "required_files") ? Tuple(String.(report["required_files"])) : REQUIRED_FILES
    files, missing = check_files(dir; required=req_files)
    report["files"] = Dict("status" => files, "missing" => missing, "required" => collect(req_files))
    exec_mode = String(get(report, "execution_mode", "wannier"))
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
    elseif exec_mode in ("primitive-unfold", "defect-extract") && haskey(report, "mode_quality")
        report["process"] = Dict("status" => "completed")
        mq = report["mode_quality"]
        q = String(get(mq, "status", "passed"))
        report["quality"] = mq
        report["status"] = q == "passed" ? "passed" : "quality_failed"
        rc = q == "passed" ? EXIT_PASSED : EXIT_QUALITY_FAILED
    elseif String(get(report, "validation_mode", "")) == "unsupervised" && haskey(report, "unsupervised_gate")
        report["process"] = Dict("status" => "completed")
        ug = report["unsupervised_gate"]
        passed_ug = Bool(get(ug, "passed", false))
        report["quality"] = Dict{String,Any}(
            "status" => passed_ug ? "passed" : "failed",
            "mode" => "unsupervised_internal_gate",
            "reasons" => get(ug, "reasons", String[]),
        )
        report["status"] = passed_ug ? "passed" : "quality_failed"
        rc = passed_ug ? EXIT_PASSED : EXIT_QUALITY_FAILED
    else
        report["process"] = Dict("status" => "completed")
        q, reasons = judge_quality(report, params)
        qdict = Dict{String,Any}("status" => q, "reasons" => reasons,
            "tolerance_meV" => params["tolerance_meV"], "max_ghost_states" => params["max_ghost_states"])
        if q != "passed"
            diag, recs = diagnose_quality_failure(report, params)
            qdict["diagnosis"] = diag
            qdict["recommendations"] = recs
        end
        report["quality"] = qdict
        report["status"] = q == "passed" ? "passed" : "quality_failed"
        rc = q == "passed" ? EXIT_PASSED : EXIT_QUALITY_FAILED
    end
    report["error_code"] = classify_error_code(report["status"], error)
    isnothing(params) || (report["tolerance_meV"] = params["tolerance_meV"])
    report["exit_code"] = rc
    if !isnothing(policy_cfg)
        report["output_policy"] = output_policy_to_dict(policy_cfg)
        du = apply_output_policy!(dir, policy_cfg, report;
                                  external_cache_dir=external_cache_dir,
                                  explicit_export_w90=explicit_export_w90)
        report["disk_usage"] = du
    else
        report["disk_usage"] = measure_disk_usage(dir; external_cache_dir=external_cache_dir)
    end
    report_path = joinpath(dir, "report.json")
    open(f -> JSON.print(f, report, 2), report_path, "w")
    # Update total_bytes / file_count / metrics_and_reports to include report.json's own size cleanly
    final_du = measure_disk_usage(dir; external_cache_dir=external_cache_dir)
    if haskey(report, "disk_usage") && report["disk_usage"] isa AbstractDict
        reclaimed_b = Int64(get(report["disk_usage"], "reclaimed_bytes", 0))
        before_b = Int64(final_du["total_bytes"]) + reclaimed_b
        pruned_cnt = get(report["disk_usage"], "pruned_files_count", 0)
        final_du["before_cleanup_bytes"] = before_b
        final_du["before_cleanup_mb"] = round(Float64(before_b) / (1024.0 * 1024.0); digits=4)
        final_du["reclaimed_bytes"] = reclaimed_b
        final_du["reclaimed_mb"] = round(Float64(reclaimed_b) / (1024.0 * 1024.0); digits=4)
        final_du["reclaimed_ratio"] = before_b > 0 ? round(Float64(reclaimed_b) / Float64(before_b); digits=4) : 0.0
        final_du["pruned_files_count"] = pruned_cnt
    end
    report["disk_usage"] = final_du
    open(f -> JSON.print(f, report, 2), report_path, "w")
    return rc
end

# ==============================================================================
# Deterministic Iteration Budget (Cost-Model-Based Per-Stage Iteration Caps)
# ==============================================================================
# Calibrated on w003 single-node exclusive clean micro-benchmarks:
#   Date:       2026-12-11
#   Commit:     1c55849 (branch agy/iter-budget)
#   Cases:      Cu4Sc2, W, Fe_up, AsB, O2Pb2, hBN (historical 2026-12-11 calibration set)
#   Settings:   JULIA_NUM_THREADS=8, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1,
#               parallel_candidates=false, calibration_fixed_iters=30
#   Filtering:  Exclude first invocation of each underlying solver algorithm per
#               process (!first_alg) to remove JIT compilation overhead.
#   Fitting:    Linear-space non-negative least squares (NNLS); log-residual
#               p90 <= ln(2) = 0.6931 required and passed for all 5 submodels.
#   nb source:  nb_compressed from compress_active_problem for joint fitting
#               (effective_nb for damped_smv); runtime construct() uses
#               effective_nb because compress_active_problem has not run yet.
#
# Submodel calibration summary (all p90 <= 0.6931):
#   damped_smv_pdwf : N=29, p90=0.4165, max=0.5182  (c0*nk*nbvec + c1*nk*nbvec*nb^3)
#   damped_smv_scdm : N=15, p90=0.2176, max=1.4679  (c0*nk*nbvec + c1*nk*nbvec*nb^3)
#   joint           : N=12, p90=0.2381, max=0.2787  (c0*nk*nbvec + c1*nk*nbvec*nb*nw)
#   mlwf_cg         : N=12, p90=0.1498, max=0.2503  (c0*nk*nbvec + c1*nk*nbvec*nw^3)
#   mlwf_lbfgs      : N=52, p90=0.2917, max=0.5270  (c0*nk*nbvec + c1*nk*nbvec*nw^3)
const DETERMINISTIC_BUDGET_CALIBRATION_DATE = "2026-12-11"
const DETERMINISTIC_BUDGET_CALIBRATION_COMMIT = "1c55849"
const DETERMINISTIC_BUDGET_CALIBRATION_CASES = ("Cu4Sc2", "W", "Fe_up", "AsB", "O2Pb2", "hBN")

# Micro-benchmarks are measured under contention-free single-process conditions.
# In production, concurrent candidate construction runs slower per wall-clock second,
# but iteration counts do not change — only wall-clock time stretches (covered by the
# 4x safety timeout). Kept at 1.0 in a single place so budgets stay deterministic.
const DETERMINISTIC_BUDGET_LOAD_FACTOR = 1.0
const DETERMINISTIC_BUDGET_MIN_ITERS = 10
const DETERMINISTIC_BUDGET_SAFETY_FACTOR = 4.0
const DETERMINISTIC_BUDGET_MAX_N_AO = 2048

const DETERMINISTIC_BUDGET_MODELS = Dict{String,NamedTuple{(:c0,:c1,:N,:p90,:max,:form),Tuple{Float64,Float64,Int,Float64,Float64,String}}}(
    "damped_smv_pdwf" => (c0=4.786903e-6, c1=3.527142e-10, N=29, p90=0.4165, max=0.5182, form="c0*nk*nbvec + c1*nk*nbvec*nb^3"),
    "damped_smv_scdm" => (c0=5.997830e-5, c1=5.933971e-10, N=15, p90=0.2176, max=1.4679, form="c0*nk*nbvec + c1*nk*nbvec*nb^3"),
    "joint"           => (c0=0.0,         c1=6.697281e-8,  N=12, p90=0.2381, max=0.2787, form="c0*nk*nbvec + c1*nk*nbvec*nb*nw"),
    "mlwf_cg"         => (c0=1.043447e-5, c1=1.062193e-9,  N=12, p90=0.1498, max=0.2503, form="c0*nk*nbvec + c1*nk*nbvec*nw^3"),
    "mlwf_lbfgs"      => (c0=1.165948e-5, c1=1.446770e-9,  N=52, p90=0.2917, max=0.5270, form="c0*nk*nbvec + c1*nk*nbvec*nw^3"),
)

function deterministic_budget_constants_dict()
    models = Dict{String,Any}()
    for (k, v) in DETERMINISTIC_BUDGET_MODELS
        models[k] = Dict{String,Any}(
            "c0" => v.c0,
            "c1" => v.c1,
            "N" => v.N,
            "p90" => v.p90,
            "max" => v.max,
            "form" => v.form,
        )
    end
    return Dict{String,Any}(
        "calibration_date" => DETERMINISTIC_BUDGET_CALIBRATION_DATE,
        "calibration_commit" => DETERMINISTIC_BUDGET_CALIBRATION_COMMIT,
        "calibration_cases" => collect(DETERMINISTIC_BUDGET_CALIBRATION_CASES),
        "load_factor" => DETERMINISTIC_BUDGET_LOAD_FACTOR,
        "min_iters" => DETERMINISTIC_BUDGET_MIN_ITERS,
        "safety_factor" => DETERMINISTIC_BUDGET_SAFETY_FACTOR,
        "max_n_ao_default" => DETERMINISTIC_BUDGET_MAX_N_AO,
        "runtime_nb_source" => "effective_nb",
        "models" => models,
    )
end

"""Resolve whether deterministic iteration budgeting is enabled.
Defaults to true for n_ao <= 2048 and false for larger supercells, unless explicitly set in `opts`."""
function resolve_deterministic_budget(opts::AbstractDict, n_ao::Int)
    if haskey(opts, "deterministic_budget")
        return Bool(opts["deterministic_budget"])
    end
    return n_ao <= DETERMINISTIC_BUDGET_MAX_N_AO
end

"""Predict wall-clock seconds per iteration and dominant work term for a given cost submodel."""
function budget_t_iter(model::AbstractString, nk::Int, nbvec::Int, nb::Int, nw::Int)
    haskey(DETERMINISTIC_BUDGET_MODELS, model) || throw(ArgumentError("Unknown deterministic budget model: $model"))
    m = DETERMINISTIC_BUDGET_MODELS[String(model)]
    base = Float64(nk) * Float64(nbvec)
    work = if model == "damped_smv_pdwf" || model == "damped_smv_scdm"
        base * Float64(nb)^3
    elseif model == "joint"
        base * Float64(nb) * Float64(nw)
    elseif model == "mlwf_cg" || model == "mlwf_lbfgs"
        base * Float64(nw)^3
    else
        throw(ArgumentError("Unknown deterministic budget model: $model"))
    end
    t_iter = m.c0 * base + m.c1 * work
    return t_iter, work
end

"""Compute deterministic iteration cap and 4x safety timeout for one optimization stage."""
function compute_stage_iters_cap(model::AbstractString, seconds_nominal::Float64, iters_configured::Int,
                                 nk::Int, nbvec::Int, nb::Int, nw::Int;
                                 load_factor::Float64=DETERMINISTIC_BUDGET_LOAD_FACTOR,
                                 min_iters::Int=DETERMINISTIC_BUDGET_MIN_ITERS,
                                 safety_factor::Float64=DETERMINISTIC_BUDGET_SAFETY_FACTOR)
    t_iter, work = budget_t_iter(model, nk, nbvec, nb, nw)
    safety_sec = isfinite(seconds_nominal) ? (seconds_nominal * safety_factor) : Inf
    if iters_configured <= 0
        return (model=String(model), work=work, t_iter_model=t_iter,
                seconds_nominal=seconds_nominal, safety_seconds=safety_sec,
                iters_configured=iters_configured, iters_cap=0)
    end
    lo = min(min_iters, iters_configured)
    raw = (isfinite(seconds_nominal) && seconds_nominal > 0.0 && t_iter > 0.0) ?
          floor(Int, seconds_nominal * load_factor / t_iter) : iters_configured
    iters_cap = clamp(raw, lo, iters_configured)
    return (model=String(model), work=work, t_iter_model=t_iter,
            seconds_nominal=seconds_nominal, safety_seconds=safety_sec,
            iters_configured=iters_configured, iters_cap=iters_cap)
end

"""Calibration-only switch: pin every optimization stage to `N` fixed iterations,
infinite wall-clock limit, and disable convergence early stopping."""
function apply_calibration_fixed_iters!(c::Dict{String,Any}, opts::AbstractDict)
    cal = get(opts, "calibration_fixed_iters", get(c, "calibration_fixed_iters", nothing))
    (isnothing(cal) || cal === false) && return false
    n = Int(cal)
    n > 0 || throw(ArgumentError("calibration_fixed_iters must be a positive integer, got $cal"))
    c["subspace_opt_iters"] = n
    c["subspace_opt_seconds"] = Inf
    c["subspace_opt_warmstart_iters"] = n
    c["subspace_opt_warmstart_seconds"] = Inf
    c["pre_joint_smv_iters"] = n
    c["pre_joint_smv_seconds"] = Inf
    c["mlwf_iterations"] = n
    c["mlwf_seconds"] = Inf
    c["subspace_opt_post_mlwf_iters"] = n
    c["subspace_opt_post_mlwf_seconds"] = Inf
    c["calibration_disable_early_stop"] = true
    c["calibration_fixed_iters"] = n
    return true
end

function _stage_budget_entry(st)
    return Dict{String,Any}(
        "model" => st.model,
        "work" => st.work,
        "t_iter_model" => st.t_iter_model,
        "seconds_nominal" => st.seconds_nominal,
        "safety_seconds" => st.safety_seconds,
        "iters_configured" => st.iters_configured,
        "iters_cap" => st.iters_cap,
        "hit_fallback" => false,
    )
end

"""Translate nominal wall-clock stage budgets in `c` into deterministic iteration caps
plus 4x safety timeouts. Leaves `c` completely untouched when deterministic budgeting
is disabled (explicitly `deterministic_budget = false` or default off for `n_ao > 2048`)."""
function apply_deterministic_budget!(c::Dict{String,Any}, opts::AbstractDict,
                                     n_ao::Int, nk::Int, nbvec::Int, nb::Int, nw::Int)
    if !resolve_deterministic_budget(opts, n_ao)
        return Dict{String,Any}(
            "mode" => "wall_clock",
            "enabled" => false,
            "any_fallback_hit" => false,
            "stages" => Dict{String,Any}(),
        )
    end

    stages = Dict{String,Any}()
    sub_mode = String(get(c, "subspace_opt_mode", "none"))
    init_method = String(get(c, "init_method", "scdm"))
    mlwf_opt = String(get(c, "mlwf_optimizer", "cg"))
    mlwf_model = (mlwf_opt == "cg") ? "mlwf_cg" : "mlwf_lbfgs"

    # Snapshot nominal subspace_opt values before mutating them (used as fallback defaults
    # for pre_joint_smv and split_joint_manifold warmstart).
    nom_sub_iters = Int(get(c, "subspace_opt_iters", 1500))
    nom_sub_sec = Float64(get(c, "subspace_opt_seconds", 180.0))

    if get(c, "pre_joint_smv", false) == true
        pj_iters_cfg = Int(get(c, "pre_joint_smv_iters", nom_sub_iters))
        pj_sec_nom = Float64(get(c, "pre_joint_smv_seconds", nom_sub_sec))
        st = compute_stage_iters_cap("damped_smv_scdm", pj_sec_nom, pj_iters_cfg, nk, nbvec, nb, nw)
        c["pre_joint_smv_iters"] = st.iters_cap
        c["pre_joint_smv_seconds"] = st.safety_seconds
        stages["pre_joint_smv"] = _stage_budget_entry(st)
    end

    if get(c, "use_MLWF", false) == true
        mlwf_iters_cfg = Int(get(c, "mlwf_iterations", 12000))
        mlwf_sec_nom = Float64(get(c, "mlwf_seconds", Inf))
        st = compute_stage_iters_cap(mlwf_model, mlwf_sec_nom, mlwf_iters_cfg, nk, nbvec, nb, nw)
        c["mlwf_iterations"] = st.iters_cap
        c["mlwf_seconds"] = st.safety_seconds
        stages["pre_mlwf"] = _stage_budget_entry(st)
    end

    if sub_mode != "none"
        sub_model = if sub_mode == "damped_smv"
            (init_method in ("pdwf", "pdwf_seed")) ? "damped_smv_pdwf" : "damped_smv_scdm"
        else
            "joint"
        end
        st = compute_stage_iters_cap(sub_model, nom_sub_sec, nom_sub_iters, nk, nbvec, nb, nw)
        c["subspace_opt_iters"] = st.iters_cap
        c["subspace_opt_seconds"] = st.safety_seconds
        stages["subspace_opt"] = _stage_budget_entry(st)

        if sub_mode == "split_joint_manifold" && String(get(c, "spread_form", "log")) == "log"
            warm_iters_cfg = Int(get(c, "subspace_opt_warmstart_iters", 50))
            warm_sec_nom = Float64(get(c, "subspace_opt_warmstart_seconds", min(nom_sub_sec * 0.25, 30.0)))
            st_w = compute_stage_iters_cap("joint", warm_sec_nom, warm_iters_cfg, nk, nbvec, nb, nw)
            c["subspace_opt_warmstart_iters"] = st_w.iters_cap
            c["subspace_opt_warmstart_seconds"] = st_w.safety_seconds
            stages["subspace_opt_warmstart"] = _stage_budget_entry(st_w)
        end

        if sub_mode in ("joint_manifold", "split_joint_manifold", "tail_joint_manifold") && get(c, "subspace_opt_post_mlwf", true) == true
            post_iters_cfg = Int(get(c, "subspace_opt_post_mlwf_iters", 5000))
            post_sec_nom = Float64(get(c, "subspace_opt_post_mlwf_seconds", 1800.0))
            st_p = compute_stage_iters_cap(mlwf_model, post_sec_nom, post_iters_cfg, nk, nbvec, nb, nw)
            c["subspace_opt_post_mlwf_iters"] = st_p.iters_cap
            c["subspace_opt_post_mlwf_seconds"] = st_p.safety_seconds
            stages["post_mlwf"] = _stage_budget_entry(st_p)
        end
    end

    return Dict{String,Any}(
        "mode" => "deterministic",
        "enabled" => true,
        "load_factor" => DETERMINISTIC_BUDGET_LOAD_FACTOR,
        "safety_factor" => DETERMINISTIC_BUDGET_SAFETY_FACTOR,
        "nb_source" => "effective_nb",
        "nk" => nk,
        "nbvec" => nbvec,
        "nb" => nb,
        "nw" => nw,
        "any_fallback_hit" => false,
        "stages" => stages,
    )
end

"""Inspect `convergence_stages` after a candidate run, mark any stage that hit its 4x
wall-clock safety timeout (`stop_reason == \"time_limit\"`), and return warning strings."""
function finalize_iteration_budget!(budget_plan::Dict{String,Any}, convergence_stages::AbstractDict)
    warnings = String[]
    get(budget_plan, "enabled", false) == true || return warnings
    stages = get(budget_plan, "stages", Dict{String,Any}())
    any_hit = false
    for (st_name, entry) in stages
        stop_reason = if st_name == "subspace_opt_warmstart"
            so = get(convergence_stages, "subspace_opt", nothing)
            so isa AbstractDict ? get(so, "warmstart_stop_reason", nothing) : nothing
        else
            st_info = get(convergence_stages, st_name, nothing)
            st_info isa AbstractDict ? get(st_info, "stop_reason", nothing) : nothing
        end
        hit = (stop_reason == "time_limit")
        entry["hit_fallback"] = hit
        if hit
            any_hit = true
            push!(warnings, "Deterministic budget safety timeout (4x=$(round(Float64(entry["safety_seconds"]); digits=1))s) hit in stage $(st_name) (model=$(entry["model"]), iters_cap=$(entry["iters_cap"])).")
        end
    end
    budget_plan["any_fallback_hit"] = any_hit
    return warnings
end

# ==============================================================================
# Configurable Output Retention Policy (minimal | research [default] | debug)
# and Per-Run Disk Usage Accounting
# ==============================================================================

const CANDIDATE_LARGE_FILES = Set([
    "W_AO.h5", "H_k_wann.h5", "U_optimized.h5",
    "wannier90_hr.dat", "wannier90_mdr_hr.dat", "wannier90_tb.dat", "wannier_hr.dat",
    "wannier90_centres.xyz", "wannier90.spn", "wannier90_spin.npz",
    "reference.json",
])
const CANDIDATE_LARGE_EXTS = (".h5", ".hdf5", ".npz", ".mmn", ".amn", ".eig", ".chk", ".spn", ".wout")
const WINNER_REDUNDANT_MINIMAL_FILES = (
    "W_AO.h5", "H_k_wann.h5", "U_optimized.h5",
    "reference_selection.json", "metrics_selection.json", "disentangle-report.json",
)

"""Resolve effective output retention policy (`minimal`, `research`, or `debug`) and
cache/temp retention flags. Precedence: CLI flags > TOML config > policy defaults.
Not counted as manual solver parameters."""
function resolve_output_policy(opts::AbstractDict=Dict{String,Any}();
                               cli_policy::Union{Nothing,AbstractString}=nothing,
                               cli_keep_cache::Union{Nothing,Bool}=nothing,
                               cli_keep_temp::Union{Nothing,Bool}=nothing,
                               cli_save_w_ao::Union{Nothing,Bool}=nothing)
    raw_pol = if !isnothing(cli_policy)
        lowercase(strip(String(cli_policy)))
    elseif haskey(opts, "output_policy")
        lowercase(strip(String(opts["output_policy"])))
    else
        DEFAULT_OUTPUT_POLICY
    end
    raw_pol in OUTPUT_POLICIES ||
        error("[ERR_USAGE] Invalid output_policy '$raw_pol'; expected minimal, research, or debug")

    pol_source = !isnothing(cli_policy) ? "cli" : (haskey(opts, "output_policy") ? "config" : "default")

    keep_winner_matrices = (raw_pol != "minimal")
    keep_candidate_matrices = (raw_pol == "debug")
    keep_candidate_metadata = (raw_pol != "minimal")
    failed_diag_level = raw_pol == "minimal" ? "summary" : (raw_pol == "research" ? "detailed" : "full")
    keep_cache_default = (raw_pol == "debug")
    keep_temp_default = false
    keep_external_export = (raw_pol != "minimal")

    function _resolve_bool_opt(cli_v, key, def_v)
        if !isnothing(cli_v)
            return Bool(cli_v), "cli"
        elseif haskey(opts, key)
            v = opts[key]
            v isa Bool || error("[ERR_USAGE] $key must be a boolean (true/false)")
            return Bool(v), "config"
        else
            return def_v, "policy_default"
        end
    end

    keep_cache, keep_cache_src = _resolve_bool_opt(cli_keep_cache, "keep_cache", keep_cache_default)
    keep_temp, keep_temp_src = _resolve_bool_opt(cli_keep_temp, "keep_temp", keep_temp_default)
    save_w_ao_default = (raw_pol == "debug")
    save_w_ao, save_w_ao_src = _resolve_bool_opt(cli_save_w_ao, "save_w_ao", save_w_ao_default)

    return (
        policy=raw_pol,
        policy_source=pol_source,
        keep_winner_matrices=keep_winner_matrices,
        keep_candidate_matrices=keep_candidate_matrices,
        keep_candidate_metadata=keep_candidate_metadata,
        failed_diagnostics_level=failed_diag_level,
        keep_cache=keep_cache,
        keep_cache_source=keep_cache_src,
        keep_temp=keep_temp,
        keep_temp_source=keep_temp_src,
        keep_external_export=keep_external_export,
        save_w_ao=save_w_ao,
        save_w_ao_source=save_w_ao_src,
    )
end

function output_policy_to_dict(p)
    return Dict{String,Any}(
        "policy" => p.policy,
        "policy_source" => p.policy_source,
        "keep_winner_matrices" => p.keep_winner_matrices,
        "keep_candidate_matrices" => p.keep_candidate_matrices,
        "keep_candidate_metadata" => p.keep_candidate_metadata,
        "failed_diagnostics_level" => p.failed_diagnostics_level,
        "keep_cache" => p.keep_cache,
        "keep_cache_source" => p.keep_cache_source,
        "keep_temp" => p.keep_temp,
        "keep_temp_source" => p.keep_temp_source,
        "keep_external_export" => p.keep_external_export,
        "save_w_ao" => hasproperty(p, :save_w_ao) ? p.save_w_ao : (p.policy == "debug"),
        "save_w_ao_source" => hasproperty(p, :save_w_ao_source) ? p.save_w_ao_source : "policy_default",
        "candidate_summary_file" => "candidates_summary.json",
    )
end

"""Best-effort software version and git commit capture for run provenance."""
function detect_software_version(root_dir::AbstractString)
    commit = nothing
    branch = nothing
    dirty = nothing
    try
        commit = strip(read(Cmd(`git -C $root_dir rev-parse --short=12 HEAD`; ignorestatus=false), String))
        branch = strip(read(Cmd(`git -C $root_dir rev-parse --abbrev-ref HEAD`; ignorestatus=false), String))
        st = strip(read(Cmd(`git -C $root_dir status --porcelain`; ignorestatus=false), String))
        dirty = !isempty(st)
    catch
    end
    return Dict{String,Any}(
        "autowannier_version" => AUTOWANNIER_VERSION,
        "runtime" => "julia-$(VERSION)",
        "git_commit" => commit,
        "git_branch" => branch,
        "git_dirty" => dirty,
    )
end

function _is_candidate_large_file(name::AbstractString)
    name in CANDIDATE_LARGE_FILES && return true
    low = lowercase(name)
    return any(ext -> endswith(low, ext), CANDIDATE_LARGE_EXTS)
end

function _classify_output_file(rel_path::AbstractString)
    norm = replace(String(rel_path), '\\' => '/')
    parts = split(norm, '/')
    top = first(parts)
    base = last(parts)
    if top == "candidates"
        return _is_candidate_large_file(base) ? "candidate_matrices" : "candidate_metadata"
    elseif top == "wannier90" || top == "external"
        return "external_export"
    elseif top == "exact_pao" || top == "cache"
        return "local_cache"
    elseif top == "temp" || startswith(top, "jl_")
        return "temp_files"
    elseif base in ("wannier90_hr.dat", "wannier90_tb.dat", "wannier90_centres.xyz",
                    "wannier90_spin.npz", "wannier90.spn", "W_AO.h5", "H_k_wann.h5", "U_optimized.h5")
        return "final_model"
    elseif endswith(lowercase(base), ".json") || endswith(lowercase(base), ".md") ||
           endswith(lowercase(base), ".jsonl") || endswith(lowercase(base), ".csv")
        return "metrics_and_reports"
    else
        return "other"
    end
end

function _dir_bytes_and_count(root::AbstractString)
    isdir(root) || return Int64(0), 0
    total = Int64(0)
    cnt = 0
    for (r, _, files) in walkdir(root; follow_symlinks=false)
        for f in files
            p = joinpath(r, f)
            if isfile(p) && !islink(p)
                total += Int64(filesize(p))
                cnt += 1
            end
        end
    end
    return total, cnt
end

"""Recursively measure disk usage under `dir`, broken down by artifact category and largest files."""
function measure_disk_usage(dir::AbstractString; external_cache_dir::Union{Nothing,AbstractString}=nothing)
    cats = Dict{String,Int64}(
        "final_model" => 0,
        "metrics_and_reports" => 0,
        "candidate_metadata" => 0,
        "candidate_matrices" => 0,
        "external_export" => 0,
        "local_cache" => 0,
        "temp_files" => 0,
        "other" => 0,
    )
    file_entries = Tuple{String,Int64}[]
    total = Int64(0)
    if isdir(dir)
        for (r, _, files) in walkdir(dir; follow_symlinks=false)
            for f in files
                p = joinpath(r, f)
                (isfile(p) && !islink(p)) || continue
                sz = Int64(filesize(p))
                rel = replace(relpath(p, dir), '\\' => '/')
                cat = _classify_output_file(rel)
                cats[cat] = get(cats, cat, Int64(0)) + sz
                total += sz
                push!(file_entries, (rel, sz))
            end
        end
    end
    sort!(file_entries; by=x -> -x[2])
    top_n = min(10, length(file_entries))
    largest = [Dict{String,Any}(
        "path" => file_entries[i][1],
        "bytes" => file_entries[i][2],
        "mb" => round(Float64(file_entries[i][2]) / (1024.0 * 1024.0); digits=4),
    ) for i in 1:top_n]
    cats_mb = Dict{String,Float64}(k => round(Float64(v) / (1024.0 * 1024.0); digits=4) for (k, v) in cats)
    out = Dict{String,Any}(
        "total_bytes" => total,
        "total_mb" => round(Float64(total) / (1024.0 * 1024.0); digits=4),
        "file_count" => length(file_entries),
        "by_category_bytes" => cats,
        "by_category_mb" => cats_mb,
        "largest_files" => largest,
    )
    if !isnothing(external_cache_dir) && isdir(external_cache_dir)
        abs_out = rstrip(abspath(dir), '/')
        abs_ext = rstrip(abspath(external_cache_dir), '/')
        if abs_ext != abs_out && !startswith(abs_ext, abs_out * "/")
            ext_b, ext_n = _dir_bytes_and_count(abs_ext)
            out["external_cache_dir"] = abs_ext
            out["external_cache_bytes"] = ext_b
            out["external_cache_mb"] = round(Float64(ext_b) / (1024.0 * 1024.0); digits=4)
            out["external_cache_file_count"] = ext_n
        end
    end
    return out
end

function _extract_candidate_params(cfg::AbstractDict)
    keys_keep = ("kmesh", "num_band", "num_wann", "scdm_entanglement", "scdm_basis", "scdm_mu",
                 "scdm_sigma", "scdm_frozen", "init_method", "subspace_opt_mode",
                 "subspace_opt_optimizer", "subspace_opt_iters", "spread_form", "overlap_mode",
                 "use_MLWF", "mlwf_iterations", "target_policy")
    out = Dict{String,Any}()
    for k in keys_keep
        haskey(cfg, k) && (out[k] = cfg[k])
    end
    return out
end

"""Build structured `candidates_summary.json` capturing per-candidate parameters, metrics,
selection rationale, and failed-candidate diagnostics according to `policy_cfg`."""
function build_candidates_summary(results::AbstractVector,
                                  failed_candidates::AbstractVector,
                                  chosen_idx::Union{Nothing,Int},
                                  params,
                                  policy_cfg;
                                  cand_cfgs::AbstractVector=Any[],
                                  cand_ids::AbstractVector=String[])
    diag_lvl = policy_cfg.failed_diagnostics_level
    entries = Dict{String,Any}[]
    n_qual_failed = 0
    for (idx, r) in enumerate(results)
        is_sel = (!isnothing(chosen_idx) && idx == chosen_idx)
        cid = idx <= length(cand_ids) ? String(cand_ids[idx]) :
              string(get(r, "candidate_id", "$(get(r, "phase", "default"))-nw-$(get(r, "num_wann", 0))"))
        q_status, q_reasons = isnothing(params) ? ("not_evaluated", String[]) : judge_quality(r, params)
        q_status == "failed" && (n_qual_failed += 1)
        g_cnt = ghost_count(r)
        unm = something(get(r, "unmatched_targets", 0), 0)
        entry = Dict{String,Any}(
            "candidate_id" => cid,
            "index" => idx,
            "phase" => get(r, "phase", "default"),
            "num_wann" => get(r, "num_wann", nothing),
            "kmesh" => get(r, "kmesh", nothing),
            "outer_nb" => get(r, "outer_nb", get(r, "effective_nb", nothing)),
            "selected" => is_sel,
            "quality_status" => q_status,
            "quality_reasons" => q_reasons,
            "target_rms_meV" => get(r, "target_rms_meV", nothing),
            "target_max_meV" => get(r, "target_max_meV", nothing),
            "ghost_count" => g_cnt,
            "unmatched_targets" => unm,
            "Omega" => get(r, "Omega", nothing),
            "spread_mean" => get(r, "spread_mean", nothing),
            "spread_max" => get(r, "spread_max", nothing),
            "large_matrices_retained" => (is_sel ? policy_cfg.keep_winner_matrices : policy_cfg.keep_candidate_matrices),
        )
        if idx <= length(cand_cfgs) && cand_cfgs[idx] isa AbstractDict
            entry["parameters"] = _extract_candidate_params(cand_cfgs[idx])
        end
        if q_status == "failed" && !isnothing(params)
            if diag_lvl == "summary"
                entry["failure_summary"] = isempty(q_reasons) ? "quality acceptance failed" : join(q_reasons, "; ")
            else
                diag, recs = diagnose_quality_failure(r, params)
                entry["failure_diagnostics"] = Dict{String,Any}(
                    "reasons" => q_reasons,
                    "diagnosis" => diag,
                    "recommendations" => recs,
                )
            end
        end
        push!(entries, entry)
    end

    # Rank candidates by selection key (unmatched + ghosts, target_rms_meV, num_wann)
    rank_key(e) = (
        isnothing(e["target_rms_meV"]) ? 1 : 0,
        something(e["unmatched_targets"], 0) + something(e["ghost_count"], 0),
        isnothing(e["target_rms_meV"]) ? Inf : Float64(e["target_rms_meV"]),
        something(e["num_wann"], typemax(Int)),
    )
    ranked = sort(collect(1:length(entries)); by=i -> rank_key(entries[i]))
    for (rk, i) in enumerate(ranked)
        entries[i]["selection_rank"] = rk
    end

    rationale = if isnothing(chosen_idx) || isempty(entries)
        "No valid candidate succeeded."
    else
        w = entries[chosen_idx]
        w_pen = something(w["unmatched_targets"], 0) + something(w["ghost_count"], 0)
        w_rms = isnothing(w["target_rms_meV"]) ? "N/A" : string(round(Float64(w["target_rms_meV"]); digits=4))
        base_msg = "Selected '$(w["candidate_id"])' (phase=$(w["phase"]), nw=$(w["num_wann"]), penalty=$(w_pen), selection_rms=$(w_rms) meV) by lexicographic rule (unmatched+ghosts, target_rms_meV, num_wann)."
        if length(ranked) >= 2
            r2 = entries[ranked[2]]
            r2_pen = something(r2["unmatched_targets"], 0) + something(r2["ghost_count"], 0)
            r2_rms = isnothing(r2["target_rms_meV"]) ? "N/A" : string(round(Float64(r2["target_rms_meV"]); digits=4))
            base_msg * " Runner-up: '$(r2["candidate_id"])' (nw=$(r2["num_wann"]), penalty=$(r2_pen), selection_rms=$(r2_rms) meV)."
        else
            base_msg
        end
    end

    failed_out = Dict{String,Any}[]
    for fc in failed_candidates
        if diag_lvl == "summary"
            push!(failed_out, Dict{String,Any}(
                "candidate_id" => get(fc, "candidate_id", "unknown"),
                "phase" => get(fc, "phase", "default"),
                "num_wann" => get(fc, "num_wann", nothing),
                "error_summary" => first(string(get(fc, "error_message", "unknown error")), 200),
            ))
        elseif diag_lvl == "detailed"
            d_copy = Dict{String,Any}(k => v for (k, v) in fc if k != "backtrace")
            push!(failed_out, d_copy)
        else
            push!(failed_out, Dict{String,Any}(fc))
        end
    end

    chosen_entry = (!isnothing(chosen_idx) && 1 <= chosen_idx <= length(entries)) ? entries[chosen_idx] : nothing
    return Dict{String,Any}(
        "policy" => policy_cfg.policy,
        "selection_rule" => "(unmatched_targets + ghost_count, target_rms_meV, num_wann)",
        "chosen_candidate_id" => isnothing(chosen_entry) ? nothing : chosen_entry["candidate_id"],
        "chosen_phase" => isnothing(chosen_entry) ? nothing : chosen_entry["phase"],
        "chosen_num_wann" => isnothing(chosen_entry) ? nothing : chosen_entry["num_wann"],
        "selection_rationale" => rationale,
        "total_evaluated" => length(entries),
        "total_failed_quality" => n_qual_failed,
        "total_failed_runtime" => length(failed_out),
        "candidates" => entries,
        "failed_candidates" => failed_out,
    )
end

function _prune_empty_dirs!(root::AbstractString)
    isdir(root) || return
    for (r, dirs, files) in walkdir(root; topdown=false, follow_symlinks=false)
        if isempty(readdir(r))
            rm(r; force=true)
        end
    end
end

"""Apply the configured output retention policy to output directory `dir` and return
the exact disk-usage accounting record (including bytes before/after cleanup and reclaimed bytes)."""
function apply_output_policy!(dir::AbstractString, policy_cfg, report::AbstractDict;
                              external_cache_dir::Union{Nothing,AbstractString}=nothing,
                              explicit_export_w90::Bool=false)
    before = measure_disk_usage(dir; external_cache_dir=external_cache_dir)
    pruned = 0

    function _rm_file!(p)
        if isfile(p) || islink(p)
            rm(p; force=true)
            pruned += 1
        end
    end

    function _rm_dir!(p)
        if isdir(p)
            _, n = _dir_bytes_and_count(p)
            rm(p; recursive=true, force=true)
            pruned += n
        end
    end

    # 1. Candidate directory retention
    cand_root = joinpath(dir, "candidates")
    if isdir(cand_root)
        if !policy_cfg.keep_candidate_metadata
            _rm_dir!(cand_root)
        elseif !policy_cfg.keep_candidate_matrices
            for (r, _, files) in walkdir(cand_root; follow_symlinks=false)
                for f in files
                    if _is_candidate_large_file(f)
                        _rm_file!(joinpath(r, f))
                    end
                end
            end
            _prune_empty_dirs!(cand_root)
        end
    end

    # 2. Winner redundant large files & extra reports in `minimal` policy
    #    (REQUIRED_FILES + spin deliverables + scdm_config.json + candidates_summary.json + report.json are ALWAYS kept)
    save_wao_eff = hasproperty(policy_cfg, :save_w_ao) ? policy_cfg.save_w_ao : (policy_cfg.policy == "debug")
    if !save_wao_eff
        _rm_file!(joinpath(dir, "W_AO.h5"))
    end
    if !policy_cfg.keep_winner_matrices
        for fname in WINNER_REDUNDANT_MINIMAL_FILES
            (fname == "W_AO.h5" && save_wao_eff) && continue
            _rm_file!(joinpath(dir, fname))
        end
    end
    if !policy_cfg.keep_external_export && !explicit_export_w90
        _rm_dir!(joinpath(dir, "wannier90"))
    end

    # 3. Output-local reusable cache cleanup (NEVER deletes external AW_EIGEN_CACHE / eigen_cache_dir)
    if !policy_cfg.keep_cache
        for cname in ("exact_pao", "cache")
            _rm_dir!(joinpath(dir, cname))
        end
    end

    # 4. Output-local solver temporary files cleanup
    if !policy_cfg.keep_temp
        _rm_dir!(joinpath(dir, "temp"))
    end

    after = measure_disk_usage(dir; external_cache_dir=external_cache_dir)
    reclaimed = max(Int64(0), before["total_bytes"] - after["total_bytes"])
    after["before_cleanup_bytes"] = before["total_bytes"]
    after["before_cleanup_mb"] = before["total_mb"]
    after["reclaimed_bytes"] = reclaimed
    after["reclaimed_mb"] = round(Float64(reclaimed) / (1024.0 * 1024.0); digits=4)
    after["reclaimed_ratio"] = before["total_bytes"] > 0 ? round(Float64(reclaimed) / Float64(before["total_bytes"]); digits=4) : 0.0
    after["pruned_files_count"] = pruned
    return after
end

end
