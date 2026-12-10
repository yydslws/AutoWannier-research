# Pure decision logic of the few-band CLI: configuration, parameter control and
# the three-state outcome (process exit / files written / physical acceptance).
# Kept free of solver includes so tests/release/fewband_status.jl can load it alone.
module FewbandLib
using TOML, JSON
export parse_cli, load_options, target_spec, resolve_parameters, recommend_large_supercell_defaults!, audit_manual_parameters, recommend_kmesh, refine_kmesh, points_disjoint_from_mesh, holdout_points, holdout_mesh_for, HOLDOUT_SHIFT, recommend_sigma, constant_shift_band_error, num_wann_candidates, choose_candidate, ghost_count, judge_quality, check_files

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

const TARGET_MANUAL_KEYS = (
    "target_window_relative_eV",
    "target_window_eV",
    "target_halfwidth_eV",
    "target_count",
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
    end
    throw(ArgumentError("Invalid --target '$spec'; expected window:a,b, abs-window:a,b, halfwidth:x, count:N, auto, auto:fermi, or auto:valence"))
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
        elseif a == "--kmesh"
            i < n || throw(ArgumentError("Missing value for --kmesh"))
            parts = split(args[i + 1], ",")
            length(parts) == 3 || throw(ArgumentError("--kmesh expects nx,ny,nz"))
            overrides["kmesh"] = [parse(Int, strip(x)) for x in parts]; i += 2
        elseif startswith(a, "--kmesh=")
            parts = split(split(a, "=", limit=2)[2], ",")
            length(parts) == 3 || throw(ArgumentError("--kmesh expects nx,ny,nz"))
            overrides["kmesh"] = [parse(Int, strip(x)) for x in parts]; i += 1
        elseif a == "--spin-channel"
            i < n || throw(ArgumentError("Missing value for --spin-channel"))
            overrides["spin_channel"] = args[i + 1]; i += 2
        elseif startswith(a, "--spin-channel=")
            overrides["spin_channel"] = split(a, "=", limit=2)[2]; i += 1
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
            reference_dft=isnothing(reference_dft) ? nothing : abspath(reference_dft), overrides=overrides)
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
function target_spec(opts; auto_target=false)
    auto = auto_target || get(opts, "auto_target", false) == true
    hw = get(opts, "target_halfwidth_eV", nothing)
    raw_win = get(opts, "target_window_eV", nothing)
    raw_rwin = get(opts, "target_window_relative_eV", nothing)
    has_cnt = haskey(opts, "target_count")
    n_modes = Int(!isnothing(hw)) + Int(!isnothing(raw_win)) + Int(!isnothing(raw_rwin)) + Int(has_cnt)
    n_modes > 1 && error("Choose only one of target_count, target_halfwidth_eV, target_window_eV, or target_window_relative_eV")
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
    if n_modes == 0 && !auto
        error("Specify target_count or target_halfwidth_eV (or target_window_eV / --target window:a,b) (or pass --auto-target)")
    end
    if has_cnt
        nf = opts["target_count"]
        nf isa Integer && iseven(nf) && nf > 0 || error("target_count must be a positive even integer")
    end
    auto_mode = String(get(opts, "auto_target_mode", "smart"))
    auto_mode in ("smart", "fermi", "valence") ||
        error("auto_target_mode must be smart, fermi, or valence")
    return (halfwidth=hw, window=win, rel_window=rel_win, auto=auto && n_modes == 0, auto_mode=auto_mode)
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
    return params
end

"""Choose a physics-based default k-mesh from detected periodic axes, reciprocal lengths |b_i| (1/A), and AO size n."""
function recommend_kmesh(periodic_axes, B::AbstractMatrix{<:Real}, n::Int)
    active = [Bool(periodic_axes[i]) for i in 1:3]
    ndim = count(active)
    ndim == 0 && return [1, 1, 1]
    b_norms = [sqrt(sum(abs2, @view(B[:, i]))) for i in 1:3]
    even_clamp(v, lo, hi) = clamp(2 * cld(Int(v), 2), lo, hi)
    if ndim == 1
        dk = n <= 256 ? 0.16 : 0.30
        lo, hi = n <= 256 ? (8, 16) : (4, 8)
        return [active[i] ? even_clamp(ceil(Int, b_norms[i] / dk), lo, hi) : 1 for i in 1:3]
    elseif ndim == 2
        if n <= 256
            dk = 0.20
            return [active[i] ? even_clamp(ceil(Int, b_norms[i] / dk), 6, 12) : 1 for i in 1:3]
        elseif n <= 2048
            return [active[i] ? 6 : 1 for i in 1:3]
        else
            return [active[i] ? 4 : 1 for i in 1:3]
        end
    else
        if n <= 256
            dk = 0.28
            return [active[i] ? even_clamp(ceil(Int, b_norms[i] / dk), 6, 10) : 1 for i in 1:3]
        elseif n <= 2048
            return [active[i] ? 4 : 1 for i in 1:3]
        else
            return [active[i] ? 2 : 1 for i in 1:3]
        end
    end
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
    even_up(v) = 2 * cld(Int(v), 2)
    for i in 1:3
        active[i] || continue
        cur = Int(mesh[i])
        cur >= cap && continue
        prop = target_dk > 0 ? even_up(ceil(Int, b_norms[i] / target_dk)) : (cur + 2)
        next_mesh[i] = clamp(max(cur + 2, prop), cur, cap)
    end
    next_mesh == Int.(mesh) && return nothing
    # Analytic memory estimate: eigenvectors (n*nb) + neighbor overlaps (~14*nb^2) + workspace (~32 B/complex entry)
    nk_next = prod(next_mesh)
    est_bytes = nk_next * (n * nb + 14 * nb * nb) * 32
    est_bytes <= max_bytes || return nothing
    return next_mesh
end

_round_even_up(x::Int, hi::Int) = iseven(x) ? x : (x + 1 <= hi ? x + 1 : max(2, x - 1))

"""Candidate Wannier counts for the controller: explicit num_wann wins, else a short scan."""
function num_wann_candidates(opts, params, nf; auto_escalate::Bool=false, spinful::Bool=false,
                             min_nw::Int=nf, isolated_nws::Vector{Int}=Int[], n_ao::Int=0)
    nb = params["num_band"]
    if haskey(opts, "num_wann")
        return [opts["num_wann"]]
    end
    if haskey(params, "num_wann_candidates")
        c = filter(w -> nf <= w <= nb && (!spinful || iseven(w)), params["num_wann_candidates"])
        return c
    end
    floor_nw = clamp(max(nf, min_nw), nf, nb)
    spinful && (floor_nw = _round_even_up(floor_nw, nb))
    if !auto_escalate && isempty(isolated_nws) && min_nw <= nf
        w = min(2nf, nb)
        spinful && (w = _round_even_up(max(nf, w), nb))
        return [w]
    end
    if auto_escalate && n_ao > 50_000 && !spinful && min_nw <= nf && isempty(isolated_nws) && nf <= 8 && nb >= 8 * nf
        return unique(Int[clamp(6 * nf, floor_nw, nb), clamp(8 * nf, floor_nw, nb)])
    end
    iso = filter(w -> floor_nw <= w <= nb && (!spinful || iseven(w)), isolated_nws)
    if min_nw > nf
        step = spinful ? 4 : 2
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
    if spinful
        raw = [_round_even_up(w, nb) for w in raw]
        raw = filter(w -> w >= floor_nw && w <= nb && iseven(w), raw)
    end
    out = unique(raw)
    return length(out) > 4 ? out[1:4] : out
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

function classify_error_code(status, err)
    status == "passed" && return "OK"
    status == "quality_failed" && return "ERR_QUALITY_FAILED"
    status == "files_incomplete" && return "ERR_FILES_INCOMPLETE"
    msg = isnothing(err) ? "" : string(err)
    for tag in ("ERR_NON_HERMITIAN", "ERR_S_NOT_PD", "ERR_INPUT_FORMAT", "ERR_INPUT_INVALID", "ERR_DOCK_UNAVAILABLE")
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
        push!(diag, "Wannier subspace spread/interpolation accuracy did not reach the $(get(params, "tolerance_meV", 5.0)) meV threshold under automatic settings.")
        push!(recs, "Try refining --kmesh, adjusting --target bounds to avoid band-crossing cuts, or setting explicit num_wann_candidates.")
    end
    return diag, unique(recs)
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
    open(f -> JSON.print(f, report, 2), joinpath(dir, "report.json"), "w")
    return rc
end

end
