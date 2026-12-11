#!/usr/bin/env julia
# Experiment X1 driver: Quasi-Atomic Orbital (QO / QUAMBO) prototype benchmark on the 15-case dev set.
# Reuses workflow/fewband.jl's prepare, _auto_select_target, construct, and fewband_score.py scoring.
#
# Usage:
#   julia --project=. experiments/qo/run_qo_bench.jl \
#       --cases-json <path/to/cases.json> \
#       --v-out-dir <path/to/algo-1210/out> \
#       --out-dir <path/to/x1-qo-1211> \
#       [--only case1,case2]

using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, Statistics

const REPO_ROOT = dirname(dirname(@__DIR__))
include(joinpath(REPO_ROOT, "workflow", "fewband.jl"))
include(joinpath(@__DIR__, "qo_shells.jl"))

function parse_bench_args(args)
    cases_json = ""
    v_out_dir = ""
    out_dir = ""
    only_cases = Set{String}()
    resume = false
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--cases-json"
            cases_json = abspath(args[i + 1]); i += 2
        elseif a == "--v-out-dir"
            v_out_dir = abspath(args[i + 1]); i += 2
        elseif a == "--out-dir"
            out_dir = abspath(args[i + 1]); i += 2
        elseif a == "--only"
            for s in split(args[i + 1], ",")
                st = strip(s)
                !isempty(st) && push!(only_cases, st)
            end
            i += 2
        elseif a == "--resume"
            resume = true; i += 1
        else
            error("Unknown argument: $a")
        end
    end
    (!isempty(cases_json) && !isempty(v_out_dir) && !isempty(out_dir)) ||
        error("Required: --cases-json, --v-out-dir, --out-dir")
    return (; cases_json, v_out_dir, out_dir, only_cases, resume)
end

function extract_spin_channel(case_args)
    for idx in 1:(length(case_args) - 1)
        if case_args[idx] == "--spin-channel"
            return String(case_args[idx + 1])
        end
    end
    return nothing
end

"""Compute adjacent-k subspace overlap minimum singular values on `U` using `data.K` overlaps."""
function compute_subspace_smoothness(U::Array{ComplexF64,3}, data, frozen_ids_k::Vector{Vector{Int}})
    nk = size(U, 3)
    all_svs = Float64[]
    same_nf_min = Inf
    jump_nf_min = Inf
    worst_sv = Inf
    worst_pair = nothing
    for ik in 1:nk
        Uk = @view U[:, :, ik]
        nf_k = length(frozen_ids_k[ik])
        for nb in data.K[ik].neighbors
            jk = nb.k_index
            M = Uk' * nb.overlap * @view(U[:, :, jk])
            sv = minimum(svdvals(M))
            push!(all_svs, sv)
            nf_j = length(frozen_ids_k[jk])
            if nf_k == nf_j
                sv < same_nf_min && (same_nf_min = sv)
            else
                sv < jump_nf_min && (jump_nf_min = sv)
            end
            if sv < worst_sv
                worst_sv = sv
                worst_pair = Dict{String,Any}(
                    "ik" => ik,
                    "jk" => jk,
                    "k_frac" => round.(data.ks[:, ik]; digits=6),
                    "kb_frac" => round.(data.ks[:, jk]; digits=6),
                    "nf_k" => nf_k,
                    "nf_kb" => nf_j,
                    "nf_jump" => (nf_k != nf_j),
                    "min_sv" => sv,
                )
            end
        end
    end
    isempty(all_svs) && return Dict{String,Any}("subspace_overlap_min_sv" => nothing)
    sort!(all_svs)
    n = length(all_svs)
    p05 = all_svs[max(1, round(Int, 0.05 * n))]
    p50 = all_svs[max(1, round(Int, 0.50 * n))]
    return Dict{String,Any}(
        "subspace_overlap_min_sv" => first(all_svs),
        "subspace_overlap_p05_sv" => p05,
        "subspace_overlap_median_sv" => p50,
        "subspace_overlap_same_nf_min_sv" => isfinite(same_nf_min) ? same_nf_min : nothing,
        "subspace_overlap_jump_nf_min_sv" => isfinite(jump_nf_min) ? jump_nf_min : nothing,
        "subspace_overlap_worst_pair" => worst_pair,
        "n_neighbor_pairs" => n,
    )
end

"""Summarize where holdout target errors lie inside [win_lo, win_hi] using worst_target_states and reference/hr."""
function compute_window_error_profile(vdir::AbstractString, win::Tuple{Float64,Float64}, ef::Float64)
    py_script = """
import json, sys, numpy as np
from pathlib import Path
from scipy.optimize import linear_sum_assignment

out = Path(sys.argv[1])
wlo, whi, ef = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
data = json.loads((out / "reference.json").read_text())
with (out / "wannier90_hr.dat").open() as stream:
    next(stream)
    nw, nr = int(next(stream)), int(next(stream))
    weights = np.fromstring(" ".join(next(stream) for _ in range((nr + 14) // 15)), sep=" ")
    rows = np.loadtxt(stream).reshape(nr, nw, nw, 7)
cells = rows[:, 0, 0, :3]
h = (rows[..., 5] + 1j * rows[..., 6]).transpose(0, 2, 1)

span = max(whi - wlo, 1e-9)
bins = {"lower_third": [], "middle_third": [], "upper_third": [], "low_edge_0.3eV": [], "high_edge_0.3eV": [], "interior": []}
worst = None
for k, target in zip(data["points"], data["ref"]):
    if not target:
        continue
    phase = np.exp(2j * np.pi * (cells @ k)) / weights
    energies = np.linalg.eigvalsh(np.einsum("r,rij->ij", phase, h))
    diff = np.subtract.outer(target, energies)
    ii, jj = linear_sum_assignment(np.abs(diff))
    for i, j in zip(ii, jj):
        e_ref = float(target[i])
        err = abs(float(diff[i, j]) * 1000.0)
        frac = (e_ref - wlo) / span
        if frac < 1.0/3.0:
            bins["lower_third"].append(err)
        elif frac < 2.0/3.0:
            bins["middle_third"].append(err)
        else:
            bins["upper_third"].append(err)
        if e_ref - wlo <= 0.3:
            bins["low_edge_0.3eV"].append(err)
        elif whi - e_ref <= 0.3:
            bins["high_edge_0.3eV"].append(err)
        else:
            bins["interior"].append(err)
        if worst is None or err > worst["abs_err_meV"]:
            worst = dict(abs_err_meV=round(err, 3), ref_eV=round(e_ref, 5), rel_ef_eV=round(e_ref - ef, 5),
                         win_frac=round(frac, 4), k_frac=[round(float(x), 5) for x in k])
summary = {"worst_state": worst}
for bk, vals in bins.items():
    if vals:
        arr = np.asarray(vals)
        summary[bk] = {"count": int(len(arr)), "rms_meV": round(float(np.sqrt(np.mean(arr**2))), 3), "max_meV": round(float(np.max(arr)), 3)}
    else:
        summary[bk] = {"count": 0, "rms_meV": None, "max_meV": None}
print(json.dumps(summary))
"""
    py = get(ENV, "AW_PYTHON", "python3")
    raw = read(`$py -c $py_script $vdir $(win[1]) $(win[2]) $ef`, String)
    return JSON.parse(raw)
end

function run_one_case(case_def::Dict{String,Any}, v_out_dir::AbstractString, out_dir::AbstractString; resume::Bool=false)
    v_name = String(case_def["name"])
    case_name = replace(v_name, r"_V$" => "")
    pre = String(case_def["input"])
    spin_channel = extract_spin_channel(case_def["args"])

    v_rep_path = joinpath(v_out_dir, v_name, "report.json")
    isfile(v_rep_path) || error("Missing V-group report for $v_name at $v_rep_path")
    v_rep = JSON.parsefile(v_rep_path)
    v_mesh = Int.(v_rep["parameters"]["kmesh"])

    case_out = joinpath(out_dir, case_name)
    mkpath(case_out)
    cache_root = joinpath(out_dir, "cache")
    mkpath(cache_root)

    println("\n============================================================")
    println("[X1-QO] Case: $case_name | kmesh=$v_mesh | input=$pre")
    flush(stdout)

    t_prep_start = time()
    d = solver_inputs(pre)
    val_audit = validate_ao_inputs(d)
    spin, coupling = detect_spin_mode(d)
    isspinful = (spin == "noncollinear")
    opts = Dict{String,Any}(
        "auto_target" => true,
        "auto_target_mode" => "smart",
        "tolerance_meV" => 5.0,
        "kmesh" => copy(v_mesh),
    )
    if spin == "collinear"
        isnothing(spin_channel) && error("Collinear case $case_name missing --spin-channel")
        opts["spin_channel"] = spin_channel
        d = channel_inputs(d, spin_channel)
    end
    ef = Float64(d.fermi_energy_eV)
    params, _, _ = resolve_parameters(opts, d.n; spinful=isspinful)
    params["kmesh"] = copy(v_mesh)
    backend = resolve_eigensolver_backend(opts, d.n)
    if backend == "dense_interior" && d.n <= 256
        params["num_band"] = d.n
    end
    mesh = copy(v_mesh)

    cfg_base = Dict{String,Any}(
        "kmesh" => copy(mesh),
        "num_band" => params["num_band"],
        "fermi_level" => ef,
        "eigensolver" => backend,
        "scdm_entanglement" => "erfc",
        "scdm_basis" => "lowdin",
        "scdm_anchor" => "optimal",
        "scdm_mu" => ef,
        "scdm_sigma" => 2.0,
        "scdm_frozen" => true,
        "scdm_allow_rank_deficient_init" => true,
        "target_policy" => "frozen_window",
        "scdm_frozen_policy" => "window",
        "subspace_opt_mode" => "none",
        "spread_form" => "log",
        "methods" => Dict("scdm_entanglement" => true),
        "write_hr" => true,
    )
    isspinful && (cfg_base["soc_degeneracy_tol_eV"] = 0.005)
    channel = spin == "collinear" ? spin_channel : nothing
    isnothing(channel) || (cfg_base["spin_channel"] = channel)
    trs = job.is_real_hs(d.H, d.S)
    directory = job.eigen_cache_directory(cache_root, pre; channel=channel)

    ox = _openmx_input_for(pre)
    overlap_mode = "midpoint"
    if !isnothing(ox) && d.n <= 256
        ex_cache = isnothing(directory) ? joinpath(case_out, "exact_pao") : directory
        try
            spin_counts = isspinful ? d.counts .÷ 2 : nothing
            _, X_pao = kmesh.exact_pao_blocks(pre, ox, kmesh.stencil(Int.(mesh), d.B)[1];
                                              cache_dir=ex_cache, position=true, spin_counts=spin_counts)
            isnothing(spin_counts) || (cfg_base["exact_pao_spin_counts"] = spin_counts)
            if !hasproperty(d, :R_pos) || isnothing(d.R_pos)
                d = merge(d, (; R_pos=X_pao))
            end
            cfg_base["overlap_mode"] = "exact_pao"
            cfg_base["exact_pao_openmx"] = ox
            cfg_base["exact_pao_cache"] = ex_cache
            overlap_mode = "exact_pao"
        catch err
            @warn "Exact PAO overlaps unavailable for $case_name, using midpoint: $err"
        end
    end

    Random.seed!(1206)
    data_raw = job.prepare(cfg_base, d.H, d.S, d.B, d.pos, pre)
    d_with_dir = merge(d, (; dir=pre))
    auto_sel = _auto_select_target(data_raw, ef, d_with_dir, opts, spin, isspinful, directory, trs, "smart")
    auto_sel.kind == :window || error("Expected window auto-target for dev case $case_name, got $(auto_sel.kind)")
    win = auto_sel.win
    mid = 0.5 * (win[1] + win[2])
    eff_ef = abs(mid - ef) <= 0.5 ? ef : mid
    hw = 0.5 * (win[2] - win[1])
    cfg_base["fermi_level"] = eff_ef
    cfg_base["scdm_mu"] = eff_ef
    cfg_base["scdm_frozen_bounds"] = [win[1] - eff_ef, win[2] - eff_ef]

    nf_raw = maximum(e -> count(x -> win[1] <= x <= win[2], e), data_raw.E)
    semicore_dropped = 0
    data_pre_virt = data_raw
    if d.n <= 2048
        n_drop = _count_deep_semicore(data_raw.E, win[1]; spinful=isspinful)
        min_keep = max(2 * nf_raw, isspinful ? 8 : 6)
        if n_drop > 0 && length(data_raw.E[1]) - n_drop >= min_keep
            data_pre_virt = _slice_prepared_drop_low(data_raw, n_drop)
            semicore_dropped = n_drop
        end
    end
    nb_outer = length(data_pre_virt.E[1])
    cfg_base["num_band"] = nb_outer

    # Frozen indices on data_pre_virt (exact match to --target auto window, Kramers-safe for SOC)
    frozen_ids_k = if isspinful
        [first(scdm_entanglement.frozen_indices_soc(e, cfg_base)) for e in data_pre_virt.E]
    else
        [findall(x -> win[1] <= x <= win[2], e) for e in data_pre_virt.E]
    end
    nf = maximum(length, frozen_ids_k)
    t_prep_s = time() - t_prep_start

    # Exact selection and hold-out reference sets (same definitions as workflow/fewband.jl)
    dense_backend = (backend == "dense_interior")
    holdout_mesh = holdout_mesh_for(mesh, d.n)
    sel_pts = [(collect(I.I) .- 0.5) ./ holdout_mesh for I in CartesianIndices(Tuple(holdout_mesh))]
    for k in sel_pts
        for ax in 1:3
            k[ax] = holdout_mesh[ax] > 1 ? mod(k[ax] + sqrt(2.0) / 100.0, 1.0) : 0.0
        end
    end
    t_sel_ref_s = @elapsed (sel_ref, sel_ref_ef2, sel_ref_full) = reference_spectra(
        d, vec(sel_pts), eff_ef, hw, cfg_base, nothing; trs=trs, dense=dense_backend, win=win, true_ef=ef)

    hpts = holdout_points(holdout_mesh)
    t_ho_ref_s = @elapsed (ho_ref, ho_ref_ef2, ho_ref_full) = reference_spectra(
        d, hpts, eff_ef, hw, cfg_base, nothing; trs=trs, dense=dense_backend, win=win, true_ef=ef)

    # Select projector schemes (a), (b1..b3), (c)
    t_shell_s = @elapsed (schemes, _) = select_qo_projector_schemes(
        pre, d.counts, data_pre_virt.E, data_pre_virt.C, data_pre_virt.S, frozen_ids_k;
        nf=nf, win_hi=win[2], spinful=isspinful)

    println("  spin=$spin class=$(auto_sel.selection_info["material_class"]) ov=$overlap_mode n=$(d.n) sc=$semicore_dropped nb_outer=$nb_outer nf=$nf win=$(round.(collect(win); digits=3))")
    println("  prep=$(round(t_prep_s; digits=2))s sel_ref=$(round(t_sel_ref_s; digits=2))s ho_ref=$(round(t_ho_ref_s; digits=2))s")
    for sc in schemes
        println("  scheme $(sc.name): $(sc.desc)")
    end
    flush(stdout)

    # Run all schemes x (no_mlwf, mlwf), deduplicating identical projector ID sets
    seen_runs = Dict{Tuple{Vector{Int},Bool}, Dict{String,Any}}()
    variant_records = Dict{String,Any}[]

    for sc in schemes
        nw = length(sc.ids)
        for do_mlwf in (false, true)
            vtag = "$(sc.name)_$(do_mlwf ? "mlwf" : "nomlwf")"
            vdir = joinpath(case_out, vtag)
            mkpath(vdir)
            dedup_key = (sc.ids, do_mlwf)

            if resume && isfile(joinpath(vdir, "report.json"))
                prev = JSON.parsefile(joinpath(vdir, "report.json"))
                if get(prev, "status", "") in ("passed", "failed")
                    seen_runs[dedup_key] = prev
                    push!(variant_records, prev)
                    println("  [resume] $vtag nw=$nw | ho_rms=$(prev["holdout_rms_meV"]) max=$(prev["holdout_max_meV"]) g=$(prev["holdout_ghosts"])")
                    flush(stdout)
                    continue
                end
            end

            if haskey(seen_runs, dedup_key)
                orig = seen_runs[dedup_key]
                rec = deepcopy(orig)
                rec["variant"] = vtag
                rec["scheme"] = sc.name
                rec["family"] = sc.family
                rec["duplicate_of"] = orig["variant"]
                open(io -> JSON.print(io, rec, 2), joinpath(vdir, "report.json"), "w")
                push!(variant_records, rec)
                println("  [dup] $vtag == $(orig["variant"]) | ho_rms=$(rec["holdout_rms_meV"]) max=$(rec["holdout_max_meV"]) g=$(rec["holdout_ghosts"])")
                flush(stdout)
                continue
            end

            cfg_v = deepcopy(cfg_base)
            cfg_v["init_method"] = "qo"
            cfg_v["qo_projector_ids"] = sc.ids
            cfg_v["qo_frozen_ids"] = frozen_ids_k
            cfg_v["subspace_opt_mode"] = "none"
            cfg_v["use_MLWF"] = do_mlwf
            if do_mlwf
                cfg_v["mlwf_optimizer"] = "lbfgs"
                cfg_v["mlwf_iterations"] = 1500
                cfg_v["mlwf_seconds"] = 600.0
            end

            rec = Dict{String,Any}(
                "case" => case_name,
                "variant" => vtag,
                "scheme" => sc.name,
                "family" => sc.family,
                "use_mlwf" => do_mlwf,
                "projector_desc" => sc.desc,
                "projector_ids" => sc.ids,
                "a_augmented" => sc.augmented,
                "num_wann" => nw,
                "outer_nb" => nb_outer,
                "max_frozen" => nf,
                "kmesh" => copy(mesh),
                "duplicate_of" => nothing,
            )

            try
                t_c0 = time()
                sel_metrics, U, _ = construct(
                    vdir, pre, d, cfg_v, data_pre_virt, nw, mesh,
                    sel_pts, sel_ref, eff_ef, hw;
                    win=win, isspinful=isspinful, opts=opts,
                    true_ef=ef, ref_ef2=sel_ref_ef2, ref_full=sel_ref_full,
                    screening=true,
                )
                t_construct_s = time() - t_c0

                # Preserve selection files and score on hold-out set
                for (f, g) in (("reference.json", "reference_selection.json"), ("metrics.json", "metrics_selection.json"))
                    isfile(joinpath(vdir, f)) && mv(joinpath(vdir, f), joinpath(vdir, g); force=true)
                end
                win_json = [win[1], win[2]]
                open(io -> JSON.print(io, (; points=hpts, ref=ho_ref, ef=eff_ef, true_ef=ef, hw,
                                           window=win_json, ref_ef2=ho_ref_ef2, ref_full=ho_ref_full)),
                     joinpath(vdir, "reference.json"), "w")
                t_ho_score_s = @elapsed run(`$(get(ENV, "AW_PYTHON", "python3")) $(joinpath(REPO_ROOT, "workflow", "fewband_score.py")) $vdir`)
                ho_metrics = JSON.parsefile(joinpath(vdir, "metrics.json"))

                dis_rep = JSON.parsefile(joinpath(vdir, "disentangle-report.json"))
                smooth = compute_subspace_smoothness(U, data_pre_virt, frozen_ids_k)
                err_prof = compute_window_error_profile(vdir, win, ef)

                ho_rms = get(ho_metrics, "target_rms_meV", nothing)
                ho_max = get(ho_metrics, "target_max_meV", nothing)
                ho_g = ghost_count(ho_metrics)
                passed_5meV = !isnothing(ho_rms) && (ho_rms <= 5.0) && (ho_g == 0)

                qo_s = Float64(get(dis_rep, "scdm_seconds", 0.0))
                mlwf_s = Float64(get(dis_rep, "MLWF_seconds", 0.0))
                t_algo_s = t_prep_s + t_shell_s + qo_s + mlwf_s
                t_e2e_s = t_prep_s + t_shell_s + t_construct_s + t_ho_ref_s + t_ho_score_s

                merge!(rec, Dict{String,Any}(
                    "status" => passed_5meV ? "passed" : "failed",
                    "error" => nothing,
                    "selection_rms_meV" => get(sel_metrics, "target_rms_meV", nothing),
                    "selection_max_meV" => get(sel_metrics, "target_max_meV", nothing),
                    "selection_ghosts" => ghost_count(sel_metrics),
                    "holdout_rms_meV" => ho_rms,
                    "holdout_max_meV" => ho_max,
                    "holdout_ghosts" => ho_g,
                    "holdout_ef2_rms_meV" => get(ho_metrics, "ef2_rms_meV", nothing),
                    "holdout_band_gap_error_meV" => get(ho_metrics, "band_gap_error_meV", nothing),
                    "holdout_worst_states" => get(ho_metrics, "worst_target_states", Any[]),
                    "holdout_worst_ghosts" => get(ho_metrics, "worst_ghost_states", Any[]),
                    "window_error_profile" => err_prof,
                    "Omega_I" => get(dis_rep, "Omega_I_final", nothing),
                    "Omega_initial" => get(dis_rep, "Omega_initial", nothing),
                    "Omega" => get(dis_rep, "Omega", nothing),
                    "mlwf_iterations" => get(dis_rep, "MLWF_iterations_actual", nothing),
                    "mlwf_converged" => get(dis_rep, "MLWF_converged", nothing),
                    "final_frozen_projector_error" => get(dis_rep, "final_frozen_projector_error", nothing),
                    "qo_audit" => get(dis_rep, "scdm", Dict()),
                    "smoothness" => smooth,
                    "timing" => Dict{String,Any}(
                        "prepare_s" => round(t_prep_s; digits=3),
                        "shell_select_s" => round(t_shell_s; digits=3),
                        "qo_init_s" => round(qo_s; digits=4),
                        "mlwf_s" => round(mlwf_s; digits=3),
                        "construct_total_s" => round(t_construct_s; digits=3),
                        "holdout_ref_s" => round(t_ho_ref_s; digits=3),
                        "holdout_score_s" => round(t_ho_score_s; digits=3),
                        "single_shot_algo_s" => round(t_algo_s; digits=3),
                        "single_shot_e2e_s" => round(t_e2e_s; digits=3),
                    ),
                ))
                if isspinful
                    for k in ("kramers_trim_max_splitting_meV", "trs_k_minus_k_max_diff_meV", "frozen_counts_all_even")
                        haskey(dis_rep, k) && (rec[k] = dis_rep[k])
                    end
                end
                seen_runs[dedup_key] = rec
                rms_str = isnothing(ho_rms) ? "NA" : string(round(ho_rms; digits=3))
                max_str = isnothing(ho_max) ? "NA" : string(round(ho_max; digits=3))
                sv_str = isnothing(smooth["subspace_overlap_min_sv"]) ? "NA" : string(round(smooth["subspace_overlap_min_sv"]; digits=4))
                println("  [$(rec["status"])] $vtag nw=$nw | ho_rms=$(rms_str) max=$(max_str) g=$ho_g | min_sv=$sv_str | qo=$(round(qo_s;digits=3))s mlwf=$(round(mlwf_s;digits=2))s e2e=$(round(t_e2e_s;digits=1))s")
                flush(stdout)
            catch err
                rec["status"] = "error"
                rec["error"] = sprint(showerror, err)
                println("  [ERROR] $vtag: $(rec["error"])")
                flush(stdout)
            end

            open(io -> JSON.print(io, rec, 2), joinpath(vdir, "report.json"), "w")
            push!(variant_records, rec)
        end
    end

    case_summary = Dict{String,Any}(
        "case" => case_name,
        "input" => pre,
        "spin_mode" => spin,
        "spin_channel" => spin_channel,
        "material_class" => auto_sel.selection_info["material_class"],
        "overlap_mode" => overlap_mode,
        "input_dimension" => d.n,
        "semicore_excluded_bands" => semicore_dropped,
        "outer_nb" => nb_outer,
        "max_frozen" => nf,
        "kmesh" => copy(mesh),
        "target_window_eV" => [win[1], win[2]],
        "fermi_energy_eV" => ef,
        "prepare_seconds" => round(t_prep_s; digits=3),
        "selection_ref_seconds" => round(t_sel_ref_s; digits=3),
        "holdout_ref_seconds" => round(t_ho_ref_s; digits=3),
        "v_baseline" => Dict{String,Any}(
            "name" => v_name,
            "status" => get(v_rep, "status", nothing),
            "holdout_rms_meV" => get(v_rep, "target_rms_meV", nothing),
            "holdout_max_meV" => get(v_rep, "target_max_meV", nothing),
            "holdout_ghosts" => ghost_count(v_rep),
            "num_wann" => get(v_rep, "model_dimension", nothing),
            "kmesh" => v_mesh,
            "elapsed_seconds" => get(v_rep, "elapsed_seconds", nothing),
            "chosen_phase" => get(get(v_rep, "controller", Dict()), "chosen_phase", nothing),
            "target_window_eV" => get(v_rep, "target_window_eV", nothing),
            "semicore_excluded_bands" => get(v_rep, "semicore_excluded_bands", nothing),
        ),
        "variants" => variant_records,
    )
    open(io -> JSON.print(io, case_summary, 2), joinpath(case_out, "qo_summary.json"), "w")
    return case_summary
end

function main()
    opts = parse_bench_args(ARGS)
    mkpath(opts.out_dir)
    cases_all = JSON.parsefile(opts.cases_json)
    v_cases = vcat(cases_all["V1"], cases_all["V2"], cases_all["V3"])

    summaries = Dict{String,Any}[]
    for c in v_cases
        cname = replace(String(c["name"]), r"_V$" => "")
        if !isempty(opts.only_cases) && !(cname in opts.only_cases)
            continue
        end
        s = run_one_case(c, opts.v_out_dir, opts.out_dir; resume=opts.resume)
        push!(summaries, s)
    end

    # Merge with any previously completed case summaries in out_dir so partial/incremental runs combine cleanly
    merged = Dict{String,Any}()
    for c in v_cases
        cname = replace(String(c["name"]), r"_V$" => "")
        sp = joinpath(opts.out_dir, cname, "qo_summary.json")
        isfile(sp) && (merged[cname] = JSON.parsefile(sp))
    end
    ordered = [merged[replace(String(c["name"]), r"_V$" => "")] for c in v_cases if haskey(merged, replace(String(c["name"]), r"_V$" => ""))]
    open(io -> JSON.print(io, ordered, 2), joinpath(opts.out_dir, "all_qo_summary.json"), "w")
    println("\nDone. Wrote $(length(ordered)) case summaries to $(joinpath(opts.out_dir, "all_qo_summary.json")).")
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
