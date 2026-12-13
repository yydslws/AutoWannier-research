# Experiment X2b runner: Post-processing Hamiltonian tail refinement across dev_V, batch1, and dev_Q.
# Method: from each delivered model, run tail_only, comb_0.1, comb_1.0 (using unchanged tail_objective.jl),
# then pick the best of {start, tail_only, comb_0.1, comb_1.0} strictly by selection-set (ghosts, RMS).
# Holdout metrics are computed only for reporting.
#
# Usage:
#   julia --project=. experiments/x2_tail/run_x2b_refine.jl <manifest.json> <out_dir> [summary_name]
using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, Printf

const ROOT = normpath(joinpath(@__DIR__, "../.."))
Threads.nthreads() > 1 && BLAS.set_num_threads(parse(Int, get(ENV, "AW_BLAS_THREADS", "1")))

for f in ["scdm_utils.jl", "kmesh.jl", "spread_functional.jl", "maximally_localized.jl",
          "scdm_entanglement.jl", "subspace_opt.jl", "jobs/job_scdm_entanglement.jl"]
    include(joinpath(ROOT, f))
end
include(joinpath(ROOT, "workflow", "solver_inputs.jl"))
include(joinpath(ROOT, "workflow", "spin_mode.jl"))

using .kmesh
using .spread_functional
using .scdm_entanglement
using .subspace_opt
using .job_scdm_entanglement

const DEFAULT_VARIANTS = [
    ("tail_only", 1.0, 0.0),
    ("comb_0.1",  1.0, 0.1),
    ("comb_1.0",  1.0, 1.0),
]

const TBG148_VARIANTS = [
    ("comb_1.0",  1.0, 1.0),
    ("tail_only", 1.0, 0.0),
    ("comb_0.1",  1.0, 0.1),
]

function score_hr(hr_path::AbstractString, ref_path::AbstractString)
    tmp = mktempdir()
    try
        cp(hr_path, joinpath(tmp, "wannier90_hr.dat"))
        cp(ref_path, joinpath(tmp, "reference.json"))
        py = get(ENV, "AW_PYTHON", "python3")
        run(`$py $(joinpath(ROOT, "workflow", "fewband_score.py")) $tmp`)
        return JSON.parsefile(joinpath(tmp, "metrics.json"))
    finally
        rm(tmp; recursive=true, force=true)
    end
end

function extract_score_summary(m::AbstractDict)
    ghosts = get(m, "ghosts_total", nothing)
    if isnothing(ghosts)
        ghosts = something(get(m, "excess_window_states", 0), 0) +
                 something(get(m, "unmatched_inside_target_span", 0), 0)
    end
    return Dict{String, Any}(
        "rms_meV" => get(m, "target_rms_meV", nothing),
        "max_meV" => get(m, "target_max_meV", nothing),
        "ghosts" => Int(ghosts),
        "boundary_crossings" => get(m, "boundary_crossing_states", 0),
        "unmatched_targets" => get(m, "unmatched_targets", 0),
        "validation_points" => get(m, "validation_points", 0),
    )
end

function sel_rank_key(s::AbstractDict)
    g = Int(something(get(s, "ghosts", 999999), 999999))
    r = get(s, "rms_meV", nothing)
    rf = (r === nothing || !isfinite(Float64(r))) ? Inf : Float64(r)
    return (g, rf)
end

function reconstruct_U_from_W_AO(W_AO::Array{ComplexF64, 3}, C::Vector{Matrix{ComplexF64}}, S)
    nk = length(C)
    size(W_AO, 3) == nk || error("W_AO nk=$(size(W_AO, 3)) != prepared nk=$nk")
    U = Vector{Matrix{ComplexF64}}(undef, nk)
    orth_max = 0.0
    for k in 1:nk
        Uk = Matrix{ComplexF64}(C[k]' * (S[k] * W_AO[:, :, k]))
        err = norm(Uk' * Uk - I)
        orth_max = max(orth_max, err)
        if err > 1e-12
            f = svd(Uk)
            Uk = f.U * f.Vt
        end
        U[k] = Uk
    end
    return U, orth_max
end

function write_and_score_U(var_dir::AbstractString, U::Vector{Matrix{ComplexF64}},
                           energies::Vector{Vector{Float64}}, ks::Matrix{Float64},
                           mesh::Vector{Int}, lattice::Matrix{Float64},
                           ref_sel_path::AbstractString, ref_ho_path::AbstractString)
    mkpath(var_dir)
    nk = length(U)
    H = cat([U[k]' * Diagonal(energies[k]) * U[k] for k in 1:nk]...; dims=3)
    hr_path = joinpath(var_dir, "wannier90_hr.dat")
    job_scdm_entanglement.write_wannier_hr(hr_path, H, ks, mesh; lattice=lattice)
    h5open(joinpath(var_dir, "U_optimized.h5"), "w") do f
        f["U_optimized"] = cat(U...; dims=3)
    end
    m_sel = score_hr(hr_path, ref_sel_path)
    m_ho = score_hr(hr_path, ref_ho_path)
    open(io -> JSON.print(io, m_sel, 2), joinpath(var_dir, "metrics_selection.json"), "w")
    open(io -> JSON.print(io, m_ho, 2), joinpath(var_dir, "metrics_holdout.json"), "w")
    return m_sel, m_ho
end

function slice_drop_low(data, n_drop::Int)
    n_drop <= 0 && return data
    new_E = [e[(n_drop + 1):end] for e in data.E]
    new_full_E = [e[(n_drop + 1):end] for e in data.full_E]
    new_C = [c[:, (n_drop + 1):end] for c in data.C]
    new_K = map(data.K) do kp
        new_nb = [kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, nb.overlap[(n_drop + 1):end, (n_drop + 1):end]) for nb in kp.neighbors]
        kmesh.KPoint(kp.k_index, kp.n_neighbors, new_nb)
    end
    return merge(data, (; E=new_E, full_E=new_full_E, C=new_C, K=new_K))
end

function slice_take_first(data, n_keep::Int)
    n_keep >= length(data.E[1]) && return data
    new_E = [e[1:n_keep] for e in data.E]
    new_full_E = [e[1:n_keep] for e in data.full_E]
    new_C = [c[:, 1:n_keep] for c in data.C]
    new_K = map(data.K) do kp
        new_nb = [kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, nb.overlap[1:n_keep, 1:n_keep]) for nb in kp.neighbors]
        kmesh.KPoint(kp.k_index, kp.n_neighbors, new_nb)
    end
    return merge(data, (; E=new_E, full_E=new_full_E, C=new_C, K=new_K))
end

function run_case_entry(entry::AbstractDict, out_dir::AbstractString;
                        optimizer::String="lbfgs", iters::Int=2000, g_tol::Float64=1e-6,
                        seconds::Float64=1800.0, overwrite::Bool=false)
    t_case0 = time()
    group = String(entry["group"])
    case_name = String(entry["case"])
    model_dir = String(entry["model_dir"])
    input_dir = String(entry["input_dir"])
    eigen_cache_dir = get(entry, "eigen_cache_dir", nothing)

    println("\n============================================================")
    println("CASE: [$group] $case_name (optimizer=$optimizer, iters=$iters, g_tol=$g_tol, cap=$(seconds)s)")
    println("  model_dir=$model_dir")
    println("============================================================")
    flush(stdout)

    case_out = joinpath(out_dir, group, case_name)
    mkpath(case_out)

    cfg = JSON.parsefile(joinpath(model_dir, "scdm_config.json"))
    dr_rep = JSON.parsefile(joinpath(model_dir, "disentangle-report.json"))
    rep_start = JSON.parsefile(joinpath(model_dir, "report.json"))
    m_sel_rep = JSON.parsefile(joinpath(model_dir, "metrics_selection.json"))
    m_ho_rep = JSON.parsefile(joinpath(model_dir, "metrics.json"))
    ref_sel_path = joinpath(model_dir, "reference_selection.json")
    ref_ho_path = joinpath(model_dir, "reference.json")

    semicore_drop = Int(something(get(rep_start, "semicore_excluded_bands", 0), 0))
    nb_keep = Int(cfg["num_band"])
    eig_mode = String(get(cfg, "eigensolver", "dense"))

    t_prep = @elapsed begin
        d = solver_inputs(input_dir)
        spin_mode, _ = detect_spin_mode(d)
        spin_ch = get(cfg, "spin_channel", get(rep_start, "spin_channel", nothing))
        if spin_mode == "collinear" && spin_ch !== nothing
            d = channel_inputs(d, String(spin_ch))
        end
        cfg_prep = deepcopy(cfg)
        if eigen_cache_dir !== nothing && !haskey(cfg_prep, "eigen_cache_dir")
            cfg_prep["eigen_cache_dir"] = String(eigen_cache_dir)
        end
        if eig_mode != "sparse_interior"
            cfg_prep["num_band"] = d.n
        else
            cfg_prep["num_band"] = nb_keep
        end
        data = job_scdm_entanglement.prepare(cfg_prep, d.H, d.S, d.B, d.pos, input_dir)
        if eig_mode != "sparse_interior"
            semicore_drop > 0 && (data = slice_drop_low(data, semicore_drop))
            nb_keep < length(data.E[1]) && (data = slice_take_first(data, nb_keep))
        end
    end

    mesh = Int.(cfg["kmesh"])
    lattice = Matrix{Float64}(2π * inv(d.B)')
    nk = length(data.E)
    nb = length(data.E[1])
    nb == nb_keep || error("Prepared nb=$nb != config num_band=$nb_keep for $group/$case_name")
    nw = Int(cfg["num_wann"])
    sform = String(get(cfg, "spread_form", "log"))
    init_method = String(get(cfg, "init_method", "scdm"))
    spinful = Bool(get(dr_rep, "spinful", d.spinful))

    job_scdm_entanglement.resolve_frozen_bounds!(cfg, data.full_E)
    if init_method == "pdwf"
        _, _, frozen_ids, outer_ids, _ = job_scdm_entanglement.pdwf_init(data.E, data.C, data.S, cfg)
    else
        frozen_ids = get(cfg, "scdm_frozen", false) ?
            [sort!(union(collect(1:get(cfg, "scdm_frozen_prefix", 0)),
                         spinful ? first(scdm_entanglement.frozen_indices_soc(data.E[k], cfg; k=k)) :
                                   scdm_entanglement.frozen_indices(data.E[k], cfg; k=k))) for k in 1:nk] :
            [Int[] for _ in 1:nk]
        outer_ids = nothing
    end

    W_AO = h5read(joinpath(model_dir, "W_AO.h5"), "W_AO")
    U_init, orth_recon = reconstruct_U_from_W_AO(W_AO, data.C, data.S)

    ws_tail = build_tail_workspace(data.E, lattice, mesh, data.ks, nb, nw)
    omega_init = spread_functional.get_Omega(data.K, U_init; spread_form=sform)
    ltail_init = get_L_tail(ws_tail, U_init)
    omega_rep = Float64(dr_rep["Omega"])
    omega_diff = abs(omega_init - omega_rep)

    orth_err_init = maximum(norm(U_init[k]' * U_init[k] - I) for k in 1:nk)
    frz_err_init = 0.0
    for k in 1:nk
        ids = frozen_ids[k]
        isempty(ids) && continue
        Fk = Matrix{ComplexF64}(I, nb, nb)[:, ids]
        frz_err_init = max(frz_err_init, norm(Fk - U_init[k] * (U_init[k]' * Fk)))
    end

    start_dir = joinpath(case_out, "start")
    t_score_start = @elapsed begin
        m_sel_start, m_ho_start = write_and_score_U(start_dir, U_init, data.E, data.ks, mesh, lattice, ref_sel_path, ref_ho_path)
    end
    sel_start = extract_score_summary(m_sel_start)
    ho_start = extract_score_summary(m_ho_start)
    sel_rep = extract_score_summary(m_sel_rep)
    ho_rep = extract_score_summary(m_ho_rep)

    @printf("  Prepared in %.1f s | mesh=%s nb=%d nw=%d init=%s spinful=%s eig=%s\n",
            t_prep, string(mesh), nb, nw, init_method, string(spinful), eig_mode)
    @printf("  WS supercell: nR=%d n_tail_R=%d R_max=%.4f A R_c=%.4f A\n",
            size(ws_tail.R_ws, 2), ws_tail.n_tail_R, ws_tail.R_max, ws_tail.R_c)
    @printf("  Start parity: Omega=%.6f vs rep=%.6f (diff=%.2e) | L_tail=%.6e eV^2\n",
            omega_init, omega_rep, omega_diff, ltail_init)
    @printf("  Start constraints: orth_recon=%.2e orth=%.2e frz=%.2e\n", orth_recon, orth_err_init, frz_err_init)
    @printf("  Start holdout RMS=%.4f (rep=%.4f) max=%.4f ghosts=%d (rep=%d) | sel RMS=%.4f (rep=%.4f) ghosts=%d\n",
            ho_start["rms_meV"], ho_rep["rms_meV"], ho_start["max_meV"], ho_start["ghosts"], ho_rep["ghosts"],
            sel_start["rms_meV"], sel_rep["rms_meV"], sel_start["ghosts"])
    flush(stdout)

    omega_diff <= max(1e-3, 1e-4 * abs(omega_rep)) || error("Omega parity mismatch for $group/$case_name: $omega_init vs $omega_rep")
    frz_err_init < 1e-5 || error("Frozen constraint error on reconstructed U_init: $frz_err_init")
    abs(ho_start["rms_meV"] - ho_rep["rms_meV"]) < 1e-2 || error("Holdout RMS parity mismatch for $group/$case_name: $(ho_start["rms_meV"]) vs $(ho_rep["rms_meV"])")

    case_record = Dict{String, Any}(
        "group" => group,
        "case" => case_name,
        "model_dir" => model_dir,
        "input_dir" => input_dir,
        "status_start" => get(rep_start, "status", nothing),
        "mesh" => mesh,
        "nk" => nk,
        "nb" => nb,
        "nw" => nw,
        "init_method" => init_method,
        "eigensolver" => eig_mode,
        "spinful" => spinful,
        "spread_form" => sform,
        "frozen_min" => minimum(length.(frozen_ids)),
        "frozen_max" => maximum(length.(frozen_ids)),
        "outer_min" => outer_ids === nothing ? nb : minimum(length.(outer_ids)),
        "outer_max" => outer_ids === nothing ? nb : maximum(length.(outer_ids)),
        "prepare_seconds" => t_prep,
        "start_score_seconds" => t_score_start,
        "R_max_angstrom" => ws_tail.R_max,
        "R_c_angstrom" => ws_tail.R_c,
        "n_ws_R" => size(ws_tail.R_ws, 2),
        "n_tail_R" => ws_tail.n_tail_R,
        "start" => Dict{String, Any}(
            "Omega" => omega_init,
            "Omega_report" => omega_rep,
            "Omega_parity_diff" => omega_diff,
            "L_tail" => ltail_init,
            "orthonormality_error" => orth_err_init,
            "frozen_projector_error" => frz_err_init,
            "selection" => sel_start,
            "holdout" => ho_start,
            "report_selection" => sel_rep,
            "report_holdout" => ho_rep,
        ),
        "variants" => Dict{String, Any}(),
        "tbg148_comb1_only" => false,
    )

    variant_list = (case_name == "TBG148") ? TBG148_VARIANTS : DEFAULT_VARIANTS
    ran_variants = String[]

    for (vname, wt, wo) in variant_list
        var_dir = joinpath(case_out, vname)
        audit_path = joinpath(var_dir, "audit.json")
        if !overwrite && isfile(audit_path)
            println("  [$vname] loading cached audit from $audit_path")
            aud = JSON.parsefile(audit_path)
            case_record["variants"][vname] = aud
            push!(ran_variants, vname)
            if case_name == "TBG148" && vname == "comb_1.0" &&
               (Float64(get(aud, "seconds", 0.0)) >= seconds || get(aud, "stop_reason", "") == "time_limit")
                println("  [TBG148] comb_1.0 reached >= $(seconds)s cap; skipping remaining variants per X2b protocol.")
                case_record["tbg148_comb1_only"] = true
                break
            end
            continue
        end
        println("  [$vname] running w_tail=$wt w_omega=$wo ...")
        flush(stdout)
        t_v0 = time()
        U_opt, aud = optimize_tail_joint_manifold(
            data.K, U_init, data.E, lattice, mesh, data.ks, frozen_ids;
            outer_ids=outer_ids, w_tail=wt, w_omega=wo, spread_form=sform,
            iters=iters, seconds=seconds, g_tol=g_tol, optimizer=optimizer,
        )
        t_score = @elapsed begin
            m_sel, m_ho = write_and_score_U(var_dir, U_opt, data.E, data.ks, mesh, lattice, ref_sel_path, ref_ho_path)
        end
        t_vwall = time() - t_v0
        sel_s = extract_score_summary(m_sel)
        ho_s = extract_score_summary(m_ho)
        aud["variant"] = vname
        aud["selection"] = sel_s
        aud["holdout"] = ho_s
        aud["score_seconds"] = t_score
        aud["variant_wall_seconds"] = t_vwall
        aud["delta_holdout_rms_meV"] = ho_s["rms_meV"] - ho_start["rms_meV"]
        aud["delta_selection_rms_meV"] = sel_s["rms_meV"] - sel_start["rms_meV"]
        open(io -> JSON.print(io, aud, 2), audit_path, "w")
        case_record["variants"][vname] = aud
        push!(ran_variants, vname)

        @printf("    -> iters=%d (%s) opt=%.1fs wall=%.1fs | grad=%.2e | Omega=%.4f L_tail=%.4e | ho_RMS=%.4f (d=%+.4f) max=%.4f ghosts=%d | sel_RMS=%.4f ghosts=%d\n",
                aud["iterations"], aud["stop_reason"], aud["seconds"], t_vwall, aud["projected_gradient_inf"],
                aud["Omega_final"], aud["L_tail_final"],
                ho_s["rms_meV"], aud["delta_holdout_rms_meV"], ho_s["max_meV"], ho_s["ghosts"],
                sel_s["rms_meV"], sel_s["ghosts"])
        flush(stdout)

        if case_name == "TBG148" && vname == "comb_1.0" &&
           (Float64(aud["seconds"]) >= seconds || aud["stop_reason"] == "time_limit")
            println("  [TBG148] comb_1.0 reached >= $(seconds)s cap; skipping remaining variants per X2b protocol.")
            case_record["tbg148_comb1_only"] = true
            break
        end
    end

    # Select strictly by selection-set (ghosts, RMS) across {start} U ran_variants
    best_name = "start"
    best_sel = sel_start
    best_ho = ho_start
    best_key = sel_rank_key(sel_start)
    for vname in ran_variants
        aud = case_record["variants"][vname]
        sk = sel_rank_key(aud["selection"])
        if sk < best_key
            best_key = sk
            best_name = vname
            best_sel = aud["selection"]
            best_ho = aud["holdout"]
        end
    end

    refine_opt_sec = sum(Float64(case_record["variants"][v]["seconds"]) for v in ran_variants; init=0.0)
    refine_wall_sec = sum(Float64(get(case_record["variants"][v], "variant_wall_seconds", case_record["variants"][v]["seconds"])) for v in ran_variants; init=0.0)
    case_wall_sec = time() - t_case0

    case_record["selected_variant"] = best_name
    case_record["selected_selection"] = best_sel
    case_record["selected_holdout"] = best_ho
    case_record["refine_opt_seconds"] = refine_opt_sec
    case_record["refine_wall_seconds"] = refine_wall_sec
    case_record["case_total_wall_seconds"] = case_wall_sec
    case_record["ran_variants"] = ran_variants

    @printf("  ==> SELECTED [%s]: ho_RMS %.4f -> %.4f meV (max %.4f -> %.4f, ghosts %d -> %d) | refine_wall=%.1fs\n",
            best_name, ho_start["rms_meV"], best_ho["rms_meV"],
            ho_start["max_meV"], best_ho["max_meV"],
            ho_start["ghosts"], best_ho["ghosts"], refine_wall_sec)
    flush(stdout)

    open(io -> JSON.print(io, case_record, 2), joinpath(case_out, "case_summary.json"), "w")
    return case_record
end

function main()
    length(ARGS) >= 2 || error("Usage: run_x2b_refine.jl <manifest.json> <out_dir> [summary_name]")
    manifest_path = ARGS[1]
    out_dir = ARGS[2]
    summary_name = length(ARGS) >= 3 ? ARGS[3] : "summary.json"
    optimizer = get(ENV, "AW_X2_OPTIMIZER", "lbfgs")
    iters = parse(Int, get(ENV, "AW_X2_ITERS", "2000"))
    g_tol = parse(Float64, get(ENV, "AW_X2_GTOL", "1e-6"))
    seconds = parse(Float64, get(ENV, "AW_X2_SECONDS", "1800.0"))
    overwrite = get(ENV, "AW_X2_OVERWRITE", "0") == "1"

    entries = JSON.parsefile(manifest_path)
    mkpath(out_dir)
    summary_path = joinpath(out_dir, summary_name)
    summary = isfile(summary_path) ? JSON.parsefile(summary_path) : Dict{String, Any}(
        "meta" => Dict{String, Any}(),
        "cases" => Dict{String, Any}(),
        "errors" => Dict{String, Any}(),
    )
    summary["meta"] = Dict(
        "manifest" => manifest_path,
        "optimizer" => optimizer, "iters" => iters, "g_tol" => g_tol,
        "seconds_cap_per_variant" => seconds, "threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
    )
    haskey(summary, "errors") || (summary["errors"] = Dict{String, Any}())

    for entry in entries
        key = String(entry["group"]) * "/" * String(entry["case"])
        try
            rec = run_case_entry(entry, out_dir; optimizer=optimizer, iters=iters, g_tol=g_tol,
                                 seconds=seconds, overwrite=overwrite)
            summary["cases"][key] = rec
            delete!(summary["errors"], key)
        catch e
            bt = sprint(showerror, e, catch_backtrace())
            println("ERROR_CASE [$key]: $bt")
            flush(stdout)
            summary["errors"][key] = bt
        end
        open(io -> JSON.print(io, summary, 2), summary_path, "w")
    end
    println("\nALL DONE ($summary_name). Completed=$(length(summary["cases"])), Errors=$(length(summary["errors"])).")
end

main()
