# Experiment X2 runner: Real-space Hamiltonian tail objective L_tail vs spread Omega.
# Usage:
#   julia --project=. experiments/x2_tail/run_x2_tail.jl <algo_dir> <out_dir> [case1 case2 ...]
using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, Printf

const ROOT = normpath(joinpath(@__DIR__, "../.."))
Threads.nthreads() > 1 && BLAS.set_num_threads(parse(Int, get(ENV, "AW_BLAS_THREADS", "1")))

for f in ["scdm_utils.jl", "kmesh.jl", "spread_functional.jl", "maximally_localized.jl",
          "scdm_entanglement.jl", "subspace_opt.jl", "jobs/job_scdm_entanglement.jl"]
    include(joinpath(ROOT, f))
end
include(joinpath(ROOT, "workflow", "solver_inputs.jl"))

using .kmesh
using .spread_functional
using .scdm_entanglement
using .subspace_opt
using .job_scdm_entanglement

const DEFAULT_CASES = ["W", "InPd", "O2Pb2", "AgSc", "Cu4Sc2"]
const VARIANTS = [
    ("omega_only", 0.0, 1.0),
    ("tail_only",  1.0, 0.0),
    ("comb_0.1",   1.0, 0.1),
    ("comb_1.0",   1.0, 1.0),
    ("comb_10.0",  1.0, 10.0),
]

function find_v_case_input(algo_dir::AbstractString, case_name::AbstractString)
    cases = JSON.parsefile(joinpath(algo_dir, "cases.json"))
    target = case_name * "_V"
    for grp in ("V1", "V2", "V3")
        haskey(cases, grp) || continue
        for entry in cases[grp]
            if entry["name"] == target
                return String(entry["input"])
            end
        end
    end
    error("Case $target not found in $(joinpath(algo_dir, "cases.json"))")
end

function score_hr(hr_path::AbstractString, ref_path::AbstractString, score_dir::AbstractString)
    mkpath(score_dir)
    # Symlink or copy reference.json and wannier90_hr.dat into isolated temp scoring dir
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

function reconstruct_U_from_W_AO(W_AO::Array{ComplexF64, 3}, C::Vector{Matrix{ComplexF64}}, S)
    nk = length(C)
    nb = size(C[1], 2)
    nw = size(W_AO, 2)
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
    m_sel = score_hr(hr_path, ref_sel_path, var_dir)
    m_ho = score_hr(hr_path, ref_ho_path, var_dir)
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

function run_case(algo_dir::AbstractString, out_dir::AbstractString, case_name::AbstractString;
                  optimizer::String="lbfgs", iters::Int=2000, g_tol::Float64=1e-6,
                  seconds::Float64=1800.0, overwrite::Bool=false)
    println("\n============================================================")
    println("CASE: $case_name (optimizer=$optimizer, iters=$iters, g_tol=$g_tol)")
    println("============================================================")
    flush(stdout)

    v_dir = joinpath(algo_dir, "out", case_name * "_V")
    # If V-group job is still finalizing this case, wait up to 30 min for report.json + metrics.json + W_AO.h5
    t_wait0 = time()
    while !(isfile(joinpath(v_dir, "report.json")) && isfile(joinpath(v_dir, "metrics.json")) && isfile(joinpath(v_dir, "W_AO.h5")))
        (time() - t_wait0) > 1800.0 && error("Timed out waiting for V output directory: $v_dir")
        println("  waiting for $v_dir to finish ($(round(time() - t_wait0; digits=0))s)...")
        flush(stdout)
        sleep(30)
    end
    input_dir = find_v_case_input(algo_dir, case_name)
    cfg = JSON.parsefile(joinpath(v_dir, "scdm_config.json"))
    dr_v = JSON.parsefile(joinpath(v_dir, "disentangle-report.json"))
    rep_v = JSON.parsefile(joinpath(v_dir, "report.json"))
    m_sel_v = JSON.parsefile(joinpath(v_dir, "metrics_selection.json"))
    m_ho_v = JSON.parsefile(joinpath(v_dir, "metrics.json"))
    ref_sel_path = joinpath(v_dir, "reference_selection.json")
    ref_ho_path = joinpath(v_dir, "reference.json")

    semicore_drop = Int(something(get(rep_v, "semicore_excluded_bands", 0), 0))
    nb_keep = Int(cfg["num_band"])
    t_prep = @elapsed begin
        d = solver_inputs(input_dir)
        cfg_prep = deepcopy(cfg)
        cfg_prep["num_band"] = d.n
        data = job_scdm_entanglement.prepare(cfg_prep, d.H, d.S, d.B, d.pos, input_dir)
        semicore_drop > 0 && (data = slice_drop_low(data, semicore_drop))
        nb_keep < length(data.E[1]) && (data = slice_take_first(data, nb_keep))
    end
    mesh = Int.(cfg["kmesh"])
    lattice = Matrix{Float64}(2π * inv(d.B)')
    nk = length(data.E)
    nb = length(data.E[1])
    nw = Int(cfg["num_wann"])
    sform = String(get(cfg, "spread_form", "log"))
    init_method = String(get(cfg, "init_method", "scdm"))

    # Reconstruct exact frozen_ids and outer_ids matching V candidate
    if init_method == "pdwf"
        _, pd_audit, frozen_ids, outer_ids, _ = job_scdm_entanglement.pdwf_init(data.E, data.C, data.S, cfg)
    else
        frozen_ids = get(cfg, "scdm_frozen", false) ?
            [sort!(union(collect(1:get(cfg, "scdm_frozen_prefix", 0)),
                         scdm_entanglement.frozen_indices(data.E[k], cfg; k=k))) for k in 1:nk] :
            [Int[] for _ in 1:nk]
        outer_ids = nothing
    end

    # Reconstruct V's final U in the exact current eigenbasis C[k] using W_AO.h5
    W_AO = h5read(joinpath(v_dir, "W_AO.h5"), "W_AO")
    U_init, orth_recon = reconstruct_U_from_W_AO(W_AO, data.C, data.S)

    ws_tail = build_tail_workspace(data.E, lattice, mesh, data.ks, nb, nw)
    omega_init = spread_functional.get_Omega(data.K, U_init; spread_form=sform)
    ltail_init = get_L_tail(ws_tail, U_init)
    omega_v_rep = Float64(dr_v["Omega"])
    omega_diff = abs(omega_init - omega_v_rep)

    # Check frozen exactness and orthonormality of reconstructed U_init
    orth_err_init = maximum(norm(U_init[k]' * U_init[k] - I) for k in 1:nk)
    frz_err_init = 0.0
    for k in 1:nk
        ids = frozen_ids[k]
        isempty(ids) && continue
        Fk = Matrix{ComplexF64}(I, nb, nb)[:, ids]
        frz_err_init = max(frz_err_init, norm(Fk - U_init[k] * (U_init[k]' * Fk)))
    end

    # Verify V_start hr & metrics parity
    case_out = joinpath(out_dir, case_name)
    start_dir = joinpath(case_out, "V_start")
    m_sel_start, m_ho_start = write_and_score_U(start_dir, U_init, data.E, data.ks, mesh, lattice, ref_sel_path, ref_ho_path)
    sel_start = extract_score_summary(m_sel_start)
    ho_start = extract_score_summary(m_ho_start)
    sel_v = extract_score_summary(m_sel_v)
    ho_v = extract_score_summary(m_ho_v)

    @printf("  Prepared in %.1f s | mesh=%s nb=%d nw=%d init=%s\n", t_prep, string(mesh), nb, nw, init_method)
    @printf("  WS supercell: nR=%d n_tail_R=%d R_max=%.4f A R_c=%.4f A\n",
            size(ws_tail.R_ws, 2), ws_tail.n_tail_R, ws_tail.R_max, ws_tail.R_c)
    @printf("  V_start parity: Omega=%.6f vs V_rep=%.6f (diff=%.2e) | L_tail=%.6e eV^2\n",
            omega_init, omega_v_rep, omega_diff, ltail_init)
    @printf("  V_start constraints: orth_recon=%.2e orth=%.2e frz=%.2e\n", orth_recon, orth_err_init, frz_err_init)
    @printf("  V_start holdout RMS=%.4f meV (V_rep=%.4f) max=%.4f ghosts=%d | sel RMS=%.4f (V_rep=%.4f)\n",
            ho_start["rms_meV"], ho_v["rms_meV"], ho_start["max_meV"], ho_start["ghosts"],
            sel_start["rms_meV"], sel_v["rms_meV"])
    flush(stdout)

    omega_diff < 1e-3 || error("Omega parity mismatch for $case_name: $omega_init vs $omega_v_rep")
    frz_err_init < 1e-6 || error("Frozen constraint error on reconstructed U_init: $frz_err_init")
    abs(ho_start["rms_meV"] - ho_v["rms_meV"]) < 1e-3 || error("Holdout RMS parity mismatch for $case_name")

    case_record = Dict{String, Any}(
        "case" => case_name,
        "input_dir" => input_dir,
        "v_dir" => v_dir,
        "mesh" => mesh,
        "nk" => nk,
        "nb" => nb,
        "nw" => nw,
        "init_method" => init_method,
        "spread_form" => sform,
        "frozen_min" => minimum(length.(frozen_ids)),
        "frozen_max" => maximum(length.(frozen_ids)),
        "outer_min" => outer_ids === nothing ? nb : minimum(length.(outer_ids)),
        "outer_max" => outer_ids === nothing ? nb : maximum(length.(outer_ids)),
        "prepare_seconds" => t_prep,
        "R_max_angstrom" => ws_tail.R_max,
        "R_c_angstrom" => ws_tail.R_c,
        "n_ws_R" => size(ws_tail.R_ws, 2),
        "n_tail_R" => ws_tail.n_tail_R,
        "V_start" => Dict{String, Any}(
            "Omega" => omega_init,
            "Omega_V_report" => omega_v_rep,
            "Omega_parity_diff" => omega_diff,
            "L_tail" => ltail_init,
            "ratio_Ltail_over_Omega" => ltail_init / max(omega_init, eps()),
            "orthonormality_error" => orth_err_init,
            "frozen_projector_error" => frz_err_init,
            "selection" => sel_start,
            "holdout" => ho_start,
            "V_report_selection" => sel_v,
            "V_report_holdout" => ho_v,
        ),
        "variants" => Dict{String, Any}(),
    )

    for (vname, wt, wo) in VARIANTS
        var_dir = joinpath(case_out, vname)
        audit_path = joinpath(var_dir, "audit.json")
        if !overwrite && isfile(audit_path)
            println("  [$vname] loading cached audit from $audit_path")
            case_record["variants"][vname] = JSON.parsefile(audit_path)
            continue
        end
        println("  [$vname] running w_tail=$wt w_omega=$wo ...")
        flush(stdout)
        U_opt, aud = optimize_tail_joint_manifold(
            data.K, U_init, data.E, lattice, mesh, data.ks, frozen_ids;
            outer_ids=outer_ids, w_tail=wt, w_omega=wo, spread_form=sform,
            iters=iters, seconds=seconds, g_tol=g_tol, optimizer=optimizer,
        )
        m_sel, m_ho = write_and_score_U(var_dir, U_opt, data.E, data.ks, mesh, lattice, ref_sel_path, ref_ho_path)
        sel_s = extract_score_summary(m_sel)
        ho_s = extract_score_summary(m_ho)
        aud["variant"] = vname
        aud["selection"] = sel_s
        aud["holdout"] = ho_s
        aud["delta_holdout_rms_meV"] = ho_s["rms_meV"] - ho_start["rms_meV"]
        aud["delta_selection_rms_meV"] = sel_s["rms_meV"] - sel_start["rms_meV"]
        open(io -> JSON.print(io, aud, 2), audit_path, "w")
        case_record["variants"][vname] = aud

        @printf("    -> iters=%d (%s) %.1fs | grad=%.2e | Omega=%.4f L_tail=%.4e | ho_RMS=%.4f (d=%+.4f) max=%.4f ghosts=%d | sel_RMS=%.4f ghosts=%d\n",
                aud["iterations"], aud["stop_reason"], aud["seconds"], aud["projected_gradient_inf"],
                aud["Omega_final"], aud["L_tail_final"],
                ho_s["rms_meV"], aud["delta_holdout_rms_meV"], ho_s["max_meV"], ho_s["ghosts"],
                sel_s["rms_meV"], sel_s["ghosts"])
        flush(stdout)

        # Persist incremental case report
        open(io -> JSON.print(io, case_record, 2), joinpath(case_out, "case_summary.json"), "w")
    end

    return case_record
end

function main()
    length(ARGS) >= 2 || error("Usage: run_x2_tail.jl <algo_dir> <out_dir> [cases...]")
    algo_dir = ARGS[1]
    out_dir = ARGS[2]
    cases = length(ARGS) >= 3 ? ARGS[3:end] : DEFAULT_CASES
    optimizer = get(ENV, "AW_X2_OPTIMIZER", "lbfgs")
    iters = parse(Int, get(ENV, "AW_X2_ITERS", "2000"))
    g_tol = parse(Float64, get(ENV, "AW_X2_GTOL", "1e-6"))
    seconds = parse(Float64, get(ENV, "AW_X2_SECONDS", "1800.0"))
    overwrite = get(ENV, "AW_X2_OVERWRITE", "0") == "1"

    mkpath(out_dir)
    summary_path = joinpath(out_dir, "summary.json")
    summary = isfile(summary_path) ? JSON.parsefile(summary_path) : Dict{String, Any}(
        "meta" => Dict(
            "optimizer" => optimizer, "iters" => iters, "g_tol" => g_tol,
            "seconds_cap_per_variant" => seconds, "threads" => Threads.nthreads(),
            "blas_threads" => BLAS.get_num_threads(),
        ),
        "cases" => Dict{String, Any}(),
    )
    summary["meta"] = Dict(
        "optimizer" => optimizer, "iters" => iters, "g_tol" => g_tol,
        "seconds_cap_per_variant" => seconds, "threads" => Threads.nthreads(),
        "blas_threads" => BLAS.get_num_threads(),
    )

    for c in cases
        rec = run_case(algo_dir, out_dir, c; optimizer=optimizer, iters=iters, g_tol=g_tol,
                       seconds=seconds, overwrite=overwrite)
        summary["cases"][c] = rec
        open(io -> JSON.print(io, summary, 2), summary_path, "w")
    end
    println("\nALL DONE. Summary written to $summary_path")
end

main()
