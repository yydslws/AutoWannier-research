#!/usr/bin/env julia
# Reusable CLI for shifted-mesh projection correction & auto-select winner export.
# Subcommands:
#   shift       --model DIR --ao DIR --axis 1|2|3 --out D_axis.h5 [--trs-half] [--cheap-win lo,hi] [--cheap-buf 0.10] [--save-deltas]
#   export      --model DIR --d-files f1[,f2,...] --out-dir DIR [--keep-frac 1.0] [--alpha 1.0] [--rank-mode proj|frob] [--win lo,hi]
#   auto-select --model DIR --d-files f1[,f2,...] --ref-json PATH --out-dir DIR [--tol 10.0] [--expected-query-k 1000] [--alphas 0.5,0.75,1.0] [--keep-fracs 0.5,0.75,1.0] [--export-hr] [--dry-run]
using LinearAlgebra, SparseArrays, JSON, HDF5, Printf
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "workflow/shifted_correction.jl"))
include(joinpath(ROOT, "workflow/shifted_select.jl"))
include(joinpath(ROOT, "workflow/edge_match.jl"))
isfile(joinpath(ROOT, "workflow/shifted_probe.jl")) && include(joinpath(ROOT, "workflow/shifted_probe.jl"))
include(joinpath(ROOT, "workflow/shifted_auto_hook.jl"))
using .ShiftedCorrection
using .ShiftedSelect
using .EdgeMatch
using .ShiftedAutoHook

function parse_flags(args)
    d = Dict{String,Any}()
    i = 1
    while i <= length(args)
        a = args[i]
        if startswith(a, "--")
            k = a[3:end]
            if k in ("trs-half", "save-deltas", "no-copy-meta", "dry-run", "export-hr")
                d[k] = true
                i += 1
            else
                i + 1 <= length(args) || error("Missing value for flag $a")
                d[k] = args[i + 1]
                i += 2
            end
        else
            error("Unexpected positional arg: $a")
        end
    end
    return d
end

function parse_win(s)
    isnothing(s) && return nothing
    p = parse.(Float64, split(s, ","))
    length(p) == 2 || error("Expected lo,hi window, got $s")
    return (p[1], p[2])
end

length(ARGS) >= 1 || error("Usage: shifted_correction.jl <shift|export|auto-select> [flags]")
cmd = ARGS[1]
fl = parse_flags(ARGS[2:end])

if cmd == "shift"
    for f in ("scdm_utils.jl", "kmesh.jl", "spread_functional.jl", "maximally_localized.jl", "scdm_entanglement.jl",
              "subspace_opt.jl", "jobs/job_scdm_entanglement.jl", "workflow/inertia.jl", "workflow/physical_predicates.jl",
              "workflow/window_bracket.jl", "workflow/spin_mode.jl", "workflow/solver_inputs.jl")
        include(joinpath(ROOT, f))
    end
    m = load_base_model(fl["model"])
    W = reconstruct_W_ao(m)
    d_solver = solver_inputs(fl["ao"])
    ax = parse(Int, fl["axis"])
    out_p = fl["out"]
    trs_half = get(fl, "trs-half", false)
    save_deltas = get(fl, "save-deltas", false)
    cheap_win = haskey(fl, "cheap-win") ? parse_win(fl["cheap-win"]) : nothing
    cheap_buf = haskey(fl, "cheap-buf") ? parse(Float64, fl["cheap-buf"]) : 0.10
    compute_shift_axis(m, W, d_solver, job_scdm_entanglement.bloch_sparse, ax, out_p;
                       trs_half=trs_half, cheap_win=cheap_win, cheap_buf=cheap_buf, save_deltas=save_deltas)
elseif cmd == "export"
    m = load_base_model(fl["model"])
    d_paths = String.(split(fl["d-files"], ","))
    D_items = [load_d_file(p) for p in d_paths]
    out_dir = fl["out-dir"]
    keep_frac = haskey(fl, "keep-frac") ? parse(Float64, fl["keep-frac"]) : 1.0
    a_val = haskey(fl, "alpha") ? parse(Float64, fl["alpha"]) : 1.0
    rank_mode = Symbol(get(fl, "rank-mode", "proj"))
    win = haskey(fl, "win") ? parse_win(fl["win"]) : nothing
    copy_meta = !get(fl, "no-copy-meta", false)
    export_corrected_hr(m, D_items, out_dir; keep_frac=keep_frac, rank_mode=rank_mode,
                        win=win, alphas=(a_val, a_val, a_val), copy_meta=copy_meta)
elseif cmd == "auto-select"
    m = load_base_model(fl["model"])
    d_paths = String.(split(fl["d-files"], ","))
    D_items = [load_d_file(p) for p in d_paths]
    ref = JSON.parsefile(fl["ref-json"])
    win = (Float64(ref["window"][1]), Float64(ref["window"][2]))
    tol_meV = parse(Float64, get(fl, "tol", "10.0"))
    exp_qk = parse(Float64, get(fl, "expected-query-k", "1000.0"))
    alphas_try = parse.(Float64, split(get(fl, "alphas", "0.5,0.75,1.0"), ","))
    kfs_try = parse.(Float64, split(get(fl, "keep-fracs", "0.5,0.75,1.0"), ","))
    out_dir = fl["out-dir"]
    dry_run = get(fl, "dry-run", false)
    export_hr = get(fl, "export-hr", false) && !dry_run

    res = run_shifted_auto_select(
        m, D_items, ref;
        tol_meV=tol_meV, expected_query_k=exp_qk,
        alphas=alphas_try, keep_fracs=kfs_try,
        need_export_hr=export_hr, cold_load=export_hr,
        need_build_d=false, build_d_s=0.0, rank_mode=:proj,
    )
    w = res.winner
    mkpath(out_dir)
    open(joinpath(out_dir, "auto_select_summary.json"), "w") do io
        JSON.print(io, res.summary, 2)
    end
    @printf("auto-select winner=%s status=%s rms=%.2f sp/ms=%d/%d near=%d/%d (rejected %d)\n",
            w[:id], res.sel.status, w[:edge_match]["rms_meV"],
            w[:edge_match]["true_spurious"], w[:edge_match]["true_missing"],
            w[:edge_match]["near_ef_spurious"], w[:edge_match]["near_ef_missing"], length(res.sel.rejected))
    if export_hr && !w[:is_base]
        a = Float64(w[:alpha])
        export_corrected_hr(m, D_items, out_dir; keep_frac=Float64(w[:keep_frac]), rank_mode=:proj,
                            win=win, alphas=(a, a, a), copy_meta=true,
                            updated_edge_match=w[:edge_match], selection_summary=res.summary)
    elseif !w[:is_base]
        println("winner selected in memory via factored operator; skipping wannier90_hr.dat export (pass --export-hr to export)")
    else
        println("winner is raw base model; skipping corrected wannier90_hr.dat export")
    end
else
    error("Unknown subcommand: $cmd")
end
