#!/usr/bin/env julia
# Reusable CLI for task 52/55/56 shifted-mesh projection correction & Hermitianized HR export.
# Subcommands:
#   shift  --model DIR --ao DIR --axis 1|2|3 --out D_axis.h5 [--trs-half] [--cheap-win lo,hi] [--cheap-buf 0.10] [--save-deltas]
#   export --model DIR --d-files f1[,f2,...] --out-dir DIR [--keep-frac 1.0] [--rank-mode proj|frob] [--win lo,hi]
using LinearAlgebra, SparseArrays, JSON, HDF5
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "workflow/shifted_correction.jl"))
using .ShiftedCorrection

function parse_flags(args)
    d = Dict{String,Any}()
    i = 1
    while i <= length(args)
        a = args[i]
        if startswith(a, "--")
            k = a[3:end]
            if k in ("trs-half", "save-deltas", "no-copy-meta")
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

length(ARGS) >= 1 || error("Usage: shifted_correction.jl <shift|export> [flags]")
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
    rank_mode = Symbol(get(fl, "rank-mode", "proj"))
    win = haskey(fl, "win") ? parse_win(fl["win"]) : nothing
    copy_meta = !get(fl, "no-copy-meta", false)
    export_corrected_hr(m, D_items, out_dir; keep_frac=keep_frac, rank_mode=rank_mode, win=win, copy_meta=copy_meta)
else
    error("Unknown subcommand: $cmd")
end
