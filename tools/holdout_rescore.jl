# Post-hoc hold-out rescoring of finished fewband runs (no re-optimization): rebuilds the reference
# spectrum on a dense hold-out set and rescores the run's wannier90_hr.dat. Minutes for tens of runs.
# Usage: julia --project=. tools/holdout_rescore.jl cases.tsv out.json
# cases.tsv: name <TAB> out_dir <TAB> input_dir <TAB> spin_channel (or -)
const AW_ROOT = get(ENV, "AW_ROOT", normpath(joinpath(@__DIR__, "..")))
include(joinpath(AW_ROOT, "workflow", "fewband.jl"))
using JSON

function rescore(name, out, pre, ch)
    rep = JSON.parsefile(joinpath(out, "report.json"))
    refsel = JSON.parsefile(joinpath(out, isfile(joinpath(out, "reference_selection.json")) ?
                                      "reference_selection.json" : "reference.json"))
    win = refsel["window"]; hw = refsel["hw"]
    (isnothing(win) && isnothing(hw)) && return Dict("name" => name, "skipped" => "band-index target")
    d = solver_inputs(pre)
    spin, _ = detect_spin_mode(d)
    spin == "collinear" && (d = channel_inputs(d, ch))
    mesh = holdout_mesh_for(Int.(rep["kmesh"]), d.n)
    hpts = holdout_points(mesh)
    cfg = Dict{String,Any}("num_band" => rep["parameters"]["num_band"])
    trs = job.is_real_hs(d.H, d.S)
    t = @elapsed (hr, he2, hf) = reference_spectra(d, hpts, Float64(refsel["ef"]), hw, cfg, nothing;
        trs, dense=d.n <= 512, win=isnothing(win) ? nothing : (Float64(win[1]), Float64(win[2])),
        true_ef=Float64(something(refsel["true_ef"], refsel["ef"])))
    tmp = mktempdir()
    cp(joinpath(out, "wannier90_hr.dat"), joinpath(tmp, "wannier90_hr.dat"))
    open(io -> JSON.print(io, (; points=hpts, ref=hr, ef=refsel["ef"], true_ef=refsel["true_ef"], hw,
                               window=win, ref_ef2=he2, ref_full=hf)), joinpath(tmp, "reference.json"), "w")
    run(`$(get(ENV, "AW_PYTHON", "python3")) $(joinpath(AW_ROOT, "workflow", "fewband_score.py")) $tmp`)
    m = JSON.parsefile(joinpath(tmp, "metrics.json"))
    rm(tmp; recursive=true)
    g(x) = something(get(x, "excess_window_states", 0), 0) + something(get(x, "unmatched_inside_target_span", 0), 0)
    return Dict("name" => name, "status_reported" => rep["status"], "kmesh" => mesh,
                "selection_rms_meV" => rep["target_rms_meV"], "holdout_rms_meV" => m["target_rms_meV"],
                "selection_max_meV" => rep["target_max_meV"], "holdout_max_meV" => m["target_max_meV"],
                "selection_ghosts" => g(rep), "holdout_ghosts" => g(m),
                "tolerance_meV" => get(rep, "tolerance_meV", nothing), "holdout_points" => length(hpts),
                "seconds" => round(t; digits=1))
end

rows = Any[]
for line in eachline(ARGS[1])
    isempty(strip(line)) && continue
    name, out, pre, ch = split(line, '\t')
    row = try
        rescore(name, out, pre, ch == "-" ? nothing : String(ch))
    catch err
        Dict("name" => name, "error" => sprint(showerror, err)[1:min(end, 300)])
    end
    push!(rows, row)
    println(JSON.json(row)); flush(stdout)
    open(io -> JSON.print(io, rows, 2), ARGS[2], "w")
end
