# One-off, lightweight check of a solve cache before a large run:
# which training-mesh and validation-point eigenpairs (and inertia counts) are
# present via exact, TRS-folded or superset-sliced hits, and whether neighbour
# overlaps are stored. Nothing is re-solved or re-hashed beyond the one-time
# input fingerprint (memoised in <cache>/fingerprints.json).
#
#   julia --project=. workflow/cache_check.jl <deeph_dir> <cache_root> [config.toml]
using JSON, HDF5, SHA, TOML, LinearAlgebra, SparseArrays
const ROOT = dirname(@__DIR__)
include(joinpath(ROOT, "kmesh.jl"))
using .kmesh
include(joinpath(ROOT, "jobs/eigen_cache.jl"))
include(joinpath(ROOT, "workflow/fewband_lib.jl"))
using .FewbandLib

function main(args)
    length(args) in (2, 3) || (println(stderr, "Usage: cache_check.jl <deeph_dir> <cache_root> [config.toml]"); return 2)
    pre, root = abspath(args[1]), abspath(args[2])
    opts = length(args) == 3 ? TOML.parsefile(args[3]) : first(load_options(pre))
    info = isfile(joinpath(pre, "info.json")) ? JSON.parsefile(joinpath(pre, "info.json")) : Dict()
    ef = get(opts, "fermi_energy_eV", get(info, "fermi_level", nothing))
    isnothing(ef) && error("Fermi level unknown: set fermi_energy_eV")
    channel = get(opts, "spin_channel", nothing)
    # Lightweight TRS check from info.json (spinless or collinear per-channel H(R) are real).
    spinful = Bool(get(info, "spinful", get(info, "isspinful", false)))
    trs = !spinful || !isnothing(channel)
    # Dimension is only needed to cap num_band; use a large value, the cap never binds for TBG.
    params = resolve_parameters(opts, typemax(Int) ÷ 2; target_hint=get(opts, "target_count", nothing))[1]
    mesh, nb = params["kmesh"], params["num_band"]
    t = @elapsed directory = eigen_cache_directory(root, pre; channel, create=false)
    train = collect(eachcol(kmesh.constructmeshkpts(mesh)))
    valid = [(collect(I.I) .- 0.5) ./ mesh for I in CartesianIndices(Tuple(mesh))]
    foreach(k -> (k[mesh .== 1] .= 0), valid)

    tr_modes = [probe_eigenpair(directory, k, ef, nb, false; trs) for k in train]
    va_modes = [probe_eigenpair(directory, k, ef, nb, false; trs) for k in vec(valid)]
    tr_in = [probe_inertia(directory, k, ef; trs) for k in train]
    va_in = [probe_inertia(directory, k, ef; trs) for k in vec(valid)]

    is_ok(s) = s in (:exact, :trs, :superset, :superset_trs)
    tally_eigen(v) = Dict(
        "ok" => count(is_ok, v),
        "exact" => count(==(:exact), v),
        "trs" => count(==(:trs), v),
        "superset" => count(==(:superset), v),
        "superset_trs" => count(==(:superset_trs), v),
        "missing" => count(==(:missing), v),
        "unreadable" => count(==(:unreadable), v),
    )
    tally_inertia(v) = Dict(
        "ok" => count(s -> s in (:exact, :trs), v),
        "exact" => count(==(:exact), v),
        "trs" => count(==(:trs), v),
        "missing" => count(==(:missing), v),
    )

    report = Dict(
        "cache_directory" => directory,
        "fingerprint_seconds" => t,
        "fermi_energy_eV" => ef,
        "num_band" => nb,
        "kmesh" => mesh,
        "spin_channel" => channel,
        "trs_enabled" => trs,
        "training" => tally_eigen(tr_modes),
        "validation" => tally_eigen(va_modes),
        "inertia_training" => tally_inertia(tr_in),
        "inertia_validation" => tally_inertia(va_in),
        "missing_training_k" => [k for (k, s) in zip(train, tr_modes) if !is_ok(s)],
        "missing_validation_k" => [k for (k, s) in zip(vec(valid), va_modes) if !is_ok(s)],
        "neighbor_files" => isdir(directory) ? filter(f -> startswith(f, "neighbors-"), readdir(directory)) : String[],
    )
    JSON.print(stdout, report, 2)
    println()
    return all(is_ok, tr_modes) && all(is_ok, va_modes) ? 0 : 1
end
exit(main(ARGS))
