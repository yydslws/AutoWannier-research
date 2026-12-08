# One-off, lightweight check of a solve cache before a large run:
# which training-mesh and validation-point eigenpairs are present and readable,
# and whether the neighbour overlaps are stored. Nothing is re-solved or re-hashed
# beyond the one-time input fingerprint (memoised in <cache>/fingerprints.json).
#
#   julia --project=. workflow/cache_check.jl <deeph_dir> <cache_root> [config.toml]
using JSON, HDF5, SHA, TOML, LinearAlgebra, SparseArrays
const ROOT = dirname(@__DIR__)
include(joinpath(ROOT,"kmesh.jl"))
using .kmesh
include(joinpath(ROOT,"jobs/eigen_cache.jl"))
include(joinpath(ROOT,"workflow/fewband_lib.jl"))
using .FewbandLib

function main(args)
    length(args) in (2,3) || (println(stderr,"Usage: cache_check.jl <deeph_dir> <cache_root> [config.toml]"); return 2)
    pre, root = abspath(args[1]), abspath(args[2])
    opts = length(args)==3 ? TOML.parsefile(args[3]) : first(load_options(pre))
    info = isfile(joinpath(pre,"info.json")) ? JSON.parsefile(joinpath(pre,"info.json")) : Dict()
    ef = get(opts,"fermi_energy_eV",get(info,"fermi_level",nothing))
    isnothing(ef) && error("Fermi level unknown: set fermi_energy_eV")
    # Dimension is only needed to cap num_band; use a large value, the cap never binds for TBG.
    params = resolve_parameters(opts,typemax(Int)÷2; target_hint=get(opts,"target_count",nothing))[1]
    mesh, nb = params["kmesh"], params["num_band"]
    t = @elapsed directory = eigen_cache_directory(root,pre)
    train = collect(eachcol(kmesh.constructmeshkpts(mesh)))
    valid = [(collect(I.I).-0.5)./mesh for I in CartesianIndices(Tuple(mesh))]
    foreach(k->(k[mesh.==1] .= 0), valid)
    status(k) = begin
        path = joinpath(directory,bytes2hex(sha256(eigen_key(k,ef,nb,false))) * ".h5")
        isfile(path) || return "missing"
        ok = _read_valid(f->(length(read(f["energy"]))==nb ? true : nothing), path)
        isnothing(ok) ? "unreadable" : "ok"
    end
    tally(v) = Dict(s=>count(==(s),v) for s in ("ok","missing","unreadable"))
    tr, va = status.(train), status.(vec(valid))
    report = Dict("cache_directory"=>directory,"fingerprint_seconds"=>t,"fermi_energy_eV"=>ef,"num_band"=>nb,"kmesh"=>mesh,
        "training"=>tally(tr),"validation"=>tally(va),
        "missing_training_k"=>[k for (k,s) in zip(train,tr) if s!="ok"],
        "neighbor_files"=>filter(f->startswith(f,"neighbors-"),readdir(directory)))
    JSON.print(stdout,report,2)
    println()
    return all(==("ok"),tr) && all(==("ok"),va) ? 0 : 1
end
exit(main(ARGS))
