using LinearAlgebra, SparseArrays, HDF5, JSON, Random, DelimitedFiles
const ROOT = normpath(joinpath(@__DIR__, "../.."))
include(joinpath(ROOT, "scdm_utils.jl"))
include(joinpath(ROOT, "workflow/solver_inputs.jl"))
include(joinpath(ROOT, "jobs/near_fermi.jl"))

function compute_shards(request_path, indices)
    request = JSON.parsefile(request_path)
    d = solver_inputs(request["input"])
    trs = is_real_hs(d.H, d.S)
    channel = get(request, "spin_channel", get(ENV, "AW_SPIN_CHANNEL", nothing))
    (isnothing(channel) || isempty(string(channel))) && (channel = nothing)
    root = get(ENV, "AW_WORKER_CACHE", get(ENV, "AW_EIGEN_CACHE", ""))
    directory = eigen_cache_directory(isempty(root) ? nothing : root, request["input"]; channel)
    for idx in indices
        Random.seed!(1206 + idx)
        k = request["points"][idx]
        elapsed = @elapsed e, c = cached_eigenpairs(directory, k, request["ef"], request["nb"], false; trs) do
            h, s = bloch_sparse(d.H, k), bloch_sparse(d.S, k)
            near_fermi(h, s, request["ef"], request["nb"])
        end
        dest = joinpath(dirname(request_path), "k-$idx.h5")
        tmp = tempname(dirname(dest))
        h5open(tmp, "w") do f
            f["energy"] = e
            f["vectors"] = c
            f["seconds"] = elapsed
            f["peak_bytes"] = Sys.maxrss()
            f["request"] = read(request_path, String)
            f["index"] = idx
        end
        mv(tmp, dest; force=true)
    end
end
compute_shards(ARGS[1], parse.(Int, ARGS[2:end]))
