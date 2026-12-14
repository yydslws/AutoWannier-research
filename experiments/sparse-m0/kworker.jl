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
    ef = Float64(request["ef"])
    nb = Int(request["nb"])
    sym_pool = PardisoSymbolicPool()
    try
        for idx in indices
            Random.seed!(1206 + idx)
            k = request["points"][idx]
            inertia_ref = Ref(-1)
            elapsed = @elapsed e, c = cached_eigenpairs(directory, k, ef, nb, false; trs) do
                if trs && _nf_is_trim_k(k)
                    h, s = bloch_sparse_real(d.H, k), bloch_sparse_real(d.S, k)
                    near_fermi(h, s, ef, nb; sym_pool=sym_pool, inertia_out=inertia_ref)
                else
                    h, s = bloch_sparse(d.H, k), bloch_sparse(d.S, k)
                    near_fermi(h, s, ef, nb; sym_pool=sym_pool, inertia_out=inertia_ref)
                end
            end
            if inertia_ref[] >= 0 && !isnothing(directory)
                cached_inertia(() -> inertia_ref[], directory, k, ef; trs=trs)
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
    finally
        release!(sym_pool)
    end
end
compute_shards(ARGS[1], parse.(Int, ARGS[2:end]))
