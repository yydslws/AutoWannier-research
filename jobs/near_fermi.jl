using Arpack, Pardiso, LinearMaps
include("eigen_cache.jl")
include("block_krylov_schur.jl")
using ..scdm_utils: construct_linear_map, s_orthonormal_eigenpairs

function bloch_sparse(blocks, k)
    a = sum(cis(2π * dot(k, r)) * v for (r, v) in blocks)
    return (a + a') / 2
end

function _sparse_solver_mode(n::Int, nb::Int)
    mode = lowercase(strip(get(ENV, "AW_SPARSE_SOLVER", "auto")))
    if mode == "block_krylov" || mode == "bks"
        return :block_krylov
    elseif mode == "arpack"
        return :arpack
    else
        # Auto-enable multi-RHS Block Krylov-Schur on large sparse systems (3x+ faster at FP64 machine precision)
        return (n >= 4096 && nb >= 16) ? :block_krylov : :arpack
    end
end

function near_fermi(h, s, ef, nb; dense=false, tol=1e-11)
    n = size(h, 1)
    if dense
        1 <= nb <= n || error("Invalid number of interior eigenpairs")
        f = eigen(Hermitian(Matrix(h)), Hermitian(Matrix(s)))
        nb == n && return f.values, f.vectors
        ids = sort(partialsortperm(abs.(f.values .- ef), 1:nb))
        return f.values[ids], f.vectors[:, ids]
    end
    1 <= nb < n - 1 || error("Invalid number of interior eigenpairs")
    A = h - ef * s
    ps = MKLPardisoSolver()
    set_matrixtype!(ps, Pardiso.COMPLEX_HERM_INDEF)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    A_pardiso = get_matrix(ps, A, :N)
    try
        b0 = zeros(ComplexF64, n)
        set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
        pardiso(ps, A_pardiso, b0)

        if _sparse_solver_mode(n, nb) == :block_krylov
            e_bks, c_bks, ok, res_bks = block_krylov_schur_si(h, s, ps, A_pardiso, Float64(ef), nb; residual_tol=1e-7)
            if ok
                return e_bks, c_bks
            end
            @warn "Block Krylov-Schur did not reach 1e-7 residual (got $res_bks); falling back to Arpack on same LU factorization"
        end

        op = LinearMap{ComplexF64}(
            (y, x) -> begin
                set_phase!(ps, Pardiso.SOLVE_ITERATIVE_REFINE)
                pardiso(ps, y, A_pardiso, s * x)
            end,
            n;
            ismutating=true,
        )
        d, x, nconv = eigs(op; nev=nb, which=:LM, tol=tol, maxiter=2000)
        nconv == nb || error("Only $nconv of $nb eigenpairs converged")
        e, c = s_orthonormal_eigenpairs(real.(inv.(d)) .+ ef, x, s)
        sc = s * c
        defect = h * c - sc * Diagonal(e)
        residual = maximum(norm(view(defect, :, i)) / max(norm(view(sc, :, i)), eps()) for i in eachindex(e))
        residual < 1e-7 || error("Interior eigenpair residual $residual eV")
        return e, c
    finally
        set_phase!(ps, Pardiso.RELEASE_ALL)
        pardiso(ps)
    end
end

# A request directory is unique to one batch. Array workers read the same immutable request.
function shard_request(deeph, ks, ef, nb)
    return Dict("input" => realpath(deeph), "points" => collect(eachcol(ks)), "ef" => ef, "nb" => nb)
end

function local_shards(dir, request, workers, cpus; cache=nothing)
    path = joinpath(dir, "request.json")
    open(io -> JSON.print(io, request), path, "w")
    cache_env = isnothing(cache) ? "" : abspath(cache)
    solver = joinpath(@__DIR__, "../experiments/sparse-m0/kworker.jl")
    threads = string(max(1, cpus ÷ workers))
    @sync for id in 1:workers
        indices = collect(id:workers:length(request["points"]))
        cmd = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) $solver $path $indices`
        @async Base.run(addenv(cmd, "AW_WORKER_CACHE" => cache_env, "MKL_NUM_THREADS" => threads, "OPENBLAS_NUM_THREADS" => threads, "OMP_NUM_THREADS" => threads))
    end
end

function read_shards(dir, request)
    stored = read(joinpath(dir, "request.json"), String)
    JSON.parse(stored) == request || error("Shard request does not match the current solve")
    return map(eachindex(request["points"])) do idx
        h5open(joinpath(dir, "k-$idx.h5"), "r") do f
            read(f["request"]) == stored && read(f["index"]) == idx || error("Wrong k shard")
            return read(f["energy"]), read(f["vectors"]), read(f["peak_bytes"])
        end
    end
end

struct LazyBlochS <: AbstractVector{SparseMatrixCSC{ComplexF64,Int}}
    S_R::Dict{Vector{Int}, SparseMatrixCSC{ComplexF64,Int}}
    ks::Matrix{Float64}
end
Base.size(L::LazyBlochS) = (size(L.ks, 2),)
Base.getindex(L::LazyBlochS, i::Int) = bloch_sparse(L.S_R, L.ks[:, i])

function prepare_interior(config, H_R, S_R, B, pos, deeph, ks, mesh, build_neighbors)
    ef = config["fermi_level"]
    nb = get(config, "num_band", 32)
    dense = config["eigensolver"] == "dense_interior"
    channel = get(config, "spin_channel", nothing)
    trs = is_real_hs(H_R, S_R)
    E = Vector{Float64}[]
    C = Matrix{ComplexF64}[]
    peaks = Int[]
    cpus = Int(get(config, "node_cpus", 24))
    peak = get(config, "single_k_peak_bytes", nothing)
    budget = get(config, "node_memory_bytes", 93 * 2^30)
    workers = isnothing(peak) ? 1 : min(cpus, get(config, "max_k_workers", cpus), size(ks, 2), max(1, floor(Int, 0.8 * budget / peak)))
    shards = get(config, "k_shard_dir", get(ENV, "AW_K_SHARDS", nothing))
    cache = get(config, "eigen_cache_dir", get(ENV, "AW_EIGEN_CACHE", nothing))
    directory = eigen_cache_directory(cache, deeph; channel)
    n = size(first(values(H_R)), 1)
    lazy_s = n > 4096
    S_eager = SparseMatrixCSC{ComplexF64,Int}[]
    isdefined(Main, :RunTiming) && Main.RunTiming.phase!("k_solve")
    solve_seconds = @elapsed begin
        if !dense && (shards !== nothing || (n <= 20000 && workers > 1))
            request = shard_request(deeph, ks, ef, nb)
            results = if shards !== nothing
                read_shards(shards, request)
            else
                mktempdir() do dir
                    local_shards(dir, request, workers, cpus; cache)
                    read_shards(dir, request)
                end
            end
            for (idx, (e, c, peak_bytes)) in enumerate(results)
                push!(E, e); push!(C, c); push!(peaks, peak_bytes)
                lazy_s || push!(S_eager, bloch_sparse(S_R, ks[:, idx]))
            end
        else
            for k in eachcol(ks)
                s_local = lazy_s ? nothing : bloch_sparse(S_R, k)
                # Lazy H(k) & S(k) assembly: skip sparse Bloch assembly completely on cache hit for large n.
                e, c = cached_eigenpairs(directory, k, ef, nb, dense; trs) do
                    s_use = isnothing(s_local) ? bloch_sparse(S_R, k) : s_local
                    h = bloch_sparse(H_R, k)
                    near_fermi(h, s_use, ef, nb; dense)
                end
                push!(E, e); push!(C, c)
                lazy_s || push!(S_eager, s_local)
                push!(peaks, Sys.maxrss())
            end
        end
    end
    S = lazy_s ? LazyBlochS(S_R, ks) : S_eager
    isdefined(Main, :RunTiming) && Main.RunTiming.phase!("neighbor_overlaps")
    overlap_seconds = @elapsed K = build_neighbors ? cached_neighbors(directory, mesh, ef, nb, dense, get(config, "overlap_mode", "midpoint"), C) do
        kmesh.get_kpoints(mesh, B, C, S_R, pos; config, deeph_dir=deeph)
    end : nothing
    return (; E, C, S, K, ks, offset=0, full_E=E, worker_peak_bytes=peaks, solve_seconds, overlap_seconds)
end
