#!/usr/bin/env julia
# Clean, reusable k-point parallel cache prefill worker (Task 54).
# Uses the exact same cache key (k, solve centre ef, nb, trs) and SolverPrecisionPolicy as fewband.jl.
# Usage:
#   julia tools/kpoint_prefill.jl --input DIR --cache-root DIR --ef F --nb I --mesh N1,N2,N3 \
#         [--worker-id 0] [--n-workers 1] [--precision auto-ram-relief|fp64|fp32-ir-gmres] [--out-json PATH]
using LinearAlgebra, SparseArrays, HDF5, JSON, Random
const ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "scdm_utils.jl"))
include(joinpath(ROOT, "workflow/solver_inputs.jl"))
include(joinpath(ROOT, "jobs/near_fermi.jl"))
include(joinpath(ROOT, "workflow/mixed_precision_solver.jl"))
include(joinpath(ROOT, "workflow/physical_predicates.jl"))
include(joinpath(ROOT, "workflow/solver_precision_policy.jl"))
using .SolverPrecisionPolicy

function parse_flags(args)
    d = Dict{String,Any}()
    i = 1
    while i <= length(args)
        a = args[i]
        startswith(a, "--") || error("Unexpected arg: $a")
        k = a[3:end]
        i + 1 <= length(args) || error("Missing value for $a")
        d[k] = args[i + 1]
        i += 2
    end
    return d
end

fl = parse_flags(ARGS)
inp = fl["input"]
root = fl["cache-root"]
ef = parse(Float64, fl["ef"])
nb = parse(Int, fl["nb"])
mesh = parse.(Int, split(fl["mesh"], ","))
length(mesh) == 3 || error("--mesh expects N1,N2,N3")
w = parse(Int, get(fl, "worker-id", "0"))
nwk = parse(Int, get(fl, "n-workers", "1"))
req_prec = get(fl, "precision", "auto-ram-relief")
out_json = get(fl, "out-json", nothing)

t_start = time()
d = solver_inputs(inp)
trs = is_real_hs(d.H, d.S)
nnz_H = PhysicalPredicates.bloch_union_nnz(d.H, d.n)
lat = Matrix{Float64}(2π * inv(d.B)')
p_axes = PhysicalPredicates.detect_periodic_axes(lat, collect(keys(d.H)); H_R=d.H, S_R=d.S, n=d.n)
lu_est = PhysicalPredicates.estimate_lu_memory_gb(d.n, nnz_H; is_real=false, dim=count(p_axes))
quota, qsrc = detect_ram_quota_gb()
nnz_H_res = max(nnz_H, sum(nnz, values(d.H); init=0))
eff_prec, sp_info = decide_solver_precision(req_prec, "sparse_interior", lu_est, quota;
                                            quota_source=qsrc, n_ao=d.n, nb=nb, nnz_H=nnz_H_res, nthreads=Threads.nthreads())
directory = eigen_cache_directory(root, inp)
ks = [Float64[i / mesh[1], j / mesh[2], l / mesh[3]] for i in 0:mesh[1]-1 for j in 0:mesh[2]-1 for l in 0:mesh[3]-1]
key(k) = ntuple(a -> mod(round(Int, k[a] * mesh[a]), mesh[a]), 3)
seen = Set{NTuple{3,Int}}()
uniq = Vector{Vector{Float64}}()
for k in ks
    trs && (key(-k) in seen) && continue
    push!(seen, key(k))
    push!(uniq, k)
end
mine = [uniq[i] for i in reverse(eachindex(uniq)) if (length(uniq) - i) % nwk == w]
println("prefill worker $(w)/$(nwk): prec=$(eff_prec) ($(sp_info["reason"])), lu_est=$(sp_info["lu_mem_est_gb"])GB, quota=$(sp_info["ram_quota_gb"])GB ($(qsrc)), unique=$(length(uniq)), mine=$(length(mine)), dir=$(directory)")
flush(stdout)

records = Dict{String,Any}[]
sym_pool = PardisoSymbolicPool()
try
    for k in mine
        st = probe_eigenpair(directory, k, ef, nb, false; trs=trs)
        if st in (:exact, :trs, :superset, :superset_trs)
            println("k=$(k): cache hit ($(st))")
            push!(records, Dict("k" => k, "status" => String(st), "t_s" => 0.0, "is_real" => trs && _nf_is_trim_k(k)))
            continue
        end
        Random.seed!(1206)
        inertia_ref = Ref(-1)
        is_r = trs && _nf_is_trim_k(k)
        t_k = @elapsed cached_eigenpairs(directory, k, ef, nb, false; trs=trs) do
            Hk = is_r ? bloch_sparse_real(d.H, k) : bloch_sparse(d.H, k)
            Sk = is_r ? bloch_sparse_real(d.S, k) : bloch_sparse(d.S, k)
            if eff_prec in (:fp32_ir, :fp32_ir_gmres)
                e, v, _ = near_fermi_mixed_precision(Hk, Sk, ef, nb; mode=eff_prec, eig_tol=1e-8, allow_fallback=true)
                (e, v)
            else
                near_fermi(Hk, Sk, ef, nb; sym_pool=sym_pool, inertia_out=inertia_ref)
            end
        end
        inertia_ref[] >= 0 && cached_inertia(() -> inertia_ref[], directory, k, ef; trs=trs)
        rss_gb = Sys.maxrss() / (1024.0^3)
        println("k=$(k): solved ($(eff_prec), real=$(is_r)) in $(round(t_k; digits=1)) s, maxrss $(round(rss_gb; digits=1)) GB")
        flush(stdout)
        push!(records, Dict("k" => k, "status" => "solved", "t_s" => round(t_k; digits=2), "is_real" => is_r, "maxrss_gb" => round(rss_gb; digits=2)))
    end
finally
    release!(sym_pool)
end

summary = Dict{String,Any}(
    "worker_id" => w, "n_workers" => nwk, "mesh" => mesh, "nb" => nb, "ef" => ef,
    "precision" => sp_info, "n_unique" => length(uniq), "n_mine" => length(mine),
    "n_solved" => count(r -> r["status"] == "solved", records),
    "wall_s" => round(time() - t_start; digits=2),
    "peak_rss_gb" => round(Sys.maxrss() / (1024.0^3); digits=2),
    "cache_dir" => directory, "records" => records,
)
if !isnothing(out_json)
    mkpath(dirname(abspath(out_json)))
    open(out_json, "w") do io; JSON.print(io, summary, 2); end
end
println("prefill worker $(w)/$(nwk) done: wall=$(summary["wall_s"])s solved=$(summary["n_solved"])/$(length(mine)) peak_rss=$(summary["peak_rss_gb"])GB")
