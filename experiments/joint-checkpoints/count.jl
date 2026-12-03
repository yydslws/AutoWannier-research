using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, JLD
const ROOT = normpath(joinpath(@__DIR__, "../.."))
for file in ("scdm_utils.jl", "kmesh.jl", "spread_functional.jl", "maximally_localized.jl",
             "scdm_entanglement.jl", "subspace_opt.jl", "jobs/job_scdm_entanglement.jl", "workflow/solver_inputs.jl")
    include(joinpath(ROOT, file))
end
BLAS.set_num_threads(1)

function count_rule(request)
    cfg = JSON.parsefile(request["config"])
    pre = request["pre"]
    (;spinful,counts,H,S,B,pos) = solver_inputs(pre)
    safe = merge(cfg, Dict("scdm_frozen"=>false))
    data = job_scdm_entanglement.prepare(safe,H,S,B,pos,pre)
    job_scdm_entanglement.resolve_frozen_bounds!(cfg,data.full_E)
    n = cfg["common_target_count"]
    first = cfg["common_target_offset"] - data.offset + 1
    last = first+n-1
    lower = 2
    for (e,c,s) in zip(data.E,data.C,data.S)
        indices = [i for i in eachindex(e) if !(first<=i<=last) && e[first]<=e[i]<=e[last]+0.5]
        isempty(indices) && continue
        valence = (sqrt(Hermitian(s))*c[:,indices])[request["orbitals"],:]
        lower = max(lower,count(>=(0.1),vec(sum(abs2,valence;dims=1))))
    end
    upper = min(max(8,ceil(Int,0.03*n)),16,length(data.E[1])-n,length(cfg["scdm_column_pool"])-n)
    curve = []
    for extra in lower:2:upper
        cfg["num_wann"] = n+extra
        u,a = scdm_entanglement.construct(data.E,data.C,cfg;overlaps=data.S,spinful=spinful,site_norbits=counts)
        oi = spread_functional.get_Omega_I(data.K,u)/(n+extra)
        sv = sqrt(minimum(minimum,a["gram_eigenvalues"]))
        push!(curve,(;extra,oi,sv))
        if length(curve)>=2
            prev = curve[end-1]
            if prev.sv>=1e-8 && prev.oi>0 && (prev.oi-oi)/prev.oi<0.05
                return (;lower,upper,curve,extra=prev.extra)
            end
        end
    end
    return (;lower,upper,curve,extra=nothing)
end
println("READY")
flush(stdout)
for line in eachline(stdin)
    reply = try
        redirect_stdout(stderr) do
            count_rule(JSON.parse(line))
        end
    catch e
        Dict("error"=>sprint(showerror,e))
    end
    println(JSON.json(reply))
    flush(stdout)
end
