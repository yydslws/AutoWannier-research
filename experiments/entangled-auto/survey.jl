using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, JLD
const ROOT = normpath(joinpath(@__DIR__, "../.."))
for file in ("scdm_utils.jl", "kmesh.jl", "spread_functional.jl", "maximally_localized.jl",
             "scdm_entanglement.jl", "subspace_opt.jl", "jobs/job_scdm_entanglement.jl", "workflow/solver_inputs.jl")
    include(joinpath(ROOT, file))
end
BLAS.set_num_threads(1)

function evaluate_anchor(X, weights, cols, data, cfg, target)
    frames = Matrix{ComplexF64}[]
    coverage = Inf
    for k in eachindex(X)
        A = X[k][:,cols]
        f = svd(A)
        minimum(f.S) > 1e-12 * max(1,maximum(f.S)) || return nothing
        frame = f.U * f.Vt
        if cfg["scdm_frozen"]
            ids = scdm_entanglement.frozen_indices(data.E[k],cfg)
            length(union(ids,1:get(cfg,"scdm_frozen_prefix",0))) <= length(cols) || return nothing
            _,audit = scdm_entanglement.frozen_complete(frame,A,data.E[k],cfg["fermi_level"],2.,
                weights[k];bounds=scdm_entanglement.frozen_bounds(cfg),indices=ids,
                prefix=get(cfg,"scdm_frozen_prefix",0),allow_rank_deficient_alignment=true)
            audit["gauge_min_singular"] > 1e-3 || return nothing
        end
        coverage = min(coverage,minimum(svdvals(frame[target,:])))
        push!(frames,frame)
    end
    return coverage, coverage >= 0.90 ? spread_functional.get_Omega_I(data.K,frames)/length(cols) : Inf
end

function survey(req)
    cfg = JSON.parsefile(req["config"])
    pre = req["pre"]
    (;spinful,H,S,B,pos) = solver_inputs(pre)
    spinful && error("spinful input requires paired pivots")
    data = job_scdm_entanglement.prepare(merge(cfg,Dict("scdm_frozen"=>false)),H,S,B,pos,pre)
    job_scdm_entanglement.resolve_frozen_bounds!(cfg,data.full_E)
    n = cfg["common_target_count"]
    first = cfg["common_target_offset"] - data.offset + 1
    target = first:first+n-1
    pool = cfg["scdm_column_pool"]
    C = [scdm_entanglement.weighted_adjoint(c,ones(size(c,2));overlap=s,basis="lowdin")[:,pool] for (c,s) in zip(data.C,data.S)]
    width = req["U"] - req["L"]
    for shift in (-0.1,0.,0.1,0.25), scale in (0.2,0.1,0.35)
        mu = req["U"] + shift*width
        sigma = scale*width
        w = [scdm_entanglement.weights(e,"erfc",mu,sigma) for e in data.E]
        X = [v .* c for (v,c) in zip(w,C)]
        grams = [x'*x for x in X]
        pivots = [qr(x,Val(true)).p for x in X]
        for nw in n .+ [0,1,2,4,6]
            nw <= min(size(X[1])...) || continue
            seen = Set{Tuple}()
            raw = feasible = nothing
            aligned_score = -Inf
            for (k,p) in enumerate(pivots)
                cols = p[1:nw]
                Tuple(cols) in seen && continue
                push!(seen,Tuple(cols))
                # A partial mesh minimum bounds the complete minimum from above.
                cutoff = isnothing(raw) ? -Inf : min(raw.s,max(0.05,aligned_score))
                s = Inf
                for g in grams
                    s = min(s,sqrt(max(0.,eigmin(Hermitian(g[cols,cols])))))
                    s < cutoff && break
                end
                s < cutoff && continue
                row = (;mu,sigma,nw,anchor=k,s,columns=pool[cols])
                if isnothing(raw) || s > raw.s
                    raw = row
                end
                s >= 0.05 && s > aligned_score || continue
                metrics = evaluate_anchor(X,w,cols,data,cfg,target)
                isnothing(metrics) && continue
                aligned_score = s
                coverage,spread = metrics
                feasible = coverage >= 0.90 ? (;row...,coverage,spread) : nothing
            end
            println(JSON.json((;shift,scale,raw,feasible)));flush(stdout)
        end
    end
end
println("READY");flush(stdout)
survey(JSON.parse(readline()))
println("DONE")
