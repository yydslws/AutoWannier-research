using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, TOML
const ROOT = dirname(@__DIR__)
for file in ("scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl",
             "scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl",
             "workflow/solver_inputs.jl")
    include(joinpath(ROOT,file))
end
include("inertia.jl")
include("fewband_lib.jl")
include("w90_bridge.jl")
include("spin_mode.jl")
using .FewbandLib
const job = job_scdm_entanglement

# Finite-difference Berry connection from the same overlaps used for the spread.
function write_tb(out, lattice, data, frames, mesh)
    _, nw, nk = size(frames)
    connection = zeros(ComplexF64,nw,nw,3,nk)
    for k in 1:nk, b in data.K[k].neighbors
        M = frames[:,:,k]' * b.overlap * frames[:,:,b.k_index]
        A = (M-M')/(2im)
        A[diagind(A)] .= angle.(diag(M))
        for axis in eachindex(b.b_vector)
            connection[:,:,axis,k] .-= b.weight*b.b_vector[axis]*A
        end
    end
    open(joinpath(out,"wannier90_hr.dat")) do hr
        open(joinpath(out,"wannier90_tb.dat"),"w") do tb
            println(tb,readline(hr))
            for v in eachcol(lattice)
                println(tb,join(v," "))
            end
            println(tb,readline(hr))
            nr = parse(Int,readline(hr))
            println(tb,nr)
            for _ in 1:cld(nr,15)
                println(tb,readline(hr))
            end
            cells = Vector{Int}[]
            for _ in 1:nr, j in 1:nw, i in 1:nw
                row = split(readline(hr))
                if i==j==1
                    push!(cells,parse.(Int,row[1:3]))
                    println(tb,"\n",join(last(cells)," "))
                end
                println(tb,join(row[4:end]," "))
            end
            for r in cells
                println(tb,"\n",join(r," "))
                phases = cis.(-2π .* vec(r' * data.ks))/nk
                P = reshape(reshape(connection,:,nk)*phases,nw,nw,3)
                for j in 1:nw, i in 1:nw
                    println(tb,i," ",j," ",join(Iterators.flatten((real(z),imag(z)) for z in P[i,j,:])," "))
                end
            end
        end
    end
end

"""Reference spectra at the validation points, through the shared solve & inertia cache.
Skips sparse Bloch assembly completely whenever eigenpairs and inertia hit cache/TRS/superset."""
function reference_spectra(d,points,ef,hw,cfg,directory; trs::Bool=false)
    brackets(e) = first(e)<ef-hw && last(e)>ef+hw
    map(points) do k
        hs = Ref{Any}(nothing)
        get_hs() = isnothing(hs[]) ? (hs[] = (job.bloch_sparse(d.H,k), job.bloch_sparse(d.S,k))) : hs[]
        solve(nb) = job.cached_eigenpairs(directory,k,ef,nb,false; trs) do
            H, S = get_hs()
            job.near_fermi(H,S,ef,nb)
        end
        local e
        if !isnothing(hw)
            hit = job.find_bracketing_eigenpairs(directory,k,ef,hw,false; trs)
            if !isnothing(hit)
                e = hit[1]
            else
                nb = min(32,cfg["num_band"])
                e,_ = solve(nb)
                while !brackets(e) && nb<cfg["num_band"]
                    nb = min(2nb,cfg["num_band"])
                    e,_ = solve(nb)
                end
            end
            brackets(e) || error("Validation spectrum does not bracket target")
            return filter(x->abs(x-ef)<=hw,e)
        end
        e,_ = solve(cfg["num_band"])
        below_k = job.cached_inertia(directory,k,ef; trs) do
            H, S = get_hs()
            occupied_below(H,S,ef)
        end
        offset = below_k-count(<(ef),e)
        return e[cfg["selection"]["bands"] .- offset]
    end
end

"""Run one Wannier construction with nw functions into dir and score it."""
function construct(dir,pre,d,cfg,data,nw,mesh,points,ref,ef,hw)
    mkpath(dir)
    c = deepcopy(cfg)
    c["num_wann"] = nw
    args = Dict("deeph_dir"=>pre,"scdm_dir"=>dir)
    stats = job.run(c,args,d.H,d.S,d.B,d.pos,d.counts,d.n,false;prepared=data)
    mv(joinpath(dir,"wannier_hr.dat"),joinpath(dir,"wannier90_hr.dat"))
    U = h5read(joinpath(dir,"U_optimized.h5"),"U_optimized")
    write_tb(dir,2π*inv(d.B)',data,U,mesh)
    open(io->JSON.print(io,(;points=vec(points),ref,ef,hw)),joinpath(dir,"reference.json"),"w")
    run(`$(get(ENV,"AW_PYTHON","python3")) $(joinpath(@__DIR__,"fewband_score.py")) $dir`)
    metrics = JSON.parsefile(joinpath(dir,"metrics.json"))
    metrics["num_wann"] = nw
    metrics["convergence_stages"] = stats["convergence_stages"]
    metrics["Omega"] = stats["Omega"]
    return metrics,U
end

function build(pre,out,cli,report,state)
    start = time()
    d = solver_inputs(pre)
    opts, path, source = load_options(pre)
    report["config"] = Dict("path"=>path,"source"=>source)
    spin, coupling = detect_spin_mode(d)
    report["spin_mode"] = spin
    report["spin_coupling_max_eV"] = coupling
    if spin == "collinear"
        haskey(opts,"spin_channel") || error("Collinear magnetic input: set spin_channel = \"up\" or \"dn\" and run once per channel")
        haskey(opts,"target_halfwidth_eV") || haskey(opts,"n_valence") ||
            error("Collinear index targets need n_valence = electrons in the chosen channel")
        d = channel_inputs(d,opts["spin_channel"])
        report["spin_channel"] = opts["spin_channel"]
    elseif spin == "noncollinear"
        error("Noncollinear/SOC input (max spin coupling $(coupling) eV) is not yet supported by the few-band CLI")
    end
    spec = target_spec(opts; auto_target=cli.auto_target)
    hw = spec.halfwidth
    ef = get(opts,"fermi_energy_eV",d.fermi_energy_eV)
    isnothing(ef) && error("Set fermi_energy_eV in wannier.toml")
    params, sources, manual = resolve_parameters(opts,d.n; target_hint=get(opts,"target_count",nothing))
    state[:params] = params
    report["parameters"] = params
    report["parameter_sources"] = sources
    report["manual_parameters"] = manual
    report["manual_parameter_count"] = length(manual)
    mesh = params["kmesh"]
    cfg = Dict{String,Any}("fermi_level"=>ef,"scdm_mu"=>ef,"scdm_sigma"=>params["scdm_sigma"],
        "kmesh"=>mesh,"num_band"=>params["num_band"],
        "scdm_entanglement"=>params["scdm_entanglement_kernel"],"scdm_basis"=>"dual","eigensolver"=>"sparse_interior",
        "scdm_frozen"=>true,"scdm_frozen_policy"=>"window","target_policy"=>"frozen_window",
        "use_MLWF"=>false,"subspace_opt_mode"=>params["subspace_opt_mode"],
        "subspace_opt_optimizer"=>params["subspace_opt_optimizer"],"subspace_opt_prox"=>params["subspace_opt_prox"],
        "spread_form"=>"log","subspace_opt_iters"=>params["subspace_opt_iters"],"subspace_opt_seconds"=>params["subspace_opt_seconds"],
        "subspace_opt_post_mlwf_iters"=>params["subspace_opt_post_mlwf_iters"],"subspace_opt_post_mlwf_seconds"=>params["subspace_opt_post_mlwf_seconds"],
        "methods"=>Dict("scdm_entanglement"=>true),"write_hr"=>true)
    if haskey(opts,"fixed_orbital_columns")
        cols = opts["fixed_orbital_columns"]
        allunique(cols) && all(i->1<=i<=d.n,cols) || error("Invalid fixed orbital columns")
        cfg["scdm_fixed_columns"] = cols
        cfg["scdm_fixed_anchor_index"] = 1
    end
    for key in ("mlwf_g_tol","eigen_cache_dir","node_cpus","max_k_workers","single_k_peak_bytes","node_memory_bytes")
        haskey(opts,key) && (cfg[key]=opts[key])
    end
    channel = spin == "collinear" ? opts["spin_channel"] : nothing
    isnothing(channel) || (cfg["spin_channel"] = channel)
    trs = job.is_real_hs(d.H,d.S)
    report["trs_cache_folding"] = trs
    cache_root = get(cfg,"eigen_cache_dir",get(ENV,"AW_EIGEN_CACHE",nothing))
    directory = job.eigen_cache_directory(cache_root,pre; channel)
    report["cache"] = isnothing(directory) ? nothing : directory
    Random.seed!(1206)
    data = job.prepare(cfg,d.H,d.S,d.B,d.pos,pre)
    brackets(e) = first(e)<ef-hw && last(e)>ef+hw
    inertia_seconds = 0.0
    if isnothing(hw)
        inertia_seconds = @elapsed begin
            below = [job.cached_inertia(directory,data.ks[:,ik],ef; trs) do
                occupied_below(job.bloch_sparse(d.H,data.ks[:,ik]),data.S[ik],ef)
            end for ik in 1:size(data.ks,2)]
        end
        offsets = below .- [count(<(ef),e) for e in data.E]
        infofile = joinpath(pre,"info.json")
        info = isfile(infofile) ? JSON.parsefile(infofile) : Dict()
        electrons = get(opts,"n_valence",get(info,"n_valence",get(info,"occupation",nothing)))
        if isnothing(electrons)
            votes = [below[i] for (i,e) in enumerate(data.E) if minimum(abs.(e .- ef))>1e-8]
            isempty(votes) && error("Set n_valence: all sampled spectra touch Ef")
            modes = unique(votes)
            freq = [count(==(v),votes) for v in modes]
            count(==(maximum(freq)),freq)==1 || error("Set n_valence: tied Ef counts")
            occ = modes[argmax(freq)]
            source = "Ef count mode"
        else
            # Spin-degenerate inputs hold two electrons per band; a collinear channel one.
            occ = spin == "collinear" ? Int(electrons) : Int(electrons/2)
            source = haskey(opts,"n_valence") ? "config" : "DeepH"
        end
        # Boundary gaps for target sizes 2m, as far as the outer manifold resolves them.
        gaps = Union{Float64,Nothing}[]
        for m in 1:8
            ok = all(((e,off),)->1<=occ-off-m && occ-off+m<length(e),zip(data.E,offsets))
            ok || break
            push!(gaps,minimum(min(e[occ-off-m+1]-e[occ-off-m],e[occ-off+m+1]-e[occ-off+m]) for (e,off) in zip(data.E,offsets)))
        end
        if spec.auto
            isempty(gaps) && error("Increase num_band to resolve boundary gaps")
            nf = 2argmax(gaps)
        else
            nf = opts["target_count"]
        end
        bands = occ-nf÷2+1:occ+nf÷2
        ids = [collect(bands .- off) for off in offsets]
        all(all(i->1<=i<=length(e),v) for (e,v) in zip(data.E,ids)) || error("Increase num_band")
        cfg["target_local_ids"] = ids
        cfg["target_policy"] = cfg["scdm_frozen_policy"] = "global_band_indices"
        cfg["selection"] = Dict("n_occ"=>occ,"n_occ_source"=>source,"bands"=>collect(bands),
                                "target_source"=>spec.auto ? "auto (largest boundary gap)" : "config",
                                "min_gap_eV_m1_to_8"=>gaps,"occupied_below_Ef"=>below)
    else
        all(brackets,data.E) || error("Increase num_band to bracket target window")
        cfg["scdm_frozen_bounds"] = [-hw,hw]
        nf = maximum(e->count(x->abs(x-ef)<=hw,e),data.E)
        if nf==0
            distances = [minimum(abs.(e .- ef)) for e in data.E]
            k = argmin(distances)
            error("Empty target window. Closest k=$(data.ks[:,k]), |E-Ef|=$(distances[k]) eV. Refine kmesh, widen target_halfwidth_eV, or set target_count instead.")
        end
    end
    candidates = num_wann_candidates(opts,params,nf)
    all(w->nf<=w<=cfg["num_band"],candidates) && !isempty(candidates) || error("Invalid num_wann for target and outer dimensions")
    points = [(collect(I.I).-0.5)./mesh for I in CartesianIndices(Tuple(mesh))]
    for k in points
        k[mesh.==1] .= 0
    end
    if haskey(opts,"validation_points_file")
        points = JSON.parsefile(joinpath(pre,opts["validation_points_file"]))
    end
    reference_seconds = @elapsed ref = reference_spectra(d,vec(points),ef,hw,cfg,directory; trs)
    results = Dict{String,Any}[]
    best = nothing
    for nw in candidates
        dir = length(candidates)==1 ? out : joinpath(out,"candidates","nw-$nw")
        metrics,U = construct(dir,pre,d,cfg,data,nw,mesh,points,ref,ef,hw)
        push!(results,metrics)
    end
    chosen = choose_candidate(results)
    isnothing(chosen) && (chosen = first(results))
    if length(candidates)>1
        src = joinpath(out,"candidates","nw-$(chosen["num_wann"])")
        for f in readdir(src)
            cp(joinpath(src,f),joinpath(out,f);force=true)
        end
    end
    nw = chosen["num_wann"]
    merge!(report,chosen)
    haskey(cfg,"selection") && merge!(report,cfg["selection"])
    if get(opts,"export_wannier90",true)
        # Cross-checks with external codes never decide the exit code; their status is recorded.
        report["external"] = try
            export_and_crosscheck(out,d,data,h5read(joinpath(out,"U_optimized.h5"),"U_optimized"),mesh,cfg,opts)
        catch err
            Dict("status"=>"error","reason"=>sprint(showerror,err))
        end
    end
    merge!(report,Dict("fermi_energy_eV"=>ef,"input_dimension"=>d.n,"model_dimension"=>nw,"target_policy"=>cfg["target_policy"],"max_target_count"=>nf,
        "dimension_ratio"=>d.n/nw,"elapsed_seconds"=>time()-start,"peak_julia_rss_bytes"=>Sys.maxrss(),
        "solve_seconds"=>data.solve_seconds,"overlap_seconds"=>data.overlap_seconds,"inertia_seconds"=>inertia_seconds,"reference_seconds"=>reference_seconds,
        "cache_stats"=>copy(job.CACHE_STATS),"controller"=>Dict("num_wann_candidates"=>candidates,"results"=>results,"chosen_num_wann"=>nw),
        "position_operator"=>"finite-difference overlap connection"))
    return report
end

function main(args)
    cli = try
        parse_cli(args)
    catch err
        println(stderr,sprint(showerror,err))
        return FewbandLib.EXIT_USAGE
    end
    out = cli.out
    if ispath(out) && !isempty(readdir(out))
        println(stderr,"Output directory must be empty: $out")
        return FewbandLib.EXIT_USAGE
    end
    mkpath(dirname(out))
    stage = mktempdir(dirname(out))
    report = Dict{String,Any}("input"=>cli.pre)
    state = Dict{Symbol,Any}(:params=>nothing)
    try
        failure = try
            build(cli.pre,stage,cli,report,state)
            nothing
        catch err
            showerror(stderr,err,catch_backtrace())
            println(stderr)
            sprint(showerror,err)
        end
        rc = FewbandLib.finalize!(report,stage,state[:params];error=failure)
        isdir(out) && rm(out)
        mv(stage,out)
        println("autowannier: status=$(report["status"]) exit=$rc report=$(joinpath(out,"report.json"))")
        return rc
    finally
        isdir(stage) && rm(stage;recursive=true)
    end
end

exit(main(ARGS))
