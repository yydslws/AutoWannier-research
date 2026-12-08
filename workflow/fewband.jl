using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, TOML
const ROOT = dirname(@__DIR__)
for file in ("scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl",
             "scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl",
             "workflow/solver_inputs.jl")
    include(joinpath(ROOT,file))
end
include("inertia.jl")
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

function build(pre,out)
    start = time()
    d = solver_inputs(pre)
    d.spinful && error("fewband currently supports spinless inputs")
    path = get(ENV,"AW_CONFIG",joinpath(pre,"wannier.toml"))
    haskey(ENV,"AW_CONFIG") && !isfile(path) && error("Missing configuration: $path")
    opts = isfile(path) ? TOML.parsefile(path) : Dict()
    ef = get(opts,"fermi_energy_eV",d.fermi_energy_eV)
    isnothing(ef) && error("Set fermi_energy_eV in wannier.toml")
    hw = get(opts,"target_halfwidth_eV",nothing)
    if !isnothing(hw)
        hw > 0 || error("target_halfwidth_eV must be positive")
        haskey(opts,"target_count") && error("Choose target_count or target_halfwidth_eV")
    end
    isnothing(hw) && !haskey(opts,"target_count") && error("Specify target_count or target_halfwidth_eV")
    tolerance = get(opts,"tolerance_meV",1.0)
    isfinite(tolerance) && tolerance > 0 || error("Expected positive tolerance_meV")
    mesh = get(opts,"kmesh",[4,4,1])
    cfg = Dict{String,Any}("fermi_level"=>ef,"scdm_mu"=>ef,"scdm_sigma"=>2.0,
        "kmesh"=>mesh,"num_band"=>min(d.n-2,get(opts,"num_band",32)),
        "scdm_entanglement"=>"gaussian","scdm_basis"=>"dual","eigensolver"=>"sparse_interior",
        "scdm_frozen"=>true,"scdm_frozen_policy"=>"window","target_policy"=>"frozen_window",
        "use_MLWF"=>false,"subspace_opt_mode"=>"joint_manifold",
        "spread_form"=>"log","subspace_opt_iters"=>300,"subspace_opt_seconds"=>120.,
        "subspace_opt_post_mlwf_iters"=>300,"subspace_opt_post_mlwf_seconds"=>60.,
        "methods"=>Dict("scdm_entanglement"=>true),"write_hr"=>true)
    if haskey(opts,"fixed_orbital_columns")
        cols = opts["fixed_orbital_columns"]
        allunique(cols) && all(i->1<=i<=d.n,cols) || error("Invalid fixed orbital columns")
        cfg["scdm_fixed_columns"] = cols
        cfg["scdm_fixed_anchor_index"] = 1
    end
    for key in ("scdm_sigma","subspace_opt_prox","mlwf_g_tol","subspace_opt_iters",
                "subspace_opt_seconds","subspace_opt_post_mlwf_iters","subspace_opt_post_mlwf_seconds")
        haskey(opts,key) && (cfg[key]=opts[key])
    end
    Random.seed!(1206)
    data = job.prepare(cfg,d.H,d.S,d.B,d.pos,pre)
    brackets(e) = first(e)<ef-hw && last(e)>ef+hw
    if isnothing(hw)
        below = [occupied_below(job.bloch_sparse(d.H,k),job.bloch_sparse(d.S,k),ef) for k in eachcol(data.ks)]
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
            occ = Int(electrons/2)
            source = haskey(opts,"n_valence") ? "wannier.toml" : "DeepH"
        end
        gaps = map(1:8) do m
            minimum(zip(data.E,offsets)) do (e,off)
                i = occ-off
                1<=i-m && i+m<length(e) || error("Increase num_band to resolve boundary gaps")
                min(e[i-m+1]-e[i-m], e[i+m+1]-e[i+m])
            end
        end
        nf = get(opts,"target_count",2argmax(gaps))
        nf isa Integer && iseven(nf) && nf>0 || error("target_count must be a positive even integer")
        bands = occ-nf÷2+1:occ+nf÷2
        ids = [collect(bands .- off) for off in offsets]
        all(all(i->1<=i<=length(e),v) for (e,v) in zip(data.E,ids)) || error("Increase num_band")
        cfg["target_local_ids"] = ids
        cfg["target_policy"] = cfg["scdm_frozen_policy"] = "global_band_indices"
        cfg["selection"] = Dict("n_occ"=>occ,"n_occ_source"=>source,"bands"=>collect(bands),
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
    nw = cfg["num_wann"] = get(opts,"num_wann",min(2nf,cfg["num_band"]))
    nf<=nw<=cfg["num_band"] || error("Invalid num_wann for target and outer dimensions")
    args = Dict("deeph_dir"=>pre,"scdm_dir"=>out)
    stats = job.run(cfg,args,d.H,d.S,d.B,d.pos,d.counts,d.n,false;prepared=data)
    mv(joinpath(out,"wannier_hr.dat"),joinpath(out,"wannier90_hr.dat"))
    write_tb(out,2π*inv(d.B)',data,h5read(joinpath(out,"U_optimized.h5"),"U_optimized"),mesh)
    points = [(collect(I.I).-0.5)./mesh for I in CartesianIndices(Tuple(mesh))]
    for k in points
        k[mesh.==1] .= 0
    end
    if haskey(opts,"validation_points_file")
        points = JSON.parsefile(joinpath(pre,opts["validation_points_file"]))
    end
    ref = map(vec(points)) do k
        H, S = job.bloch_sparse(d.H,k), job.bloch_sparse(d.S,k)
        nb = isnothing(hw) ? cfg["num_band"] : min(32,cfg["num_band"])
        e,_ = job.near_fermi(H,S,ef,nb)
        while !isnothing(hw) && !brackets(e) && nb<cfg["num_band"]
            nb = min(2nb,cfg["num_band"])
            e,_ = job.near_fermi(H,S,ef,nb)
        end
        if isnothing(hw)
            offset = occupied_below(H,S,ef)-count(<(ef),e)
            return e[cfg["selection"]["bands"] .- offset]
        end
        brackets(e) || error("Validation spectrum does not bracket target")
        filter(x->abs(x-ef)<=hw,e)
    end
    open(joinpath(out,"reference.json"),"w") do io
        JSON.print(io,(;points=vec(points),ref,ef,hw))
    end
    run(`$(get(ENV,"AW_PYTHON","python3")) $(joinpath(@__DIR__,"fewband_score.py")) $out`)
    report = JSON.parsefile(joinpath(out,"metrics.json"))
    haskey(cfg,"selection") && merge!(report,cfg["selection"])
    merge!(report,Dict("fermi_energy_eV"=>ef,"input_dimension"=>d.n,"model_dimension"=>nw,"target_policy"=>cfg["target_policy"],"max_target_count"=>nf,
        "dimension_ratio"=>d.n/nw,"elapsed_seconds"=>time()-start,"peak_julia_rss_bytes"=>Sys.maxrss(),
        "solve_seconds"=>data.solve_seconds,"overlap_seconds"=>data.overlap_seconds,
        "convergence_stages"=>stats["convergence_stages"],"position_operator"=>"finite-difference overlap connection"))
    rms = report["target_rms_meV"]
    passed = !isnothing(rms) && rms <= tolerance
    report["status"] = passed ? "passed" : "quality_failed"
    report["tolerance_meV"] = tolerance
    open(f->JSON.print(f,report,2),joinpath(out,"report.json"),"w")
    return passed ? 0 : 3
end
pre,out = abspath.(ARGS)
ispath(out) && !isempty(readdir(out)) && error("Output directory must be empty")
mkpath(dirname(out))
stage = mktempdir(dirname(out))
try
    rc = try
        build(pre,stage)
    catch err
        showerror(stderr,err,catch_backtrace())
        println(stderr)
        open(f->JSON.print(f,Dict("status"=>"failed","reason"=>sprint(showerror,err)),2),joinpath(stage,"report.json"),"w")
        1
    end
    isdir(out) && rm(out)
    mv(stage,out)
    exit(rc)
finally
    isdir(stage) && rm(stage;recursive=true)
end
