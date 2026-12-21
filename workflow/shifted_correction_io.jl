# IO, model loading, and Hermitianized wannier90_hr.dat export for ShiftedCorrection.

struct BaseWannierModel
    model_dir::String
    nw::Int
    nb::Int
    nk::Int
    n_ao::Int
    kb::Vector{Vector{Float64}}
    mesh_L::NTuple{3,Int}
    Rs::Vector{NTuple{3,Int}}
    degs::Vector{Float64}
    Hb::Array{ComplexF64,3}   # (nw, nw, nk)
    manifest::Dict{String,Any}
end

"""Read R-vectors and degeneracies from a standard `wannier90_hr.dat`."""
function read_hr_r_deg(hr_path::AbstractString)
    Rs = NTuple{3,Int}[]
    degs = Float64[]
    nw = 0
    open(hr_path, "r") do io
        readline(io)
        nw = parse(Int, strip(readline(io)))
        nr = parse(Int, strip(readline(io)))
        ds = Int[]
        while length(ds) < nr
            append!(ds, parse.(Int, split(readline(io))))
        end
        sizehint!(Rs, nr)
        sizehint!(degs, nr)
        skip_lines = nw * nw - 1
        for i in 1:nr
            p = split(readline(io))
            push!(Rs, (parse(Int, p[1]), parse(Int, p[2]), parse(Int, p[3])))
            push!(degs, Float64(ds[i]))
            for _ in 1:skip_lines
                readline(io)
            end
        end
    end
    return Rs, degs, nw
end

"""Infer per-axis mesh sizes `(L1, L2, L3)` from fractional k-points."""
function infer_mesh_sizes(kb::AbstractVector{<:AbstractVector{<:Real}})
    Ls = ntuple(3) do ax
        vals = filter(>(1e-9), unique(abs.(round.([Float64(k[ax]) for k in kb]; digits=9))))
        isempty(vals) ? 1 : round(Int, 1.0 / minimum(vals))
    end
    return Ls
end

"""Load a base Wannier model (without reconstructing the AO-basis wavefunctions `W`)."""
function load_base_model(model_dir::AbstractString; hr_path::Union{Nothing,AbstractString}=nothing)
    man = JSON.parsefile(joinpath(model_dir, "w_ao_reconstruction_manifest.json"))
    kb = [Float64.(e["k_frac"]) for e in man["per_k"]]
    nk = length(kb)
    n_ao = Int(man["n_ao"])
    U = h5read(joinpath(model_dir, "U_optimized.h5"), "U_optimized")
    nb, nw, nk_u = size(U)
    nk_u == nk || error("U_optimized nk=$nk_u does not match manifest nk=$nk")
    Hb_raw = h5read(joinpath(model_dir, "H_k_wann.h5"), "H_k_wann")
    Hb = if size(Hb_raw, 3) == nk
        Array{ComplexF64,3}(Hb_raw)
    elseif size(Hb_raw, 1) == nk
        Array{ComplexF64,3}(permutedims(Hb_raw, (2, 3, 1)))
    else
        error("Unexpected H_k_wann shape: $(size(Hb_raw)) for nk=$nk")
    end
    hp = isnothing(hr_path) ? joinpath(model_dir, "wannier90_hr.dat") : String(hr_path)
    Rs, degs, nw_hr = read_hr_r_deg(hp)
    nw_hr == nw || error("HR nw=$nw_hr does not match U_optimized nw=$nw")
    Ls = infer_mesh_sizes(kb)
    return BaseWannierModel(String(model_dir), nw, nb, nk, n_ao, kb, Ls, Rs, degs, Hb, man)
end

"""Reconstruct AO-basis Wannier gauge functions `W[:, :, b] = C(k_b) U(k_b)` on demand."""
function reconstruct_W_ao(m::BaseWannierModel)
    U = h5read(joinpath(m.model_dir, "U_optimized.h5"), "U_optimized")
    cdir = m.manifest["eigen_cache"]["dir"]
    W = Array{ComplexF64,3}(undef, m.n_ao, m.nw, m.nk)
    for b in 1:m.nk
        e = m.manifest["per_k"][b]
        ids = Int.(e["cache_band_ids"])
        h5open(joinpath(cdir, e["cache_file"]), "r") do f
            c = Matrix{ComplexF64}(read(f["vectors"]))[:, ids]
            Bool(e["trs_conjugate"]) && (c = conj.(c))
            mul!(@view(W[:, :, b]), c, @view(U[:, :, b]))
        end
    end
    return W
end

"""Load a saved per-axis D HDF5 file (compatible with task 48 `D_axis*.h5` files)."""
function load_d_file(path::AbstractString)
    return h5open(path, "r") do f
        D = Array{ComplexF64,3}(read(f["D_re"]) .+ im .* read(f["D_im"]))
        RR = read(f["R"])
        Rs = NTuple{3,Int}[(round(Int, RR[1, i]), round(Int, RR[2, i]), round(Int, RR[3, i])) for i in 1:size(RR, 2)]
        degs = Float64.(read(f["deg"]))
        ax = Int(read(f["axis"]))
        L = Int(read(f["L"]))
        t_ao = haskey(f, "t_ao_s") ? Float64(read(f["t_ao_s"])) : NaN
        t_tot = haskey(f, "t_total_s") ? Float64(read(f["t_total_s"])) : NaN
        n_samp = haskey(f, "n_samples_computed") ? Int(read(f["n_samples_computed"])) : -1
        trs_half = haskey(f, "trs_half") ? Bool(read(f["trs_half"])) : false
        Dmap = hermitianize_d_map(D, Rs, degs)
        (; axis=ax, L=L, Dmap=Dmap, nw=size(D, 1), t_ao_s=t_ao, t_total_s=t_tot,
           n_samples_computed=n_samp, trs_half=trs_half, path=String(path))
    end
end

"""Rebuild `H_W(R)` from `H_k_wann.h5` and verify orientation against the original `wannier90_hr.dat`."""
function rebuild_base_hr(m::BaseWannierModel; verify_path::Union{Nothing,AbstractString}=nothing)
    acc = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
    H0 = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
    inv_nk = 1.0 / m.nk
    for (i, r) in enumerate(m.Rs)
        M = zeros(ComplexF64, m.nw, m.nw)
        for b in 1:m.nk
            ph = cis(-2π * (m.kb[b][1] * r[1] + m.kb[b][2] * r[2] + m.kb[b][3] * r[3]))
            @views M .+= m.Hb[:, :, b] .* ph
        end
        M .*= inv_nk
        H0[r] = M
        Md = M ./ m.degs[i]
        if haskey(acc, r)
            acc[r] .+= Md
        else
            acc[r] = Md
        end
    end
    if !isnothing(verify_path) && isfile(verify_path)
        max_diff = 0.0
        open(verify_path, "r") do io
            readline(io)
            _nw = parse(Int, strip(readline(io)))
            nr = parse(Int, strip(readline(io)))
            ds = Int[]
            while length(ds) < nr
                append!(ds, parse.(Int, split(readline(io))))
            end
            for _ in 1:min(12, _nw * _nw)
                p = split(readline(io))
                r = (parse(Int, p[1]), parse(Int, p[2]), parse(Int, p[3]))
                mm, nn = parse(Int, p[4]), parse(Int, p[5])
                v = parse(Float64, p[6]) + im * parse(Float64, p[7])
                d = abs(v - H0[r][mm, nn])
                max_diff = max(max_diff, d)
            end
        end
        max_diff < 1e-5 || error("Base H_W(R) orientation check failed: max_diff=$max_diff")
    end
    return acc
end

"""Check real-space Hermiticity `max|H(R) - H(-R)†|` and missing `-R` count."""
function check_hr_hermiticity(Hmap::AbstractDict{NTuple{3,Int},Matrix{ComplexF64}})
    missing_neg = 0
    max_err = 0.0
    worst_r = (0, 0, 0)
    for (r, M) in Hmap
        nr = (-r[1], -r[2], -r[3])
        if !haskey(Hmap, nr)
            missing_neg += 1
            e = maximum(abs, M)
        else
            e = maximum(abs, M .- Hmap[nr]')
        end
        if e > max_err
            max_err = e
            worst_r = r
        end
    end
    return (; nR=length(Hmap), missing_neg, max_err, worst_r)
end

"""Export Hermitianized corrected `wannier90_hr.dat` (`deg = 1` for every `R`)."""
function export_corrected_hr(
    m::BaseWannierModel,
    D_items::AbstractVector,
    out_dir::AbstractString;
    keep_frac::Float64=1.0,
    rank_mode::Symbol=:proj,
    win::Union{Nothing,Tuple{Float64,Float64}}=nothing,
    alphas::NTuple{3,Float64}=(1.0, 1.0, 1.0),
    copy_meta::Bool=true,
    updated_edge_match::Union{Nothing,AbstractDict}=nothing,
    selection_summary::Union{Nothing,AbstractDict}=nothing,
)
    t0 = time()
    mkpath(out_dir)
    base_hr = rebuild_base_hr(m; verify_path=joinpath(m.model_dir, "wannier90_hr.dat"))
    scaled_items = [(; axis=d.axis, L=d.L, nw=d.nw,
                     Dmap=Dict(r => alphas[d.axis] .* M for (r, M) in d.Dmap))
                    for d in D_items if alphas[d.axis] != 0.0]
    corr_map, n_kept, n_total = isempty(scaled_items) ?
        (Dict{NTuple{3,Int},Matrix{ComplexF64}}(), 0, 0) :
        build_paired_correction(scaled_items; keep_frac=keep_frac, rank_mode=rank_mode, base_Hb=m.Hb, win=win)
    # Check exact zero correction on the original construction mesh
    max_grid_err = 0.0
    corr_keys = collect(keys(corr_map))
    for k in m.kb
        S = zeros(ComplexF64, m.nw, m.nw)
        for r in corr_keys
            ph = cis(2π * (k[1] * r[1] + k[2] * r[2] + k[3] * r[3]))
            @views S .+= corr_map[r] .* ph
        end
        max_grid_err = max(max_grid_err, maximum(abs, S))
    end
    max_grid_err < 1e-10 || error("Correction is not zero on base mesh! max_grid_err=$max_grid_err")

    H_tot = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
    for (r, M) in base_hr
        H_tot[r] = copy(M)
    end
    for (r, M) in corr_map
        if haskey(H_tot, r)
            H_tot[r] .+= M
        else
            H_tot[r] = copy(M)
        end
    end
    hchk = check_hr_hermiticity(H_tot)
    hchk.missing_neg == 0 || error("Exported HR missing $(hchk.missing_neg) negative R blocks!")
    hchk.max_err < 1e-9 || error("Exported HR failed Hermiticity check: max|H(R)-H(-R)†|=$(hchk.max_err) at $(hchk.worst_r)")

    keys_s = sort!(collect(keys(H_tot)))
    out_hr = joinpath(out_dir, "wannier90_hr.dat")
    open(out_hr, "w") do io
        println(io, "AutoWannier H_W + Hermitianized paired shifted-mesh corrections (deg=1, eV)")
        println(io, m.nw)
        println(io, length(keys_s))
        for c in Iterators.partition(1:length(keys_s), 15)
            println(io, join(fill("1", length(c)), " "))
        end
        nw = m.nw
        buf = IOBuffer()
        for r in keys_s
            M = H_tot[r]
            r1, r2, r3 = r
            for n in 1:nw, mm in 1:nw
                v = M[mm, n]
                @printf(buf, "%5d%5d%5d%5d%5d%16.10f%16.10f\n", r1, r2, r3, mm, n, real(v), imag(v))
            end
            write(io, take!(buf))
        end
    end
    if copy_meta
        for fn in ("scdm_config.json", "wannier90_centres.xyz")
            src = joinpath(m.model_dir, fn)
            isfile(src) && cp(src, joinpath(out_dir, fn); force=true)
        end
        # Task 61: preserve original report/metrics separately; write updated scores when provided
        for (src_fn, base_fn) in (("report.json", "base_report.json"), ("metrics.json", "base_metrics.json"))
            src = joinpath(m.model_dir, src_fn)
            isfile(src) || continue
            cp(src, joinpath(out_dir, base_fn); force=true)
            doc = JSON.parsefile(src)
            if !isnothing(updated_edge_match)
                doc["edge_match"] = deepcopy(updated_edge_match)
                if haskey(updated_edge_match, "rms_meV")
                    doc["target_rms_meV"] = updated_edge_match["rms_meV"]
                end
                if haskey(updated_edge_match, "max_meV")
                    doc["target_max_meV"] = updated_edge_match["max_meV"]
                end
            end
            doc["shifted_correction"] = Dict{String,Any}(
                "applied" => !isempty(scaled_items),
                "alphas" => collect(alphas),
                "keep_frac" => keep_frac,
                "exported_nR" => length(keys_s),
                "selection_summary" => selection_summary,
            )
            open(joinpath(out_dir, src_fn), "w") do io
                JSON.print(io, doc, 2)
            end
        end
    end
    t_exp = time() - t0
    sz_mb = filesize(out_hr) / (1024.0^2)
    meta = Dict{String,Any}(
        "model_dir" => m.model_dir,
        "out_hr" => out_hr,
        "nw" => m.nw,
        "base_nR" => length(m.Rs),
        "exported_nR" => length(keys_s),
        "pairs_kept" => n_kept,
        "pairs_total" => n_total,
        "keep_frac" => keep_frac,
        "rank_mode" => String(rank_mode),
        "axes" => [d.axis for d in D_items],
        "max_grid_zero_err" => max_grid_err,
        "max_r_herm_err" => hchk.max_err,
        "missing_neg_R" => hchk.missing_neg,
        "hr_size_mb" => round(sz_mb; digits=2),
        "export_seconds" => round(t_exp; digits=2),
    )
    open(joinpath(out_dir, "shifted_correction_meta.json"), "w") do io
        JSON.print(io, meta, 2)
    end
    @printf("exported %d R blocks (base %d, pairs %d/%d, %.1f MB) herm_err=%.2e grid0=%.2e in %.1fs\n",
            length(keys_s), length(m.Rs), n_kept, n_total, sz_mb, hchk.max_err, max_grid_err, t_exp)
    return meta
end

