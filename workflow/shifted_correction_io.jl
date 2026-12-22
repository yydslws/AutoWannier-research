# IO, in-memory model construction, and Hermitianized wannier90_hr.dat export for ShiftedCorrection.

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

"""Task 64: construct `BaseWannierModel` directly in memory from `(U, E, ks, mesh, Rs, degs)`
without reading `w_ao_reconstruction_manifest.json` or `H_k_wann.h5` from disk.
Computes `Hb[:, :, ik] = U[:, :, ik]† * Diagonal(E[ik]) * U[:, :, ik]` matching `workflow/fewband.jl`."""
function build_base_model_in_memory(
    U::AbstractArray{<:Number,3},
    E::AbstractVector{<:AbstractVector{<:Real}},
    ks,
    mesh::AbstractVector{<:Integer},
    n_ao::Int,
    Rs::AbstractVector{NTuple{3,Int}},
    degs::AbstractVector{<:Real};
    model_dir::AbstractString="",
)
    nb, nw, nk = size(U)
    length(E) == nk || throw(ArgumentError("E length $(length(E)) != nk=$nk"))
    kb = if ks isa AbstractMatrix
        [Float64[ks[1, b], ks[2, b], ks[3, b]] for b in 1:nk]
    else
        [Float64.(k) for k in ks]
    end
    Hb = Array{ComplexF64,3}(undef, nw, nw, nk)
    for ik in 1:nk
        Uk = Matrix{ComplexF64}(@view(U[:, :, ik]))
        Hb[:, :, ik] .= Uk' * Diagonal(Float64.(E[ik])) * Uk
    end
    Ls = (Int(mesh[1]), Int(mesh[2]), Int(mesh[3]))
    man = Dict{String,Any}("source" => "in_memory", "n_ao" => n_ao)
    return BaseWannierModel(String(model_dir), nw, nb, nk, n_ao, kb, Ls,
                            NTuple{3,Int}[r for r in Rs], Float64.(degs), Hb, man)
end

"""Task 64: construct AO-basis Wannier gauge `W[:, :, ik] = C[ik] * U[:, :, ik]` on demand in memory.
Call ONLY for a base model that actually triggers probing / shifted correction."""
function build_W_in_memory(U::AbstractArray{<:Number,3}, C::AbstractVector)
    nb, nw, nk = size(U)
    length(C) == nk || throw(ArgumentError("C length $(length(C)) != nk=$nk"))
    n_ao = size(C[1], 1)
    W = Array{ComplexF64,3}(undef, n_ao, nw, nk)
    for ik in 1:nk
        mul!(@view(W[:, :, ik]), C[ik], @view(U[:, :, ik]))
    end
    return W
end

"""Task 76: Persist `H_k_wann.h5` together with `(kb, Rs, degs, mesh_L, nw, nb, nk, n_ao)` so
factored delivery reload constructs `BaseWannierModel` directly without scanning `wannier90_hr.dat`."""
function save_hk_wann_with_meta(
    path::AbstractString,
    Hb::Array{ComplexF64,3},
    kb::AbstractVector{<:AbstractVector{<:Real}},
    Rs::AbstractVector{NTuple{3,Int}},
    degs::AbstractVector{<:Real},
    mesh_L;
    nb::Int=0,
    n_ao::Int=0,
)
    nw, _, nk = size(Hb)
    kb_mat = Matrix{Float64}(undef, 3, nk)
    for b in 1:nk
        kb_mat[1, b] = Float64(kb[b][1])
        kb_mat[2, b] = Float64(kb[b][2])
        kb_mat[3, b] = Float64(kb[b][3])
    end
    nR = length(Rs)
    R_mat = Matrix{Int32}(undef, 3, nR)
    for i in 1:nR
        R_mat[1, i] = Int32(Rs[i][1])
        R_mat[2, i] = Int32(Rs[i][2])
        R_mat[3, i] = Int32(Rs[i][3])
    end
    h5open(path, "w") do f
        f["H_k_wann"] = Hb
        f["kb"] = kb_mat
        f["Rs"] = R_mat
        f["degs"] = Float64.(degs)
        f["mesh_L"] = Int32[Int32(mesh_L[1]), Int32(mesh_L[2]), Int32(mesh_L[3])]
        f["nw"] = Int32(nw)
        f["nb"] = Int32(nb)
        f["nk"] = Int32(nk)
        f["n_ao"] = Int32(n_ao)
    end
    return path
end

"""Load a base Wannier model (without reconstructing the AO-basis wavefunctions `W`).
Task 76: Fast path reads `(H_k_wann, kb, Rs, degs, mesh_L, dims)` directly from `H_k_wann.h5`
without scanning `wannier90_hr.dat` text; falls back cleanly to legacy files for old models."""
function load_base_model(model_dir::AbstractString; hr_path::Union{Nothing,AbstractString}=nothing)
    hk_path = joinpath(model_dir, "H_k_wann.h5")
    if isfile(hk_path)
        fast_m = h5open(hk_path, "r") do f
            if haskey(f, "kb") && haskey(f, "Rs") && haskey(f, "degs")
                kb_mat = read(f["kb"])
                nk = size(kb_mat, 2)
                kb = [Float64[kb_mat[1, b], kb_mat[2, b], kb_mat[3, b]] for b in 1:nk]
                Hb_raw = read(f["H_k_wann"])
                Hb = size(Hb_raw, 3) == nk ? Array{ComplexF64,3}(Hb_raw) : Array{ComplexF64,3}(permutedims(Hb_raw, (2, 3, 1)))
                nw = haskey(f, "nw") ? Int(read(f["nw"])) : size(Hb, 1)
                nb = haskey(f, "nb") ? Int(read(f["nb"])) : 0
                n_ao = haskey(f, "n_ao") ? Int(read(f["n_ao"])) : 0
                R_mat = read(f["Rs"])
                Rs = NTuple{3,Int}[(Int(R_mat[1, i]), Int(R_mat[2, i]), Int(R_mat[3, i])) for i in 1:size(R_mat, 2)]
                degs = Float64.(vec(read(f["degs"])))
                Ls = haskey(f, "mesh_L") ? (v = read(f["mesh_L"]); (Int(v[1]), Int(v[2]), Int(v[3]))) : infer_mesh_sizes(kb)
                man = Dict{String,Any}("source" => "hk_wann_meta", "n_ao" => n_ao)
                return BaseWannierModel(String(model_dir), nw, nb, nk, n_ao, kb, Ls, Rs, degs, Hb, man)
            end
            return nothing
        end
        !isnothing(fast_m) && return fast_m
    end
    man = JSON.parsefile(joinpath(model_dir, "w_ao_reconstruction_manifest.json"))
    kb = [Float64.(e["k_frac"]) for e in man["per_k"]]
    nk = length(kb)
    n_ao = Int(man["n_ao"])
    U = h5read(joinpath(model_dir, "U_optimized.h5"), "U_optimized")
    nb, nw, nk_u = size(U)
    nk_u == nk || error("U_optimized nk=$nk_u does not match manifest nk=$nk")
    Hb_raw = h5read(hk_path, "H_k_wann")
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
    man = haskey(m.manifest, "eigen_cache") ? m.manifest : JSON.parsefile(joinpath(m.model_dir, "w_ao_reconstruction_manifest.json"))
    U = h5read(joinpath(m.model_dir, "U_optimized.h5"), "U_optimized")
    cdir = man["eigen_cache"]["dir"]
    W = Array{ComplexF64,3}(undef, m.n_ao, m.nw, m.nk)
    for b in 1:m.nk
        e = man["per_k"][b]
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

"""Rebuild `H_W(R)` from `m.Hb` and optionally verify orientation against `wannier90_hr.dat`."""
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
                max_diff = max(max_diff, abs(v - H0[r][mm, nn]))
            end
        end
        max_diff < 1e-5 || error("Base H_W(R) orientation check failed: max_diff=$max_diff")
    end
    return acc
end

"""Check real-space Hermiticity `max|H(R) - H(-R)†|` and missing `-R` count."""
function check_hr_hermiticity(Hmap::AbstractDict{NTuple{3,Int},Matrix{ComplexF64}})
    missing_neg = 0; max_err = 0.0; worst_r = (0, 0, 0)
    for (r, M) in Hmap
        nr = (-r[1], -r[2], -r[3])
        if !haskey(Hmap, nr)
            missing_neg += 1
            e = maximum(abs, M)
        else
            e = maximum(abs, M .- Hmap[nr]')
        end
        if e > max_err
            max_err = e; worst_r = r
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
    vpath = isempty(m.model_dir) ? nothing : joinpath(m.model_dir, "wannier90_hr.dat")
    base_hr = rebuild_base_hr(m; verify_path=vpath)
    scaled_items = [(; axis=d.axis, L=d.L, nw=d.nw,
                     Dmap=Dict(r => alphas[d.axis] .* M for (r, M) in d.Dmap))
                    for d in D_items if alphas[d.axis] != 0.0]
    corr_map, n_kept, n_total = isempty(scaled_items) ?
        (Dict{NTuple{3,Int},Matrix{ComplexF64}}(), 0, 0) :
        build_paired_correction(scaled_items; keep_frac=keep_frac, rank_mode=rank_mode, base_Hb=m.Hb, win=win)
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
    if copy_meta && !isempty(m.model_dir)
        for fn in ("scdm_config.json", "wannier90_centres.xyz")
            src = joinpath(m.model_dir, fn)
            isfile(src) && src != joinpath(out_dir, fn) && cp(src, joinpath(out_dir, fn); force=true)
        end
        for (src_fn, base_fn) in (("report.json", "base_report.json"), ("metrics.json", "base_metrics.json"))
            src = joinpath(m.model_dir, src_fn)
            isfile(src) || continue
            cp(src, joinpath(out_dir, base_fn); force=true)
            doc = JSON.parsefile(src)
            if !isnothing(updated_edge_match)
                doc["edge_match"] = deepcopy(updated_edge_match)
                haskey(updated_edge_match, "rms_meV") && (doc["target_rms_meV"] = updated_edge_match["rms_meV"])
                haskey(updated_edge_match, "max_meV") && (doc["target_max_meV"] = updated_edge_match["max_meV"])
            end
            doc["shifted_correction"] = Dict{String,Any}(
                "applied" => !isempty(scaled_items), "alphas" => collect(alphas),
                "keep_frac" => keep_frac, "exported_nR" => length(keys_s),
                "exported_hr" => true, "selection_summary" => selection_summary,
            )
            open(joinpath(out_dir, src_fn), "w") do io
                JSON.print(io, doc, 2)
            end
        end
    end
    t_exp = time() - t0
    sz_mb = filesize(out_hr) / (1024.0^2)
    meta = Dict{String,Any}(
        "model_dir" => m.model_dir, "out_hr" => out_hr, "nw" => m.nw,
        "base_nR" => length(m.Rs), "exported_nR" => length(keys_s),
        "pairs_kept" => n_kept, "pairs_total" => n_total, "keep_frac" => keep_frac,
        "rank_mode" => String(rank_mode), "axes" => [d.axis for d in D_items],
        "max_grid_zero_err" => max_grid_err, "max_r_herm_err" => hchk.max_err,
        "missing_neg_R" => hchk.missing_neg, "hr_size_mb" => round(sz_mb; digits=2),
        "export_seconds" => round(t_exp; digits=2),
    )
    open(joinpath(out_dir, "shifted_correction_meta.json"), "w") do io
        JSON.print(io, meta, 2)
    end
    @printf("exported %d R blocks (base %d, pairs %d/%d, %.1f MB) herm_err=%.2e grid0=%.2e in %.1fs\n",
            length(keys_s), length(m.Rs), n_kept, n_total, sz_mb, hchk.max_err, max_grid_err, t_exp)
    return meta
end

"""Task 62/68: probe `n_pairs` (k_s, -k_s) pairs on a shifted axis to verify TRS conjugation
`Delta(-k_s) ≈ conj(Delta(k_s))`. Returns computed `deltas` dict so `compute_shift_axis` reuses them."""
function check_trs_compatibility(
    m::BaseWannierModel,
    W::Array{ComplexF64,3},
    d_solver,
    bloch_sparse_fn,
    axis::Int;
    n_pairs::Int=3,
    rel_tol::Float64=0.05,
    max_threads::Int=8,
)
    L = m.mesh_L[axis]
    delta = zeros(Float64, 3); delta[axis] = 1.0 / (2.0 * L)
    ks = [m.kb[b] .+ delta for b in 1:m.nk]
    kkey(kv) = ntuple(i -> mod(round(Int, kv[i] * 2 * m.mesh_L[i]), 2 * m.mesh_L[i]), 3)
    k2i = Dict{NTuple{3,Int},Int}(kkey(ks[b]) => b for b in 1:m.nk)
    pairs = Tuple{Int,Int}[]
    for b in 1:m.nk
        j = get(k2i, kkey(-ks[b]), 0)
        j > b && push!(pairs, (b, j))
        length(pairs) >= n_pairs && break
    end
    idxs = Int[]
    for (i, j) in pairs; push!(idxs, i); push!(idxs, j); end
    n_pts = length(idxs)
    res_arr = Vector{Matrix{ComplexF64}}(undef, n_pts)
    n_w = clamp(max_threads, 1, max(1, min(Threads.nthreads(), n_pts)))
    if n_w > 1 && n_pts > 1
        sem = Base.Semaphore(n_w)
        @sync for t in 1:n_pts
            Threads.@spawn begin
                Base.acquire(sem)
                try
                    res_arr[t] = _eval_delta_at_k(ks[idxs[t]], m, W, d_solver, bloch_sparse_fn)[1]
                finally
                    Base.release(sem)
                end
            end
        end
    else
        for t in 1:n_pts
            res_arr[t] = _eval_delta_at_k(ks[idxs[t]], m, W, d_solver, bloch_sparse_fn)[1]
        end
    end
    deltas = Dict{Int,Matrix{ComplexF64}}(idxs[t] => res_arr[t] for t in 1:n_pts)
    rels = [norm(deltas[j] .- conj.(deltas[i])) / max(1e-12, norm(deltas[i])) for (i, j) in pairs]
    max_rel = isempty(rels) ? Inf : maximum(rels)
    return (; compatible=(max_rel <= rel_tol), max_rel_diff=max_rel, pair_diffs=rels, deltas=deltas,
              concurrent_workers=n_w)
end

"""Write `bands_overlay.csv` + `bands_overlay_ticks.json` directly from the factored operator."""
function write_shifted_kpath_band_overlay!(out::AbstractString, op::NamedTuple,
                                           alphas::NTuple{3,Float64}, beta::Float64,
                                           kpath_meta, ref_full, ef::Float64, win)
    kpts = kpath_meta.kpoints; sdist = kpath_meta.s_dist
    n_ao_b = isempty(ref_full) ? 0 : minimum(length, ref_full)
    nw = op.nw
    evs = eval_corrected_kpoints(op, kpts; alphas=alphas, beta=beta)
    open(joinpath(out, "bands_overlay.csv"), "w") do io
        println(io, join(vcat(["k_idx", "s_dist", "kx", "ky", "kz"],
                              ["ao_b$(b)" for b in 0:(n_ao_b - 1)],
                              ["wann_b$(b)" for b in 0:(nw - 1)]), ","))
        for i in eachindex(kpts)
            k = kpts[i]; ew = evs[i]; ea = ref_full[i]
            println(io, join(vcat([string(i - 1), string(round(sdist[i]; digits=6)),
                                   string(round(k[1]; digits=6)), string(round(k[2]; digits=6)), string(round(k[3]; digits=6))],
                                  [string(round(ea[b]; digits=6)) for b in 1:n_ao_b],
                                  [string(round(ew[b]; digits=6)) for b in 1:nw]), ","))
        end
    end
    meta = Dict{String,Any}(
        "path_name" => kpath_meta.path_name, "tick_labels" => kpath_meta.tick_labels,
        "tick_positions" => kpath_meta.tick_positions, "fermi_energy_eV" => ef,
        "target_window_eV" => isnothing(win) ? nothing : [win[1], win[2]],
        "n_kpts" => length(kpts), "n_ao_bands" => n_ao_b, "n_wann_bands" => nw,
        "operator_mode" => "shifted_factored_in_memory",
    )
    open(io -> JSON.print(io, meta, 2), joinpath(out, "bands_overlay_ticks.json"), "w")
end
