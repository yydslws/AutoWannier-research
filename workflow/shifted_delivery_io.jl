module ShiftedDeliveryIO

using LinearAlgebra
using JSON
using Printf

export DeliveredOperator, resolve_d_file_path, canonicalize_delivery_d_paths,
       write_delivery_manifest, load_delivered_operator, eval_delivered_kpoints,
       compute_delivered_dos

struct DeliveredOperator
    mode::Symbol                     # :factored or :hr
    nw::Int
    op::Any                          # prepare_factored_operator NamedTuple when :factored
    alphas::NTuple{3,Float64}
    beta::Float64
    hr::Any                          # (; nw, nR, R_mat, H_flat) when :hr
    manifest::Dict{String,Any}
    model_dir::String
end

function _get_sc()
    pm = parentmodule(@__MODULE__)
    isdefined(pm, :ShiftedCorrection) && return getfield(pm, :ShiftedCorrection)
    isdefined(Main, :ShiftedCorrection) && return getfield(Main, :ShiftedCorrection)
    error("ShiftedCorrection module must be loaded before ShiftedDeliveryIO")
end

"""Resolve a D-file path from a delivery manifest without clobbering valid external cache paths."""
function resolve_d_file_path(model_dir::AbstractString, raw_path::AbstractString)
    p = String(raw_path)
    if isabspath(p)
        isfile(p) && return p
        # Fallback if a staging directory was moved atomically to model_dir
        loc = joinpath(model_dir, "shifted_correction", basename(p))
        isfile(loc) && return loc
        error("ShiftedDeliveryIO: D file not found at '$p' or '$loc'")
    else
        rel_full = normpath(joinpath(model_dir, p))
        isfile(rel_full) && return rel_full
        loc = joinpath(model_dir, "shifted_correction", basename(p))
        isfile(loc) && return loc
        error("ShiftedDeliveryIO: relative D file '$p' not found under '$model_dir'")
    end
end

"""Task 75: Store relative path ONLY for D files residing inside `out_dir`; preserve valid
external cache paths verbatim (never rewrite external caches to nonexistent local paths)."""
function canonicalize_delivery_d_paths(out_dir::AbstractString, d_paths::AbstractVector{<:AbstractString})
    out_abs = normpath(abspath(out_dir))
    prefix = endswith(out_abs, "/") ? out_abs : out_abs * "/"
    res = String[]
    for raw in d_paths
        p = String(raw)
        if !isabspath(p)
            push!(res, p)
            continue
        end
        p_abs = normpath(abspath(p))
        if startswith(p_abs, prefix)
            push!(res, relpath(p_abs, out_abs))
        else
            # Check if file is actually copied locally inside out_dir/shifted_correction
            loc = joinpath(out_abs, "shifted_correction", basename(p_abs))
            if isfile(loc) && (!isfile(p_abs) || samefile(loc, p_abs))
                push!(res, joinpath("shifted_correction", basename(p_abs)))
            elseif isfile(p_abs)
                push!(res, p_abs)  # preserve valid external cache path!
            else
                push!(res, joinpath("shifted_correction", basename(p_abs)))
            end
        end
    end
    return res
end

"""Write unified `shifted_delivery_manifest.json` describing how to reload the delivered model."""
function write_delivery_manifest(
    out_dir::AbstractString,
    sh_summary::AbstractDict,
    win,
    ef::Real;
    base_hr::AbstractString="wannier90_hr.dat",
)
    applied = Bool(get(sh_summary, "applied", false))
    exported_hr = Bool(get(sh_summary, "exported_hr", false))
    raw_d = String[String(x) for x in get(sh_summary, "d_files", String[])]
    canon_d = canonicalize_delivery_d_paths(out_dir, raw_d)
    a_val = Float64(get(sh_summary, "alpha", 0.0))
    alphas = haskey(sh_summary, "alphas") ? Float64.(sh_summary["alphas"]) : Float64[a_val, a_val, a_val]
    mode_str = (applied && !exported_hr) ? "factored_in_memory" : (applied ? "exported_hr" : "base_hr")
    man = Dict{String,Any}(
        "schema_version" => 1,
        "operator_mode" => mode_str,
        "applied" => applied,
        "exported_hr" => exported_hr,
        "base_hr" => String(base_hr),
        "d_files" => canon_d,
        "alphas" => alphas,
        "alpha" => a_val,
        "beta" => Float64(get(sh_summary, "beta", 0.0)),
        "keep_frac" => Float64(get(sh_summary, "keep_frac", 1.0)),
        "rank_mode" => String(get(sh_summary, "rank_mode", "proj")),
        "win" => isnothing(win) ? nothing : Float64[Float64(win[1]), Float64(win[2])],
        "ef" => Float64(ef),
    )
    open(joinpath(out_dir, "shifted_delivery_manifest.json"), "w") do io
        JSON.print(io, man, 2)
    end
    return man
end

function _read_hr_fast(hr_path::AbstractString)
    lines = readlines(hr_path)
    length(lines) >= 4 || error("Invalid wannier90_hr.dat: $hr_path")
    nw = parse(Int, strip(lines[2]))
    nR = parse(Int, strip(lines[3]))
    degs = Float64[]
    idx = 4
    while length(degs) < nR
        append!(degs, parse.(Float64, split(lines[idx])))
        idx += 1
    end
    Rlist = Vector{NTuple{3,Int}}()
    Ridx = Dict{NTuple{3,Int},Int}()
    blocks = Vector{Matrix{ComplexF64}}()
    sizehint!(Rlist, nR); sizehint!(blocks, nR)
    for l in @view(lines[idx:end])
        s = strip(l); isempty(s) && continue
        toks = split(s); length(toks) < 7 && continue
        r = (parse(Int, toks[1]), parse(Int, toks[2]), parse(Int, toks[3]))
        mm = parse(Int, toks[4]); nn = parse(Int, toks[5])
        ri = get!(Ridx, r) do
            push!(Rlist, r); push!(blocks, zeros(ComplexF64, nw, nw)); length(Rlist)
        end
        blocks[ri][mm, nn] = ComplexF64(parse(Float64, toks[6]), parse(Float64, toks[7]))
    end
    nRu = length(Rlist)
    R_mat = Matrix{Float64}(undef, nRu, 3)
    H_flat = Matrix{ComplexF64}(undef, nw * nw, nRu)
    for i in 1:nRu
        r = Rlist[i]
        R_mat[i, 1] = r[1]; R_mat[i, 2] = r[2]; R_mat[i, 3] = r[3]
        inv_d = i <= length(degs) ? (1.0 / degs[i]) : 1.0
        H_flat[:, i] = vec(blocks[i] .* inv_d)
    end
    return (; nw, nR=nRu, R_mat, H_flat)
end

"""Task 75: ONE unified delivery loader restoring either the in-memory factored operator OR the
standard `wannier90_hr.dat` from `model_dir` (shared across path, DOS, holdout & off-grid eval)."""
function load_delivered_operator(model_dir::AbstractString; base_hr::AbstractString="wannier90_hr.dat")
    if isfile(joinpath(abspath(model_dir), "compressed_delivery_manifest.json")) && isdefined(Main, :JointCompress)
        return Main.JointCompress.load_compressed_delivery(abspath(model_dir), ShiftedDeliveryIO)
    end
    SC = _get_sc()
    mdir = abspath(model_dir)
    man_path = joinpath(mdir, "shifted_delivery_manifest.json")
    sum_path = joinpath(mdir, "shifted_correction_summary.json")
    rep_path = joinpath(mdir, "report.json")
    man = if isfile(man_path)
        JSON.parsefile(man_path)
    elseif isfile(sum_path)
        JSON.parsefile(sum_path)
    elseif isfile(rep_path)
        rep = JSON.parsefile(rep_path)
        Dict{String,Any}(get(rep, "shifted_correction", Dict{String,Any}("applied" => false)))
    else
        Dict{String,Any}("applied" => false, "exported_hr" => false)
    end

    applied = Bool(get(man, "applied", false))
    exported_hr = Bool(get(man, "exported_hr", false))
    hr_name = String(get(man, "base_hr", base_hr))

    if applied && !exported_hr
        raw_d = String[String(x) for x in get(man, "d_files", String[])]
        isempty(raw_d) && error("ShiftedDeliveryIO: manifest has applied=true, exported_hr=false but empty d_files")
        d_paths = [resolve_d_file_path(mdir, p) for p in raw_d]
        m = SC.load_base_model(mdir; hr_path=joinpath(mdir, hr_name))
        D_items = [SC.load_d_file(p) for p in d_paths]
        kf = Float64(get(man, "keep_frac", 1.0))
        rmode = Symbol(String(get(man, "rank_mode", "proj")))
        win_raw = get(man, "win", nothing)
        if isnothing(win_raw) && isfile(joinpath(mdir, "reference.json"))
            win_raw = get(JSON.parsefile(joinpath(mdir, "reference.json")), "window", nothing)
        end
        win_t = isnothing(win_raw) ? nothing : (Float64(win_raw[1]), Float64(win_raw[2]))
        op = SC.prepare_factored_operator(m, D_items; keep_frac=kf, rank_mode=rmode, win=win_t, compact=true)
        av = haskey(man, "alphas") ? Float64.(man["alphas"]) : fill(Float64(get(man, "alpha", 1.0)), 3)
        alphas = (av[1], av[2], av[3])
        beta = Float64(get(man, "beta", 0.0))
        return DeliveredOperator(:factored, m.nw, op, alphas, beta, nothing, man, mdir)
    else
        hr_data = _read_hr_fast(joinpath(mdir, hr_name))
        return DeliveredOperator(:hr, hr_data.nw, nothing, (0.0, 0.0, 0.0), 0.0, hr_data, man, mdir)
    end
end

"""Evaluate eigenvalues at arbitrary fractional k-points `ks` on the delivered operator."""
function eval_delivered_kpoints(deliv::DeliveredOperator, ks::AbstractVector{<:AbstractVector{<:Real}})
    nk = length(ks)
    nk == 0 && return Vector{Vector{Float64}}()
    if deliv.mode == :factored
        SC = _get_sc()
        return SC.eval_corrected_kpoints(deliv.op, ks; alphas=deliv.alphas, beta=deliv.beta)
    end
    hr = deliv.hr
    nw = hr.nw; nR = hr.nR
    K = Matrix{Float64}(undef, 3, nk)
    @inbounds for ik in 1:nk
        K[1, ik] = ks[ik][1]; K[2, ik] = ks[ik][2]; K[3, ik] = ks[ik][3]
    end
    RK = hr.R_mat * K
    phases = Matrix{ComplexF64}(undef, nR, nk)
    twopi = 2.0 * Float64(pi)
    @inbounds for ik in 1:nk, r in 1:nR
        phases[r, ik] = cis(twopi * RK[r, ik])
    end
    Hk_all = hr.H_flat * phases
    out = Vector{Vector{Float64}}(undef, nk)
    @inbounds for ik in 1:nk
        Hk = reshape(@view(Hk_all[:, ik]), nw, nw)
        out[ik] = eigvals(Hermitian(0.5 .* (Hk .+ Hk')))
    end
    return out
end

"""Evaluate Gaussian-smeared DOS directly on the delivered operator (no HR export needed)."""
function compute_delivered_dos(
    deliv::DeliveredOperator,
    kmesh_dos::AbstractVector{<:Integer},
    egrid::AbstractVector{<:Real};
    sigma::Float64=0.02,
)
    n1, n2, n3 = Int(kmesh_dos[1]), Int(kmesh_dos[2]), Int(kmesh_dos[3])
    ks = [Float64[(i - 1) / n1, (j - 1) / n2, (l - 1) / n3] for i in 1:n1 for j in 1:n2 for l in 1:n3]
    evs = eval_delivered_kpoints(deliv, ks)
    nk = length(evs)
    eg = Float64.(egrid)
    dos = zeros(Float64, length(eg))
    pref = 1.0 / (nk * sigma * sqrt(2.0 * Float64(pi)))
    inv_2s2 = 0.5 / (sigma * sigma)
    @inbounds for evec in evs, e in evec
        for (ie, x) in enumerate(eg)
            d = x - e
            abs(d) > 6.0 * sigma && continue
            dos[ie] += pref * exp(-d * d * inv_2s2)
        end
    end
    return (; egrid=eg, dos=dos, nk=nk, sigma=sigma)
end

end # module ShiftedDeliveryIO
