# Strict provenance manifest and verified reconstruction for W_AO = C * U.
#
# Guarantees that an archived U_optimized.h5 can NEVER be silently multiplied by
# re-solved eigenvectors C(k) in a different gauge: every k-point records exact
# eigenvalue SHA-256, gauge-sensitive eigenvector SHA-256 (amplitude + complex phase
# across spread-out AO rows + column norms), exact eigen_cache entry & band slice,
# U_optimized.h5 SHA-256, input Hamiltonian/overlap fingerprints, kmesh, band window,
# and software version/commit.
#
# Standalone CLI usage:
#   julia --project=. workflow/reconstruct_w_ao.jl <model_dir> [--out <W_AO.h5>] [--eigen-cache <dir>]

using LinearAlgebra, HDF5, JSON, SHA

isdefined(@__MODULE__, :DEEPH_PACK_H_FILES) || include(joinpath(@__DIR__, "deeph_pack_detect.jl"))

if !@isdefined(W_AO_MANIFEST_FILENAME)
    const W_AO_MANIFEST_FILENAME = "w_ao_reconstruction_manifest.json"
    const W_AO_MANIFEST_SCHEMA = "1.0"
end

function _w_ao_sample_rows(n_ao::Int; max_rows::Int=256)
    n_ao <= max_rows && return collect(1:n_ao)
    return unique(round.(Int, range(1, n_ao; length=max_rows)))
end

"""Compute a fast, gauge-sensitive SHA-256 digest of Bloch eigenvector matrix `Ck` (n_ao x nb).
Captures shape, exact complex amplitudes/phases on up to 256 evenly spaced AO rows across all bands,
and full column L2 norms. Any column phase factor, sign flip, band permutation, or degenerate-subspace
unitary rotation changes the digest."""
function eigenvector_gauge_digest(Ck::AbstractMatrix{ComplexF64}; max_rows::Int=256)
    n_ao, nb = size(Ck)
    rows = _w_ao_sample_rows(n_ao; max_rows=max_rows)
    sub = Matrix{ComplexF64}(Ck[rows, :])
    col_norms = Float64[sum(abs2, @view(Ck[:, b])) for b in 1:nb]
    ctx = SHA.SHA256_CTX()
    SHA.update!(ctx, reinterpret(UInt8, Int64[n_ao, nb, length(rows)]))
    SHA.update!(ctx, reinterpret(UInt8, Int64.(rows)))
    SHA.update!(ctx, reinterpret(UInt8, vec(sub)))
    SHA.update!(ctx, reinterpret(UInt8, col_norms))
    mode = n_ao <= max_rows ? "full_sha256" : "strided_$(length(rows))_sha256"
    return bytes2hex(SHA.digest!(ctx)), mode, rows
end

@inline function eigenvalues_digest(ek::AbstractVector{<:Real})
    return bytes2hex(sha256(reinterpret(UInt8, Float64.(ek))))
end

@inline function _file_sha256(path::AbstractString)
    return bytes2hex(open(sha256, path))
end

function _match_band_slice(e_cached::Vector{Float64}, e_target::Vector{Float64}; tol::Float64=1e-10)
    nc = length(e_cached)
    nt = length(e_target)
    nc >= nt || return nothing
    if nc == nt && maximum(abs, e_cached .- e_target; init=0.0) <= tol
        return collect(1:nt)
    end
    # Match each target energy in ascending order without reusing a cached index
    used = falses(nc)
    ids = Vector{Int}(undef, nt)
    for j in 1:nt
        best_i = 0
        best_d = tol
        et = e_target[j]
        for i in 1:nc
            used[i] && continue
            d = abs(e_cached[i] - et)
            if d <= best_d
                best_d = d
                best_i = i
            end
        end
        best_i == 0 && return nothing
        used[best_i] = true
        ids[j] = best_i
    end
    return ids
end

function _locate_k_in_eigen_cache(cache_dir::Union{Nothing,AbstractString}, k_frac::AbstractVector{Float64},
                                  e_target::Vector{Float64}, c_gauge_sha::String, trs::Bool)
    (isnothing(cache_dir) || !isdir(cache_dir)) && return nothing
    norm_k(kv) = [let y = mod(Float64(x), 1.0); (y < 1e-12 || abs(y - 1.0) < 1e-12) ? 0.0 : y end for x in kv]
    k_tag(kv) = begin
        kn = norm_k(kv)
        a = mod(round(Int64, kn[1] * 1_000_000_000), Int64(1_000_000_000))
        b = mod(round(Int64, kn[2] * 1_000_000_000), Int64(1_000_000_000))
        c = mod(round(Int64, kn[3] * 1_000_000_000), Int64(1_000_000_000))
        "k_$(a)_$(b)_$(c)"
    end
    kn = norm_k(k_frac)
    kneg = norm_k(-Float64.(k_frac))
    all_h5 = filter(f -> endswith(f, ".h5"), readdir(cache_dir))
    # Prioritize tagged files for k_norm, then k_neg (if trs), then legacy hash files
    p_fwd = k_tag(kn) * "__"
    p_rev = k_tag(kneg) * "__"
    search_batches = Tuple{Vector{String}, Bool}[]
    push!(search_batches, (sort(filter(f -> startswith(f, p_fwd), all_h5)), false))
    if trs && p_rev != p_fwd
        push!(search_batches, (sort(filter(f -> startswith(f, p_rev), all_h5)), true))
    end
    legacy = sort(filter(f -> !occursin("__", f), all_h5))
    if !isempty(legacy)
        push!(search_batches, (legacy, false))
        trs && push!(search_batches, (legacy, true))
    end
    for (files, is_conj) in search_batches
        for fname in files
            fpath = joinpath(cache_dir, fname)
            matched = try
                h5open(fpath, "r") do f
                    (haskey(f, "energy") && haskey(f, "vectors")) || return nothing
                    ec = Vector{Float64}(read(f["energy"]))
                    ids = _match_band_slice(ec, e_target)
                    isnothing(ids) && return nothing
                    cc = Matrix{ComplexF64}(read(f["vectors"]))
                    size(cc, 2) == length(ec) || return nothing
                    c_slice = is_conj ? conj.(cc[:, ids]) : cc[:, ids]
                    dig, _, _ = eigenvector_gauge_digest(c_slice)
                    dig == c_gauge_sha ? (fname, is_conj, ids) : nothing
                end
            catch
                nothing
            end
            isnothing(matched) || return matched
        end
    end
    return nothing
end

function _collect_input_fingerprints(pre::Union{Nothing,AbstractString}, cache_dir::Union{Nothing,AbstractString})
    fp = Dict{String,Any}()
    if !isnothing(cache_dir) && isfile(joinpath(cache_dir, "input.json"))
        try
            inp = JSON.parsefile(joinpath(cache_dir, "input.json"))
            if haskey(inp, "files")
                for entry in inp["files"]
                    parts = split(String(entry), "=", limit=2)
                    length(parts) == 2 && (fp[parts[1]] = parts[2])
                end
            end
        catch
        end
    end
    if !isnothing(pre) && isdir(pre)
        for fname in ("POSCAR", "info.json", DEEPH_PACK_H_FILES..., "overlap.h5", "position_matrix.h5")
            p = joinpath(pre, fname)
            isfile(p) || continue
            haskey(fp, fname) && continue
            st = stat(p)
            # Hash small metadata directly; for multi-GB files without cache input.json, hash file when <= 256 MiB else record size+mtime
            if st.size <= 256 * 1024 * 1024
                fp[fname] = _file_sha256(p)
            else
                fp[fname] = "stat:size=$(st.size):mtime=$(st.mtime)"
            end
        end
    end
    return fp
end

"""Write strict `w_ao_reconstruction_manifest.json` and embed verification attributes on
`U_optimized.h5` so `W_AO = C * U` can later be reconstructed with exact gauge verification."""
function write_w_ao_reconstruction_manifest!(out::AbstractString, data, U::Array{ComplexF64,3},
                                             mesh::AbstractVector{<:Integer}, report::AbstractDict;
                                             pre::Union{Nothing,AbstractString}=nothing,
                                             cache_dir::Union{Nothing,AbstractString}=nothing,
                                             channel=nothing,
                                             trs::Bool=false,
                                             chosen_cfg::AbstractDict=Dict{String,Any}(),
                                             semicore_dropped::Int=0,
                                             virtual_dropped::Int=0,
                                             win=nothing,
                                             ef=nothing,
                                             spin_mode=nothing,
                                             w_ao_saved::Bool=false)
    nb, nw, nk = size(U)
    n_ao = size(data.C[1], 1)
    u_path = joinpath(out, "U_optimized.h5")
    u_sha = isfile(u_path) ? _file_sha256(u_path) : nothing

    per_k = Vector{Dict{String,Any}}(undef, nk)
    digest_mode = ""
    matched_cache_count = 0
    for k in 1:nk
        ek = Float64.(data.E[k])
        ck = Matrix{ComplexF64}(data.C[k])
        e_sha = eigenvalues_digest(ek)
        c_sha, dmode, _ = eigenvector_gauge_digest(ck)
        digest_mode = dmode
        kf = Float64.(data.ks[:, k])
        loc = _locate_k_in_eigen_cache(cache_dir, kf, ek, c_sha, trs)
        isnothing(loc) || (matched_cache_count += 1)
        per_k[k] = Dict{String,Any}(
            "k_index" => k,
            "k_frac" => kf,
            "e_min_eV" => isempty(ek) ? nothing : first(ek),
            "e_max_eV" => isempty(ek) ? nothing : last(ek),
            "e_sha256" => e_sha,
            "c_gauge_sha256" => c_sha,
            "cache_file" => isnothing(loc) ? nothing : loc[1],
            "trs_conjugate" => isnothing(loc) ? false : loc[2],
            "cache_band_ids" => isnothing(loc) ? nothing : loc[3],
        )
    end
    c_bundle_sha = bytes2hex(sha256(join([e["c_gauge_sha256"] for e in per_k], "\n")))
    e_bundle_sha = bytes2hex(sha256(join([e["e_sha256"] for e in per_k], "\n")))

    cache_key = if isnothing(cache_dir)
        nothing
    else
        b = basename(normpath(cache_dir))
        startswith(b, "channel-") ? basename(dirname(normpath(cache_dir))) * "/" * b : b
    end
    input_fp = _collect_input_fingerprints(pre, cache_dir)
    sw = get(report, "software_version", Dict{String,Any}())

    manifest = Dict{String,Any}(
        "schema_version" => W_AO_MANIFEST_SCHEMA,
        "w_ao_saved" => w_ao_saved,
        "u_optimized_file" => "U_optimized.h5",
        "u_optimized_sha256" => u_sha,
        "u_shape" => [nb, nw, nk],
        "n_ao" => n_ao,
        "kmesh" => Int.(collect(mesh)),
        "spin_mode" => spin_mode,
        "spin_channel" => channel,
        "trs_cache_folding" => trs,
        "input_dir" => isnothing(pre) ? nothing : realpath(pre),
        "input_fingerprints" => input_fp,
        "band_window" => Dict{String,Any}(
            "fermi_energy_eV" => ef,
            "target_window_eV" => isnothing(win) ? nothing : [Float64(win[1]), Float64(win[2])],
            "num_band" => nb,
            "num_wann" => nw,
            "semicore_dropped" => semicore_dropped,
            "virtual_dropped" => virtual_dropped,
            "band_offset" => hasproperty(data, :offset) ? Int(data.offset) : 0,
            "eigensolver" => get(chosen_cfg, "eigensolver", nothing),
        ),
        "eigen_cache" => Dict{String,Any}(
            "dir" => isnothing(cache_dir) ? nothing : abspath(cache_dir),
            "key" => cache_key,
            "matched_kpoints" => matched_cache_count,
            "total_kpoints" => nk,
            "reconstructable_from_cache" => (matched_cache_count == nk && !isnothing(cache_dir)),
        ),
        "gauge_verification" => Dict{String,Any}(
            "digest_mode" => digest_mode,
            "e_bundle_sha256" => e_bundle_sha,
            "c_gauge_bundle_sha256" => c_bundle_sha,
        ),
        "per_k" => per_k,
        "software_version" => sw,
    )

    manifest_path = joinpath(out, W_AO_MANIFEST_FILENAME)
    open(io -> JSON.print(io, manifest, 2), manifest_path, "w")
    manifest_sha = _file_sha256(manifest_path)

    # Stamp lightweight verification attributes directly onto U_optimized.h5
    if isfile(u_path)
        try
            h5open(u_path, "r+") do f
                attrs(f)["w_ao_manifest_file"] = W_AO_MANIFEST_FILENAME
                attrs(f)["w_ao_manifest_sha256"] = manifest_sha
                attrs(f)["c_gauge_bundle_sha256"] = c_bundle_sha
                attrs(f)["e_bundle_sha256"] = e_bundle_sha
                attrs(f)["eigen_cache_key"] = something(cache_key, "")
                attrs(f)["n_ao"] = Int64(n_ao)
                attrs(f)["kmesh"] = Int64.(collect(mesh))
                attrs(f)["git_commit"] = string(something(get(sw, "git_commit", ""), ""))
                attrs(f)["autowannier_version"] = string(something(get(sw, "autowannier_version", ""), ""))
            end
            # Recompute u_optimized_sha256 after stamping attrs so manifest matches final file bytes!
            manifest["u_optimized_sha256"] = _file_sha256(u_path)
            open(io -> JSON.print(io, manifest, 2), manifest_path, "w")
            manifest_sha = _file_sha256(manifest_path)
        catch err
            @warn "Could not stamp provenance attributes on U_optimized.h5" exception=err
        end
    end

    summary = Dict{String,Any}(
        "manifest_file" => W_AO_MANIFEST_FILENAME,
        "manifest_sha256" => manifest_sha,
        "w_ao_saved" => w_ao_saved,
        "u_optimized_sha256" => manifest["u_optimized_sha256"],
        "eigen_cache_dir" => manifest["eigen_cache"]["dir"],
        "eigen_cache_key" => cache_key,
        "reconstructable_from_cache" => manifest["eigen_cache"]["reconstructable_from_cache"],
        "c_gauge_bundle_sha256" => c_bundle_sha,
        "e_bundle_sha256" => e_bundle_sha,
    )
    return summary
end

"""Reconstruct `W_AO = C * U` from an archived model directory after strictly verifying:
  1. `U_optimized.h5` SHA-256 and shape match `w_ao_reconstruction_manifest.json`.
  2. Every k-point's cached eigenvalues `E[k]` match `e_sha256`.
  3. Every k-point's cached eigenvectors `C[k]` match `c_gauge_sha256` (strict gauge identity).
Throws `[ERR_GAUGE_MISMATCH]` and writes nothing if ANY check fails."""
function reconstruct_w_ao(model_dir::AbstractString;
                          out_path::AbstractString=joinpath(model_dir, "W_AO.h5"),
                          eigen_cache_dir::Union{Nothing,AbstractString}=nothing,
                          C_override=nothing,
                          E_override=nothing)
    manifest_path = joinpath(model_dir, W_AO_MANIFEST_FILENAME)
    isfile(manifest_path) || error("[ERR_MANIFEST_MISSING] Missing $(W_AO_MANIFEST_FILENAME) in $model_dir")
    manifest = JSON.parsefile(manifest_path)

    u_path = joinpath(model_dir, String(manifest["u_optimized_file"]))
    isfile(u_path) || error("[ERR_U_MISSING] Missing U_optimized.h5 at $u_path")
    expected_u_sha = manifest["u_optimized_sha256"]
    actual_u_sha = _file_sha256(u_path)
    if !isnothing(expected_u_sha) && actual_u_sha != expected_u_sha
        error("[ERR_U_MISMATCH] U_optimized.h5 SHA-256 mismatch: expected $(expected_u_sha), got $(actual_u_sha)")
    end

    U = h5read(u_path, "U_optimized")
    nb, nw, nk = size(U)
    exp_shape = Int.(manifest["u_shape"])
    [nb, nw, nk] == exp_shape || error("[ERR_U_MISMATCH] U_optimized shape $([nb, nw, nk]) != manifest $(exp_shape)")
    n_ao = Int(manifest["n_ao"])
    per_k = manifest["per_k"]
    length(per_k) == nk || error("[ERR_MANIFEST_INVALID] Manifest per_k length $(length(per_k)) != nk=$nk")

    cache_dir = !isnothing(eigen_cache_dir) ? abspath(eigen_cache_dir) : manifest["eigen_cache"]["dir"]
    if isnothing(C_override)
        (isnothing(cache_dir) || !isdir(cache_dir)) &&
            error("[ERR_CACHE_MISSING] Cannot reconstruct W_AO without eigen_cache directory (got $(repr(cache_dir)))")
    end

    W_ao = Array{ComplexF64,3}(undef, n_ao, nw, nk)
    for k in 1:nk
        entry = per_k[k]
        ek, ck = if !isnothing(C_override)
            ek_in = isnothing(E_override) ? nothing : Float64.(E_override[k])
            ek_in, Matrix{ComplexF64}(C_override[k])
        else
            fname = entry["cache_file"]
            isnothing(fname) && error("[ERR_CACHE_MISSING] Manifest has no eigen_cache file for k=$k; refusing to reconstruct with unverified eigenvectors")
            fpath = joinpath(cache_dir, String(fname))
            isfile(fpath) || error("[ERR_CACHE_MISSING] Missing eigen_cache entry $fpath for k=$k")
            ids = Int.(entry["cache_band_ids"])
            is_conj = Bool(entry["trs_conjugate"])
            h5open(fpath, "r") do f
                ec = Vector{Float64}(read(f["energy"]))
                cc = Matrix{ComplexF64}(read(f["vectors"]))
                (maximum(ids) <= length(ec) && maximum(ids) <= size(cc, 2)) ||
                    error("[ERR_GAUGE_MISMATCH] Cached band count too small at k=$k in $fpath")
                c_sl = is_conj ? conj.(cc[:, ids]) : cc[:, ids]
                (ec[ids], c_sl)
            end
        end

        size(ck) == (n_ao, nb) || error("[ERR_GAUGE_MISMATCH] Eigenvector shape $(size(ck)) != ($n_ao, $nb) at k=$k")
        if !isnothing(ek)
            e_sha = eigenvalues_digest(ek)
            e_sha == entry["e_sha256"] ||
                error("[ERR_GAUGE_MISMATCH] Eigenvalue SHA-256 mismatch at k=$k: expected $(entry["e_sha256"]), got $e_sha")
        end
        c_sha, _, _ = eigenvector_gauge_digest(ck)
        c_sha == entry["c_gauge_sha256"] ||
            error("[ERR_GAUGE_MISMATCH] Eigenvector gauge digest mismatch at k=$k: expected $(entry["c_gauge_sha256"]), got $c_sha; refusing to multiply U_optimized by eigenvectors of a different gauge!")

        mul!(@view(W_ao[:, :, k]), ck, @view(U[:, :, k]))
    end

    tmp = out_path * ".tmp." * string(getpid())
    try
        h5open(tmp, "w") do f
            f["W_AO"] = W_ao
            attrs(f)["reconstructed_from_manifest"] = true
            attrs(f)["u_optimized_sha256"] = actual_u_sha
            attrs(f)["c_gauge_bundle_sha256"] = manifest["gauge_verification"]["c_gauge_bundle_sha256"]
        end
        mv(tmp, out_path; force=true)
    finally
        isfile(tmp) && rm(tmp; force=true)
    end
    return out_path
end

function _reconstruct_cli(args)
    isempty(args) && (println(stderr, "Usage: julia workflow/reconstruct_w_ao.jl <model_dir> [--out <W_AO.h5>] [--eigen-cache <dir>]"); return 2)
    model_dir = abspath(args[1])
    out_path = joinpath(model_dir, "W_AO.h5")
    cache_dir = nothing
    i = 2
    while i <= length(args)
        if args[i] == "--out" && i < length(args)
            out_path = abspath(args[i + 1]); i += 2
        elseif args[i] == "--eigen-cache" && i < length(args)
            cache_dir = abspath(args[i + 1]); i += 2
        else
            println(stderr, "Unknown argument: $(args[i])"); return 2
        end
    end
    reconstruct_w_ao(model_dir; out_path=out_path, eigen_cache_dir=cache_dir)
    println("Verified and wrote $out_path")
    return 0
end

abspath(PROGRAM_FILE) == (@__FILE__) && exit(_reconstruct_cli(ARGS))
