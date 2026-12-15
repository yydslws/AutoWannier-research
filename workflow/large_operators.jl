"""Streaming 10,000+ atom / 145k-AO exact Wannier operator projection engine.

Projects exact sparse CSR PAO position X_a(R), quadrupole Q_ab(R), and spin S_a(R)
directly into the localized Wannier basis via block-sparse streaming matvecs:

  A^W_a(k)    = W_k' X_a(k)' W_k + i W_k' S(k) (d_a W_k)
  G^W_ab(k)   = W_k' (Q_ab(k) + i d_b X_a(k)) W_k
                + i W_k' X_a(k) (d_b W_k) - i (W_k' X_b(k) (d_a W_k))'
                + (d_a W_k)' S(k) (d_b W_k)
  Q^W_ab(k)   = G^W_ab(k) - i d_b A^W_a(k)
  S^W_a(k)    = (1/2) W_k' Sigma_a S(k) W_k        (spinful models)

Key scaling guarantees:
- NEVER materializes n_ao x n_ao dense matrices.
- Streams W_k directly from AW_EIGEN_CACHE (C_k * U_k) without requiring a multi-GiB W_AO.h5
  (also supports W_AO.h5 or in-memory W_list when supplied).
- Streams overlap.h5 and exact_overlaps.py --format csr --quadrupole HDF5 in bounded block slabs
  so peak RAM stays well under 10 GiB even for 145,132-AO systems (TBG11164 / hBN_72x72_Vb).
- Uses exact Wigner-Seitz spectral k-differentiation for d_a W_k and verifies exact S-orthogonality,
  A^W Hermiticity, and continuum Gram PSD (G^W - A^W A^W >= 0).
"""
module LargeOperators

using Base.Threads
using HDF5
using JSON
using LinearAlgebra
using Printf
using SHA

export stream_project_large_operators, load_hr_ws_grid, load_w_bloch_frames,
       verify_cached_eigenvector_gauge,
       build_spectral_k_diff, project_from_inmemory_blocks

const QUAD_PAIRS = ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))

function _peak_rss_mb()
    if isfile("/proc/self/status")
        for line in eachline("/proc/self/status")
            if startswith(line, "VmHWM:")
                parts = split(line)
                if length(parts) >= 2
                    return round(parse(Float64, parts[2]) / 1024.0; digits=2)
                end
            end
        end
    end
    return 0.0
end

"""Read lattice matrix A_col (3x3, columns = a1, a2, a3 [Angstrom]), orbital counts per atom, and spinful flag."""
function read_deeph_metadata(deeph_dir::AbstractString)
    poscar = joinpath(deeph_dir, "POSCAR")
    info_p = joinpath(deeph_dir, "info.json")
    if isfile(poscar) && isfile(info_p)
        lines = readlines(poscar)
        scale = parse(Float64, split(lines[2])[1])
        lat_rows = zeros(Float64, 3, 3)
        for i in 1:3
            toks = split(lines[2 + i])
            for j in 1:3
                lat_rows[i, j] = parse(Float64, toks[j])
            end
        end
        if scale < 0
            scale = (-scale / abs(det(lat_rows)))^(1 / 3)
        end
        lat_col = Matrix{Float64}((lat_rows .* scale)')  # columns = a1, a2, a3
        species = split(lines[6])
        amounts = [parse(Int, x) for x in split(lines[7])]
        elements = String[]
        for (el, m) in zip(species, amounts)
            for _ in 1:m
                push!(elements, String(el))
            end
        end
        info = JSON.parsefile(info_p)
        orb_map = info["elements_orbital_map"]
        spinful = Bool(get(info, "spinful", false))
        spatial_counts = Int[sum(2 * Int(l) + 1 for l in orb_map[el]) for el in elements]
        ao_counts = spinful ? (2 .* spatial_counts) : spatial_counts
        return (is_v1=true, lat_col=lat_col, elements=elements, spatial_counts=spatial_counts,
                ao_counts=ao_counts, n_ao=sum(ao_counts), spinful=spinful, orb_types=nothing)
    else
        # DeepH v0
        lat_mat = zeros(Float64, 3, 3)
        llines = filter(!isempty, strip.(readlines(joinpath(deeph_dir, "lat.dat"))))
        for i in 1:3
            toks = split(llines[i])
            for j in 1:3
                lat_mat[i, j] = parse(Float64, toks[j])
            end
        end
        # lat.dat columns = a1, a2, a3 (same convention as exact_overlaps.py read_v0)
        el_lines = filter(!isempty, strip.(readlines(joinpath(deeph_dir, "element.dat"))))
        orb_lines = filter(!isempty, strip.(readlines(joinpath(deeph_dir, "orbital_types.dat"))))
        orb_types = [Int[parse(Int, tok) for tok in split(ln)] for ln in orb_lines]
        spatial_counts = Int[sum(2 * l + 1 for l in tt) for tt in orb_types]
        spinful = false
        if isfile(info_p)
            info = JSON.parsefile(info_p)
            spinful = Bool(get(info, "spinful", false))
        end
        ao_counts = spinful ? (2 .* spatial_counts) : spatial_counts
        return (is_v1=false, lat_col=lat_mat, elements=String.(el_lines), spatial_counts=spatial_counts,
                ao_counts=ao_counts, n_ao=sum(ao_counts), spinful=spinful, orb_types=orb_types)
    end
end

"""Parse Wigner-Seitz R vectors (3 x nr), degeneracies (nr), and num_wann from wannier90_hr.dat."""
function load_hr_ws_grid(hr_path::AbstractString)
    lines = readlines(hr_path)
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    deg = Int[]
    idx = 4
    while length(deg) < nr
        for tok in split(lines[idx])
            push!(deg, parse(Int, tok))
        end
        idx += 1
    end
    R = Matrix{Int}(undef, 3, nr)
    stride_r = nw * nw
    for r in 1:nr
        p = split(lines[idx])
        R[1, r] = parse(Int, p[1])
        R[2, r] = parse(Int, p[2])
        R[3, r] = parse(Int, p[3])
        idx += stride_r
    end
    return R, Float64.(deg), nw
end

"""Construct Monkhorst-Pack k-grid in exact AutoWannier/kmesh.jl ordering (3 x nk)."""
function construct_kgrid(mesh::AbstractVector{<:Integer})
    nx, ny, nz = Int(mesh[1]), Int(mesh[2]), Int(mesh[3])
    ks = Matrix{Float64}(undef, 3, nx * ny * nz)
    idx = 1
    for i in 0:(nx - 1), j in 0:(ny - 1), l in 0:(nz - 1)
        ks[1, idx] = i / nx
        ks[2, idx] = j / ny
        ks[3, idx] = l / nz
        idx += 1
    end
    return ks
end

"""Build exact Wigner-Seitz spectral k-differentiation matrices D_a[k, k'] (a = 1..3) such that
   d/dk_a W(k) = sum_{k'} D_a[k, k'] W(k')   (units: Angstrom, matching Cartesian k in 1/Angstrom)."""
function build_spectral_k_diff(ks::AbstractMatrix{Float64}, R::AbstractMatrix{Int},
                               deg::AbstractVector{Float64}, lat_col::AbstractMatrix{Float64})
    nk = size(ks, 2)
    nr = size(R, 2)
    R_cart = lat_col * Float64.(R)  # 3 x nr [Angstrom]
    # phases[r, k] = exp(2pi i k . R)
    E_fwd = [cis(2π * (ks[1, k] * R[1, r] + ks[2, k] * R[2, r] + ks[3, k] * R[3, r])) for r in 1:nr, k in 1:nk]
    E_inv = conj.(E_fwd) ./ Float64(nk)  # (nr x nk)
    D_mats = Vector{Matrix{ComplexF64}}(undef, 3)
    for a in 1:3
        # w[r] = i * R_cart[a, r] / deg[r]
        w = ComplexF64[(im * R_cart[a, r]) / deg[r] for r in 1:nr]
        # D[k, kp] = sum_r (w[r] * E_fwd[r, k]) * E_inv[r, kp]
        D_mats[a] = (transpose(E_fwd .* w) * E_inv)
    end
    return D_mats, R_cart
end

"""Locate and load cached eigenvector matrix C_k (n_ao x nb) for fractional k-point k_frac from AW_EIGEN_CACHE."""
function _load_cached_C_k(cache_dir::AbstractString, k_frac::AbstractVector{Float64},
                          expected_n_ao::Int, expected_nb::Int; trs::Bool=true)
    norm_k(kv) = [let y = mod(Float64(x), 1.0); (y < 1e-12 || abs(y - 1.0) < 1e-12) ? 0.0 : y end for x in kv]
    k_tag(kv) = begin
        local kt = norm_k(kv)
        local a = mod(round(Int64, kt[1] * 1_000_000_000), Int64(1_000_000_000))
        local b = mod(round(Int64, kt[2] * 1_000_000_000), Int64(1_000_000_000))
        local c = mod(round(Int64, kt[3] * 1_000_000_000), Int64(1_000_000_000))
        "k_$(a)_$(b)_$(c)"
    end
    kn = norm_k(k_frac)
    kneg = norm_k(-Float64.(k_frac))
    all_h5 = filter(f -> endswith(f, ".h5"), readdir(cache_dir))
    p_fwd = k_tag(kn) * "__"
    p_rev = k_tag(kneg) * "__"

    batches = Tuple{Vector{String}, Bool}[]
    push!(batches, (sort(filter(f -> startswith(f, p_fwd), all_h5)), false))
    if trs && p_rev != p_fwd
        push!(batches, (sort(filter(f -> startswith(f, p_rev), all_h5)), true))
    end
    legacy = sort(filter(f -> !occursin("__", f), all_h5))
    if !isempty(legacy)
        push!(batches, (legacy, false))
        trs && push!(batches, (legacy, true))
    end

    for (files, is_conj) in batches
        for fname in files
            fpath = joinpath(cache_dir, fname)
            res = try
                h5open(fpath, "r") do f
                    (haskey(f, "k") && haskey(f, "vectors")) || return nothing
                    kf_file = norm_k(Vector{Float64}(read(f["k"])))
                    k_target = is_conj ? kneg : kn
                    maximum(abs.(kf_file .- k_target)) < 1e-7 || return nothing
                    vecs = read(f["vectors"])
                    # Julia HDF5 reads (n_ao, nb) directly when written by Julia
                    C = if size(vecs, 1) == expected_n_ao && size(vecs, 2) >= expected_nb
                        Matrix{ComplexF64}(vecs[:, 1:expected_nb])
                    elseif size(vecs, 2) == expected_n_ao && size(vecs, 1) >= expected_nb
                        Matrix{ComplexF64}(transpose(vecs[1:expected_nb, :]))
                    else
                        return nothing
                    end
                    return is_conj ? conj.(C) : C
                end
            catch
                nothing
            end
            !isnothing(res) && return res
        end
    end
    error("Could not locate cached eigenvectors for k=$(k_frac) (n_ao=$(expected_n_ao), nb=$(expected_nb)) in $(cache_dir)")
end

"""Resolve actual cache subdirectory containing k_*.h5 files (handles either root AW_EIGEN_CACHE or hash subdir)."""
function _resolve_cache_subdir(cache_dir::AbstractString)
    direct = filter(f -> endswith(f, ".h5"), readdir(cache_dir))
    !isempty(direct) && return String(cache_dir)
    for entry in sort(readdir(cache_dir; join=true))
        if isdir(entry)
            sub = filter(f -> endswith(f, ".h5"), readdir(entry))
            !isempty(sub) && return entry
        end
    end
    return String(cache_dir)
end

function _gauge_sample_rows(n_ao::Int; max_rows::Int=256)
    n_ao <= max_rows && return collect(1:n_ao)
    return unique(round.(Int, range(1, n_ao; length=max_rows)))
end

"""Exact SHA-256 eigenvector gauge digest matching workflow/reconstruct_w_ao.jl (catches any phase flip,
band permutation, or degenerate-subspace unitary rotation between cached C(k) and U_optimized.h5)."""
function _eigenvector_gauge_digest(Ck::AbstractMatrix{ComplexF64}; max_rows::Int=256)
    n_ao, nb = size(Ck)
    rows = _gauge_sample_rows(n_ao; max_rows=max_rows)
    sub = Matrix{ComplexF64}(Ck[rows, :])
    col_norms = Float64[sum(abs2, @view(Ck[:, b])) for b in 1:nb]
    ctx = SHA.SHA256_CTX()
    SHA.update!(ctx, reinterpret(UInt8, Int64[n_ao, nb, length(rows)]))
    SHA.update!(ctx, reinterpret(UInt8, Int64.(rows)))
    SHA.update!(ctx, reinterpret(UInt8, vec(sub)))
    SHA.update!(ctx, reinterpret(UInt8, col_norms))
    return bytes2hex(SHA.digest!(ctx))
end

@inline function _eigenvalues_sha256(ek::AbstractVector{<:Real})
    return bytes2hex(sha256(reinterpret(UInt8, Float64.(ek))))
end

@inline function _file_sha256_lo(path::AbstractString)
    return bytes2hex(open(sha256, path))
end

"""Load and strictly verify cached eigenvector matrix C_k against a w_ao_manifest.json per_k entry.
Verifies exact band slice, eigenvalue digest, and complex eigenvector gauge SHA-256 digest."""
function verify_cached_eigenvector_gauge(cdir::AbstractString, entry::AbstractDict,
                                         expected_n_ao::Int, expected_nb::Int; trs::Bool=true)
    k_idx = Int(entry["k_index"])
    k_frac = Float64.(entry["k_frac"])
    expected_c_sha = String(entry["c_gauge_sha256"])
    expected_e_sha = get(entry, "e_sha256", nothing)
    cache_file = get(entry, "cache_file", nothing)
    is_conj_hint = Bool(get(entry, "trs_conjugate", false))
    band_ids_hint = get(entry, "cache_band_ids", nothing)

    cand_files = Tuple{String, Bool}[]
    if !isnothing(cache_file) && isfile(joinpath(cdir, String(cache_file)))
        push!(cand_files, (joinpath(cdir, String(cache_file)), is_conj_hint))
    end
    # Also allow scanning matching k-tag files in case cache directory was relocated/merged
    norm_k(kv) = [let y = mod(Float64(x), 1.0); (y < 1e-12 || abs(y - 1.0) < 1e-12) ? 0.0 : y end for x in kv]
    k_tag(kv) = begin
        local kt = norm_k(kv)
        local a = mod(round(Int64, kt[1] * 1_000_000_000), Int64(1_000_000_000))
        local b = mod(round(Int64, kt[2] * 1_000_000_000), Int64(1_000_000_000))
        local c = mod(round(Int64, kt[3] * 1_000_000_000), Int64(1_000_000_000))
        "k_$(a)_$(b)_$(c)"
    end
    kn = norm_k(k_frac)
    kneg = norm_k(-k_frac)
    all_h5 = filter(f -> endswith(f, ".h5"), readdir(cdir))
    for fn in sort(filter(f -> startswith(f, k_tag(kn) * "__"), all_h5))
        fp = joinpath(cdir, fn)
        any(x -> x[1] == fp && !x[2], cand_files) || push!(cand_files, (fp, false))
    end
    if trs && k_tag(kneg) != k_tag(kn)
        for fn in sort(filter(f -> startswith(f, k_tag(kneg) * "__"), all_h5))
            fp = joinpath(cdir, fn)
            any(x -> x[1] == fp && x[2], cand_files) || push!(cand_files, (fp, true))
        end
    end

    mismatch_reasons = String[]
    for (fpath, is_conj) in cand_files
        res = try
            h5open(fpath, "r") do f
                (haskey(f, "k") && haskey(f, "vectors")) || return nothing
                kf_file = norm_k(Vector{Float64}(read(f["k"])))
                k_target = is_conj ? kneg : kn
                maximum(abs.(kf_file .- k_target)) < 1e-7 || return nothing
                vecs = read(f["vectors"])
                C_full = if size(vecs, 1) == expected_n_ao
                    Matrix{ComplexF64}(vecs)
                elseif size(vecs, 2) == expected_n_ao
                    Matrix{ComplexF64}(transpose(vecs))
                else
                    push!(mismatch_reasons, "$(basename(fpath)): n_ao mismatch $(size(vecs)) vs $(expected_n_ao)")
                    return nothing
                end
                b_ids = if !isnothing(band_ids_hint)
                    Int.(band_ids_hint)
                else
                    collect(1:expected_nb)
                end
                if length(b_ids) != expected_nb || maximum(b_ids) > size(C_full, 2) || minimum(b_ids) < 1
                    push!(mismatch_reasons, "$(basename(fpath)): band slice $(b_ids) out of range $(size(C_full, 2))")
                    return nothing
                end
                if !isnothing(expected_e_sha) && haskey(f, "values")
                    e_all = Float64.(vec(read(f["values"])))
                    e_sub = e_all[b_ids]
                    got_e_sha = _eigenvalues_sha256(e_sub)
                    if got_e_sha != String(expected_e_sha)
                        push!(mismatch_reasons, "$(basename(fpath)): eigenvalue SHA mismatch (got $(got_e_sha[1:12]) != $(String(expected_e_sha)[1:12]))")
                        return nothing
                    end
                end
                Ck = is_conj ? conj.(C_full[:, b_ids]) : C_full[:, b_ids]
                got_c_sha = _eigenvector_gauge_digest(Ck)
                if got_c_sha != expected_c_sha
                    push!(mismatch_reasons, "$(basename(fpath)): eigenvector gauge SHA mismatch (got $(got_c_sha[1:12]) != $(expected_c_sha[1:12]))")
                    return nothing
                end
                return Ck
            end
        catch err
            push!(mismatch_reasons, "$(basename(fpath)): read error $(err)")
            nothing
        end
        !isnothing(res) && return res
    end
    error("Strict cached eigenvector gauge verification FAILED at k_index=$(k_idx) (k=$(k_frac)): " *
          "cached C(k) in $(cdir) does NOT match w_ao_manifest.json for U_optimized.h5. " *
          "Refusing to compute corrupted position/QGT operators! Details: " * join(mismatch_reasons, "; "))
end

"""Load Wannier Bloch frames W_all (Vector of nk matrices of size n_ao x nw).
Streams C_k * U_k one k-point at a time from AW_EIGEN_CACHE + U_optimized.h5 when cache_dir is provided
(completely avoiding multi-GiB W_AO.h5), enforcing strict SHA-256 gauge verification against w_ao_manifest.json
by default so stale or re-solved eigenvectors can NEVER be silently mixed with U_optimized.h5."""
function load_w_bloch_frames(model_dir::AbstractString, ks::AbstractMatrix{Float64}, n_ao::Int;
                             cache_dir::Union{Nothing,AbstractString}=nothing,
                             prefer_cache::Bool=true, trs::Bool=true,
                             verify_gauge::Bool=true, allow_unverified_legacy::Bool=false)
    nk = size(ks, 2)
    u_path = joinpath(model_dir, "U_optimized.h5")
    w_path = joinpath(model_dir, "W_AO.h5")
    manifest_path = joinpath(model_dir, "w_ao_manifest.json")

    if prefer_cache && !isnothing(cache_dir) && isdir(cache_dir) && isfile(u_path)
        cdir = _resolve_cache_subdir(cache_dir)
        U_raw = h5read(u_path, "U_optimized")  # Julia dims: (nb, nw, nk)
        nb, nw, nk_u = size(U_raw)
        nk_u == nk || error("U_optimized.h5 nk=$nk_u != mesh nk=$nk")
        if verify_gauge
            if isfile(manifest_path)
                manifest = JSON.parsefile(manifest_path)
                u_sha_expected = get(manifest, "u_optimized_sha256", nothing)
                if !isnothing(u_sha_expected)
                    u_sha_got = _file_sha256_lo(u_path)
                    u_sha_got == String(u_sha_expected) || error(
                        "U_optimized.h5 SHA-256 mismatch vs w_ao_manifest.json (got $(u_sha_got[1:12]) != $(String(u_sha_expected)[1:12])). Refusing to mix mismatched U and cached C(k)!")
                end
                Int(manifest["n_ao"]) == n_ao || error("w_ao_manifest.json n_ao=$(manifest["n_ao"]) != expected $(n_ao)")
                per_k = manifest["per_k"]
                length(per_k) == nk || error("w_ao_manifest.json per_k length $(length(per_k)) != nk=$(nk)")
                W_list = Vector{Matrix{ComplexF64}}(undef, nk)
                for ik in 1:nk
                    entry = per_k[ik]
                    kf_m = Float64.(entry["k_frac"])
                    maximum(abs.(mod.(kf_m .- ks[:, ik] .+ 0.5, 1.0) .- 0.5)) < 1e-6 || error(
                        "k-point ordering mismatch at ik=$ik: manifest k=$(kf_m) vs mesh k=$(ks[:, ik])")
                    Ck = verify_cached_eigenvector_gauge(cdir, entry, n_ao, nb; trs=trs)
                    Uk = Matrix{ComplexF64}(@view(U_raw[:, :, ik]))
                    Wk = Matrix{ComplexF64}(undef, n_ao, nw)
                    mul!(Wk, Ck, Uk)
                    W_list[ik] = Wk
                end
                return W_list, "streamed_cache_C_times_U_gauge_verified"
            elseif !allow_unverified_legacy
                error("Missing w_ao_manifest.json in $(model_dir): refusing unverified cache C(k)*U(k) combination for operator/QGT projection. Rebuild model with manifest or pass allow_unverified_legacy=true explicitly.")
            else
                @warn "w_ao_manifest.json missing in $(model_dir); proceeding with UNVERIFIED legacy cache load (allow_unverified_legacy=true). Gauge match between C(k) and U_optimized.h5 is NOT guaranteed!"
            end
        end
        W_list = Vector{Matrix{ComplexF64}}(undef, nk)
        for ik in 1:nk
            Ck = _load_cached_C_k(cdir, @view(ks[:, ik]), n_ao, nb; trs=trs)
            Uk = Matrix{ComplexF64}(@view(U_raw[:, :, ik]))
            Wk = Matrix{ComplexF64}(undef, n_ao, nw)
            mul!(Wk, Ck, Uk)
            W_list[ik] = Wk
        end
        return W_list, "streamed_cache_C_times_U_unverified_legacy"
    elseif isfile(w_path)
        W_list = Vector{Matrix{ComplexF64}}(undef, nk)
        h5open(w_path, "r") do f
            ds = f["W_AO"]
            n_ao_f, nw, nk_f = size(ds)
            n_ao_f == n_ao || error("W_AO.h5 n_ao=$n_ao_f != expected $n_ao")
            nk_f == nk || error("W_AO.h5 nk=$nk_f != mesh nk=$nk")
            for ik in 1:nk
                W_list[ik] = Matrix{ComplexF64}(ds[:, :, ik])
            end
        end
        return W_list, "W_AO.h5"
    else
        error("Neither usable cache_dir+U_optimized.h5 nor W_AO.h5 found for $(model_dir)")
    end
end

"""Apply DeepH atom-local spinor Pauli matrix Sigma_a (a=1:x, 2:y, 3:z) to V (n_ao x nw) into out.
DeepH spinful ordering per atom: [orb_1..orb_m (up), orb_1..orb_m (dn)]."""
function _apply_pauli_ao!(out::Matrix{ComplexF64}, V::Matrix{ComplexF64},
                          spatial_counts::Vector{Int}, alpha::Int)
    nw = size(V, 2)
    off = 0
    @inbounds for m in spatial_counts
        if alpha == 1  # sigma_x
            for c in 1:nw, r in 1:m
                out[off + r, c] = V[off + m + r, c]
                out[off + m + r, c] = V[off + r, c]
            end
        elseif alpha == 2  # sigma_y
            for c in 1:nw, r in 1:m
                out[off + r, c] = -im * V[off + m + r, c]
                out[off + m + r, c] =  im * V[off + r, c]
            end
        else  # sigma_z
            for c in 1:nw, r in 1:m
                out[off + r, c] =  V[off + r, c]
                out[off + m + r, c] = -V[off + m + r, c]
            end
        end
        off += 2 * m
    end
    return out
end

"""Build atomic orbital offset table (0-based starts -> 1-based Julia range off[i]+1 : off[i+1])."""
@inline function _ao_offsets(counts::Vector{Int})
    off = Vector{Int}(undef, length(counts) + 1)
    off[1] = 0
    @inbounds for i in eachindex(counts)
        off[i + 1] = off[i] + counts[i]
    end
    return off
end

"""Read (atom_pairs, chunk_boundaries, chunk_shapes) from a DeepH v1 / exact_overlaps CSR HDF5 file,
normalizing dimensions cleanly to Julia column-major layouts:
- pairs: (5, n_blocks) Int64 -> [rx, ry, rz, i0, j0]
- shapes: (2, n_blocks) Int64 -> [ni, nj]
- bounds: (n_blocks + 1,) Int64 (0-based Python flat offsets)."""
function _read_csr_index(f::HDF5.File)
    p_raw = read(f["atom_pairs"])
    pairs = size(p_raw, 1) == 5 ? Matrix{Int64}(p_raw) : Matrix{Int64}(transpose(p_raw))
    s_raw = read(f["chunk_shapes"])
    shapes = size(s_raw, 1) == 2 ? Matrix{Int64}(s_raw) : Matrix{Int64}(transpose(s_raw))
    bounds = Vector{Int64}(read(f["chunk_boundaries"]))
    return pairs, shapes, bounds
end

"""Extract block m (ni x nj) from a Python row-major flattened CSR slab slice.
Python stores block (ni, nj) in C row-major order, so Julia reshape(slice, nj, ni) is B^T!"""
@inline function _extract_rowmajor_block!(dst::Matrix{Float64}, slab::AbstractVector{Float64},
                                          pos0::Int, ni::Int, nj::Int)
    # slab[pos0 + (r-1)*nj + c] = B[r, c]
    @inbounds for r in 1:ni
        base = pos0 + (r - 1) * nj
        for c in 1:nj
            dst[r, c] = slab[base + c]
        end
    end
    return dst
end

"""Core streaming projection engine on a DeepH v1/v0 directory + exact_overlaps CSR HDF5 + Wannier model dir.

Returns Dict with:
- r_W_R: (nr, 3, nw, nw) ComplexF64 [Angstrom]
- Q_W_R: (nr, 6, nw, nw) ComplexF64 [Angstrom^2] (if Q_entries present)
- S_W_R: (nr, 3, nw, nw) ComplexF64 [hbar/2] (if spinful)
- diagnostics: wall_seconds, peak_rss_mb, max_S_orth_err, max_r_herm_err, min_g_cont_eig, etc.
"""
function stream_project_large_operators(deeph_dir::AbstractString,
                                        model_dir::AbstractString,
                                        pao_csr_h5::AbstractString;
                                        cache_dir::Union{Nothing,AbstractString}=nothing,
                                        out_h5::Union{Nothing,AbstractString}=nothing,
                                        kmesh::Union{Nothing,Vector{Int}}=nothing,
                                        chunk_blocks::Int=65536,
                                        k_batch_size::Int=0,
                                        prefer_cache::Bool=true,
                                        trs::Bool=true,
                                        verify_gauge::Bool=true,
                                        allow_unverified_legacy::Bool=false)
    t0 = time()
    meta = read_deeph_metadata(deeph_dir)
    n_ao = meta.n_ao
    spinful = meta.spinful
    lat_col = meta.lat_col
    ao_off = _ao_offsets(meta.ao_counts)
    sp_off = _ao_offsets(meta.spatial_counts)

    hr_path = joinpath(model_dir, "wannier90_hr.dat")
    isfile(hr_path) || error("Missing wannier90_hr.dat in $(model_dir)")
    R_ws, deg_ws, nw = load_hr_ws_grid(hr_path)
    nr = size(R_ws, 2)

    if isnothing(kmesh)
        rep_path = joinpath(model_dir, "report.json")
        cfg_path = joinpath(model_dir, "scdm_config.json")
        if isfile(rep_path)
            rep = JSON.parsefile(rep_path)
            kmesh = Int.(rep["kmesh"])
        elseif isfile(cfg_path)
            cfg = JSON.parsefile(cfg_path)
            kmesh = Int.(cfg["kmesh"])
        else
            error("Must provide kmesh or have report.json/scdm_config.json in $(model_dir)")
        end
    end

    ks = construct_kgrid(kmesh)
    nk = size(ks, 2)
    D_mats, R_ws_cart = build_spectral_k_diff(ks, R_ws, deg_ws, lat_col)
    active_axes = [a for a in 1:3 if maximum(abs, D_mats[a]) > 1e-13]

    t_w0 = time()
    W_all, w_source = load_w_bloch_frames(model_dir, ks, n_ao;
                                          cache_dir=cache_dir, prefer_cache=prefer_cache, trs=trs,
                                          verify_gauge=verify_gauge, allow_unverified_legacy=allow_unverified_legacy)
    t_w_sec = time() - t_w0

    # Auto-choose k_batch_size so dW_batch stays <= ~1.2 GiB
    bytes_per_W = Float64(n_ao) * Float64(nw) * 16.0
    n_act = max(1, length(active_axes))
    if k_batch_size <= 0
        k_batch_size = clamp(floor(Int, 1.2e9 / max(1.0, bytes_per_W * n_act)), 1, nk)
    end

    # Allocate k-space projected operator accumulators (tiny: nw x nw per k!)
    W_S_W = [zeros(ComplexF64, nw, nw) for _ in 1:nk]
    W_dS_W = [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:3]
    W_S_dW = [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:3]
    dW_S_dW = [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:3, _ in 1:3]
    S_spin_k = spinful ? [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:3] : nothing

    W_Xdag_W = [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:3]
    W_X_dW = [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:3, _ in 1:3]
    W_idX_W = [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:3, _ in 1:3]

    has_Q = h5open(pao_csr_h5, "r") do f
        haskey(f, "Q_entries")
    end
    W_Q_W = has_Q ? [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:6] : nothing

    # Helper to compute spectral dW[kb_idx, axis] for a batch of k-points
    function build_dW_batch(k_range::UnitRange{Int})
        nb_k = length(k_range)
        dW = [zeros(ComplexF64, n_ao, nw) for _ in 1:nb_k, _ in 1:3]
        for (loc, ik) in enumerate(k_range)
            for a in active_axes
                Da = D_mats[a]
                dst = dW[loc, a]
                for kp in 1:nk
                    c = Da[ik, kp]
                    abs2(c) < 1e-30 && continue
                    LinearAlgebra.axpy!(c, W_all[kp], dst)
                end
            end
        end
        return dW
    end

    # Detect DeepH v0 auto-upgraded via dock_convert to wiki orbital order
    v0_perms = nothing
    if !meta.is_v1 && !isnothing(meta.orb_types)
        rep_p = joinpath(model_dir, "report.json")
        if isfile(rep_p)
            rep_d = JSON.parsefile(rep_p)
            dc = get(rep_d, "dock_convert", nothing)
            if dc isa Dict && get(dc, "status", "") == "ok"
                function _o2w_perm(l::Int)
                    l == 0 && return Int[1]
                    l == 1 && return Int[2, 3, 1]
                    l == 2 && return Int[3, 5, 1, 4, 2]
                    return vcat(collect((2l + 1):-2:1), collect(2:2:(2l)))
                end
                v0_perms = [begin
                    idx = Int[]; off_l = 0
                    for l in tt
                        append!(idx, _o2w_perm(l) .+ off_l)
                        off_l += 2l + 1
                    end
                    idx
                end for tt in meta.orb_types]
            end
        end
    end

    # =========================================================================
    # PASS 1: Stream overlap.h5 (or v0 overlaps.h5) -> S_W, W' S dW, dW' S dW, spin S_W
    # =========================================================================
    t_s0 = time()
    ov_v1 = joinpath(deeph_dir, "overlap.h5")
    ov_v0 = joinpath(deeph_dir, "overlaps.h5")
    if isfile(ov_v1)
        h5open(ov_v1, "r") do fov
            pairs_s, shapes_s, bounds_s = _read_csr_index(fov)
            ds_ent = fov["entries"]
            n_blk_s = size(pairs_s, 2)
            # Precompute unique R list for fast phase lookup
            for kb0 in 1:k_batch_size:nk
                kb1 = min(nk, kb0 + k_batch_size - 1)
                k_rng = kb0:kb1
                nb_k = length(k_rng)
                dW_b = build_dW_batch(k_rng)
                # Thread-local accumulators per k in batch
                n_th = max(1, nthreads())
                tl_WSW = [[zeros(ComplexF64, nw, nw) for _ in 1:nb_k] for _ in 1:n_th]
                tl_WdSW = [[zeros(ComplexF64, nw, nw) for _ in 1:nb_k, _ in 1:3] for _ in 1:n_th]
                tl_WSdW = [[zeros(ComplexF64, nw, nw) for _ in 1:nb_k, _ in 1:3] for _ in 1:n_th]
                tl_dWSdW = [[zeros(ComplexF64, nw, nw) for _ in 1:nb_k, _ in 1:3, _ in 1:3] for _ in 1:n_th]
                # For spinful, accumulate SW_k (n_ao x nw) for each k in batch to apply Pauli cleanly
                SW_batch = spinful ? [zeros(ComplexF64, n_ao, nw) for _ in 1:nb_k] : nothing
                sw_locks = spinful ? [ReentrantLock() for _ in 1:nb_k] : nothing

                for s0 in 1:chunk_blocks:n_blk_s
                    s1 = min(n_blk_s, s0 + chunk_blocks - 1)
                    f0 = bounds_s[s0] + 1
                    f1 = bounds_s[s1 + 1]
                    slab = Vector{Float64}(ds_ent[f0:f1])
                    base_off = bounds_s[s0]
                    # Parallelize over k-points in batch (or blocks if nb_k == 1)
                    if nb_k >= n_th && !spinful
                        @threads for loc in 1:nb_k
                            tid = threadid()
                            ik = k_rng[loc]
                            kf1, kf2, kf3 = ks[1, ik], ks[2, ik], ks[3, ik]
                            Wk = W_all[ik]
                            blk = Matrix{Float64}(undef, 64, 64)
                            tmpW = Matrix{ComplexF64}(undef, 64, nw)
                            tmpD = [Matrix{ComplexF64}(undef, 64, nw) for _ in 1:3]
                            for m in s0:s1
                                rx = pairs_s[1, m]; ry = pairs_s[2, m]; rz = pairs_s[3, m]
                                i0 = pairs_s[4, m] + 1; j0 = pairs_s[5, m] + 1
                                ni = Int(shapes_s[1, m]); nj = Int(shapes_s[2, m])
                                ph = cis(2π * (kf1 * rx + kf2 * ry + kf3 * rz))
                                pos0 = Int(bounds_s[m] - base_off)
                                if size(blk, 1) < ni || size(blk, 2) < nj
                                    blk = Matrix{Float64}(undef, ni, nj)
                                    tmpW = Matrix{ComplexF64}(undef, ni, nw)
                                    tmpD = [Matrix{ComplexF64}(undef, ni, nw) for _ in 1:3]
                                end
                                Bv = @view(blk[1:ni, 1:nj])
                                @inbounds for r in 1:ni
                                    bpos = pos0 + (r - 1) * nj
                                    for c in 1:nj
                                        Bv[r, c] = slab[bpos + c]
                                    end
                                end
                                ri = (ao_off[i0] + 1):(ao_off[i0] + ni)
                                rj = (ao_off[j0] + 1):(ao_off[j0] + nj)
                                Wi = @view(Wk[ri, :]); Wj = @view(Wk[rj, :])
                                tW = @view(tmpW[1:ni, :])
                                mul!(tW, Bv, Wj)
                                mul!(tl_WSW[tid][loc], Wi', tW, ph, one(ComplexF64))
                                rc1 = lat_col[1, 1] * rx + lat_col[1, 2] * ry + lat_col[1, 3] * rz
                                rc2 = lat_col[2, 1] * rx + lat_col[2, 2] * ry + lat_col[2, 3] * rz
                                rc3 = lat_col[3, 1] * rx + lat_col[3, 2] * ry + lat_col[3, 3] * rz
                                rc1 != 0.0 && mul!(tl_WdSW[tid][loc, 1], Wi', tW, im * rc1 * ph, one(ComplexF64))
                                rc2 != 0.0 && mul!(tl_WdSW[tid][loc, 2], Wi', tW, im * rc2 * ph, one(ComplexF64))
                                rc3 != 0.0 && mul!(tl_WdSW[tid][loc, 3], Wi', tW, im * rc3 * ph, one(ComplexF64))
                                for a in active_axes
                                    dWj = @view(dW_b[loc, a][rj, :])
                                    tDa = @view(tmpD[a][1:ni, :])
                                    mul!(tDa, Bv, dWj)
                                    mul!(tl_WSdW[tid][loc, a], Wi', tDa, ph, one(ComplexF64))
                                    for b in active_axes
                                        dWi_b = @view(dW_b[loc, b][ri, :])
                                        mul!(tl_dWSdW[tid][loc, b, a], dWi_b', tDa, ph, one(ComplexF64))
                                    end
                                end
                            end
                        end
                    else
                        # Parallelize over blocks within slab
                        n_loc_blk = s1 - s0 + 1
                        blk_per_t = cld(n_loc_blk, n_th)
                        @threads for t in 1:n_th
                            b_start = s0 + (t - 1) * blk_per_t
                            b_end = min(s1, b_start + blk_per_t - 1)
                            b_start > b_end && continue
                            blk = Matrix{Float64}(undef, 64, 64)
                            tmpW = Matrix{ComplexF64}(undef, 64, nw)
                            tmpD = [Matrix{ComplexF64}(undef, 64, nw) for _ in 1:3]
                            for m in b_start:b_end
                                rx = pairs_s[1, m]; ry = pairs_s[2, m]; rz = pairs_s[3, m]
                                i0 = pairs_s[4, m] + 1; j0 = pairs_s[5, m] + 1
                                ni = Int(shapes_s[1, m]); nj = Int(shapes_s[2, m])
                                pos0 = Int(bounds_s[m] - base_off)
                                if size(blk, 1) < ni || size(blk, 2) < nj
                                    blk = Matrix{Float64}(undef, ni, nj)
                                    tmpW = Matrix{ComplexF64}(undef, ni, nw)
                                    tmpD = [Matrix{ComplexF64}(undef, ni, nw) for _ in 1:3]
                                end
                                Bv = @view(blk[1:ni, 1:nj])
                                @inbounds for r in 1:ni
                                    bpos = pos0 + (r - 1) * nj
                                    for c in 1:nj
                                        Bv[r, c] = slab[bpos + c]
                                    end
                                end
                                # Handle spinful spatial overlap -> block-diagonal [S, 0; 0, S] on [up; dn]
                                if spinful && ni == meta.spatial_counts[i0] && nj == meta.spatial_counts[j0]
                                    n_ch = 2
                                    ch_off_i = (ao_off[i0], ao_off[i0] + ni)
                                    ch_off_j = (ao_off[j0], ao_off[j0] + nj)
                                else
                                    n_ch = 1
                                    ch_off_i = (ao_off[i0], ao_off[i0])
                                    ch_off_j = (ao_off[j0], ao_off[j0])
                                end
                                for loc in 1:nb_k
                                    ik = k_rng[loc]
                                    ph = cis(2π * (ks[1, ik] * rx + ks[2, ik] * ry + ks[3, ik] * rz))
                                    Wk = W_all[ik]
                                    for ch in 1:n_ch
                                        ri = (ch_off_i[ch] + 1):(ch_off_i[ch] + ni)
                                        rj = (ch_off_j[ch] + 1):(ch_off_j[ch] + nj)
                                        Wi = @view(Wk[ri, :]); Wj = @view(Wk[rj, :])
                                        tW = @view(tmpW[1:ni, :])
                                        mul!(tW, Bv, Wj)
                                        mul!(tl_WSW[t][loc], Wi', tW, ph, one(ComplexF64))
                                        rc1 = lat_col[1, 1] * rx + lat_col[1, 2] * ry + lat_col[1, 3] * rz
                                        rc2 = lat_col[2, 1] * rx + lat_col[2, 2] * ry + lat_col[2, 3] * rz
                                        rc3 = lat_col[3, 1] * rx + lat_col[3, 2] * ry + lat_col[3, 3] * rz
                                        rc1 != 0.0 && mul!(tl_WdSW[t][loc, 1], Wi', tW, im * rc1 * ph, one(ComplexF64))
                                        rc2 != 0.0 && mul!(tl_WdSW[t][loc, 2], Wi', tW, im * rc2 * ph, one(ComplexF64))
                                        rc3 != 0.0 && mul!(tl_WdSW[t][loc, 3], Wi', tW, im * rc3 * ph, one(ComplexF64))
                                        if spinful
                                            lock(sw_locks[loc]) do
                                                @views SW_batch[loc][ri, :] .+= ph .* tW
                                            end
                                        end
                                        for a in active_axes
                                            dWj = @view(dW_b[loc, a][rj, :])
                                            tDa = @view(tmpD[a][1:ni, :])
                                            mul!(tDa, Bv, dWj)
                                            mul!(tl_WSdW[t][loc, a], Wi', tDa, ph, one(ComplexF64))
                                            for b in active_axes
                                                dWi_b = @view(dW_b[loc, b][ri, :])
                                                mul!(tl_dWSdW[t][loc, b, a], dWi_b', tDa, ph, one(ComplexF64))
                                            end
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
                for t in 1:n_th, loc in 1:nb_k
                    ik = k_rng[loc]
                    W_S_W[ik] .+= tl_WSW[t][loc]
                    for a in 1:3
                        W_dS_W[ik, a] .+= tl_WdSW[t][loc, a]
                    end
                    for a in active_axes
                        W_S_dW[ik, a] .+= tl_WSdW[t][loc, a]
                        for b in active_axes
                            dW_S_dW[ik, b, a] .+= tl_dWSdW[t][loc, b, a]
                        end
                    end
                end
                if spinful
                    pv = Matrix{ComplexF64}(undef, n_ao, nw)
                    for loc in 1:nb_k
                        ik = k_rng[loc]
                        for alpha in 1:3
                            _apply_pauli_ao!(pv, SW_batch[loc], meta.spatial_counts, alpha)
                            mul!(S_spin_k[ik, alpha], W_all[ik]', pv, ComplexF64(0.5), zero(ComplexF64))
                        end
                    end
                end
            end
        end
    elseif isfile(ov_v0)
        # DeepH v0 overlaps.h5
        h5open(ov_v0, "r") do fov
            raw_keys = collect(keys(fov))
            for kb0 in 1:k_batch_size:nk
                kb1 = min(nk, kb0 + k_batch_size - 1)
                k_rng = kb0:kb1
                nb_k = length(k_rng)
                dW_b = build_dW_batch(k_rng)
                SW_batch = spinful ? [zeros(ComplexF64, n_ao, nw) for _ in 1:nb_k] : nothing
                for kstr in raw_keys
                    nums = parse.(Int, split(strip(kstr, ['[', ']', '(', ')', ' ']), ','))
                    rx, ry, rz, i0, j0 = nums[1], nums[2], nums[3], nums[4], nums[5]
                    B_raw = read(fov[kstr])
                    # Julia HDF5 reverses C dimensions: transpose to restore (ni, nj)
                    Bv = Matrix{Float64}(transpose(B_raw))
                    if !isnothing(v0_perms)
                        Bv = Bv[v0_perms[i0], v0_perms[j0]]
                    end
                    ni, nj = size(Bv)
                    if spinful && ni == meta.spatial_counts[i0] && nj == meta.spatial_counts[j0]
                        n_ch = 2
                        ch_off_i = (ao_off[i0], ao_off[i0] + ni)
                        ch_off_j = (ao_off[j0], ao_off[j0] + nj)
                    else
                        n_ch = 1
                        ch_off_i = (ao_off[i0], ao_off[i0])
                        ch_off_j = (ao_off[j0], ao_off[j0])
                    end
                    for loc in 1:nb_k
                        ik = k_rng[loc]
                        ph = cis(2π * (ks[1, ik] * rx + ks[2, ik] * ry + ks[3, ik] * rz))
                        Wk = W_all[ik]
                        for ch in 1:n_ch
                            ri = (ch_off_i[ch] + 1):(ch_off_i[ch] + ni)
                            rj = (ch_off_j[ch] + 1):(ch_off_j[ch] + nj)
                            Wi = @view(Wk[ri, :]); Wj = @view(Wk[rj, :])
                            tW = Bv * Wj
                            mul!(W_S_W[ik], Wi', tW, ph, one(ComplexF64))
                            rc1 = lat_col[1, 1] * rx + lat_col[1, 2] * ry + lat_col[1, 3] * rz
                            rc2 = lat_col[2, 1] * rx + lat_col[2, 2] * ry + lat_col[2, 3] * rz
                            rc3 = lat_col[3, 1] * rx + lat_col[3, 2] * ry + lat_col[3, 3] * rz
                            rc1 != 0.0 && mul!(W_dS_W[ik, 1], Wi', tW, im * rc1 * ph, one(ComplexF64))
                            rc2 != 0.0 && mul!(W_dS_W[ik, 2], Wi', tW, im * rc2 * ph, one(ComplexF64))
                            rc3 != 0.0 && mul!(W_dS_W[ik, 3], Wi', tW, im * rc3 * ph, one(ComplexF64))
                            if spinful
                                @views SW_batch[loc][ri, :] .+= ph .* tW
                            end
                            for a in active_axes
                                tDa = Bv * @view(dW_b[loc, a][rj, :])
                                mul!(W_S_dW[ik, a], Wi', tDa, ph, one(ComplexF64))
                                for b in active_axes
                                    mul!(dW_S_dW[ik, b, a], (@view(dW_b[loc, b][ri, :]))', tDa, ph, one(ComplexF64))
                                end
                            end
                        end
                    end
                end
                if spinful
                    pv = Matrix{ComplexF64}(undef, n_ao, nw)
                    for loc in 1:nb_k
                        ik = k_rng[loc]
                        for alpha in 1:3
                            _apply_pauli_ao!(pv, SW_batch[loc], meta.spatial_counts, alpha)
                            mul!(S_spin_k[ik, alpha], W_all[ik]', pv, ComplexF64(0.5), zero(ComplexF64))
                        end
                    end
                end
            end
        end
    else
        error("No overlap.h5 or overlaps.h5 found in $(deeph_dir)")
    end
    t_s_sec = time() - t_s0

    # =========================================================================
    # PASS 2: Stream pao_csr.h5 X_entries -> W' X' W, W' X dW, W' (i d_b X_a) W
    # =========================================================================
    t_x0 = time()
    h5open(pao_csr_h5, "r") do fpao
        pao_order = haskey(attributes(fpao), "orbital_order") ? String(read(attributes(fpao)["orbital_order"])) : "wiki"
        pao_perms = (!isnothing(v0_perms) && pao_order != "wiki") ? v0_perms : nothing
        pairs_p, shapes_p, bounds_p = _read_csr_index(fpao)
        ds_x = fpao["X_entries"]  # Julia dims: (nnz, 3) (Python shape: (3, nnz))
        x_col_major = (size(ds_x, 2) == 3)
        n_blk_p = size(pairs_p, 2)
        n_th = max(1, nthreads())

        for kb0 in 1:k_batch_size:nk
            kb1 = min(nk, kb0 + k_batch_size - 1)
            k_rng = kb0:kb1
            nb_k = length(k_rng)
            dW_b = build_dW_batch(k_rng)
            tl_Xdag = [[zeros(ComplexF64, nw, nw) for _ in 1:nb_k, _ in 1:3] for _ in 1:n_th]
            tl_XdW = [[zeros(ComplexF64, nw, nw) for _ in 1:nb_k, _ in 1:3, _ in 1:3] for _ in 1:n_th]
            tl_idX = [[zeros(ComplexF64, nw, nw) for _ in 1:nb_k, _ in 1:3, _ in 1:3] for _ in 1:n_th]

            for s0 in 1:chunk_blocks:n_blk_p
                s1 = min(n_blk_p, s0 + chunk_blocks - 1)
                f0 = bounds_p[s0] + 1
                f1 = bounds_p[s1 + 1]
                slab_x = x_col_major ? Matrix{Float64}(ds_x[f0:f1, 1:3]) : Matrix{Float64}(transpose(ds_x[1:3, f0:f1]))
                base_off = bounds_p[s0]

                n_loc_blk = s1 - s0 + 1
                blk_per_t = cld(n_loc_blk, n_th)
                @threads for t in 1:n_th
                    b_start = s0 + (t - 1) * blk_per_t
                    b_end = min(s1, b_start + blk_per_t - 1)
                    b_start > b_end && continue
                    blk = Matrix{Float64}(undef, 64, 64)
                    tmpW = Matrix{ComplexF64}(undef, 64, nw)
                    tmpD = Matrix{ComplexF64}(undef, 64, nw)
                    for m in b_start:b_end
                        rx = pairs_p[1, m]; ry = pairs_p[2, m]; rz = pairs_p[3, m]
                        i0 = pairs_p[4, m] + 1; j0 = pairs_p[5, m] + 1
                        ni = Int(shapes_p[1, m]); nj = Int(shapes_p[2, m])
                        pos0 = Int(bounds_p[m] - base_off)
                        rc1 = lat_col[1, 1] * rx + lat_col[1, 2] * ry + lat_col[1, 3] * rz
                        rc2 = lat_col[2, 1] * rx + lat_col[2, 2] * ry + lat_col[2, 3] * rz
                        rc3 = lat_col[3, 1] * rx + lat_col[3, 2] * ry + lat_col[3, 3] * rz
                        rc_vec = (rc1, rc2, rc3)
                        if size(blk, 1) < ni || size(blk, 2) < nj
                            blk = Matrix{Float64}(undef, ni, nj)
                            tmpW = Matrix{ComplexF64}(undef, ni, nw)
                            tmpD = Matrix{ComplexF64}(undef, ni, nw)
                        end
                        Bv = @view(blk[1:ni, 1:nj])
                        tW = @view(tmpW[1:ni, :])
                        tD = @view(tmpD[1:ni, :])
                        n_ch = (spinful && ni == meta.spatial_counts[i0] && nj == meta.spatial_counts[j0]) ? 2 : 1
                        ch_off_i = n_ch == 2 ? (ao_off[i0], ao_off[i0] + ni) : (ao_off[i0], ao_off[i0])
                        ch_off_j = n_ch == 2 ? (ao_off[j0], ao_off[j0] + nj) : (ao_off[j0], ao_off[j0])
                        for a in 1:3
                            if isnothing(pao_perms)
                                @inbounds for r in 1:ni
                                    bpos = pos0 + (r - 1) * nj
                                    for c in 1:nj
                                        Bv[r, c] = slab_x[bpos + c, a]
                                    end
                                end
                            else
                                pi = pao_perms[i0]; pj = pao_perms[j0]
                                @inbounds for r in 1:ni
                                    bpos = pos0 + (pi[r] - 1) * nj
                                    for c in 1:nj
                                        Bv[r, c] = slab_x[bpos + pj[c], a]
                                    end
                                end
                            end
                            for loc in 1:nb_k
                                ik = k_rng[loc]
                                ph = cis(2π * (ks[1, ik] * rx + ks[2, ik] * ry + ks[3, ik] * rz))
                                Wk = W_all[ik]
                                for ch in 1:n_ch
                                    ri = (ch_off_i[ch] + 1):(ch_off_i[ch] + ni)
                                    rj = (ch_off_j[ch] + 1):(ch_off_j[ch] + nj)
                                    Wi = @view(Wk[ri, :]); Wj = @view(Wk[rj, :])
                                    # tW = X_a * Wj -> Wi' * (ph * tW) is W' X_a(k) W; its adjoint is W' X_a(k)' W!
                                    mul!(tW, Bv, Wj)
                                    # Accumulate W' X_a(k)' W via (tW' * Wi) * conj(ph) -> wait: (Wi' * (ph * Bv * Wj))' = conj(ph) * (tW' * Wi)!
                                    mul!(tl_Xdag[t][loc, a], tW', Wi, conj(ph), one(ComplexF64))
                                    # i d_b X_a(k) has factor (-R_cart[b]) * ph
                                    if has_Q
                                        for b in 1:3
                                            rb = rc_vec[b]
                                            rb == 0.0 && continue
                                            mul!(tl_idX[t][loc, a, b], Wi', tW, ComplexF64(-rb) * ph, one(ComplexF64))
                                        end
                                    end
                                    for b in active_axes
                                        mul!(tD, Bv, @view(dW_b[loc, b][rj, :]))
                                        mul!(tl_XdW[t][loc, a, b], Wi', tD, ph, one(ComplexF64))
                                    end
                                end
                            end
                        end
                    end
                end
            end

            for t in 1:n_th, loc in 1:nb_k
                ik = k_rng[loc]
                for a in 1:3
                    W_Xdag_W[ik, a] .+= tl_Xdag[t][loc, a]
                    for b in 1:3
                        W_X_dW[ik, a, b] .+= tl_XdW[t][loc, a, b]
                        W_idX_W[ik, a, b] .+= tl_idX[t][loc, a, b]
                    end
                end
            end
        end

        # =====================================================================
        # PASS 3 (SINGLE STREAMING PASS): pao_csr.h5 Q_entries -> W' Q_ab(k) W
        # =====================================================================
        if has_Q
            ds_q = fpao["Q_entries"]  # Julia dims: (nnz, 6)
            q_col_major = (size(ds_q, 2) == 6)
            tl_Q = [[zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:6] for _ in 1:n_th]
            for s0 in 1:chunk_blocks:n_blk_p
                s1 = min(n_blk_p, s0 + chunk_blocks - 1)
                f0 = bounds_p[s0] + 1
                f1 = bounds_p[s1 + 1]
                slab_q = q_col_major ? Matrix{Float64}(ds_q[f0:f1, 1:6]) : Matrix{Float64}(transpose(ds_q[1:6, f0:f1]))
                base_off = bounds_p[s0]
                n_loc_blk = s1 - s0 + 1
                blk_per_t = cld(n_loc_blk, n_th)
                @threads for t in 1:n_th
                    b_start = s0 + (t - 1) * blk_per_t
                    b_end = min(s1, b_start + blk_per_t - 1)
                    b_start > b_end && continue
                    blk = Matrix{Float64}(undef, 64, 64)
                    tmpW = Matrix{ComplexF64}(undef, 64, nw)
                    for m in b_start:b_end
                        rx = pairs_p[1, m]; ry = pairs_p[2, m]; rz = pairs_p[3, m]
                        i0 = pairs_p[4, m] + 1; j0 = pairs_p[5, m] + 1
                        ni = Int(shapes_p[1, m]); nj = Int(shapes_p[2, m])
                        pos0 = Int(bounds_p[m] - base_off)
                        if size(blk, 1) < ni || size(blk, 2) < nj
                            blk = Matrix{Float64}(undef, ni, nj)
                            tmpW = Matrix{ComplexF64}(undef, ni, nw)
                        end
                        Bv = @view(blk[1:ni, 1:nj])
                        tW = @view(tmpW[1:ni, :])
                        n_ch = (spinful && ni == meta.spatial_counts[i0] && nj == meta.spatial_counts[j0]) ? 2 : 1
                        ch_off_i = n_ch == 2 ? (ao_off[i0], ao_off[i0] + ni) : (ao_off[i0], ao_off[i0])
                        ch_off_j = n_ch == 2 ? (ao_off[j0], ao_off[j0] + nj) : (ao_off[j0], ao_off[j0])
                        for qidx in 1:6
                            if isnothing(pao_perms)
                                @inbounds for r in 1:ni
                                    bpos = pos0 + (r - 1) * nj
                                    for c in 1:nj
                                        Bv[r, c] = slab_q[bpos + c, qidx]
                                    end
                                end
                            else
                                pi = pao_perms[i0]; pj = pao_perms[j0]
                                @inbounds for r in 1:ni
                                    bpos = pos0 + (pi[r] - 1) * nj
                                    for c in 1:nj
                                        Bv[r, c] = slab_q[bpos + pj[c], qidx]
                                    end
                                end
                            end
                            for ik in 1:nk
                                ph = cis(2π * (ks[1, ik] * rx + ks[2, ik] * ry + ks[3, ik] * rz))
                                Wk = W_all[ik]
                                for ch in 1:n_ch
                                    ri = (ch_off_i[ch] + 1):(ch_off_i[ch] + ni)
                                    rj = (ch_off_j[ch] + 1):(ch_off_j[ch] + nj)
                                    mul!(tW, Bv, @view(Wk[rj, :]))
                                    mul!(tl_Q[t][ik, qidx], (@view(Wk[ri, :]))', tW, ph, one(ComplexF64))
                                end
                            end
                        end
                    end
                end
            end
            for t in 1:n_th, ik in 1:nk, qidx in 1:6
                W_Q_W[ik, qidx] .+= tl_Q[t][ik, qidx]
            end
        end
    end
    t_xq_sec = time() - t_x0

    # =========================================================================
    # Assemble A^W_a(k), G^W_ab(k), Q^W_ab(k), verify physical identities, and IFT to R
    # =========================================================================
    I_nw = Matrix{ComplexF64}(I, nw, nw)
    max_S_orth_err = maximum(maximum(abs.(W_S_W[ik] .- I_nw)) for ik in 1:nk)

    # Exact S(k)-tangent covariant projection of spectral dW:
    # Enforce exact d_a(W' S W) = 0 -> (W' S dW_cov) + (W' S dW_cov)' + W' (d_a S) W == 0 identically!
    # Algebraically updates W_S_dW, W_X_dW, and dW_S_dW with dW_cov = dW - W * Delta_a in O(nw^3).
    max_dW_proj_norm = 0.0
    for ik in 1:nk
        Delta = Vector{Matrix{ComplexF64}}(undef, 3)
        for a in 1:3
            Da = 0.5 .* (W_S_dW[ik, a] .+ adjoint(W_S_dW[ik, a]) .+ W_dS_W[ik, a])
            Da = 0.5 .* (Da .+ Da')
            Delta[a] = Da
            max_dW_proj_norm = max(max_dW_proj_norm, maximum(abs.(Da)))
        end
        # Update dW_S_dW using original W_S_dW before mutating W_S_dW
        for a in 1:3, b in 1:3
            dW_S_dW[ik, a, b] = (dW_S_dW[ik, a, b]
                                 .- Delta[a] * W_S_dW[ik, b]
                                 .- adjoint(W_S_dW[ik, a]) * Delta[b]
                                 .+ Delta[a] * Delta[b])
        end
        for a in 1:3
            W_S_dW[ik, a] = W_S_dW[ik, a] .- Delta[a]
            W_X_W_a = adjoint(W_Xdag_W[ik, a])
            for b in 1:3
                W_X_dW[ik, a, b] = W_X_dW[ik, a, b] .- W_X_W_a * Delta[b]
            end
        end
    end

    A_W_k = [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:3]
    max_r_herm_err = 0.0
    for ik in 1:nk, a in 1:3
        Ak = W_Xdag_W[ik, a] .+ im .* W_S_dW[ik, a]
        max_r_herm_err = max(max_r_herm_err, maximum(abs.(Ak .- Ak')))
        A_W_k[ik, a] = 0.5 .* (Ak .+ Ak')
    end

    # Inverse FT to Wigner-Seitz R: O_R[r] = (1/nk) sum_k exp(-2pi i k . R) O_k[k]
    E_inv = [cis(-2π * (ks[1, k] * R_ws[1, r] + ks[2, k] * R_ws[2, r] + ks[3, k] * R_ws[3, r])) / Float64(nk)
             for r in 1:nr, k in 1:nk]
    E_fwd = [cis(2π * (ks[1, k] * R_ws[1, r] + ks[2, k] * R_ws[2, r] + ks[3, k] * R_ws[3, r])) / deg_ws[r]
             for k in 1:nk, r in 1:nr]

    r_W_R = zeros(ComplexF64, nr, 3, nw, nw)
    for a in 1:3, r in 1:nr
        acc = zeros(ComplexF64, nw, nw)
        for ik in 1:nk
            LinearAlgebra.axpy!(E_inv[r, ik], A_W_k[ik, a], acc)
        end
        r_W_R[r, a, :, :] .= acc
    end

    # Symmetrize r_W_R under R -> -R for exact Hermiticity
    rmap = Dict((R_ws[1, r], R_ws[2, r], R_ws[3, r]) => r for r in 1:nr)
    r_W_R_sym = copy(r_W_R)
    for r in 1:nr
        nr_idx = get(rmap, (-R_ws[1, r], -R_ws[2, r], -R_ws[3, r]), 0)
        if nr_idx > 0
            for a in 1:3
                r_W_R_sym[r, a, :, :] .= 0.5 .* (r_W_R[r, a, :, :] .+ adjoint(r_W_R[nr_idx, a, :, :]))
            end
        end
    end
    r_W_R = r_W_R_sym

    # Exact Bloch derivative d_b A^W_a(k) on training grid (matching interpolation.py bloch_dr_raw)
    dA_W_k = [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:3, _ in 1:3]
    for a in 1:3, b in 1:3, ik in 1:nk
        acc = zeros(ComplexF64, nw, nw)
        for r in 1:nr
            coeff = (im * R_ws_cart[b, r]) * E_fwd[ik, r]
            abs2(coeff) < 1e-30 && continue
            @views LinearAlgebra.axpy!(coeff, r_W_R[r, a, :, :], acc)
        end
        dA_W_k[ik, b, a] = acc
    end

    Q_W_R = nothing
    min_g_cont_eig = nothing
    max_G_herm_err = nothing
    if has_Q
        G_W_k = [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:3, _ in 1:3]
        q_idx_map = Dict((1, 1) => 1, (1, 2) => 2, (2, 1) => 2, (1, 3) => 3, (3, 1) => 3,
                         (2, 2) => 4, (2, 3) => 5, (3, 2) => 5, (3, 3) => 6)
        max_G_herm_err = 0.0
        min_g_cont_eig = Inf
        for ik in 1:nk
            for a in 1:3, b in 1:3
                qidx = q_idx_map[(a, b)]
                # G_W[a, b] = W'(Q_ab + i d_b X_a)W + i W' X_a d_b W - i (W' X_b d_a W)' + d_a W' S d_b W
                G_W_k[ik, a, b] = (W_Q_W[ik, qidx] .+ W_idX_W[ik, a, b]
                                   .+ im .* W_X_dW[ik, a, b]
                                   .- im .* adjoint(W_X_dW[ik, b, a])
                                   .+ dW_S_dW[ik, a, b])
            end
            # Check G_W[a, b]' == G_W[b, a] and PSD of 3*nw x 3*nw Gram complement (G_W - A_W A_W)
            BigG = zeros(ComplexF64, 3 * nw, 3 * nw)
            for a in 1:3, b in 1:3
                max_G_herm_err = max(max_G_herm_err, maximum(abs.(G_W_k[ik, a, b] .- adjoint(G_W_k[ik, b, a]))))
                ra = ((a - 1) * nw + 1):(a * nw)
                rb = ((b - 1) * nw + 1):(b * nw)
                BigG[ra, rb] .= G_W_k[ik, a, b] .- A_W_k[ik, a] * A_W_k[ik, b]
            end
            BigG_h = Hermitian(0.5 .* (BigG .+ BigG'))
            min_g_cont_eig = min(min_g_cont_eig, minimum(eigvals(BigG_h)))
        end

        Q_W_k = [zeros(ComplexF64, nw, nw) for _ in 1:nk, _ in 1:6]
        for ik in 1:nk, (qidx, (a, b)) in enumerate(QUAD_PAIRS)
            # Q_W[a, b](k) + i d_b A_W[a](k) == G_W[a, b](k) identically!
            Q_W_k[ik, qidx] = G_W_k[ik, a, b] .- im .* dA_W_k[ik, b, a]
        end

        Q_W_R = zeros(ComplexF64, nr, 6, nw, nw)
        for qidx in 1:6, r in 1:nr
            acc = zeros(ComplexF64, nw, nw)
            for ik in 1:nk
                LinearAlgebra.axpy!(E_inv[r, ik], Q_W_k[ik, qidx], acc)
            end
            Q_W_R[r, qidx, :, :] .= acc
        end
    end

    S_W_R = nothing
    if spinful
        S_W_R = zeros(ComplexF64, nr, 3, nw, nw)
        for a in 1:3, r in 1:nr
            acc = zeros(ComplexF64, nw, nw)
            for ik in 1:nk
                LinearAlgebra.axpy!(E_inv[r, ik], S_spin_k[ik, a], acc)
            end
            S_W_R[r, a, :, :] .= acc
        end
        S_sym = copy(S_W_R)
        for r in 1:nr
            nr_idx = get(rmap, (-R_ws[1, r], -R_ws[2, r], -R_ws[3, r]), 0)
            if nr_idx > 0
                for a in 1:3
                    S_sym[r, a, :, :] .= 0.5 .* (S_W_R[r, a, :, :] .+ adjoint(S_W_R[nr_idx, a, :, :]))
                end
            end
        end
        S_W_R = S_sym
    end

    wall_sec = round(time() - t0; digits=2)
    diag = Dict{String,Any}(
        "n_ao" => n_ao,
        "num_wann" => nw,
        "nk" => nk,
        "nr" => nr,
        "kmesh" => collect(Int, kmesh),
        "spinful" => spinful,
        "has_quadrupole" => has_Q,
        "w_source" => w_source,
        "k_batch_size" => k_batch_size,
        "chunk_blocks" => chunk_blocks,
        "threads" => nthreads(),
        "load_w_seconds" => round(t_w_sec; digits=2),
        "stream_S_seconds" => round(t_s_sec; digits=2),
        "stream_XQ_seconds" => round(t_xq_sec; digits=2),
        "wall_seconds" => wall_sec,
        "peak_rss_mb" => _peak_rss_mb(),
        "max_S_orth_err" => max_S_orth_err,
        "max_r_herm_err" => max_r_herm_err,
        "max_G_herm_err" => max_G_herm_err,
        "min_g_cont_eig" => min_g_cont_eig,
        "position_operator_mode" => "exact_continuum_ao",
        "gauge_verified" => (w_source == "streamed_cache_C_times_U_gauge_verified" || w_source == "W_AO.h5"),
        "gauge_verification_mode" => w_source,
    )

    if !isnothing(out_h5)
        mkpath(dirname(abspath(out_h5)))
        tmp_out = out_h5 * ".tmp.$(getpid()).h5"
        h5open(tmp_out, "w") do f
            # Store in Python-friendly row-major order via permutedims so Python reads:
            # R: (nr, 3), deg: (nr,), r_W_R: (nr, 3, nw, nw), Q_W_R: (nr, 6, nw, nw), S_W_R: (nr, 3, nw, nw)
            f["R"] = R_ws  # Julia (3, nr) -> Python (nr, 3)
            f["deg"] = deg_ws
            f["lattice"] = Matrix{Float64}(lat_col')  # Julia (3, 3) row-major -> Python (3, 3) A_col
            f["r_W_R_re"] = permutedims(real.(r_W_R), (4, 3, 2, 1))
            f["r_W_R_im"] = permutedims(imag.(r_W_R), (4, 3, 2, 1))
            if !isnothing(Q_W_R)
                f["Q_W_R_re"] = permutedims(real.(Q_W_R), (4, 3, 2, 1))
                f["Q_W_R_im"] = permutedims(imag.(Q_W_R), (4, 3, 2, 1))
            end
            if !isnothing(S_W_R)
                f["S_W_R_re"] = permutedims(real.(S_W_R), (4, 3, 2, 1))
                f["S_W_R_im"] = permutedims(imag.(S_W_R), (4, 3, 2, 1))
            end
            f["diagnostics_json"] = JSON.json(diag)
            attributes(f)["position_operator_mode"] = "exact_continuum_ao"
            attributes(f)["num_wann"] = Int64(nw)
            attributes(f)["n_ao"] = Int64(n_ao)
            attributes(f)["has_quadrupole"] = has_Q
            attributes(f)["has_spin"] = spinful
            attributes(f)["gauge_verified"] = (w_source == "streamed_cache_C_times_U_gauge_verified" || w_source == "W_AO.h5")
            attributes(f)["gauge_verification_mode"] = w_source
        end
        mv(tmp_out, out_h5; force=true)
    end

    return Dict{String,Any}(
        "R" => R_ws,
        "deg" => deg_ws,
        "r_W_R" => r_W_R,
        "Q_W_R" => Q_W_R,
        "S_W_R" => S_W_R,
        "diagnostics" => diag,
    )
end

end # module LargeOperators

if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 4
        println(stderr, "Usage: julia workflow/large_operators.jl DEEPH_DIR MODEL_DIR PAO_CSR_H5 OUT_H5 [CACHE_DIR]")
        exit(2)
    end
    deeph_dir, model_dir, pao_csr_h5, out_h5 = ARGS[1], ARGS[2], ARGS[3], ARGS[4]
    cache_dir = length(ARGS) >= 5 && !isempty(ARGS[5]) && lowercase(ARGS[5]) != "none" ? ARGS[5] : nothing
    res = LargeOperators.stream_project_large_operators(deeph_dir, model_dir, pao_csr_h5;
                                                        cache_dir=cache_dir, out_h5=out_h5)
    println(LargeOperators.JSON.json(res["diagnostics"]))
end
