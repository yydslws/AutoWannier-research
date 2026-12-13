using SHA, JSON, HDF5, SparseArrays

# Hit/miss counters for the report (per process).
const CACHE_STATS = Dict{String,Int}(
    "eigen_hits" => 0,
    "eigen_misses" => 0,
    "eigen_trs_hits" => 0,
    "eigen_superset_hits" => 0,
    "inertia_hits" => 0,
    "inertia_misses" => 0,
    "neighbor_hits" => 0,
    "neighbor_misses" => 0,
    "discarded" => 0,
)

function reset_cache_stats!()
    for k in keys(CACHE_STATS)
        CACHE_STATS[k] = 0
    end
    return CACHE_STATS
end

# Solve cache shared by the interior eigensolver, inertia counts, neighbour overlaps
# and validation reference spectra. One directory per input Hamiltonian (and per
# spin channel for collinear magnetic runs).
#
# Key improvements over 5d202d0 (while staying 100% backward-compatible with
# existing cached directories and .h5 entries):
# 1. Strip volatile metadata (e.g. fermi_level) from info.json when hashing new
#    cache directories, while auto-reusing an existing legacy directory if present.
# 2. Canonicalise fractional k-points to [0, 1) on a 1e-9 grid (eliminates -0.0,
#    periodic-image and rounding misses) and optionally fold k <-> -k via TRS when
#    H(R), S(R) are real.
# 3. Support mathematically exact superset slicing: a cached interior spectrum
#    [e_1, e_n] can serve any (ef_req, nb_req) whose target radius [ef_req - r,
#    ef_req + r] lies strictly inside (e_1, e_n).
# 4. Cache inertia counts occupied_below(H, S, ef) with TRS folding.
# 5. Decouple neighbour-overlap cache keys from ef/dense and sample eigenvector
#    rows evenly across the orbital dimension.

const K_QUANT_SCALE = Int64(1_000_000_000)
const _VOLATILE_INFO_KEYS = Set(["fermi_level", "fermi_energy_eV", "comment", "note", "notes", "timestamp"])

_block_is_real(m::SparseMatrixCSC, atol::Float64) =
    eltype(m) <: Real || all(x -> abs(imag(x)) <= atol, nonzeros(m))
_block_is_real(m::AbstractArray, atol::Float64) =
    eltype(m) <: Real || all(x -> abs(imag(x)) <= atol, m)

"""Return true iff all real-space H(R) and S(R) blocks are real (implies H(-k)=H(k)*, S(-k)=S(k)*)."""
function is_real_hs(H_R, S_R; atol::Float64=1e-12)
    return all(m -> _block_is_real(m, atol), values(H_R)) &&
           all(m -> _block_is_real(m, atol), values(S_R))
end

function _normalize_k(k)
    v = Float64.(collect(k))
    length(v) == 2 && push!(v, 0.0)
    return map(v) do x
        y = mod(x, 1.0)
        (y < 1e-12 || abs(y - 1.0) < 1e-12) ? 0.0 : y
    end
end

function _k_ints(k)
    kn = _normalize_k(k)
    return ntuple(i -> mod(round(Int64, kn[i] * K_QUANT_SCALE), K_QUANT_SCALE), 3)
end

function _k_tag(k)
    a, b, c = _k_ints(k)
    return "k_$(a)_$(b)_$(c)"
end

_trs_k(k) = _normalize_k(-Float64.(collect(k)))
_same_k(k1, k2) = _k_ints(k1) == _k_ints(k2)

function _input_files(input)
    v1 = isfile(joinpath(input, "POSCAR")) && any(name -> isfile(joinpath(input, name)), ("hamiltonian.h5", "hamiltonian_pred.h5"))
    if v1
        h = isfile(joinpath(input, "hamiltonian_pred.h5")) ? "hamiltonian_pred.h5" : "hamiltonian.h5"
        files = [h, "info.json", "POSCAR"]
        isfile(joinpath(input, "overlap.h5")) && push!(files, "overlap.h5")
    else
        h = isfile(joinpath(input, "hamiltonians_pred.h5")) ? "hamiltonians_pred.h5" : "hamiltonians.h5"
        files = [h, "overlaps.h5", "orbital_types.dat"]
        isfile(joinpath(input, "info.json")) && push!(files, "info.json")
    end
    return files
end

function _canonical_json_str(x)
    if x isa AbstractDict
        ks = sort!(collect(string.(keys(x))))
        parts = [JSON.json(k) * ":" * _canonical_json_str(x[k]) for k in ks]
        return "{" * join(parts, ",") * "}"
    elseif x isa AbstractVector
        return "[" * join([_canonical_json_str(v) for v in x], ",") * "]"
    else
        return JSON.json(x)
    end
end

function _normalized_info_digest(path)
    try
        obj = JSON.parsefile(path)
        if obj isa AbstractDict
            filtered = Dict{String,Any}()
            for (k, v) in obj
                string(k) in _VOLATILE_INFO_KEYS && continue
                filtered[string(k)] = v
            end
            return bytes2hex(sha256(_canonical_json_str(filtered)))
        end
    catch
    end
    return bytes2hex(open(sha256, path))
end

function _read_memo(path)
    isfile(path) || return Dict{String,String}()
    try
        return Dict{String,String}(JSON.parsefile(path))
    catch
        return Dict{String,String}()
    end
end

function _file_digest(path, memo; normalized_info::Bool=false)
    st = stat(path)
    prefix = normalized_info ? "norminfo|" : ""
    key = string(prefix, realpath(path), "|", st.size, "|", st.mtime)
    haskey(memo, key) && return memo[key], false
    digest = normalized_info ? _normalized_info_digest(path) : bytes2hex(open(sha256, path))
    memo[key] = digest
    return digest, true
end

function _has_h5_entries(dir)
    isdir(dir) || return false
    return any(f -> endswith(f, ".h5"), readdir(dir))
end

function _h5_entry_count(dir)
    isdir(dir) || return 0
    return count(f -> endswith(f, ".h5"), readdir(dir))
end

function eigen_cache_directory(root, input; channel=nothing, create::Bool=true)
    isnothing(root) && return nothing
    create && mkpath(root)
    memo_path = joinpath(root, "fingerprints.json")
    memo = _read_memo(memo_path)
    files = _input_files(input)
    changed = false
    raw_by_name = Dict{String,String}()
    stable_hashes = String[]
    for name in files
        p = joinpath(input, name)
        d_raw, fresh_raw = _file_digest(p, memo; normalized_info=false)
        changed |= fresh_raw
        raw_by_name[name] = d_raw
        if name == "info.json"
            d_norm, fresh_norm = _file_digest(p, memo; normalized_info=true)
            changed |= fresh_norm
            push!(stable_hashes, name * "=" * d_norm)
        else
            push!(stable_hashes, name * "=" * d_raw)
        end
    end
    if changed && isdir(root)
        # Merge with any entries written concurrently by peer processes before atomic rename.
        disk_memo = _read_memo(memo_path)
        merge!(disk_memo, memo)
        tmp = tempname(root)
        try
            open(io -> JSON.print(io, disk_memo, 1), tmp, "w")
            Base.Filesystem.rename(tmp, memo_path)
        finally
            rm(tmp; force=true)
        end
    end
    # Candidate legacy directory hashes:
    # (a) 5d202d0 / PR#1 order: [h, info.json, POSCAR, overlap.h5] (or v0 order)
    # (b) night-1208/large worker order: [h, overlap.h5, info.json, POSCAR]
    legacy_b = [name * "=" * raw_by_name[name] for name in files]
    legacy_dirs = [joinpath(root, bytes2hex(sha256(join(legacy_b, "\n"))))]
    if "overlap.h5" in files && length(files) >= 4
        alt_order = [files[1], "overlap.h5", "info.json", "POSCAR"]
        if all(n -> haskey(raw_by_name, n), alt_order)
            legacy_a = [name * "=" * raw_by_name[name] for name in alt_order]
            push!(legacy_dirs, joinpath(root, bytes2hex(sha256(join(legacy_a, "\n")))))
        end
    end
    # Keep v0 without info.json bit-identical to 5d202d0; sort v1/info.json stable hashes so future order edits cannot bust cache.
    stable_list = ("info.json" in files) ? sort(stable_hashes) : stable_hashes
    stable_dir = joinpath(root, bytes2hex(sha256(join(stable_list, "\n"))))
    # Preserve existing populated legacy caches (e.g. night-1208 TBG1084/11164) automatically.
    base_dir = stable_dir
    if _h5_entry_count(stable_dir) == 0
        best_dir, best_cnt = nothing, 0
        for ld in unique(legacy_dirs)
            cnt = _h5_entry_count(ld)
            if cnt > best_cnt
                best_dir, best_cnt = ld, cnt
            end
        end
        !isnothing(best_dir) && (base_dir = best_dir)
    end
    directory = isnothing(channel) ? base_dir : joinpath(base_dir, "channel-" * string(channel))
    if create
        mkpath(directory)
        manifest = joinpath(directory, "input.json")
        if !isfile(manifest)
            open(io -> JSON.print(io, Dict(
                "input" => realpath(input),
                "channel" => channel,
                "files" => stable_list,
                "legacy_files" => legacy_b,
            ), 1), manifest, "w")
        end
    end
    return directory
end

function _atomic_h5(write!, directory, path)
    tmp, io = mktemp(directory)
    close(io)
    try
        h5open(write!, tmp, "w")
        try; chmod(tmp, 0o664); catch; end
        Base.Filesystem.rename(tmp, path)
    finally
        rm(tmp; force=true)
    end
end

function _atomic_json(obj, directory, path)
    tmp, io = mktemp(directory)
    close(io)
    try
        open(f -> JSON.print(f, obj, 1), tmp, "w")
        try; chmod(tmp, 0o664); catch; end
        Base.Filesystem.rename(tmp, path)
    finally
        rm(tmp; force=true)
    end
end

# A cached entry that cannot be read or has the wrong shape is recomputed and
# overwritten, so a truncated file from a killed job never needs a separate audit.
function _read_valid(read!, path; count_discard::Bool=true)
    isfile(path) || return nothing
    try
        return h5open(read!, path, "r")
    catch err
        @warn "Discarding unreadable cache entry" path exception=err
        count_discard && (CACHE_STATS["discarded"] += 1)
        return nothing
    end
end

eigen_key(k, ef, nb, dense) = join(("v1", bitstring(Float64(ef)), string(nb), string(dense), bitstring.(Float64.(k))...), "-")

_legacy_eigen_path(directory, k, ef, nb, dense) =
    joinpath(directory, bytes2hex(sha256(eigen_key(k, ef, nb, dense))) * ".h5")

_tagged_eigen_path(directory, k_norm, ef, nb, dense) =
    joinpath(directory, _k_tag(k_norm) * "__" * bytes2hex(sha256(eigen_key(k_norm, ef, nb, dense)))[1:24] * ".h5")

function _try_slice_superset(e::Vector{Float64}, ef_req::Float64, nb_req::Int; ef_cached=nothing, tol::Float64=1e-9)
    n = length(e)
    n >= nb_req && all(isfinite, e) || return nothing
    perm = issorted(e) ? nothing : sortperm(e)
    es = isnothing(perm) ? e : e[perm]
    if n == nb_req && !isnothing(ef_cached) && Float64(ef_cached) == ef_req
        return isnothing(perm) ? collect(1:n) : perm
    end
    ids_local = sort!(partialsortperm(abs.(es .- ef_req), 1:nb_req))
    r = maximum(abs.(es[ids_local] .- ef_req))
    # Strict interior containment guarantees no missing eigenvalues and no degenerate boundary split.
    if es[1] < ef_req - r - tol && ef_req + r + tol < es[end]
        return isnothing(perm) ? ids_local : perm[ids_local]
    end
    return nothing
end

function _read_exact_eigen(path, nb; count_discard::Bool=true)
    return _read_valid(path; count_discard) do f
        e, c = read(f["energy"]), read(f["vectors"])
        length(e) == nb && size(c, 2) == nb && all(isfinite, e) || return nothing
        (Vector{Float64}(e), Matrix{ComplexF64}(c))
    end
end

function _find_superset_eigen(directory, k_norm, ef_req::Float64, nb_req::Int, dense::Bool; count_discard::Bool=true)
    prefix = _k_tag(k_norm) * "__"
    candidates = filter(f -> startswith(f, prefix) && endswith(f, ".h5"), readdir(directory))
    isempty(candidates) && return nothing
    # Prefer smaller sufficient supersets? Reading just `energy` is tiny; pick first valid match.
    for fname in sort!(candidates)
        path = joinpath(directory, fname)
        hit = _read_valid(path; count_discard) do f
            cached_dense = haskey(f, "dense") ? Bool(read(f["dense"])) : false
            # Dense solutions can serve sparse requests, but not vice versa.
            dense && !cached_dense && return nothing
            e = Vector{Float64}(read(f["energy"]))
            ef_c = haskey(f, "ef") ? Float64(read(f["ef"])) : nothing
            ids = _try_slice_superset(e, ef_req, nb_req; ef_cached=ef_c)
            isnothing(ids) && return nothing
            c = Matrix{ComplexF64}(read(f["vectors"]))
            size(c, 2) == length(e) || return nothing
            return (e[ids], c[:, ids])
        end
        isnothing(hit) || return hit
    end
    return nothing
end

"""Probe whether (k, ef, nb, dense) can be served from cache without mutating CACHE_STATS.
Returns one of :exact, :trs, :superset, :superset_trs, :unreadable, :missing."""
function probe_eigenpair(directory, k, ef, nb, dense; trs::Bool=false)
    isnothing(directory) && return :missing
    isdir(directory) || return :missing
    k_norm = _normalize_k(k)
    ef_f = Float64(ef)
    saw_bad = false
    for p in (_tagged_eigen_path(directory, k_norm, ef_f, nb, dense),
              _legacy_eigen_path(directory, k_norm, ef_f, nb, dense),
              _legacy_eigen_path(directory, k, ef_f, nb, dense))
        isfile(p) || continue
        ok = _read_valid(p; count_discard=false) do f
            e = read(f["energy"])
            length(e) == nb && all(isfinite, e) ? true : nothing
        end
        ok === true && return :exact
        saw_bad = true
    end
    if trs
        k_neg = _trs_k(k_norm)
        if !_same_k(k_norm, k_neg)
            for p in (_tagged_eigen_path(directory, k_neg, ef_f, nb, dense),
                      _legacy_eigen_path(directory, k_neg, ef_f, nb, dense))
                isfile(p) || continue
                ok = _read_valid(p; count_discard=false) do f
                    e = read(f["energy"])
                    length(e) == nb && all(isfinite, e) ? true : nothing
                end
                ok === true && return :trs
                saw_bad = true
            end
        end
    end
    if !isnothing(_find_superset_eigen(directory, k_norm, ef_f, nb, dense; count_discard=false))
        return :superset
    end
    if trs
        k_neg = _trs_k(k_norm)
        if !_same_k(k_norm, k_neg) && !isnothing(_find_superset_eigen(directory, k_neg, ef_f, nb, dense; count_discard=false))
            return :superset_trs
        end
    end
    return saw_bad ? :unreadable : :missing
end

"""Check if any cached spectrum at k (or -k when trs=true) strictly brackets [ef-hw, ef+hw]."""
function find_bracketing_eigenpairs(directory, k, ef, hw, dense; trs::Bool=false)
    isnothing(directory) && return nothing
    isdir(directory) || return nothing
    ef_f, hw_f = Float64(ef), Float64(hw)
    k_norm = _normalize_k(k)
    search_list = trs && !_same_k(k_norm, _trs_k(k_norm)) ? ((k_norm, false), (_trs_k(k_norm), true)) : ((k_norm, false),)
    for (kc, conj_flag) in search_list
        prefix = _k_tag(kc) * "__"
        for fname in sort!(filter(f -> startswith(f, prefix) && endswith(f, ".h5"), readdir(directory)))
            path = joinpath(directory, fname)
            hit = _read_valid(path) do f
                cached_dense = haskey(f, "dense") ? Bool(read(f["dense"])) : false
                dense && !cached_dense && return nothing
                e = Vector{Float64}(read(f["energy"]))
                all(isfinite, e) && !isempty(e) || return nothing
                es = issorted(e) ? e : sort(e)
                first(es) < ef_f - hw_f && last(es) > ef_f + hw_f || return nothing
                c = Matrix{ComplexF64}(read(f["vectors"]))
                size(c, 2) == length(e) || return nothing
                if !issorted(e)
                    p = sortperm(e)
                    e, c = e[p], c[:, p]
                end
                return (e, conj_flag ? conj.(c) : c)
            end
            if !isnothing(hit)
                CACHE_STATS["eigen_hits"] += 1
                CACHE_STATS["eigen_superset_hits"] += 1
                conj_flag && (CACHE_STATS["eigen_trs_hits"] += 1)
                return hit
            end
        end
    end
    return nothing
end

function cached_eigenpairs(solve, directory, k, ef, nb, dense; trs::Bool=false)
    isnothing(directory) && return solve()
    k_norm = _normalize_k(k)
    ef_f = Float64(ef)
    nb_i = Int(nb)
    dense_b = Bool(dense)

    # 1-2. Deterministic exact / TRS lookup.
    # When TRS holds and k != -k, always prefer the canonical lexicographically smaller
    # representative min(k, -k) first so a duplicate file for the other partner never
    # changes the loaded eigenvector gauge or invalidates neighbor overlaps.
    tagged_path = _tagged_eigen_path(directory, k_norm, ef_f, nb_i, dense_b)
    self_paths = unique([
        tagged_path,
        _legacy_eigen_path(directory, k_norm, ef_f, nb_i, dense_b),
        _legacy_eigen_path(directory, k, ef_f, nb_i, dense_b),
    ])
    k_neg = _trs_k(k_norm)
    has_partner = trs && !_same_k(k_norm, k_neg)
    neg_paths = has_partner ? unique([
        _tagged_eigen_path(directory, k_neg, ef_f, nb_i, dense_b),
        _legacy_eigen_path(directory, k_neg, ef_f, nb_i, dense_b),
    ]) : String[]
    prefer_neg = has_partner && (k_neg < k_norm)
    lookup_order = prefer_neg ? ((neg_paths, true), (self_paths, false)) : ((self_paths, false), (neg_paths, true))
    for (paths, is_trs) in lookup_order
        for p in paths
            hit = _read_exact_eigen(p, nb_i)
            if !isnothing(hit)
                CACHE_STATS["eigen_hits"] += 1
                if is_trs
                    CACHE_STATS["eigen_trs_hits"] += 1
                    return (hit[1], conj.(hit[2]))
                end
                return hit
            end
        end
    end

    # 3. Exact interior superset slicing at k (and -k under TRS).
    sup = _find_superset_eigen(directory, k_norm, ef_f, nb_i, dense_b)
    if !isnothing(sup)
        CACHE_STATS["eigen_hits"] += 1
        CACHE_STATS["eigen_superset_hits"] += 1
        return sup
    end
    if has_partner
        sup_neg = _find_superset_eigen(directory, k_neg, ef_f, nb_i, dense_b)
        if !isnothing(sup_neg)
            CACHE_STATS["eigen_hits"] += 1
            CACHE_STATS["eigen_trs_hits"] += 1
            CACHE_STATS["eigen_superset_hits"] += 1
            return (sup_neg[1], conj.(sup_neg[2]))
        end
    end

    # 4. Cache miss: solve and store with full metadata for future superset/TRS hits.
    CACHE_STATS["eigen_misses"] += 1
    e, c = solve()
    _atomic_h5(directory, tagged_path) do f
        f["energy"] = Vector{Float64}(e)
        f["vectors"] = Matrix{ComplexF64}(c)
        f["k"] = k_norm
        f["ef"] = ef_f
        f["nb"] = nb_i
        f["dense"] = dense_b
    end
    return e, c
end

_inertia_path(directory, k_norm, ef) =
    joinpath(directory, "inertia_" * _k_tag(k_norm) * "_" * bytes2hex(sha256(bitstring(Float64(ef))))[1:16] * ".json")

function _read_inertia(path, ef; count_discard::Bool=true)
    isfile(path) || return nothing
    try
        obj = JSON.parsefile(path)
        Float64(obj["ef"]) == Float64(ef) || return nothing
        return Int(obj["below"])
    catch err
        @warn "Discarding unreadable inertia cache entry" path exception=err
        count_discard && (CACHE_STATS["discarded"] += 1)
        return nothing
    end
end

function probe_inertia(directory, k, ef; trs::Bool=false)
    isnothing(directory) && return :missing
    isdir(directory) || return :missing
    k_norm = _normalize_k(k)
    ef_f = Float64(ef)
    !isnothing(_read_inertia(_inertia_path(directory, k_norm, ef_f), ef_f; count_discard=false)) && return :exact
    if trs
        k_neg = _trs_k(k_norm)
        if !_same_k(k_norm, k_neg) && !isnothing(_read_inertia(_inertia_path(directory, k_neg, ef_f), ef_f; count_discard=false))
            return :trs
        end
    end
    return :missing
end

"""Cache inertia counts occupied_below(H, S, ef), reusing -k when TRS holds."""
function cached_inertia(solve, directory, k, ef; trs::Bool=false)
    isnothing(directory) && return solve()
    k_norm = _normalize_k(k)
    ef_f = Float64(ef)
    p = _inertia_path(directory, k_norm, ef_f)
    hit = _read_inertia(p, ef_f)
    if !isnothing(hit)
        CACHE_STATS["inertia_hits"] += 1
        return hit
    end
    if trs
        k_neg = _trs_k(k_norm)
        if !_same_k(k_norm, k_neg)
            hit_neg = _read_inertia(_inertia_path(directory, k_neg, ef_f), ef_f)
            if !isnothing(hit_neg)
                CACHE_STATS["inertia_hits"] += 1
                return hit_neg
            end
        end
    end
    CACHE_STATS["inertia_misses"] += 1
    below = Int(solve())
    _atomic_json(Dict("k" => k_norm, "ef" => ef_f, "below" => below), directory, p)
    return below
end

function _eigenvector_fingerprint(C)
    # Sample up to 16 evenly spaced rows per k-point (plus matrix shape) to avoid
    # collisions when the first few orbitals are zero/core states.
    chunks = Vector{UInt8}()
    for c in C
        nr, nc = size(c)
        append!(chunks, reinterpret(UInt8, Int64[nr, nc]))
        nr == 0 && continue
        idx = unique!(round.(Int, range(1, nr; length=min(16, nr))))
        append!(chunks, reinterpret(UInt8, vec(ComplexF64.(c[idx, :]))))
    end
    return bytes2hex(sha256(chunks))
end

function _legacy_eigenvector_fingerprint(C)
    rows = [vec(c[1:min(4, size(c, 1)), :]) for c in C]
    return bytes2hex(sha256(reinterpret(UInt8, reduce(vcat, rows))))
end

function _read_neighbors_file(path, expected_key)
    return _read_valid(path) do f
        read(f["key"]) == expected_key || return nothing
        nk = read(f["nk"])
        map(1:nk) do ik
            g = f["k$ik"]
            jk, w, b, M = read(g["k_index"]), read(g["weight"]), read(g["b"]), read(g["overlap"])
            nbrs = [kmesh.Neighbor(jk[j], b[:, j], w[j], M[:, :, j]) for j in eachindex(jk)]
            kmesh.KPoint(ik, length(nbrs), nbrs)
        end
    end
end

"""Cache of the neighbour overlap matrices M(k,b). Keyed on mesh, nb, overlap mode
and an evenly sampled fingerprint of the eigenvectors C (independent of ef/dense so
superset-sliced eigenvectors still hit)."""
function cached_neighbors(build, directory, mesh, ef, nb, dense, mode, C)
    isnothing(directory) && return build()
    fp = _eigenvector_fingerprint(C)
    key = join(("nbr-v2", join(mesh, "x"), string(nb), mode, fp), "-")
    # Simple readable filename (one file per mesh/nb/mode); gauge tag inside ensures consistency.
    clean_path = joinpath(directory, "neighbors_" * join(mesh, "x") * "_nb" * string(nb) * "_" * mode * ".h5")
    v2_path = joinpath(directory, "neighbors-v2-" * bytes2hex(sha256(key))[1:24] * ".h5")
    for p in (clean_path, v2_path)
        hit = _read_neighbors_file(p, key)
        if !isnothing(hit)
            CACHE_STATS["neighbor_hits"] += 1
            return hit
        end
    end
    # Fallback to legacy v1 neighbor cache if present.
    legacy_fp = _legacy_eigenvector_fingerprint(C)
    legacy_key = join(("nbr-v1", join(mesh, "x"), bitstring(Float64(ef)), string(nb), string(dense), mode, legacy_fp), "-")
    legacy_path = joinpath(directory, "neighbors-" * bytes2hex(sha256(legacy_key))[1:24] * ".h5")
    hit_legacy = _read_neighbors_file(legacy_path, legacy_key)
    if !isnothing(hit_legacy)
        CACHE_STATS["neighbor_hits"] += 1
        return hit_legacy
    end
    CACHE_STATS["neighbor_misses"] += 1
    K = build()
    _atomic_h5(directory, clean_path) do f
        f["key"] = key
        f["nk"] = length(K)
        for (ik, p) in enumerate(K)
            g = create_group(f, "k$ik")
            g["k_index"] = [n.k_index for n in p.neighbors]
            g["weight"] = [n.weight for n in p.neighbors]
            g["b"] = reduce(hcat, [n.b_vector for n in p.neighbors])
            g["overlap"] = cat([n.overlap for n in p.neighbors]...; dims=3)
        end
    end
    return K
end
