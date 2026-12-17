isdefined(@__MODULE__, :deeph_hamiltonian_file) || include(joinpath(@__DIR__, "deeph_pack_detect.jl"))

if !@isdefined(_DEEPH_V1_CACHE_LOCK)
    const _DEEPH_V1_CACHE_LOCK = ReentrantLock()
    const _DEEPH_V1_CACHE = Vector{Pair{Tuple{String,String}, Any}}()
    const _DEEPH_V1_CACHE_MAX = 2
end

function clear_deeph_v1_cache!()
    lock(_DEEPH_V1_CACHE_LOCK) do
        empty!(_DEEPH_V1_CACHE)
    end
    return nothing
end

@inline _entries_are_real(entries::AbstractArray{<:Real}) = true
@inline function _entries_are_real(entries::AbstractArray{<:Complex})
    @inbounds for x in entries
        imag(x) == 0 || return false
    end
    return true
end

function _v1_cell_groups(pairs, bounds, shapes, n_entries::Int, path::AbstractString)
    size(pairs, 1) == 5 && length(bounds) == size(pairs, 2) + 1 && size(shapes) == (2, size(pairs, 2)) ||
        error("Invalid DeepH block index in $path")
    first(bounds) == 0 && last(bounds) == n_entries || error("Invalid DeepH boundaries in $path")
    by_cell = Dict{NTuple{3,Int},Vector{Int}}()
    @inbounds for k in axes(pairs, 2)
        push!(get!(Vector{Int}, by_cell, (Int(pairs[1, k]), Int(pairs[2, k]), Int(pairs[3, k]))), k)
    end
    return collect(by_cell)
end

function _build_v1_cell_pattern(r::NTuple{3,Int}, keys::Vector{Int}, pairs, bounds, shapes,
                                counts::Vector{Int}, starts::Vector{Int}, n::Int,
                                spinful::Bool, overlap::Bool, path::AbstractString)
    k_first = first(keys)
    i0, j0 = pairs[4, k_first] + 1, pairs[5, k_first] + 1
    already_doubled = spinful && overlap && shapes[1, k_first] == counts[i0] && shapes[2, k_first] == counts[j0]
    copies = (spinful && overlap && !already_doubled) ? 2 : 1
    order = sort(keys; by=k -> (pairs[5, k], pairs[4, k]))
    lengths = zeros(Int, n)
    previous = (-1, -1)
    @inbounds for k in order
        i, j = pairs[4, k] + 1, pairs[5, k] + 1
        (i, j) != previous || error("[ERR_INPUT_FORMAT] Duplicate DeepH atom pair in cell $r")
        previous = (i, j)
        nr, nc = shapes[1, k], shapes[2, k]
        (nr, nc) == (counts[i] ÷ copies, counts[j] ÷ copies) && nr * nc == bounds[k + 1] - bounds[k] ||
            error("[ERR_INPUT_FORMAT] Invalid DeepH block $k in $path")
        for c in (starts[j] + 1):starts[j + 1]
            lengths[c] += nr
        end
    end
    colptr = Vector{Int}(undef, n + 1)
    colptr[1] = 1
    @inbounds for c in 1:n
        colptr[c + 1] = colptr[c] + lengths[c]
    end
    return order, copies, colptr
end

function _fill_v1_cell_block(::Type{T}, order::Vector{Int}, copies::Int, colptr::Vector{Int},
                             pairs, bounds, shapes, entries_1d, starts::Vector{Int}, n::Int) where {T<:Union{Float64,ComplexF64}}
    nnz_cell = colptr[end] - 1
    next = copy(colptr)
    rows = Vector{Int}(undef, nnz_cell)
    values = Vector{T}(undef, nnz_cell)
    @inbounds for k in order
        i, j = pairs[4, k] + 1, pairs[5, k] + 1
        nr, nc = shapes[1, k], shapes[2, k]
        si = starts[i]
        sj = starts[j]
        bk = bounds[k]
        for spin in 0:(copies - 1)
            col_base = sj + spin * nc
            row_base = si + spin * nr
            for b in 1:nc
                col = col_base + b
                q = next[col]
                for a in 1:nr
                    rows[q] = row_base + a
                    val = entries_1d[bk + (a - 1) * nc + b]
                    values[q] = T === Float64 ? Float64(real(val)) : ComplexF64(val)
                    q += 1
                end
                next[col] = q
            end
        end
    end
    return dropzeros!(SparseMatrixCSC(n, n, colptr, rows, values))
end

function _assemble_v1_sparse_blocks(pairs, bounds, shapes, entries_1d, orbital_counts, spinful; overlap=false, path="")
    counts = Int.(orbital_counts) .* (1 + Int(spinful))
    starts = cumsum(vcat(0, counts))
    n = last(starts)
    cells = _v1_cell_groups(pairs, bounds, shapes, length(entries_1d), path)
    T = _entries_are_real(entries_1d) ? Float64 : ComplexF64
    assembled = Vector{Pair{Vector{Int}, SparseMatrixCSC{T, Int}}}(undef, length(cells))
    if Threads.nthreads() > 1 && length(cells) > 1
        Threads.@threads for idx in eachindex(cells)
            r, keys = cells[idx]
            order, copies, colptr = _build_v1_cell_pattern(r, keys, pairs, bounds, shapes, counts, starts, n, Bool(spinful), Bool(overlap), path)
            assembled[idx] = collect(r) => _fill_v1_cell_block(T, order, copies, colptr, pairs, bounds, shapes, entries_1d, starts, n)
        end
    else
        for idx in eachindex(cells)
            r, keys = cells[idx]
            order, copies, colptr = _build_v1_cell_pattern(r, keys, pairs, bounds, shapes, counts, starts, n, Bool(spinful), Bool(overlap), path)
            assembled[idx] = collect(r) => _fill_v1_cell_block(T, order, copies, colptr, pairs, bounds, shapes, entries_1d, starts, n)
        end
    end
    return Dict{Vector{Int}, SparseMatrixCSC{T, Int}}(assembled)
end

function v1_blocks(path, orbital_counts, spinful; overlap=false)
    pairs, bounds, shapes, entries = h5open(path, "r") do f
        Tuple(read(f[key]) for key in ("atom_pairs", "chunk_boundaries", "chunk_shapes", "entries"))
    end
    n_entries = length(entries)
    blocks = _assemble_v1_sparse_blocks(pairs, bounds, shapes, entries, orbital_counts, spinful; overlap, path)
    pairs = nothing; bounds = nothing; shapes = nothing; entries = nothing
    if n_entries >= 10_000_000
        GC.gc()
    end
    return blocks
end

"""Read DeepH-pack/dock `position_matrix.h5` (Angstrom).
Follows deepx_dock convention: `entries` has 3 Cartesian components (shape `(num_entries, 3)` in Julia
column-major / `(3, num_entries)` in Python HDF5). Supports both un-doubled and pre-doubled spinful blocks."""
function v1_position_blocks(path, orbital_counts, spinful)
    pairs, bounds, shapes, entries = h5open(path, "r") do f
        Tuple(read(f[key]) for key in ("atom_pairs", "chunk_boundaries", "chunk_shapes", "entries"))
    end
    ndims(entries) == 2 || error("[ERR_INPUT_FORMAT] Expected 2D entries (num_entries x 3) in $path, got shape $(size(entries))")
    comps = if size(entries, 2) == 3
        (@view(entries[:, 1]), @view(entries[:, 2]), @view(entries[:, 3]))
    elseif size(entries, 1) == 3
        (@view(entries[1, :]), @view(entries[2, :]), @view(entries[3, :]))
    else
        error("[ERR_INPUT_FORMAT] Expected 3 Cartesian components in $path, got shape $(size(entries))")
    end
    counts = Int.(orbital_counts) .* (1 + Int(spinful))
    starts = cumsum(vcat(0, counts))
    n = last(starts)
    cells = _v1_cell_groups(pairs, bounds, shapes, length(comps[1]), path)
    T = _entries_are_real(entries) ? Float64 : ComplexF64
    out_x = Vector{Pair{Vector{Int}, SparseMatrixCSC{T, Int}}}(undef, length(cells))
    out_y = Vector{Pair{Vector{Int}, SparseMatrixCSC{T, Int}}}(undef, length(cells))
    out_z = Vector{Pair{Vector{Int}, SparseMatrixCSC{T, Int}}}(undef, length(cells))
    if Threads.nthreads() > 1 && length(cells) > 1
        Threads.@threads for idx in eachindex(cells)
            r, keys = cells[idx]
            order, copies, colptr = _build_v1_cell_pattern(r, keys, pairs, bounds, shapes, counts, starts, n, Bool(spinful), true, path)
            rv = collect(r)
            out_x[idx] = rv => _fill_v1_cell_block(T, order, copies, copy(colptr), pairs, bounds, shapes, comps[1], starts, n)
            out_y[idx] = rv => _fill_v1_cell_block(T, order, copies, copy(colptr), pairs, bounds, shapes, comps[2], starts, n)
            out_z[idx] = rv => _fill_v1_cell_block(T, order, copies, colptr, pairs, bounds, shapes, comps[3], starts, n)
        end
    else
        for idx in eachindex(cells)
            r, keys = cells[idx]
            order, copies, colptr = _build_v1_cell_pattern(r, keys, pairs, bounds, shapes, counts, starts, n, Bool(spinful), true, path)
            rv = collect(r)
            out_x[idx] = rv => _fill_v1_cell_block(T, order, copies, copy(colptr), pairs, bounds, shapes, comps[1], starts, n)
            out_y[idx] = rv => _fill_v1_cell_block(T, order, copies, copy(colptr), pairs, bounds, shapes, comps[2], starts, n)
            out_z[idx] = rv => _fill_v1_cell_block(T, order, copies, colptr, pairs, bounds, shapes, comps[3], starts, n)
        end
    end
    return (
        Dict{Vector{Int}, SparseMatrixCSC{T, Int}}(out_x),
        Dict{Vector{Int}, SparseMatrixCSC{T, Int}}(out_y),
        Dict{Vector{Int}, SparseMatrixCSC{T, Int}}(out_z),
    )
end

function _v1_dir_fingerprint(pre::AbstractString, hfile::AbstractString)
    parts = String[]
    for fname in ("POSCAR", "info.json", hfile, "overlap.h5", "position_matrix.h5")
        p = joinpath(pre, fname)
        if isfile(p)
            st = stat(p)
            push!(parts, string(fname, ":", st.size, ":", st.mtime))
        end
    end
    return join(parts, "|")
end

function deeph_v1_inputs(pre; use_cache::Bool=true)
    if any(f -> startswith(f, "hamiltonian") && endswith(f, ".h5") && occursin("_part", f), readdir(pre))
        error("[ERR_INPUT_FORMAT] Split DeepH H(R) shards (split_hkb) must be merged before Wannierization")
    end
    hfile = something(deeph_hamiltonian_file(pre), "hamiltonian.h5")
    cache_key = (realpath(pre), _v1_dir_fingerprint(pre, hfile))
    if use_cache
        hit = lock(_DEEPH_V1_CACHE_LOCK) do
            for (k, v) in _DEEPH_V1_CACHE
                k == cache_key && return v
            end
            return nothing
        end
        hit !== nothing && return hit
    end
    info = JSON.parsefile(joinpath(pre, "info.json"))
    lines = readlines(joinpath(pre, "POSCAR"))
    scale = only(parse.(Float64, split(lines[2])))
    xyz(line) = parse.(Float64, split(line)[1:3])
    lattice = hcat(xyz.(lines[3:5])...)
    scale = scale < 0 ? cbrt(-scale / abs(det(lattice))) : scale
    lattice .*= scale
    elements, amounts = split(lines[6]), parse.(Int, split(lines[7]))
    length(elements) == length(amounts) || error("POSCAR element/count mismatch")
    orbitals = [sum(l -> 2l + 1, info["elements_orbital_map"][el]) for (el, m) in zip(elements, amounts) for _ in 1:m]
    length(orbitals) == info["atoms_quantity"] && sum(orbitals) == info["orbits_quantity"] || error("POSCAR and info.json disagree")
    mode = startswith(lowercase(strip(lines[8])), "s") ? 9 : 8
    coords = hcat(xyz.(lines[mode+1:mode+length(orbitals)])...)
    positions = startswith(lowercase(strip(lines[mode])), "d") ? lattice * coords : scale * coords
    B = 2π * inv(lattice)'
    spinful = Bool(info["spinful"])
    counts = orbitals .* (1 + spinful)
    pos = scdm_utils.build_orbital_positions(positions, counts)
    H = v1_blocks(joinpath(pre, hfile), orbitals, spinful)
    orthogonal_basis = get(info, "orthogonal_basis", false)
    S = orthogonal_basis ? Dict([0, 0, 0] => spdiagm(0 => ones(Float64, sum(counts)))) : v1_blocks(joinpath(pre, "overlap.h5"), orbitals, spinful; overlap=true)
    pos_file = joinpath(pre, "position_matrix.h5")
    R_pos = isfile(pos_file) ? v1_position_blocks(pos_file, orbitals, spinful) : nothing
    res = (; fermi_energy_eV=get(info, "fermi_energy_eV", get(info, "fermi_level", nothing)),
             orthogonal_basis, spinful, counts, n=sum(counts), H, S, B=Matrix(B), pos, R_pos)
    # Do not permanently pin giant (>=50k AO) datasets in process-global cache;
    # retaining a second 4+ GiB dataset can double process RSS under Pardiso LU.
    if use_cache && res.n < 50_000
        lock(_DEEPH_V1_CACHE_LOCK) do
            filter!(p -> p.first != cache_key, _DEEPH_V1_CACHE)
            push!(_DEEPH_V1_CACHE, cache_key => res)
            while length(_DEEPH_V1_CACHE) > _DEEPH_V1_CACHE_MAX
                popfirst!(_DEEPH_V1_CACHE)
            end
        end
    end
    return res
end
