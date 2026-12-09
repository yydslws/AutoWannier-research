function _assemble_v1_sparse_blocks(pairs, bounds, shapes, entries_1d, orbital_counts, spinful; overlap=false, path="")
    counts = orbital_counts .* (1 + spinful)
    starts = cumsum(vcat(0, counts))
    n = last(starts)
    size(pairs, 1) == 5 && length(bounds) == size(pairs, 2) + 1 && size(shapes) == (2, size(pairs, 2)) ||
        error("Invalid DeepH block index in $path")
    first(bounds) == 0 && last(bounds) == length(entries_1d) || error("Invalid DeepH boundaries in $path")
    by_cell = Dict{NTuple{3,Int},Vector{Int}}()
    for k in axes(pairs, 2)
        push!(get!(Vector{Int}, by_cell, Tuple(pairs[1:3, k])), k)
    end
    blocks = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
    for (r, keys) in by_cell
        k_first = first(keys)
        i0, j0 = pairs[4:5, k_first] .+ 1
        already_doubled = spinful && overlap && Tuple(shapes[:, k_first]) == (counts[i0], counts[j0])
        copies = (spinful && overlap && !already_doubled) ? 2 : 1
        order = sort(keys; by=k -> (pairs[5, k], pairs[4, k]))
        lengths = zeros(Int, n)
        previous = (-1, -1)
        for k in order
            i, j = pairs[4:5, k] .+ 1
            (i, j) != previous || error("[ERR_INPUT_FORMAT] Duplicate DeepH atom pair in cell $r")
            previous = (i, j)
            nr, nc = shapes[:, k]
            (nr, nc) == (counts[i] ÷ copies, counts[j] ÷ copies) && nr * nc == bounds[k + 1] - bounds[k] ||
                error("[ERR_INPUT_FORMAT] Invalid DeepH block $k in $path")
            lengths[starts[j]+1:starts[j+1]] .+= nr
        end
        colptr = cumsum(vcat(1, lengths))
        next = copy(colptr)
        rows = Vector{Int}(undef, last(colptr) - 1)
        values = Vector{ComplexF64}(undef, length(rows))
        for k in order
            i, j = pairs[4:5, k] .+ 1
            nr, nc = shapes[:, k]
            for spin in 0:copies-1, b in 1:nc
                col = starts[j] + spin * nc + b
                for a in 1:nr
                    q = next[col]
                    rows[q] = starts[i] + spin * nr + a
                    values[q] = entries_1d[bounds[k] + (a - 1) * nc + b]
                    next[col] += 1
                end
            end
        end
        blocks[collect(r)] = dropzeros!(SparseMatrixCSC(n, n, colptr, rows, values))
    end
    return blocks
end

function v1_blocks(path, orbital_counts, spinful; overlap=false)
    pairs, bounds, shapes, entries = h5open(path, "r") do f
        Tuple(read(f[key]) for key in ("atom_pairs", "chunk_boundaries", "chunk_shapes", "entries"))
    end
    return _assemble_v1_sparse_blocks(pairs, bounds, shapes, entries, orbital_counts, spinful; overlap, path)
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
    return Tuple(_assemble_v1_sparse_blocks(pairs, bounds, shapes, c, orbital_counts, spinful; overlap=true, path=path) for c in comps)
end

function deeph_v1_inputs(pre)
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
    if any(f -> startswith(f, "hamiltonian") && endswith(f, ".h5") && occursin("_part", f), readdir(pre))
        error("[ERR_INPUT_FORMAT] Split DeepH H(R) shards (split_hkb) must be merged before Wannierization")
    end
    hfile = isfile(joinpath(pre, "hamiltonian_pred.h5")) ? "hamiltonian_pred.h5" : "hamiltonian.h5"
    H = v1_blocks(joinpath(pre, hfile), orbitals, spinful)
    orthogonal_basis = get(info, "orthogonal_basis", false)
    S = orthogonal_basis ? Dict([0, 0, 0] => spdiagm(0 => ones(ComplexF64, sum(counts)))) : v1_blocks(joinpath(pre, "overlap.h5"), orbitals, spinful; overlap=true)
    pos_file = joinpath(pre, "position_matrix.h5")
    R_pos = isfile(pos_file) ? v1_position_blocks(pos_file, orbitals, spinful) : nothing
    return (; fermi_energy_eV=get(info, "fermi_energy_eV", get(info, "fermi_level", nothing)),
            orthogonal_basis, spinful, counts, n=sum(counts), H, S, B=Matrix(B), pos, R_pos)
end
