"""Exact Primitive-Cell Unfolding & Strict Translational Symmetry Verification (Lever 5a).

Provides:
  1. Automatic detection of candidate subcell translation vectors `T_a` from atomic
     positions, species, and orbital counts, with exact integer Hermite Normal Form (HNF)
     extraction of the primitive lattice `A_pc` and integer supercell matrix `M`
     (`A_sc = A_pc * M`, `N_cells = |det(M)|`).
  2. Strict, explicit verification of translational invariance of BOTH real-space
     Hamiltonian `H(R)` and overlap `S(R)` across all `N_cells` subcell images
     (including missing zero blocks, onsite shifts, bond perturbations, strain gradients,
     and numerical noise).
  3. Hard refusal (`:translational_symmetry_broken`) whenever ANY defect, vacancy,
     substitutional impurity, strain gradient, moire twist, or matrix perturbation breaks
     translational symmetry -- never manufacturing artificial compression.
  4. Exact primitive-cell real-space collapse `(H_pc(R_p), S_pc(R_p))` and Bloch matrices
     `(H_pc(k_p), S_pc(k_p))` with exact atom-mapping phase factors and normalization.
  5. Exact Ku / Popescu-Zunger / Lee-Ozaki band unfolding spectral weights `W_n(k_p)` in
     the non-orthogonal atomic-orbital S-metric (supporting both exact S-metric orthogonal
     projector `:projector` and Ku trace `:ku_trace`), satisfying `0 <= W_n(k_p) <= 1` and
     the exact sum rule `sum_n W_n(k_p) = n_ao_pc`.
"""
module PrimitiveUnfold

using LinearAlgebra
using SparseArrays

include(joinpath(@__DIR__, "deeph_pack_detect.jl"))
using JSON
using HDF5

export StructureMeta, SymmetryReport, PrimitiveModel,
       load_deeph_pack_system,
       assemble_bloch, apply_bloch_S,
       detect_geometric_translations,
       extract_primitive_lattice_hnf,
       map_atoms_to_primitive,
       verify_matrix_symmetry,
       analyze_translational_symmetry,
       collapse_to_primitive,
       fold_kpoint,
       folded_G_vectors,
       unfolding_projector,
       unfold_spectral_weights,
       spectral_function

"""Atomic structure & basis metadata for a supercell or primitive cell."""
struct StructureMeta
    lattice::Matrix{Float64}             # 3x3 columns = direct lattice vectors (Angstrom)
    B::Matrix{Float64}                   # 3x3 columns = reciprocal lattice vectors (2pi * inv(A)')
    elements::Vector{String}             # length n_atoms
    positions::Matrix{Float64}           # 3 x n_atoms Cartesian (Angstrom)
    frac_coords::Matrix{Float64}         # 3 x n_atoms fractional (A^-1 * positions)
    counts::Vector{Int}                  # AO count per atom (spin-doubled if spinful)
    orbital_l::Vector{Vector{Int}}       # angular momentum l per orbital on each atom (length counts[i])
    spinful::Bool
    orthogonal_basis::Bool
    fermi_energy_eV::Union{Nothing,Float64}
    occupation::Union{Nothing,Float64}
end

"""Construct `StructureMeta` from direct lattice, species, Cartesian positions, and orbital counts."""
function StructureMeta(
    lattice::AbstractMatrix{<:Real},
    elements::AbstractVector{<:AbstractString},
    positions::AbstractMatrix{<:Real},
    counts::AbstractVector{<:Integer};
    orbital_l::Union{Nothing,Vector{Vector{Int}}}=nothing,
    spinful::Bool=false,
    orthogonal_basis::Bool=false,
    fermi_energy_eV::Union{Nothing,Float64}=nothing,
    occupation::Union{Nothing,Float64}=nothing,
)
    A = Matrix{Float64}(lattice)
    size(A) == (3, 3) || throw(ArgumentError("lattice must be 3x3"))
    nat = length(elements)
    size(positions) == (3, nat) || throw(ArgumentError("positions must be 3 x n_atoms"))
    length(counts) == nat || throw(ArgumentError("counts length must match n_atoms"))
    B = Matrix{Float64}(2π * inv(A)')
    frac = A \ Matrix{Float64}(positions)
    orb_l = if isnothing(orbital_l)
        [zeros(Int, Int(c)) for c in counts]
    else
        length(orbital_l) == nat || throw(ArgumentError("orbital_l length must match n_atoms"))
        orbital_l
    end
    return StructureMeta(
        A, B, String.(elements), Matrix{Float64}(positions), frac,
        Int.(counts), orb_l, spinful, orthogonal_basis,
        fermi_energy_eV, occupation,
    )
end

"""Detailed translational-symmetry audit report."""
struct SymmetryReport
    is_pristine::Bool
    status::Symbol                       # :pristine_supercell | :already_primitive | :translational_symmetry_broken
    reason::String
    n_cells::Int
    M::Matrix{Int}                       # 3x3 integer supercell matrix A_sc = A_pc * M
    A_pc::Matrix{Float64}
    B_pc::Matrix{Float64}
    n_atoms_pc::Int
    n_ao_pc::Int
    p_of_atom::Vector{Int}
    L_of_atom::Matrix{Int}               # 3 x n_atoms integer primitive cell indices
    rep_atoms::Vector{Int}
    max_pos_err_A::Float64
    max_H_err_eV::Float64
    rms_H_err_eV::Float64
    max_H_block_frob_eV::Float64
    max_S_err::Float64
    rms_S_err::Float64
    max_S_block_frob::Float64
    tol_pos_A::Float64
    tol_H_eV::Float64
    tol_S::Float64
    H_pc::Union{Nothing,Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}}
    S_pc::Union{Nothing,Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}}
end

"""Exact primitive-cell tight-binding / AO model obtained by verified collapse."""
struct PrimitiveModel
    meta_pc::StructureMeta
    meta_sc::StructureMeta
    M::Matrix{Int}
    n_cells::Int
    p_of_atom::Vector{Int}
    L_of_atom::Matrix{Int}
    rep_atoms::Vector{Int}
    H_pc::Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}
    S_pc::Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}
    report::SymmetryReport
end

# ---------------------------------------------------------------------------
# DeepH-pack I/O (self-contained, identical layout to workflow/deeph_v1.jl)
# ---------------------------------------------------------------------------

function _assemble_v1_h5(path::AbstractString, orbitals::Vector{Int}, spinful::Bool; overlap::Bool=false)
    counts = orbitals .* (1 + Int(spinful))
    starts = cumsum(vcat(0, counts))
    n = last(starts)
    h5open(path, "r") do f
        pairs = read(f["atom_pairs"])
        bounds = read(f["chunk_boundaries"])
        shapes = read(f["chunk_shapes"])
        entries = read(f["entries"])
        size(pairs, 1) == 5 && length(bounds) == size(pairs, 2) + 1 && size(shapes) == (2, size(pairs, 2)) ||
            error("Invalid DeepH-pack index in $path")
        by_cell = Dict{NTuple{3,Int},Vector{Int}}()
        @inbounds for k in axes(pairs, 2)
            push!(get!(Vector{Int}, by_cell, (Int(pairs[1, k]), Int(pairs[2, k]), Int(pairs[3, k]))), k)
        end
        out = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
        for (r, keys) in by_cell
            k0 = first(keys)
            i0, j0 = Int(pairs[4, k0]) + 1, Int(pairs[5, k0]) + 1
            already_doubled = spinful && overlap && shapes[1, k0] == counts[i0] && shapes[2, k0] == counts[j0]
            copies = (spinful && overlap && !already_doubled) ? 2 : 1
            order = sort(keys; by=k -> (pairs[5, k], pairs[4, k]))
            lengths = zeros(Int, n)
            @inbounds for k in order
                i, j = Int(pairs[4, k]) + 1, Int(pairs[5, k]) + 1
                nr, nc = Int(shapes[1, k]), Int(shapes[2, k])
                (nr, nc) == (counts[i] ÷ copies, counts[j] ÷ copies) ||
                    error("Invalid block shape in $path at block $k")
                for c in (starts[j] + 1):starts[j + 1]
                    lengths[c] += nr
                end
            end
            colptr = Vector{Int}(undef, n + 1)
            colptr[1] = 1
            @inbounds for c in 1:n
                colptr[c + 1] = colptr[c] + lengths[c]
            end
            nnz_cell = colptr[end] - 1
            next = copy(colptr)
            rows = Vector{Int}(undef, nnz_cell)
            vals = Vector{ComplexF64}(undef, nnz_cell)
            @inbounds for k in order
                i, j = Int(pairs[4, k]) + 1, Int(pairs[5, k]) + 1
                nr, nc = Int(shapes[1, k]), Int(shapes[2, k])
                si, sj, bk = starts[i], starts[j], Int(bounds[k])
                for spin in 0:(copies - 1)
                    col_base = sj + spin * nc
                    row_base = si + spin * nr
                    for b in 1:nc
                        col = col_base + b
                        q = next[col]
                        for a in 1:nr
                            rows[q] = row_base + a
                            vals[q] = ComplexF64(entries[bk + (a - 1) * nc + b])
                            q += 1
                        end
                        next[col] = q
                    end
                end
            end
            out[collect(r)] = dropzeros!(SparseMatrixCSC(n, n, colptr, rows, vals))
        end
        return out
    end
end

"""
    load_deeph_pack_system(pre::AbstractString) -> (meta::StructureMeta, H_R, S_R)

Load a DeepH-pack directory (`POSCAR`, `info.json`, `hamiltonian_pred.h5` or `hamiltonian.h5`,
and `overlap.h5`) into `(StructureMeta, H_R, S_R)`.
"""
function load_structure_meta(pre::AbstractString)
    info = JSON.parsefile(joinpath(pre, "info.json"))
    lines = readlines(joinpath(pre, "POSCAR"))
    scale = only(parse.(Float64, split(lines[2])))
    xyz(line) = parse.(Float64, split(line)[1:3])
    lattice = hcat(xyz.(lines[3:5])...)
    scale = scale < 0 ? cbrt(-scale / abs(det(lattice))) : scale
    lattice .*= scale

    el_names = String.(split(lines[6]))
    amounts = parse.(Int, split(lines[7]))
    length(el_names) == length(amounts) || error("POSCAR element/count mismatch in $pre")
    elements = String[]
    orbitals = Int[]
    orbital_l_nospin = Vector{Int}[]
    for (el, m) in zip(el_names, amounts)
        ls = Int.(info["elements_orbital_map"][el])
        l_expanded = Int[]
        for l in ls
            append!(l_expanded, fill(l, 2l + 1))
        end
        for _ in 1:m
            push!(elements, el)
            push!(orbitals, length(l_expanded))
            push!(orbital_l_nospin, copy(l_expanded))
        end
    end
    nat = length(elements)
    nat == Int(info["atoms_quantity"]) && sum(orbitals) == Int(info["orbits_quantity"]) ||
        error("POSCAR and info.json disagree in $pre")

    mode = startswith(lowercase(strip(lines[8])), "s") ? 9 : 8
    coords = hcat(xyz.(lines[mode+1:mode+nat])...)
    positions = startswith(lowercase(strip(lines[mode])), "d") ? lattice * coords : scale * coords
    spinful = Bool(get(info, "spinful", false))
    counts = orbitals .* (1 + Int(spinful))
    orbital_l = spinful ? [vcat(l, l) for l in orbital_l_nospin] : orbital_l_nospin
    orthogonal_basis = Bool(get(info, "orthogonal_basis", false))
    ef = get(info, "fermi_energy_eV", get(info, "fermi_level", nothing))
    ef_val = isnothing(ef) ? nothing : Float64(ef)
    occ = get(info, "occupation", nothing)
    occ_val = isnothing(occ) ? nothing : Float64(occ)

    return StructureMeta(
        lattice, elements, positions, counts;
        orbital_l=orbital_l, spinful=spinful, orthogonal_basis=orthogonal_basis,
        fermi_energy_eV=ef_val, occupation=occ_val,
    )
end

function load_deeph_pack_system(pre::AbstractString)
    hfile = deeph_hamiltonian_file(pre)
    isnothing(hfile) && error("No hamiltonian(.h5/_pred.h5) found in $pre")
    meta = load_structure_meta(pre)
    orbitals = meta.spinful ? (meta.counts .÷ 2) : meta.counts
    H_R = _assemble_v1_h5(joinpath(pre, hfile), orbitals, meta.spinful; overlap=false)
    S_R = if meta.orthogonal_basis
        Dict([0, 0, 0] => SparseMatrixCSC{ComplexF64,Int}(spdiagm(0 => ones(ComplexF64, sum(meta.counts)))))
    else
        _assemble_v1_h5(joinpath(pre, "overlap.h5"), orbitals, meta.spinful; overlap=true)
    end
    return meta, H_R, S_R
end

# ---------------------------------------------------------------------------
# Bloch assembly (matches AutoWannier convention H(k) = sum_R exp(i 2pi k.R) H_R)
# ---------------------------------------------------------------------------

"""
    assemble_bloch(O_R, k_frac; hermitize=true, dense=false)

Assemble Bloch matrix `O(k) = sum_R exp(i 2pi k_frac . R) O_R`.
"""
function assemble_bloch(
    O_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    k_frac::AbstractVector{<:Real};
    hermitize::Bool=true,
    dense::Bool=false,
)
    first_mat = first(values(O_R))
    n = size(first_mat, 1)
    if dense
        M = zeros(ComplexF64, n, n)
        @inbounds for (r, v) in O_R
            ph = cis(2π * (k_frac[1] * r[1] + k_frac[2] * r[2] + k_frac[3] * r[3]))
            if v isa SparseMatrixCSC
                rows = rowvals(v); vals = nonzeros(v)
                for col in 1:n, idx in nzrange(v, col)
                    M[rows[idx], col] += ComplexF64(vals[idx]) * ph
                end
            else
                M .+= ph .* v
            end
        end
        return hermitize ? Matrix{ComplexF64}(0.5 .* (M .+ M')) : M
    else
        acc = spzeros(ComplexF64, n, n)
        for (r, v) in O_R
            ph = cis(2π * (k_frac[1] * r[1] + k_frac[2] * r[2] + k_frac[3] * r[3]))
            acc = acc + ph * SparseMatrixCSC{ComplexF64,Int}(v)
        end
        return hermitize ? SparseMatrixCSC{ComplexF64,Int}(0.5 * (acc + acc')) : acc
    end
end

"""Stream `S(k) * X` directly from `S_R` without assembling `S(k)`."""
function apply_bloch_S(
    S_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    k_frac::AbstractVector{<:Real},
    X::AbstractMatrix{ComplexF64},
)
    Y = zeros(ComplexF64, size(X))
    for (r, v) in S_R
        ph = cis(2π * (k_frac[1] * r[1] + k_frac[2] * r[2] + k_frac[3] * r[3]))
        mul!(Y, v, X, 0.5 * ph, one(ComplexF64))
        mul!(Y, adjoint(v), X, 0.5 * conj(ph), one(ComplexF64))
    end
    return Y
end

# ---------------------------------------------------------------------------
# Geometric translation detection & exact integer HNF primitive extraction
# ---------------------------------------------------------------------------

@inline function _min_image_cart(A::Matrix{Float64}, df::AbstractVector{Float64})
    d = df .- round.(df)
    return A * d
end

@inline function _min_image_dist(A::Matrix{Float64}, f1::AbstractVector{Float64}, f2::AbstractVector{Float64})
    return norm(_min_image_cart(A, f1 .- f2))
end

"""
    detect_geometric_translations(meta::StructureMeta; tol_pos=1e-4)

Find all fractional subcell translations `t in [0, 1)^3` that map EVERY atom `I`
to a unique atom `J` of identical element and orbital count within Cartesian
distance `tol_pos` (Angstrom). Returns `(translations, max_pos_err_A, is_closed_group)`.
"""
struct _PeriodicGrid
    nb1::Int
    nb2::Int
    nb3::Int
    inv_b_norm::NTuple{3,Float64}
    bins::Vector{Vector{Int}}
end

function _build_periodic_grid(A::Matrix{Float64}, frac::Matrix{Float64}, idxs::AbstractVector{Int}; h_bin::Float64=1.5)
    B = Matrix{Float64}(2π * inv(A)')
    ibn = (norm(@view(B[:, 1])) / (2π), norm(@view(B[:, 2])) / (2π), norm(@view(B[:, 3])) / (2π))
    L1 = norm(@view(A[:, 1])); L2 = norm(@view(A[:, 2])); L3 = norm(@view(A[:, 3]))
    nb1 = clamp(floor(Int, L1 / max(h_bin, 0.5)), 1, 48)
    nb2 = clamp(floor(Int, L2 / max(h_bin, 0.5)), 1, 48)
    nb3 = clamp(floor(Int, L3 / max(h_bin, 0.5)), 1, 48)
    bins = [Int[] for _ in 1:(nb1 * nb2 * nb3)]
    @inbounds for (pos, ia) in enumerate(idxs)
        f1 = mod(frac[1, ia], 1.0); f2 = mod(frac[2, ia], 1.0); f3 = mod(frac[3, ia], 1.0)
        b1 = clamp(floor(Int, f1 * nb1) + 1, 1, nb1)
        b2 = clamp(floor(Int, f2 * nb2) + 1, 1, nb2)
        b3 = clamp(floor(Int, f3 * nb3) + 1, 1, nb3)
        push!(bins[((b3 - 1) * nb2 + (b2 - 1)) * nb1 + b1], pos)
    end
    return _PeriodicGrid(nb1, nb2, nb3, ibn, bins)
end

@inline function _min_image_dist_scalar(A::Matrix{Float64}, f1x::Float64, f1y::Float64, f1z::Float64,
                                        f2x::Float64, f2y::Float64, f2z::Float64)::Float64
    df1 = f1x - f2x; df1 -= round(df1)
    df2 = f1y - f2y; df2 -= round(df2)
    df3 = f1z - f2z; df3 -= round(df3)
    @inbounds begin
        dx = A[1, 1] * df1 + A[1, 2] * df2 + A[1, 3] * df3
        dy = A[2, 1] * df1 + A[2, 2] * df2 + A[2, 3] * df3
        dz = A[3, 1] * df1 + A[3, 2] * df2 + A[3, 3] * df3
    end
    return sqrt(dx * dx + dy * dy + dz * dz)
end

function _find_nearest_in_grid(A::Matrix{Float64}, frac::Matrix{Float64}, idxs::AbstractVector{Int},
                               grid::_PeriodicGrid, fx::Float64, fy::Float64, fz::Float64, tol::Float64)
    f1 = mod(fx, 1.0); f2 = mod(fy, 1.0); f3 = mod(fz, 1.0)
    nb1, nb2, nb3 = grid.nb1, grid.nb2, grid.nb3
    c1 = clamp(floor(Int, f1 * nb1) + 1, 1, nb1)
    c2 = clamp(floor(Int, f2 * nb2) + 1, 1, nb2)
    c3 = clamp(floor(Int, f3 * nb3) + 1, 1, nb3)
    r1 = min(nb1 ÷ 2, ceil(Int, tol * grid.inv_b_norm[1] * nb1) + 1)
    r2 = min(nb2 ÷ 2, ceil(Int, tol * grid.inv_b_norm[2] * nb2) + 1)
    r3 = min(nb3 ÷ 2, ceil(Int, tol * grid.inv_b_norm[3] * nb3) + 1)
    best_d = Inf
    best_pos = 0
    @inbounds for d3 in -r3:r3
        b3 = mod1(c3 + d3, nb3)
        o3 = (b3 - 1) * nb2
        for d2 in -r2:r2
            b2 = mod1(c2 + d2, nb2)
            o2 = (o3 + (b2 - 1)) * nb1
            for d1 in -r1:r1
                b1 = mod1(c1 + d1, nb1)
                bucket = grid.bins[o2 + b1]
                for pos in bucket
                    ib = idxs[pos]
                    d = _min_image_dist_scalar(A, f1, f2, f3, frac[1, ib], frac[2, ib], frac[3, ib])
                    if d < best_d
                        best_d = d
                        best_pos = pos
                    end
                end
            end
        end
    end
    return best_pos, best_d
end

function _has_point_in_grid(A::Matrix{Float64}, pts::Matrix{Float64}, grid::_PeriodicGrid,
                            fx::Float64, fy::Float64, fz::Float64, tol::Float64)::Bool
    f1 = mod(fx, 1.0); f2 = mod(fy, 1.0); f3 = mod(fz, 1.0)
    nb1, nb2, nb3 = grid.nb1, grid.nb2, grid.nb3
    c1 = clamp(floor(Int, f1 * nb1) + 1, 1, nb1)
    c2 = clamp(floor(Int, f2 * nb2) + 1, 1, nb2)
    c3 = clamp(floor(Int, f3 * nb3) + 1, 1, nb3)
    r1 = min(nb1 ÷ 2, ceil(Int, tol * grid.inv_b_norm[1] * nb1) + 1)
    r2 = min(nb2 ÷ 2, ceil(Int, tol * grid.inv_b_norm[2] * nb2) + 1)
    r3 = min(nb3 ÷ 2, ceil(Int, tol * grid.inv_b_norm[3] * nb3) + 1)
    @inbounds for d3 in -r3:r3
        b3 = mod1(c3 + d3, nb3); o3 = (b3 - 1) * nb2
        for d2 in -r2:r2
            b2 = mod1(c2 + d2, nb2); o2 = (o3 + (b2 - 1)) * nb1
            for d1 in -r1:r1
                b1 = mod1(c1 + d1, nb1)
                for idx in grid.bins[o2 + b1]
                    if _min_image_dist_scalar(A, f1, f2, f3, pts[1, idx], pts[2, idx], pts[3, idx]) <= tol
                        return true
                    end
                end
            end
        end
    end
    return false
end

function _generate_closed_subgroup(A::Matrix{Float64}, gens::Vector{Vector{Float64}}, tol::Float64, max_order::Int)
    L1 = norm(@view(A[:, 1])); L2 = norm(@view(A[:, 2])); L3 = norm(@view(A[:, 3]))
    cb1 = clamp(floor(Int, L1 / max(1.0, 2.0 * tol)), 1, 64)
    cb2 = clamp(floor(Int, L2 / max(1.0, 2.0 * tol)), 1, 64)
    cb3 = clamp(floor(Int, L3 / max(1.0, 2.0 * tol)), 1, 64)
    bins = Dict{NTuple{3,Int},Vector{Int}}()
    group = Vector{Float64}[]
    function _try_add!(tx::Float64, ty::Float64, tz::Float64)::Bool
        tx = mod(tx, 1.0); ty = mod(ty, 1.0); tz = mod(tz, 1.0)
        (abs(tx) < 1e-12 || abs(tx - 1.0) < 1e-12) && (tx = 0.0)
        (abs(ty) < 1e-12 || abs(ty - 1.0) < 1e-12) && (ty = 0.0)
        (abs(tz) < 1e-12 || abs(tz - 1.0) < 1e-12) && (tz = 0.0)
        q1 = clamp(floor(Int, tx * cb1) + 1, 1, cb1)
        q2 = clamp(floor(Int, ty * cb2) + 1, 1, cb2)
        q3 = clamp(floor(Int, tz * cb3) + 1, 1, cb3)
        for d3 in -1:1, d2 in -1:1, d1 in -1:1
            bk = (mod1(q1 + d1, cb1), mod1(q2 + d2, cb2), mod1(q3 + d3, cb3))
            haskey(bins, bk) || continue
            for ci in bins[bk]
                tc = group[ci]
                _min_image_dist_scalar(A, tx, ty, tz, tc[1], tc[2], tc[3]) <= tol && return false
            end
        end
        push!(group, [tx, ty, tz])
        push!(get!(Vector{Int}, bins, (q1, q2, q3)), length(group))
        return true
    end
    _try_add!(0.0, 0.0, 0.0)
    nz_gens = Vector{Float64}[]
    for g in gens
        _min_image_dist_scalar(A, g[1], g[2], g[3], 0.0, 0.0, 0.0) <= tol && continue
        push!(nz_gens, g)
        _try_add!(g[1], g[2], g[3])
    end
    isempty(nz_gens) && return group
    # BFS closure under the accepted generators (bounded by max_order)
    head = 1
    while head <= length(group) && length(group) <= max_order
        cur = group[head]; head += 1
        for g in nz_gens
            _try_add!(cur[1] + g[1], cur[2] + g[2], cur[3] + g[3])
            length(group) > max_order && return gens
        end
    end
    return length(group) <= max_order ? group : gens
end

function _verify_translation_closure(A::Matrix{Float64}, cands::Vector{Vector{Float64}}, tol::Float64)::Bool
    nc = length(cands)
    nc <= 1 && return true
    pts = hcat(cands...)
    grid = _build_periodic_grid(A, pts, collect(1:nc); h_bin=max(1.5, 4.0 * tol))
    if nc <= 128
        @inbounds for i in 1:nc, j in i:nc
            _has_point_in_grid(A, pts, grid, pts[1, i] + pts[1, j], pts[2, i] + pts[2, j], pts[3, i] + pts[3, j], tol) || return false
        end
        return true
    end
    # Large translation group (e.g. N_cells=5184): verify O(N_cells) via HNF determinant & generator closure
    try
        _, M = extract_primitive_lattice_hnf(A, cands)
        abs(round(Int, det(Float64.(M)))) == nc || return false
        F_pc = inv(Float64.(M))
        gens = [mod.(F_pc[:, d], 1.0) for d in 1:3]
        @inbounds for g in gens
            _has_point_in_grid(A, pts, grid, g[1], g[2], g[3], tol) || return false
            for i in 1:nc
                _has_point_in_grid(A, pts, grid, pts[1, i] + g[1], pts[2, i] + g[2], pts[3, i] + g[3], tol) || return false
            end
        end
        return true
    catch
        return false
    end
end

function detect_geometric_translations(meta::StructureMeta; tol_pos::Float64=1e-4)
    nat = length(meta.elements)
    nat == 0 && return [zeros(3)], 0.0, true
    A = meta.lattice
    frac = mod.(meta.frac_coords, 1.0)

    species_groups = Dict{Tuple{String,Int},Vector{Int}}()
    for i in 1:nat
        push!(get!(Vector{Int}, species_groups, (meta.elements[i], meta.counts[i])), i)
    end
    grids = Dict{Tuple{String,Int},_PeriodicGrid}()
    for (k, idxs) in species_groups
        grids[k] = _build_periodic_grid(A, frac, idxs; h_bin=max(1.5, 4.0 * tol_pos))
    end

    anchor_key = argmin(k -> length(species_groups[k]), collect(keys(species_groups)))
    anchor_atoms = species_groups[anchor_key]
    i0 = anchor_atoms[1]

    translations = Vector{Float64}[]
    max_err_overall = 0.0
    t_grid_bins = Dict{NTuple{3,Int},Vector{Int}}()
    B_inv = (norm(@view((2π * inv(A)')[:, 1])) / (2π),
             norm(@view((2π * inv(A)')[:, 2])) / (2π),
             norm(@view((2π * inv(A)')[:, 3])) / (2π))

    cand_j0s = if length(anchor_atoms) > 64
        dists = [_min_image_dist_scalar(A, frac[1, j], frac[2, j], frac[3, j], frac[1, i0], frac[2, i0], frac[3, i0]) for j in anchor_atoms]
        anchor_atoms[partialsortperm(dists, 1:64)]
    else
        anchor_atoms
    end
    for j0 in cand_j0s
        tx = mod(frac[1, j0] - frac[1, i0], 1.0)
        ty = mod(frac[2, j0] - frac[2, i0], 1.0)
        tz = mod(frac[3, j0] - frac[3, i0], 1.0)
        (abs(tx) < 1e-12 || abs(tx - 1.0) < 1e-12) && (tx = 0.0)
        (abs(ty) < 1e-12 || abs(ty - 1.0) < 1e-12) && (ty = 0.0)
        (abs(tz) < 1e-12 || abs(tz - 1.0) < 1e-12) && (tz = 0.0)

        valid = true
        t_max_err = 0.0
        for (k, idxs) in species_groups
            m = length(idxs)
            g = grids[k]
            used = falses(m)
            @inbounds for a in 1:m
                ia = idxs[a]
                best_b, best_d = _find_nearest_in_grid(A, frac, idxs, g,
                    frac[1, ia] + tx, frac[2, ia] + ty, frac[3, ia] + tz, tol_pos)
                if best_d > tol_pos || best_b == 0 || used[best_b]
                    valid = false
                    break
                end
                used[best_b] = true
                best_d > t_max_err && (t_max_err = best_d)
            end
            valid || break
        end

        if valid
            is_dup = false
            for t_old in translations
                if _min_image_dist_scalar(A, tx, ty, tz, t_old[1], t_old[2], t_old[3]) <= tol_pos
                    is_dup = true
                    break
                end
            end
            if !is_dup
                push!(translations, [tx, ty, tz])
                max_err_overall = max(max_err_overall, t_max_err)
            end
        end
    end

    isempty(translations) && push!(translations, zeros(3))
    if length(anchor_atoms) > 64 && length(translations) > 1
        translations = _generate_closed_subgroup(A, translations, max(2 * tol_pos, 1e-3), length(anchor_atoms))
    end
    is_closed = _verify_translation_closure(A, translations, 2 * tol_pos + 1e-12)
    return translations, max_err_overall, is_closed
end

"""Column Hermite Normal Form of a 3 x m integer matrix over BigInt, returning 3x3 lower-triangular H with H[i,i] > 0."""
function _column_hnf_3x(K::Matrix{BigInt})
    A = copy(K)
    m = size(A, 2)
    for r in 1:3
        while true
            pivot_c = 0
            pivot_v = BigInt(0)
            for c in r:m
                v = abs(A[r, c])
                if v > 0 && (pivot_c == 0 || v < pivot_v)
                    pivot_c = c
                    pivot_v = v
                end
            end
            pivot_c != 0 || error("Singular translation lattice in HNF")
            if pivot_c != r
                A[:, r], A[:, pivot_c] = A[:, pivot_c], A[:, r]
            end
            if A[r, r] < 0
                A[:, r] .= .-A[:, r]
            end
            any_nonzero = false
            for c in (r + 1):m
                if A[r, c] != 0
                    q = fld(A[r, c], A[r, r])
                    A[:, c] .-= q .* A[:, r]
                    if A[r, c] != 0
                        any_nonzero = true
                    end
                end
            end
            any_nonzero || break
        end
        for c in 1:(r - 1)
            q = fld(A[r, c], A[r, r])
            A[:, c] .-= q .* A[:, r]
        end
    end
    return A[:, 1:3]
end

"""
    extract_primitive_lattice_hnf(A_sc::Matrix{Float64}, translations::Vector{Vector{Float64}}; frac_tol=1e-3)

Given a closed translation group `translations` of order `N_cells`, compute the exact
primitive lattice `A_pc` and integer supercell matrix `M` satisfying `A_sc = A_pc * M`
and `|det(M)| == N_cells`.
"""
function extract_primitive_lattice_hnf(
    A_sc::Matrix{Float64},
    translations::Vector{Vector{Float64}};
    frac_tol::Float64=1e-3,
)
    n_cells = length(translations)
    if n_cells <= 1
        return copy(A_sc), Matrix{Int}(I, 3, 3)
    end
    D = BigInt(n_cells)
    cols = Matrix{BigInt}(undef, 3, 3 + n_cells)
    cols[:, 1:3] .= BigInt(0)
    for d in 1:3
        cols[d, d] = D
    end
    for (idx, t) in enumerate(translations)
        for d in 1:3
            scaled = t[d] * n_cells
            r = round(Int, scaled)
            abs(scaled - r) <= frac_tol * max(1, n_cells) ||
                error("Non-rational subcell translation $t for N_cells=$n_cells")
            cols[d, 3 + idx] = BigInt(r)
        end
    end
    H_big = _column_hnf_3x(cols)
    F_pc = Float64.(H_big) ./ Float64(n_cells)
    M_float = inv(F_pc)
    M = round.(Int, M_float)
    maximum(abs.(M_float .- M)) < 1e-6 || error("Non-integer supercell matrix M=$M_float")
    abs(round(Int, det(Float64.(M)))) == n_cells ||
        error("HNF determinant $(abs(round(Int, det(Float64.(M))))) != N_cells=$n_cells")
    if det(Float64.(M)) < 0
        F_pc[:, 1] .*= -1
        M[1, :] .*= -1
    end
    A_pc = A_sc * F_pc
    return A_pc, M
end

"""
    map_atoms_to_primitive(meta::StructureMeta, A_pc::Matrix{Float64}, M::Matrix{Int}; tol_pos=1e-4)

Map every supercell atom `I` to `(p_of_atom[I], L_of_atom[:, I])` where `p in 1:n_atoms_pc`
and `L in Z^3` satisfies `r_I = r_rep[p] + A_pc * L` within `tol_pos`.
"""
function map_atoms_to_primitive(
    meta::StructureMeta,
    A_pc::Matrix{Float64},
    M::Matrix{Int};
    tol_pos::Float64=1e-4,
)
    nat = length(meta.elements)
    n_cells = abs(round(Int, det(Float64.(M))))
    f_pc = Float64.(M) * meta.frac_coords   # 3 x nat

    rep_atoms = Int[]
    p_of_atom = zeros(Int, nat)
    L_of_atom = zeros(Int, 3, nat)
    max_err = 0.0

    for i in 1:nat
        matched_p = 0
        for (p, r_idx) in enumerate(rep_atoms)
            meta.elements[i] == meta.elements[r_idx] && meta.counts[i] == meta.counts[r_idx] || continue
            df = f_pc[:, i] .- f_pc[:, r_idx]
            L_cand = round.(Int, df)
            err = norm(A_pc * (df .- L_cand))
            if err <= tol_pos
                matched_p = p
                p_of_atom[i] = p
                L_of_atom[:, i] .= L_cand
                max_err = max(max_err, err)
                break
            end
        end
        if matched_p == 0
            push!(rep_atoms, i)
            p_of_atom[i] = length(rep_atoms)
            L_of_atom[:, i] .= 0
        end
    end

    orbit_counts = zeros(Int, length(rep_atoms))
    for i in 1:nat
        orbit_counts[p_of_atom[i]] += 1
    end
    all_complete = all(==(n_cells), orbit_counts)
    return p_of_atom, L_of_atom, rep_atoms, max_err, all_complete
end

# ---------------------------------------------------------------------------
# Strict O(nnz) matrix translational invariance verification & primitive collapse
# ---------------------------------------------------------------------------

function _extract_atom_blocks(
    O_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    counts::Vector{Int},
)
    nat = length(counts)
    starts = cumsum(vcat(0, counts))
    n = last(starts)
    atom_of_ao = Vector{Int}(undef, n)
    local_ao = Vector{Int}(undef, n)
    @inbounds for i in 1:nat
        s = starts[i]
        for a in 1:counts[i]
            atom_of_ao[s + a] = i
            local_ao[s + a] = a
        end
    end

    blocks = Dict{Tuple{NTuple{3,Int},Int,Int},Matrix{ComplexF64}}()
    for (r_vec, mat) in O_R
        r = (Int(r_vec[1]), Int(r_vec[2]), Int(r_vec[3]))
        sp = mat isa SparseMatrixCSC ? mat : sparse(mat)
        rows = rowvals(sp)
        vals = nonzeros(sp)
        @inbounds for col in 1:n
            j = atom_of_ao[col]
            lj = local_ao[col]
            for idx in nzrange(sp, col)
                v = ComplexF64(vals[idx])
                v == 0 && continue
                row = rows[idx]
                i = atom_of_ao[row]
                li = local_ao[row]
                key = (r, i, j)
                blk = get!(blocks, key) do
                    zeros(ComplexF64, counts[i], counts[j])
                end
                blk[li, lj] += v
            end
        end
    end
    return blocks
end

"""
    verify_matrix_symmetry(O_R, meta, p_of_atom, L_of_atom, rep_atoms, M; build_primitive=false)

Strictly verify translational invariance of real-space sparse operator `O_R` across ALL
`N_cells = |det(M)|` subcell images, accounting for missing zero blocks.
Returns `(; max_entry_err, rms_entry_err, max_block_frob_err, O_pc)`.
"""
function verify_matrix_symmetry(
    O_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    meta::StructureMeta,
    p_of_atom::Vector{Int},
    L_of_atom::Matrix{Int},
    rep_atoms::Vector{Int},
    M::Matrix{Int};
    build_primitive::Bool=false,
)
    n_cells = abs(round(Int, det(Float64.(M))))
    blocks = _extract_atom_blocks(O_R, meta.counts)

    grouped = Dict{Tuple{Int,Int,NTuple{3,Int}},Vector{Matrix{ComplexF64}}}()
    seen_I = Dict{Tuple{Int,Int,NTuple{3,Int}},Set{Int}}()

    for ((r_sc, i, j), blk) in blocks
        p = p_of_atom[i]
        q = p_of_atom[j]
        rx = M[1, 1] * r_sc[1] + M[1, 2] * r_sc[2] + M[1, 3] * r_sc[3] + L_of_atom[1, j] - L_of_atom[1, i]
        ry = M[2, 1] * r_sc[1] + M[2, 2] * r_sc[2] + M[2, 3] * r_sc[3] + L_of_atom[2, j] - L_of_atom[2, i]
        rz = M[3, 1] * r_sc[1] + M[3, 2] * r_sc[2] + M[3, 3] * r_sc[3] + L_of_atom[3, j] - L_of_atom[3, i]
        pkey = (p, q, (rx, ry, rz))
        iset = get!(Set{Int}, seen_I, pkey)
        i in iset && error("Duplicate image for primitive key $pkey at atom $i")
        push!(iset, i)
        push!(get!(Vector{Matrix{ComplexF64}}, grouped, pkey), blk)
    end

    max_entry_err = 0.0
    max_block_frob_err = 0.0
    sum_sq_err = 0.0
    total_entries = 0

    counts_pc = [meta.counts[r] for r in rep_atoms]
    starts_pc = cumsum(vcat(0, counts_pc))
    n_ao_pc = last(starts_pc)

    pc_by_R = build_primitive ? Dict{NTuple{3,Int},Matrix{ComplexF64}}() : nothing

    for ((p, q, r_pc), blks) in grouped
        nr, nc = size(first(blks))
        k = length(blks)
        mean_blk = zeros(ComplexF64, nr, nc)
        for b in blks
            mean_blk .+= b
        end
        mean_blk ./= n_cells

        has_zero_copy = k < n_cells
        @inbounds for u in 1:nr, v in 1:nc
            rmin = has_zero_copy ? 0.0 : Inf
            rmax = has_zero_copy ? 0.0 : -Inf
            imin = has_zero_copy ? 0.0 : Inf
            imax = has_zero_copy ? 0.0 : -Inf
            for b in blks
                z = b[u, v]
                rz, iz = real(z), imag(z)
                if rz < rmin; rmin = rz; end
                if rz > rmax; rmax = rz; end
                if iz < imin; imin = iz; end
                if iz > imax; imax = iz; end
            end
            span = hypot(rmax - rmin, imax - imin)
            if span > max_entry_err
                exact_max = 0.0
                if has_zero_copy
                    for b in blks
                        d = abs(b[u, v])
                        d > exact_max && (exact_max = d)
                    end
                end
                if k <= 128
                    for a in 1:k
                        za = blks[a][u, v]
                        for b_idx in (a + 1):k
                            d = abs(za - blks[b_idx][u, v])
                            d > exact_max && (exact_max = d)
                        end
                    end
                else
                    exact_max = span
                end
                if exact_max > max_entry_err
                    max_entry_err = exact_max
                end
            end
        end

        for b in blks
            frob = norm(b .- mean_blk)
            frob > max_block_frob_err && (max_block_frob_err = frob)
            sum_sq_err += frob^2
        end
        if has_zero_copy
            frob0 = norm(mean_blk)
            frob0 > max_block_frob_err && (max_block_frob_err = frob0)
            sum_sq_err += (n_cells - k) * frob0^2
        end
        total_entries += n_cells * nr * nc

        if build_primitive
            mat = get!(pc_by_R, r_pc) do
                zeros(ComplexF64, n_ao_pc, n_ao_pc)
            end
            mat[(starts_pc[p] + 1):starts_pc[p + 1], (starts_pc[q] + 1):starts_pc[q + 1]] .= mean_blk
        end
    end

    rms_entry_err = total_entries > 0 ? sqrt(sum_sq_err / total_entries) : 0.0

    O_pc = if build_primitive
        d = Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
        for (r_pc, mat) in pc_by_R
            sp = dropzeros!(sparse(mat))
            nnz(sp) > 0 && (d[collect(r_pc)] = sp)
        end
        d
    else
        nothing
    end

    return (; max_entry_err, rms_entry_err, max_block_frob_err, O_pc)
end

# ---------------------------------------------------------------------------
# Full symmetry analysis & strict primitive collapse
# ---------------------------------------------------------------------------

"""
    analyze_translational_symmetry(meta, H_R, S_R; tol_pos=1e-4, tol_H=1e-5, tol_S=1e-6) -> SymmetryReport

Strictly verify whether `(meta, H_R, S_R)` is an exact periodic supercell of a smaller
primitive cell. Refuses collapse (`is_pristine = false`, `status = :translational_symmetry_broken`)
whenever:
  - Atomic positions/species/orbital counts lack a closed non-trivial Bravais translation group
    (vacancies, substitutional defects, adatoms, moire twists, strain gradients), OR
  - `max ||H_shifted - H||_inf > tol_H`, OR
  - `max ||S_shifted - S||_inf > tol_S`.
"""
function analyze_translational_symmetry(
    meta::StructureMeta,
    H_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    S_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix};
    tol_pos::Float64=1e-4,
    tol_H::Float64=1e-5,
    tol_S::Float64=1e-6,
)
    nat = length(meta.elements)
    n_ao = sum(meta.counts)
    idM = Matrix{Int}(I, 3, 3)

    translations, max_pos_err, is_closed = detect_geometric_translations(meta; tol_pos=tol_pos)
    n_cells = length(translations)

    if !is_closed
        return SymmetryReport(
            false, :translational_symmetry_broken,
            "Candidate geometric translations (count=$n_cells) do not form a closed Bravais subgroup within tol_pos=$tol_pos A.",
            1, idM, copy(meta.lattice), copy(meta.B), nat, n_ao,
            collect(1:nat), zeros(Int, 3, nat), collect(1:nat),
            max_pos_err, NaN, NaN, NaN, NaN, NaN, NaN,
            tol_pos, tol_H, tol_S, nothing, nothing,
        )
    end

    if n_cells <= 1
        el_counts = Dict{String,Int}()
        for e in meta.elements
            el_counts[e] = get(el_counts, e, 0) + 1
        end
        cnts = collect(values(el_counts))
        g = reduce(gcd, cnts)
        status = (nat >= 16 || (length(cnts) > 1 && g == 1 && maximum(cnts) >= 8)) ?
                 :translational_symmetry_broken : :already_primitive
        reason = status == :translational_symmetry_broken ?
            "No non-trivial exact geometric subcell translations found (nat=$nat, species_counts=$el_counts, gcd=$g); likely vacancy, defect, strain, or moire structure." :
            "No non-trivial subcell translations found (N_cells=1); structure is already primitive."
        return SymmetryReport(
            false, status, reason,
            1, idM, copy(meta.lattice), copy(meta.B), nat, n_ao,
            collect(1:nat), zeros(Int, 3, nat), collect(1:nat),
            max_pos_err, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            tol_pos, tol_H, tol_S, nothing, nothing,
        )
    end

    A_pc, M = extract_primitive_lattice_hnf(meta.lattice, translations)
    B_pc = Matrix{Float64}(2π * inv(A_pc)')
    p_of_atom, L_of_atom, rep_atoms, map_err, all_complete =
        map_atoms_to_primitive(meta, A_pc, M; tol_pos=max(tol_pos, max_pos_err + 1e-12))

    if !all_complete
        return SymmetryReport(
            false, :translational_symmetry_broken,
            "Atomic orbits under extracted primitive lattice (N_cells=$n_cells) are incomplete; translational symmetry broken.",
            n_cells, M, A_pc, B_pc, length(rep_atoms), sum(meta.counts[r] for r in rep_atoms),
            p_of_atom, L_of_atom, rep_atoms,
            max(max_pos_err, map_err), NaN, NaN, NaN, NaN, NaN, NaN,
            tol_pos, tol_H, tol_S, nothing, nothing,
        )
    end

    h_chk = verify_matrix_symmetry(H_R, meta, p_of_atom, L_of_atom, rep_atoms, M; build_primitive=true)
    s_chk = verify_matrix_symmetry(S_R, meta, p_of_atom, L_of_atom, rep_atoms, M; build_primitive=true)

    h_ok = h_chk.max_entry_err <= tol_H
    s_ok = s_chk.max_entry_err <= tol_S
    is_pristine = h_ok && s_ok

    n_atoms_pc = length(rep_atoms)
    n_ao_pc = sum(meta.counts[r] for r in rep_atoms)

    if !is_pristine
        reasons = String[]
        !h_ok && push!(reasons, "H(R) translational symmetry broken: max|Delta H|=$(h_chk.max_entry_err) eV > tol_H=$tol_H eV")
        !s_ok && push!(reasons, "S(R) translational symmetry broken: max|Delta S|=$(s_chk.max_entry_err) > tol_S=$tol_S")
        return SymmetryReport(
            false, :translational_symmetry_broken,
            join(reasons, "; "),
            n_cells, M, A_pc, B_pc, n_atoms_pc, n_ao_pc,
            p_of_atom, L_of_atom, rep_atoms,
            max(max_pos_err, map_err),
            h_chk.max_entry_err, h_chk.rms_entry_err, h_chk.max_block_frob_err,
            s_chk.max_entry_err, s_chk.rms_entry_err, s_chk.max_block_frob_err,
            tol_pos, tol_H, tol_S, nothing, nothing,
        )
    end

    return SymmetryReport(
        true, :pristine_supercell,
        "Verified exact periodic supercell: N_cells=$n_cells ($n_atoms_pc atoms, $n_ao_pc AO per primitive cell), max|Delta H|=$(h_chk.max_entry_err) eV, max|Delta S|=$(s_chk.max_entry_err).",
        n_cells, M, A_pc, B_pc, n_atoms_pc, n_ao_pc,
        p_of_atom, L_of_atom, rep_atoms,
        max(max_pos_err, map_err),
        h_chk.max_entry_err, h_chk.rms_entry_err, h_chk.max_block_frob_err,
        s_chk.max_entry_err, s_chk.rms_entry_err, s_chk.max_block_frob_err,
        tol_pos, tol_H, tol_S, h_chk.O_pc, s_chk.O_pc,
    )
end

"""
    collapse_to_primitive(meta, H_R, S_R; tol_pos=1e-4, tol_H=1e-5, tol_S=1e-6) -> PrimitiveModel

Verify exact translational symmetry of geometry, `H(R)`, and `S(R)`, and construct the
exact primitive-cell model `(H_pc, S_pc)`.

STRICT REFUSAL: Throws an `ArgumentError` whenever `!report.is_pristine` (e.g., defects,
vacancies, strain gradients, moire twists, or H/S perturbations). NEVER alters the physical
problem to manufacture artificial compression.
"""
function collapse_to_primitive(
    meta::StructureMeta,
    H_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    S_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix};
    tol_pos::Float64=1e-4,
    tol_H::Float64=1e-5,
    tol_S::Float64=1e-6,
)
    rep = analyze_translational_symmetry(meta, H_R, S_R; tol_pos=tol_pos, tol_H=tol_H, tol_S=tol_S)
    if !rep.is_pristine
        throw(ArgumentError("[REFUSED: $(rep.status)] Primitive collapse refused: $(rep.reason)"))
    end
    els_pc = [meta.elements[r] for r in rep.rep_atoms]
    pos_pc = meta.positions[:, rep.rep_atoms]
    cnt_pc = [meta.counts[r] for r in rep.rep_atoms]
    orbl_pc = [meta.orbital_l[r] for r in rep.rep_atoms]
    occ_pc = isnothing(meta.occupation) ? nothing : meta.occupation / rep.n_cells
    meta_pc = StructureMeta(
        rep.A_pc, els_pc, pos_pc, cnt_pc;
        orbital_l=orbl_pc, spinful=meta.spinful, orthogonal_basis=meta.orthogonal_basis,
        fermi_energy_eV=meta.fermi_energy_eV, occupation=occ_pc,
    )
    return PrimitiveModel(
        meta_pc, meta, rep.M, rep.n_cells,
        rep.p_of_atom, rep.L_of_atom, rep.rep_atoms,
        rep.H_pc, rep.S_pc, rep,
    )
end

# ---------------------------------------------------------------------------
# Folding / Unfolding Kinematics & Non-Orthogonal S-Metric Spectral Weights
# ---------------------------------------------------------------------------

"""Fold primitive fractional k-point `k_p` into supercell fractional coordinates `k_sc = mod(M' * k_p, 1)`."""
function fold_kpoint(M::AbstractMatrix{<:Integer}, k_p::AbstractVector{<:Real})
    k_sc = Float64.(M') * Float64.(k_p)
    return mod.(k_sc, 1.0)
end

"""Enumerate the `N_cells = |det(M)|` reciprocal lattice unfolding shifts `G_r in (M')^-1 Z^3 / Z^3`."""
function folded_G_vectors(M::AbstractMatrix{<:Integer})
    n_cells = abs(round(Int, det(Float64.(M))))
    Mt_inv = inv(Float64.(M'))
    bounds = [sum(abs, M[:, d]) for d in 1:3]
    Gs = Vector{Float64}[]
    for g1 in 0:bounds[1], g2 in 0:bounds[2], g3 in 0:bounds[3]
        g = mod.(Mt_inv * Float64[g1, g2, g3], 1.0)
        for d in 1:3
            (abs(g[d]) < 1e-12 || abs(g[d] - 1.0) < 1e-12) && (g[d] = 0.0)
        end
        if !any(h -> maximum(abs.(mod.(g .- h .+ 0.5, 1.0) .- 0.5)) < 1e-9, Gs)
            push!(Gs, g)
            length(Gs) == n_cells && break
        end
    end
    length(Gs) == n_cells || error("Failed to enumerate all $n_cells folded G vectors")
    return Gs
end

"""
    unfolding_projector(p_of_atom, L_of_atom, counts_sc, counts_pc, n_cells, k_p) -> SparseMatrixCSC

Build the `n_ao_sc x n_ao_pc` isometric folding matrix `P(k_p)`:
    P[(I, m), (p(I), m)] = (1 / sqrt(n_cells)) * exp(i 2pi k_p . L(I))
Works identically for pristine supercells AND vacancy/defect supercells mapped onto the
host primitive lattice (where absent vacancy atoms simply have no rows in `P`).
"""
function unfolding_projector(
    p_of_atom::AbstractVector{<:Integer},
    L_of_atom::AbstractMatrix{<:Integer},
    counts_sc::AbstractVector{<:Integer},
    counts_pc::AbstractVector{<:Integer},
    n_cells::Int,
    k_p::AbstractVector{<:Real},
)
    nat_sc = length(counts_sc)
    starts_sc = cumsum(vcat(0, Int.(counts_sc)))
    starts_pc = cumsum(vcat(0, Int.(counts_pc)))
    n_ao_sc = last(starts_sc)
    n_ao_pc = last(starts_pc)

    inv_sqrt_N = 1.0 / sqrt(Float64(n_cells))
    I_idx = Int[]
    J_idx = Int[]
    V_val = ComplexF64[]
    sizehint!(I_idx, n_ao_sc)
    sizehint!(J_idx, n_ao_sc)
    sizehint!(V_val, n_ao_sc)

    @inbounds for i in 1:nat_sc
        p = p_of_atom[i]
        p <= 0 && continue
        cnt = counts_sc[i]
        cnt == counts_pc[p] || error("Orbital count mismatch between supercell atom $i ($cnt) and primitive sublattice $p ($(counts_pc[p]))")
        ph = inv_sqrt_N * cis(2π * (k_p[1] * L_of_atom[1, i] + k_p[2] * L_of_atom[2, i] + k_p[3] * L_of_atom[3, i]))
        si = starts_sc[i]
        sp = starts_pc[p]
        for m in 1:cnt
            push!(I_idx, si + m)
            push!(J_idx, sp + m)
            push!(V_val, ph)
        end
    end
    return sparse(I_idx, J_idx, V_val, n_ao_sc, n_ao_pc)
end

"""
    unfold_spectral_weights(C_sc, S_sc_k, p_of_atom, L_of_atom, counts_sc, counts_pc, n_cells, k_p;
                            method=:projector, reg=1e-12) -> Vector{Float64}

Compute exact Ku / Popescu-Zunger / Lee-Ozaki band unfolding spectral weights `W_n(k_p)`
for S-orthonormal supercell eigenvectors `C_sc` (`C_sc' * S_sc_k * C_sc = I`) in a
non-orthogonal AO basis:
  - `method = :projector` (default): exact S-metric orthogonal projector onto `span(P(k_p))`:
        W_n(k_p) = V_n' * (P' * S_sc * P)^{-1} * V_n,   V = P' * (S_sc * C_sc)
    Guaranteed `0 <= W_n(k_p) <= 1` and exact sum rule `sum_{n=1}^{n_ao_sc} W_n(k_p) = n_ao_pc`
    for BOTH pristine and vacancy/defect supercells.
  - `method = :ku_trace`: Mulliken/Ku non-orthogonal trace formula:
        W_n(k_p) = Re[ (P' * C_sc)_{:,n}' * (P' * S_sc * C_sc)_{:,n} ]
    Identical to `:projector` on every pristine supercell, and satisfies `sum_G W_n(k_p + G) = 1`
    even with vacancies.
"""
function unfold_spectral_weights(
    C_sc::AbstractMatrix{ComplexF64},
    S_sc_k::AbstractMatrix,
    p_of_atom::AbstractVector{<:Integer},
    L_of_atom::AbstractMatrix{<:Integer},
    counts_sc::AbstractVector{<:Integer},
    counts_pc::AbstractVector{<:Integer},
    n_cells::Int,
    k_p::AbstractVector{<:Real};
    method::Symbol=:projector,
    reg::Float64=1e-12,
)
    P = unfolding_projector(p_of_atom, L_of_atom, counts_sc, counts_pc, n_cells, k_p)
    SC = S_sc_k * C_sc
    V = Matrix{ComplexF64}(P' * SC)
    nb = size(C_sc, 2)
    W = Vector{Float64}(undef, nb)

    if method == :projector
        S_sub = Matrix{ComplexF64}(P' * (S_sc_k * P))
        S_sub_h = Hermitian(0.5 .* (S_sub .+ S_sub'))
        F = eigen(S_sub_h)
        smax = maximum(abs, F.values)
        inv_vals = [v > reg * max(1.0, smax) ? 1.0 / v : 0.0 for v in F.values]
        U = F.vectors' * V
        @inbounds for n in 1:nb
            acc = 0.0
            for j in eachindex(inv_vals)
                acc += inv_vals[j] * abs2(U[j, n])
            end
            W[n] = acc
        end
    elseif method == :ku_trace
        PC = Matrix{ComplexF64}(P' * C_sc)
        @inbounds for n in 1:nb
            W[n] = real(dot(@view(PC[:, n]), @view(V[:, n])))
        end
    else
        throw(ArgumentError("Unknown unfolding method :$method (expected :projector or :ku_trace)"))
    end
    return W
end

"""Convenience overload using `PrimitiveModel` directly."""
function unfold_spectral_weights(
    C_sc::AbstractMatrix{ComplexF64},
    S_sc_k::AbstractMatrix,
    pm::PrimitiveModel,
    k_p::AbstractVector{<:Real};
    method::Symbol=:projector,
)
    return unfold_spectral_weights(
        C_sc, S_sc_k, pm.p_of_atom, pm.L_of_atom,
        pm.meta_sc.counts, pm.meta_pc.counts, pm.n_cells, k_p;
        method=method,
    )
end

"""
    spectral_function(energies, weights, E_grid; eta=0.05) -> Vector{Float64}

Evaluate Lorentzian-broadened unfolded spectral function:
    A(k_p, E) = sum_n W_n(k_p) * (eta / pi) / ((E - E_n)^2 + eta^2).
"""
function spectral_function(
    energies::AbstractVector{<:Real},
    weights::AbstractVector{<:Real},
    E_grid::AbstractVector{<:Real};
    eta::Float64=0.05,
)
    length(energies) == length(weights) || throw(DimensionMismatch("energies and weights must match"))
    eta > 0 || throw(ArgumentError("eta must be positive"))
    A = zeros(Float64, length(E_grid))
    pref = eta / π
    eta2 = eta * eta
    @inbounds for (E_n, w_n) in zip(energies, weights)
        w_n == 0 && continue
        for (idx, E) in enumerate(E_grid)
            d = E - E_n
            A[idx] += w_n * pref / (d * d + eta2)
        end
    end
    return A
end

end # module PrimitiveUnfold
