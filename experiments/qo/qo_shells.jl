# QO projector shell selection for experiment X1:
#   (a) min_valence: per-species first-zeta valence shells (chemically defined valence l,
#       disambiguated against dropped semicore zetas by Lowdin weight in data_pre_virt)
#   (b) pdwf_1..pdwf_3: top-3 sets from workflow/pdwf_shells.jl `select_pdwf_projector_sets`
#       (with exact Kramers-paired spinor extension for noncollinear SOC inputs)
#   (c) min_valence_plus_pdwf1: union of (a) and (b) rank #1
using LinearAlgebra, JSON

struct QOShell
    atom::Int
    species::String
    l::Int
    shell_in_atom::Int
    orbs::Vector{Int}
end

const _SYMBOL_TO_Z = Dict{String,Int}(
    "H"=>1, "He"=>2, "Li"=>3, "Be"=>4, "B"=>5, "C"=>6, "N"=>7, "O"=>8, "F"=>9, "Ne"=>10,
    "Na"=>11, "Mg"=>12, "Al"=>13, "Si"=>14, "P"=>15, "S"=>16, "Cl"=>17, "Ar"=>18,
    "K"=>19, "Ca"=>20, "Sc"=>21, "Ti"=>22, "V"=>23, "Cr"=>24, "Mn"=>25, "Fe"=>26, "Co"=>27, "Ni"=>28, "Cu"=>29, "Zn"=>30,
    "Ga"=>31, "Ge"=>32, "As"=>33, "Se"=>34, "Br"=>35, "Kr"=>36,
    "Rb"=>37, "Sr"=>38, "Y"=>39, "Zr"=>40, "Nb"=>41, "Mo"=>42, "Tc"=>43, "Ru"=>44, "Rh"=>45, "Pd"=>46, "Ag"=>47, "Cd"=>48,
    "In"=>49, "Sn"=>50, "Sb"=>51, "Te"=>52, "I"=>53, "Xe"=>54,
    "Cs"=>55, "Ba"=>56, "La"=>57, "Ce"=>58, "Pr"=>59, "Nd"=>60, "Pm"=>61, "Sm"=>62, "Eu"=>63, "Gd"=>64, "Tb"=>65, "Dy"=>66, "Ho"=>67, "Er"=>68, "Tm"=>69, "Yb"=>70, "Lu"=>71,
    "Hf"=>72, "Ta"=>73, "W"=>74, "Re"=>75, "Os"=>76, "Ir"=>77, "Pt"=>78, "Au"=>79, "Hg"=>80,
    "Tl"=>81, "Pb"=>82, "Bi"=>83, "Po"=>84, "At"=>85, "Rn"=>86,
    "Fr"=>87, "Ra"=>88, "Ac"=>89, "Th"=>90, "Pa"=>91, "U"=>92, "Np"=>93, "Pu"=>94,
)

const _Z_TO_SYMBOL = Dict{Int,String}(v => k for (k, v) in _SYMBOL_TO_Z)

function species_to_Z(sp::AbstractString)
    s = strip(String(sp))
    z = tryparse(Int, s)
    !isnothing(z) && return z
    return get(_SYMBOL_TO_Z, s, 0)
end

function species_label(sp::AbstractString)
    z = species_to_Z(sp)
    return z > 0 ? get(_Z_TO_SYMBOL, z, String(sp)) : String(sp)
end

"""Chemical minimal valence angular momenta `l` for atomic number Z."""
function valence_ls_for_Z(Z::Int)
    Z <= 0 && return [0, 1]
    Z in (1, 2) && return [0]
    Z in (3, 4, 11, 12, 19, 20, 37, 38, 55, 56, 87, 88) && return [0]
    (5 <= Z <= 10 || 13 <= Z <= 18 || 31 <= Z <= 36 || 49 <= Z <= 54 || 81 <= Z <= 86) && return [0, 1]
    (21 <= Z <= 30 || 39 <= Z <= 48 || 72 <= Z <= 80) && return [0, 2]
    (57 <= Z <= 71 || 89 <= Z <= 103) && return [0, 2, 3]
    return [0, 1]
end

"""Parse per-atom angular-momentum shells for both spinless and spinful (Kramers-paired) DeepH inputs.
For spinless inputs, delegates to `parse_orbital_shells` from `workflow/pdwf_shells.jl`."""
function parse_qo_shells(pre::AbstractString, counts::AbstractVector{<:Integer}; spinful::Bool=false)
    if !spinful
        base = parse_orbital_shells(pre, counts; spinful=false)
        return [QOShell(s.atom, s.species, s.l, s.shell_in_atom, collect(s.orbs)) for s in base]
    end
    nat = length(counts)
    all(iseven, counts) || error("Spinful counts must be even per atom")
    spatial_counts = [Int(c) ÷ 2 for c in counts]
    species_per_atom = String[]
    ls_per_atom = Vector{Vector{Int}}()

    info_path = joinpath(pre, "info.json")
    poscar_path = joinpath(pre, "POSCAR")
    orb_path = joinpath(pre, "orbital_types.dat")
    elem_path = joinpath(pre, "element.dat")

    if isfile(info_path) && isfile(poscar_path)
        info = JSON.parsefile(info_path)
        if haskey(info, "elements_orbital_map")
            lines = readlines(poscar_path)
            if length(lines) >= 7
                elems = split(lines[6])
                amts = parse.(Int, split(lines[7]))
                if length(elems) == length(amts) && sum(amts) == nat
                    omap = info["elements_orbital_map"]
                    for (el, m) in zip(elems, amts), _ in 1:m
                        push!(species_per_atom, String(el))
                        push!(ls_per_atom, Int.(omap[el]))
                    end
                end
            end
        end
    elseif isfile(orb_path)
        orb_lines = filter(!isempty, strip.(readlines(orb_path)))
        if length(orb_lines) == nat
            elems = isfile(elem_path) ? filter(!isempty, strip.(readlines(elem_path))) : [string(i) for i in 1:nat]
            length(elems) == nat || (elems = [string(i) for i in 1:nat])
            for a in 1:nat
                push!(species_per_atom, String(elems[a]))
                push!(ls_per_atom, parse.(Int, split(orb_lines[a])))
            end
        end
    end

    shells = QOShell[]
    if length(ls_per_atom) == nat && all(a -> sum(l -> 2l + 1, ls_per_atom[a]) == spatial_counts[a], 1:nat)
        atom_start = 1
        for a in 1:nat
            nsp = spatial_counts[a]
            loc = 0
            for (si, l) in enumerate(ls_per_atom[a])
                dim = 2l + 1
                up_orbs = collect((atom_start + loc):(atom_start + loc + dim - 1))
                dn_orbs = collect((atom_start + nsp + loc):(atom_start + nsp + loc + dim - 1))
                push!(shells, QOShell(a, species_per_atom[a], l, si, vcat(up_orbs, dn_orbs)))
                loc += dim
            end
            atom_start += 2 * nsp
        end
        return shells
    end

    # Safe fallback: one Kramers-paired shell per atom
    atom_start = 1
    for a in 1:nat
        dim = Int(counts[a])
        push!(shells, QOShell(a, "atom$a", -1, 1, collect(atom_start:(atom_start + dim - 1))))
        atom_start += dim
    end
    return shells
end

"""Compute Lowdin orbital weights |S(k)^{1/2} C(k)|^2 identically to `workflow/pdwf_shells.jl`."""
function _qo_lowdin_orb_weights(n_ao::Int, E::Vector{Vector{Float64}},
                                C::Vector{Matrix{ComplexF64}}, S::Vector,
                                target_ids::Vector{Vector{Int}}; max_k_sample::Int=16)
    nk = length(E)
    active_ks = [k for k in 1:nk if !isempty(target_ids[k])]
    isempty(active_ks) && (active_ks = collect(1:nk))
    step = max(1, cld(length(active_ks), max_k_sample))
    ks_use = active_ks[1:step:end]

    orb_w = zeros(Float64, n_ao)
    for k in ks_use
        nb_k = size(C[k], 2)
        tset = Set(target_ids[k])
        tids = isempty(target_ids[k]) ? collect(1:nb_k) : collect(1:maximum(target_ids[k]))
        Sk = Hermitian(0.5 .* (Matrix(S[k]) .+ Matrix(S[k])'))
        F = eigen(Sk)
        vals = max.(F.values, 0.0)
        S_half = F.vectors * Diagonal(sqrt.(vals)) * F.vectors'
        C_low = S_half * @view(C[k][:, tids])
        @inbounds for mu in 1:n_ao
            s = 0.0
            for (j, b) in enumerate(tids)
                wt = (b in tset) ? 2.0 : 1.0
                s += wt * abs2(C_low[mu, j])
            end
            orb_w[mu] += s
        end
    end
    orb_w ./= max(1, length(ks_use))
    return orb_w
end

"""Group shells by (species, shell_in_atom, l) and score by mean Lowdin weight per orbital."""
function _score_shell_groups(shells::Vector{QOShell}, orb_w::Vector{Float64})
    groups = Dict{Tuple{String,Int,Int}, Vector{QOShell}}()
    for sh in shells
        push!(get!(Vector{QOShell}, groups, (sh.species, sh.shell_in_atom, sh.l)), sh)
    end
    scored = NamedTuple{(:key, :species, :shell_in_atom, :l, :orbs, :weight, :dim),
                        Tuple{Tuple{String,Int,Int}, String, Int, Int, Vector{Int}, Float64, Int}}[]
    for (key, shs) in groups
        orbs = sort!(reduce(vcat, [s.orbs for s in shs]))
        w_mean = sum(orb_w[orbs]) / length(orbs)
        push!(scored, (; key, species=key[1], shell_in_atom=key[2], l=key[3], orbs, weight=w_mean, dim=length(orbs)))
    end
    sort!(scored; by = g -> -g.weight)
    return scored
end

"""Describe a set of projector orbital indices in terms of symmetry-grouped species shells."""
function describe_projector_set(ids::Vector{Int}, shells::Vector{QOShell})
    id_set = Set(ids)
    l_names = Dict(0 => "s", 1 => "p", 2 => "d", 3 => "f", 4 => "g")
    # Count zeta index per (species, l) in shell_in_atom order
    by_sl = Dict{Tuple{String,Int}, Vector{Int}}()
    for sh in shells
        v = get!(Vector{Int}, by_sl, (sh.species, sh.l))
        sh.shell_in_atom in v || push!(v, sh.shell_in_atom)
    end
    for v in values(by_sl)
        sort!(v)
    end
    groups = Dict{Tuple{String,Int,Int}, Vector{Int}}()
    for sh in shells
        append!(get!(Vector{Int}, groups, (sh.species, sh.shell_in_atom, sh.l)), sh.orbs)
    end
    by_sp = Dict{String, Vector{String}}()
    for ((sp, si, l), orbs) in sort!(collect(groups); by=x -> (species_label(x[1][1]), x[1][3], x[1][2]))
        if all(o -> o in id_set, orbs)
            zeta_idx = findfirst(==(si), by_sl[(sp, l)])
            lname = get(l_names, l, "l$l")
            push!(get!(Vector{String}, by_sp, species_label(sp)), "$(lname)$(zeta_idx)")
        end
    end
    parts = [string(sp, ":", join(by_sp[sp], ",")) for sp in sort!(collect(keys(by_sp)))]
    return join(parts, "+") * " (nw=$(length(ids)))"
end

"""Build all QO projector schemes for experiment X1:
  - `a_min_valence`: chemical minimal valence basis (first-zeta valence shell per element & valence l)
  - `b_pdwf_1`, `b_pdwf_2`, `b_pdwf_3`: top-3 sets from `select_pdwf_projector_sets`
  - `c_min_plus_pdwf1`: union of (a) and (b) rank #1"""
function select_qo_projector_schemes(pre::AbstractString, counts::AbstractVector{<:Integer},
                                     E::Vector{Vector{Float64}}, C::Vector{Matrix{ComplexF64}},
                                     S::Vector, target_ids::Vector{Vector{Int}};
                                     nf::Int, win_hi::Float64, spinful::Bool=false)
    shells = parse_qo_shells(pre, counts; spinful=spinful)
    n_ao = sum(counts)
    nb_v = length(E[1])
    orb_w = _qo_lowdin_orb_weights(n_ao, E, C, S, target_ids)
    scored = _score_shell_groups(shells, orb_w)

    # (a) Minimal valence basis: for each species and each chemical valence l present in basis,
    # pick the highest-Lowdin-weight shell (first-zeta valence, excluding dropped semicore zetas).
    species_list = unique([sh.species for sh in shells])
    ids_a = Int[]
    chosen_keys_a = Set{Tuple{String,Int,Int}}()
    for sp in species_list
        Z = species_to_Z(sp)
        vls = valence_ls_for_Z(Z)
        for l_req in vls
            cands = [g for g in scored if g.species == sp && g.l == l_req]
            isempty(cands) && continue
            best_g = first(cands)  # scored is already sorted by descending weight
            append!(ids_a, best_g.orbs)
            push!(chosen_keys_a, best_g.key)
        end
    end
    sort!(unique!(ids_a))
    a_augmented = false
    if length(ids_a) < nf
        a_augmented = true
        for g in scored
            g.key in chosen_keys_a && continue
            if length(ids_a) + length(g.orbs) <= nb_v
                append!(ids_a, g.orbs)
                push!(chosen_keys_a, g.key)
                sort!(unique!(ids_a))
                length(ids_a) >= nf && break
            end
        end
    end

    # (b) PDWF shell sets: top 3 sets
    n_below = maximum(e -> count(<=(win_hi), e), E)
    pd_min_nw = max(nf, min(n_below, nb_v))
    pd_max_nw = nb_v
    pdwf_sets = if !spinful
        select_pdwf_projector_sets(pre, counts, E, C, S, target_ids;
                                   min_nw=pd_min_nw, max_nw=pd_max_nw, max_sets=3)
    else
        # Exact spinor-paired equivalent of workflow/pdwf_shells.jl:select_pdwf_projector_sets
        seen_sl = Set{Tuple{String,Int}}()
        primary = typeof(scored)()
        polar_or_sec = typeof(scored)()
        for g in scored
            sl = (g.species, g.l)
            if 0 <= g.l <= 2 && !(sl in seen_sl)
                push!(seen_sl, sl)
                push!(primary, g)
            else
                push!(polar_or_sec, g)
            end
        end
        ordered = vcat(primary, polar_or_sec)
        sets_sp = Vector{Int}[]
        acc = Int[]
        seen_sizes = Set{Int}()
        for g in ordered
            nw_cur = length(acc) + length(g.orbs)
            nw_cur > pd_max_nw && continue
            append!(acc, g.orbs)
            if nw_cur >= pd_min_nw && !(nw_cur in seen_sizes)
                push!(seen_sizes, nw_cur)
                push!(sets_sp, sort(acc))
                length(sets_sp) >= 3 && break
            end
        end
        sets_sp
    end

    # Fallback if pdwf_sets has < 3 sets due to pd_min_nw == n_below being close to nb_v
    if isempty(pdwf_sets) && pd_min_nw > nf
        if !spinful
            pdwf_sets = select_pdwf_projector_sets(pre, counts, E, C, S, target_ids;
                                                   min_nw=nf, max_nw=pd_max_nw, max_sets=3)
        end
    end

    schemes = NamedTuple{(:name, :family, :ids, :desc, :augmented),
                         Tuple{String, String, Vector{Int}, String, Bool}}[]
    if nf <= length(ids_a) <= nb_v
        push!(schemes, (name="a_min_val", family="a", ids=ids_a,
                        desc=describe_projector_set(ids_a, shells), augmented=a_augmented))
    end
    for (idx, pset) in enumerate(pdwf_sets)
        if nf <= length(pset) <= nb_v
            push!(schemes, (name="b_pdwf_$(idx)", family="b$(idx)", ids=pset,
                            desc=describe_projector_set(pset, shells), augmented=false))
        end
    end
    if !isempty(pdwf_sets)
        ids_c = sort!(unique(vcat(ids_a, first(pdwf_sets))))
        if nf <= length(ids_c) <= nb_v
            push!(schemes, (name="c_min_plus_b1", family="c", ids=ids_c,
                            desc=describe_projector_set(ids_c, shells), augmented=false))
        end
    end

    return schemes, shells
end
