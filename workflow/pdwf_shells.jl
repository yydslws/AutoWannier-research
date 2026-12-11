# Symmetry-preserving, S-orthogonal atomic shell selector for PDWF (Qiao et al., npj Comput. Mater. 2023).
# Parses full angular-momentum shells (atom, species, l, zeta) from DeepH v0 or v1 inputs and ranks
# complete species-shell groups by their Lowdin-orthonormalized (S^{1/2} C) weight on target states.
using LinearAlgebra, JSON

struct OrbitalShell
    atom::Int
    species::String
    l::Int
    shell_in_atom::Int
    orbs::UnitRange{Int}
end

"""Parse per-atom angular-momentum shells from DeepH v1 (info.json + POSCAR) or DeepH v0 (orbital_types.dat + element.dat).
Supports both spinless and spinful (per-atom [up; dn] interleaved) AO layouts; falls back to one shell per atom."""
function parse_orbital_shells(pre::AbstractString, counts::AbstractVector{<:Integer}; spinful::Bool=false)
    nat = length(counts)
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

    shells = OrbitalShell[]
    mult = spinful ? 2 : 1
    if length(ls_per_atom) == nat && all(a -> mult * sum(l -> 2l + 1, ls_per_atom[a]) == counts[a], 1:nat)
        pos = 1
        for a in 1:nat
            if spinful
                # Spinful per-atom layout is [up_shells; dn_shells]; emit separate up/dn shells
                # sharing (species, shell_in_atom, l) so spin-coupled complete shells stay paired
                # in group selection while remaining individually addressable.
                h_atom = counts[a] ÷ 2
                for s_blk in 0:1
                    p_loc = pos + s_blk * h_atom
                    for (si, l) in enumerate(ls_per_atom[a])
                        dim = 2l + 1
                        push!(shells, OrbitalShell(a, species_per_atom[a], l, si, p_loc:(p_loc + dim - 1)))
                        p_loc += dim
                    end
                end
                pos += counts[a]
            else
                for (si, l) in enumerate(ls_per_atom[a])
                    dim = 2l + 1
                    push!(shells, OrbitalShell(a, species_per_atom[a], l, si, pos:(pos + dim - 1)))
                    pos += dim
                end
            end
        end
        return shells
    end

    # Safe fallback: one shell per atom
    pos = 1
    for a in 1:nat
        dim = Int(counts[a])
        push!(shells, OrbitalShell(a, "atom$a", -1, 1, pos:(pos + dim - 1)))
        pos += dim
    end
    return shells
end

"""Select symmetry-preserving, complete-shell PDWF projector sets ranked by Lowdin (S^{1/2} C) target weight.
Groups equivalent `(species, shell_in_atom)` shells across all atoms of the same species so crystal symmetry
and angular-momentum multiplets (p/d/f) are never broken. Prioritizes one primary zeta shell per `(species, l)`
before adding secondary split-zeta shells."""
function select_pdwf_projector_sets(pre::AbstractString, counts::AbstractVector{<:Integer},
                                    E::Vector{Vector{Float64}}, C::Vector{Matrix{ComplexF64}},
                                    S::Vector, target_ids::Vector{Vector{Int}};
                                    min_nw::Int, max_nw::Int, max_sets::Int=3, max_k_sample::Int=16,
                                    spinful::Bool=false)
    shells = parse_orbital_shells(pre, counts; spinful=spinful)
    isempty(shells) && return Vector{Int}[]
    n_ao = sum(counts)
    nk = length(E)
    active_ks = [k for k in 1:nk if !isempty(target_ids[k])]
    isempty(active_ks) && (active_ks = collect(1:nk))
    step = max(1, cld(length(active_ks), max_k_sample))
    ks_use = active_ks[1:step:end]

    # Accumulate Lowdin-orthonormalized orbital weights |S(k)^{1/2} C(k)|^2 over all bands
    # up through the target manifold (1..max_target_idx) with 2x weight on target_ids[k]
    # so deep bonding shells (P 3s, W 6s, B 2s) stay ranked while true target CBM shells
    # (e.g. Ca 4s) outrank diffuse split-zeta valence tails (e.g. Ca 5s).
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

    # Group shells by (species, shell_in_atom, l) so symmetry-equivalent atoms move together
    groups = Dict{Tuple{String,Int,Int}, Vector{OrbitalShell}}()
    for sh in shells
        push!(get!(Vector{OrbitalShell}, groups, (sh.species, sh.shell_in_atom, sh.l)), sh)
    end
    # Score each group by mean Lowdin weight per orbital
    scored = NamedTuple{(:key, :species, :l, :orbs, :weight, :dim),
                        Tuple{Tuple{String,Int,Int}, String, Int, Vector{Int}, Float64, Int}}[]
    for (key, shs) in groups
        orbs = sort!(reduce(vcat, [collect(s.orbs) for s in shs]))
        w_mean = sum(orb_w[orbs]) / length(orbs)
        push!(scored, (; key, species=key[1], l=key[3], orbs, weight=w_mean, dim=length(orbs)))
    end
    sort!(scored; by = g -> -g.weight)

    # Prioritize primary s/p/d shells (l <= 2) before f-polarization (l >= 3) and secondary split-zeta shells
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

    # Build cumulative complete-shell projector sets within [min_nw, max_nw]
    sets = Vector{Int}[]
    acc = Int[]
    seen_sizes = Set{Int}()
    for g in ordered
        nw_cur = length(acc) + length(g.orbs)
        if nw_cur > max_nw
            continue
        end
        append!(acc, g.orbs)
        if nw_cur >= min_nw && !(nw_cur in seen_sizes)
            push!(seen_sizes, nw_cur)
            push!(sets, sort(acc))
            length(sets) >= max_sets && break
        end
    end
    return sets
end
