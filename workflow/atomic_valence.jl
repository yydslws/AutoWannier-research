module AtomicValence

using LinearAlgebra
using SparseArrays
using JSON

export outer_valence_electrons,
       atomic_number_of,
       detect_atom_semicore_electrons,
       infer_species_valence_from_hamiltonian,
       should_verify_placeholder_ef

# Standard outer-shell (main-group ns+np / transition-metal (n-1)d+ns) neutral valence counts.
const OUTER_VALENCE = Dict{String,Int}(
    "H"  => 1,  "He" => 2,
    "Li" => 1,  "Be" => 2,  "B"  => 3,  "C"  => 4,  "N"  => 5,  "O"  => 6,  "F"  => 7,  "Ne" => 8,
    "Na" => 1,  "Mg" => 2,  "Al" => 3,  "Si" => 4,  "P"  => 5,  "S"  => 6,  "Cl" => 7,  "Ar" => 8,
    "K"  => 1,  "Ca" => 2,
    "Sc" => 3,  "Ti" => 4,  "V"  => 5,  "Cr" => 6,  "Mn" => 7,
    "Fe" => 8,  "Co" => 9,  "Ni" => 10, "Cu" => 11, "Zn" => 12,
    "Ga" => 3,  "Ge" => 4,  "As" => 5,  "Se" => 6,  "Br" => 7,  "Kr" => 8,
    "Rb" => 1,  "Sr" => 2,
    "Y"  => 3,  "Zr" => 4,  "Nb" => 5,  "Mo" => 6,  "Tc" => 7,
    "Ru" => 8,  "Rh" => 9,  "Pd" => 10, "Ag" => 11, "Cd" => 12,
    "In" => 3,  "Sn" => 4,  "Sb" => 5,  "Te" => 6,  "I"  => 7,  "Xe" => 8,
    "Cs" => 1,  "Ba" => 2,
    "La" => 3,  "Hf" => 4,  "Ta" => 5,  "W"  => 6,  "Re" => 7,
    "Os" => 8,  "Ir" => 9,  "Pt" => 10, "Au" => 11, "Hg" => 12,
    "Tl" => 3,  "Pb" => 4,  "Bi" => 5,
)

const ATOMIC_Z = Dict{String,Int}(
    "H"  => 1,  "He" => 2,
    "Li" => 3,  "Be" => 4,  "B"  => 5,  "C"  => 6,  "N"  => 7,  "O"  => 8,  "F"  => 9,  "Ne" => 10,
    "Na" => 11, "Mg" => 12, "Al" => 13, "Si" => 14, "P"  => 15, "S"  => 16, "Cl" => 17, "Ar" => 18,
    "K"  => 19, "Ca" => 20, "Sc" => 21, "Ti" => 22, "V"  => 23, "Cr" => 24, "Mn" => 25, "Fe" => 26,
    "Co" => 27, "Ni" => 28, "Cu" => 29, "Zn" => 30, "Ga" => 31, "Ge" => 32, "As" => 33, "Se" => 34,
    "Br" => 35, "Kr" => 36, "Rb" => 37, "Sr" => 38, "Y"  => 39, "Zr" => 40, "Nb" => 41, "Mo" => 42,
    "Tc" => 43, "Ru" => 44, "Rh" => 45, "Pd" => 46, "Ag" => 47, "Cd" => 48, "In" => 49, "Sn" => 50,
    "Sb" => 51, "Te" => 52, "I"  => 53, "Xe" => 54, "Cs" => 55, "Ba" => 56, "La" => 57,
    "Hf" => 72, "Ta" => 73, "W"  => 74, "Re" => 75, "Os" => 76, "Ir" => 77, "Pt" => 78, "Au" => 79,
    "Hg" => 80, "Tl" => 81, "Pb" => 82, "Bi" => 83,
)

outer_valence_electrons(el::AbstractString) = get(OUTER_VALENCE, strip(String(el)), nothing)
atomic_number_of(el::AbstractString) = get(ATOMIC_Z, strip(String(el)), nothing)

_has_s_semi(Z::Int) = Z >= 11
_has_p_semi(Z::Int) = Z >= 11
_has_d_semi(Z::Int) = Z >= 31
_has_f_semi(Z::Int) = Z >= 72

"""
    detect_atom_semicore_electrons(el, l_list, H_at, S_at; spinful=false)

Infer total valence electrons (outer valence + pseudopotential semicore shells) for a single atom
directly from its onsite generalized eigenproblems `(H_at[idxs_l, idxs_l], S_at[idxs_l, idxs_l])`
partitioned by angular momentum channel `l`. Requires zero element-specific electron tables.
"""
function detect_atom_semicore_electrons(
    el::AbstractString,
    l_list::AbstractVector{<:Integer},
    H_at::AbstractMatrix,
    S_at::AbstractMatrix;
    spinful::Bool=false,
)
    el_s = strip(String(el))
    z_out = outer_valence_electrons(el_s)
    Z = atomic_number_of(el_s)
    isnothing(z_out) && error("Unknown element symbol '$el_s' for valence inference")

    dim_orb = sum(2 * Int(l) + 1 for l in l_list)
    n_at = size(H_at, 1)
    n_sub = (spinful && n_at == 2 * dim_orb) ? dim_orb : n_at
    n_sub == dim_orb || error("Atomic onsite block size ($n_at) mismatch for $el_s (expected $dim_orb)")

    H_blk = 0.5 .* (Matrix{ComplexF64}(@view H_at[1:n_sub, 1:n_sub]) .+ Matrix{ComplexF64}(@view H_at[1:n_sub, 1:n_sub])')
    S_blk = 0.5 .* (Matrix{ComplexF64}(@view S_at[1:n_sub, 1:n_sub]) .+ Matrix{ComplexF64}(@view S_at[1:n_sub, 1:n_sub])')

    by_l = Dict{Int,Vector{Int}}(0 => Int[], 1 => Int[], 2 => Int[], 3 => Int[])
    pos = 0
    for l in l_list
        lv = Int(l)
        d_l = 2 * lv + 1
        append!(get!(Vector{Int}, by_l, lv), (pos + 1):(pos + d_l))
        pos += d_l
    end

    ev_by_l = Dict{Int,Vector{Float64}}()
    for (lv, idxs) in by_l
        isempty(idxs) && continue
        F = eigen(Hermitian(H_blk[idxs, idxs]), Hermitian(S_blk[idxs, idxs]))
        ev_by_l[lv] = sort(Float64.(real.(F.values)))
    end

    ev_0 = get(ev_by_l, 0, Float64[])
    ev_1 = get(ev_by_l, 1, Float64[])
    ev_2 = get(ev_by_l, 2, Float64[])
    ev_3 = get(ev_by_l, 3, Float64[])

    # Anchor separating true valence ns from diffuse zeta-2/polarization s* states:
    # if p channels exist, lowest valence p (up to 2nd 3-tuple when 1st is semicore) bounds valence s.
    p_upper = if isempty(ev_1)
        isempty(ev_2) ? Inf : (ev_2[1] + 5.0)
    elseif length(ev_1) >= 6
        ev_1[4] + 2.0
    else
        ev_1[1] + 2.0
    end

    n_semi_s = 0
    if !isnothing(Z) && _has_s_semi(Z) && length(ev_0) >= 2
        k = 1
        while k <= length(ev_0) - 1
            if (ev_0[k + 1] - ev_0[k] >= 20.0) && (ev_0[k + 1] <= p_upper)
                n_semi_s += 1
                k += 1
            else
                break
            end
        end
    end
    e_s_val = isempty(ev_0) ? 0.0 : ev_0[min(length(ev_0), n_semi_s + 1)]

    function _count_semi_tuples(ev_l::Vector{Float64}, mult::Int, margin::Float64)
        cnt = 0
        idx = 1
        while idx + mult - 1 <= length(ev_l)
            tup_max = maximum(@view ev_l[idx:(idx + mult - 1)])
            if tup_max <= e_s_val - margin
                cnt += 1
                idx += mult
            else
                break
            end
        end
        return cnt
    end

    n_semi_p = (!isnothing(Z) && _has_p_semi(Z)) ? _count_semi_tuples(ev_1, 3, 12.0) : 0
    n_semi_d = (!isnothing(Z) && _has_d_semi(Z)) ? _count_semi_tuples(ev_2, 5, 5.0) : 0
    n_semi_f = (!isnothing(Z) && _has_f_semi(Z)) ? _count_semi_tuples(ev_3, 7, 5.0) : 0

    z_val = z_out + 2 * n_semi_s + 6 * n_semi_p + 10 * n_semi_d + 14 * n_semi_f
    return (
        z_val = Float64(z_val),
        outer = z_out,
        n_semi_s = n_semi_s,
        n_semi_p = n_semi_p,
        n_semi_d = n_semi_d,
        n_semi_f = n_semi_f,
        e_s_val = e_s_val,
    )
end

function _read_species_vector(dir::AbstractString)
    poscar = joinpath(dir, "POSCAR")
    if isfile(poscar)
        lines = readlines(poscar)
        if length(lines) >= 7
            els = split(lines[6])
            cnts = parse.(Int, split(lines[7]))
            if length(els) == length(cnts)
                sp = String[]
                for (e, c) in zip(els, cnts)
                    for _ in 1:c
                        push!(sp, String(e))
                    end
                end
                return sp
            end
        end
    end
    elem_dat = joinpath(dir, "element.dat")
    if isfile(elem_dat)
        sp = [strip(l) for l in readlines(elem_dat) if !isempty(strip(l))]
        !isempty(sp) && return sp
    end
    return nothing
end

"""
    infer_species_valence_from_hamiltonian(dir, d)

Inspect `info.json`, `POSCAR`/`element.dat`, and `(H(0), S(0))` onsite atomic blocks
to infer pseudopotential valence electron counts per species and total neutral electrons.
"""
function infer_species_valence_from_hamiltonian(dir::AbstractString, d)
    fail(msg::String) = (ok=false, reason=msg, valence_map=Dict{String,Float64}(),
                         nelec_neutral=0.0, species=String[], semicore_summary=Dict{String,Any}())
    info_path = joinpath(dir, "info.json")
    isfile(info_path) || return fail("missing info.json")
    info = JSON.parsefile(info_path)
    eom = get(info, "elements_orbital_map", nothing)
    eom isa AbstractDict || return fail("missing elements_orbital_map in info.json")
    sp = _read_species_vector(dir)
    isnothing(sp) && return fail("missing POSCAR or element.dat")
    length(sp) == length(d.counts) || return fail("species length $(length(sp)) != counts $(length(d.counts))")
    sum(d.counts) == d.n || return fail("sum(counts) != d.n")

    zero_R = [0, 0, 0]
    haskey(d.H, zero_R) && haskey(d.S, zero_R) || return fail("missing R=[0,0,0] block")
    H0 = d.H[zero_R]
    S0 = d.S[zero_R]
    spinful = hasproperty(d, :spinful) ? Bool(d.spinful) : Bool(get(info, "spinful", false))

    starts = cumsum(vcat(0, Int.(d.counts)))
    val_map = Dict{String,Float64}()
    semi_sum = Dict{String,Any}()
    try
        for i in eachindex(sp)
            el = sp[i]
            haskey(val_map, el) && continue
            haskey(eom, el) || return fail("elements_orbital_map missing species '$el'")
            l_list = Int.(eom[el])
            rng = (starts[i] + 1):starts[i + 1]
            res = detect_atom_semicore_electrons(el, l_list, H0[rng, rng], S0[rng, rng]; spinful=spinful)
            val_map[el] = res.z_val
            semi_sum[el] = Dict{String,Any}(
                "outer" => res.outer,
                "total" => res.z_val,
                "semicore_shells" => [res.n_semi_s, res.n_semi_p, res.n_semi_d, res.n_semi_f],
                "e_s_val_eV" => res.e_s_val,
            )
        end
    catch err
        return fail(sprint(showerror, err))
    end

    nelec = sum(val_map[el] for el in sp)
    return (
        ok = true,
        reason = "ok",
        valence_map = val_map,
        nelec_neutral = nelec,
        species = sp,
        semicore_summary = semi_sum,
    )
end

"""
    should_verify_placeholder_ef(dir, d_ef, opts) -> Bool

Return true when `fermi_energy_eV` was omitted OR looks like an uninitialized DeepH placeholder
(`0.0` with no recorded electron occupation in `info.json` and no user CLI/config override).
"""
function should_verify_placeholder_ef(dir::AbstractString, d_ef, opts::AbstractDict)
    haskey(opts, "fermi_energy_eV") && return false
    isnothing(d_ef) && return true
    abs(Float64(d_ef)) > 1e-12 && return false
    info_path = joinpath(dir, "info.json")
    isfile(info_path) || return true
    info = JSON.parsefile(info_path)
    for k in ("occupation", "electron_count", "nelec", "num_electrons", "n_electrons", "total_electrons")
        if haskey(info, k) && !isnothing(info[k])
            return false
        end
    end
    return true
end

end # module AtomicValence
