module FermiLevel

using LinearAlgebra
using SparseArrays
using JSON

# Load Sylvester inertia helpers (`occupied_below`, `InertiaSymbolicHandle`, `release!`)
if !isdefined(@__MODULE__, :occupied_below)
    include(joinpath(@__DIR__, "inertia.jl"))
end

export KB_EV_PER_K,
       FermiResult,
       normalize_spin_mode,
       spin_degeneracy_factor,
       validate_fermi_inputs,
       read_metadata_physics_inputs,
       extract_openmx_electron_count,
       determine_fermi_level_spectrum,
       determine_fermi_level_inertia,
       determine_fermi_level,
       fermi_result_to_dict

const KB_EV_PER_K = 8.617333262145179e-5

"""
    FermiResult

Structured result returned by physics-validated Fermi energy determination.
When `status !== :ok`, `ef_eV` is strictly `nothing` (never silently guessed as 0.0 eV).
"""
struct FermiResult
    status::Symbol
    missing_fields::Vector{String}
    inconsistency_reasons::Vector{String}
    message::String
    ef_eV::Union{Nothing,Float64}
    phase::Symbol
    vbm_eV::Union{Nothing,Float64}
    cbm_eV::Union{Nothing,Float64}
    band_gap_eV::Union{Nothing,Float64}
    dos_at_ef::Union{Nothing,Float64}
    nelec_neutral::Union{Nothing,Float64}
    charge::Union{Nothing,Float64}
    nelec_effective::Union{Nothing,Float64}
    spin_mode::Union{Nothing,String}
    spin_degeneracy::Union{Nothing,Float64}
    smearing_K::Float64
    smearing_eV::Float64
    method::Symbol
    n_up::Union{Nothing,Float64}
    n_dn::Union{Nothing,Float64}
    magnetic_moment_muB::Union{Nothing,Float64}
    diagnostics::Dict{String,Any}
end

function _fail_result(
    status::Symbol;
    missing_fields::Vector{String}=String[],
    inconsistency_reasons::Vector{String}=String[],
    message::String="",
    nelec_neutral::Union{Nothing,Float64}=nothing,
    charge::Union{Nothing,Float64}=nothing,
    nelec_effective::Union{Nothing,Float64}=nothing,
    spin_mode::Union{Nothing,String}=nothing,
    spin_degeneracy::Union{Nothing,Float64}=nothing,
    smearing_K::Float64=0.0,
    smearing_eV::Float64=0.0,
    diagnostics::Dict{String,Any}=Dict{String,Any}(),
)
    return FermiResult(
        status, missing_fields, inconsistency_reasons, message,
        nothing, :unknown, nothing, nothing, nothing, nothing,
        nelec_neutral, charge, nelec_effective, spin_mode, spin_degeneracy,
        smearing_K, smearing_eV, :none, nothing, nothing, nothing, diagnostics,
    )
end

function fermi_result_to_dict(r::FermiResult)
    return Dict{String,Any}(
        "status" => String(r.status),
        "missing_fields" => copy(r.missing_fields),
        "inconsistency_reasons" => copy(r.inconsistency_reasons),
        "message" => r.message,
        "ef_eV" => r.ef_eV,
        "phase" => String(r.phase),
        "vbm_eV" => r.vbm_eV,
        "cbm_eV" => r.cbm_eV,
        "band_gap_eV" => r.band_gap_eV,
        "dos_at_ef" => r.dos_at_ef,
        "nelec_neutral" => r.nelec_neutral,
        "charge" => r.charge,
        "nelec_effective" => r.nelec_effective,
        "spin_mode" => r.spin_mode,
        "spin_degeneracy" => r.spin_degeneracy,
        "smearing_K" => r.smearing_K,
        "smearing_eV" => r.smearing_eV,
        "method" => String(r.method),
        "n_up" => r.n_up,
        "n_dn" => r.n_dn,
        "magnetic_moment_muB" => r.magnetic_moment_muB,
        "diagnostics" => copy(r.diagnostics),
    )
end

"""Normalize spin mode string/symbol into canonical `"non_spin"`, `"collinear"`, or `"soc"`."""
function normalize_spin_mode(spin_mode)
    isnothing(spin_mode) && return nothing
    s = lowercase(strip(String(spin_mode)))
    if s in ("non_spin", "spinless", "non_spin_polarized", "nonspin", "unpolarized", "off")
        return "non_spin"
    elseif s in ("collinear", "spin_polarized", "collinear_spin", "on")
        return "collinear"
    elseif s in ("soc", "noncollinear", "noncollinear_magnetic", "nc", "spinor")
        return "soc"
    else
        return nothing
    end
end

"""Return spin degeneracy factor `g_s`: 2.0 for `non_spin`, 1.0 for `collinear` and `soc`."""
function spin_degeneracy_factor(canonical_mode::AbstractString)
    canonical_mode == "non_spin" && return 2.0
    (canonical_mode == "collinear" || canonical_mode == "soc") && return 1.0
    throw(ArgumentError("Unknown canonical spin_mode: $canonical_mode"))
end

"""
    validate_fermi_inputs(; electron_count=nothing, species=nothing,
        valence_electrons_per_species=nothing, charge=nothing, spin_mode=nothing,
        kweights=nothing, nk=nothing, n_ao=nothing, spinful=nothing,
        has_both_collinear_channels=true, channel_electron_count=nothing,
        smearing_K=0.0, smearing_eV=nothing, normalize_kweights=false)

Explicitly validate every required physical input for Fermi-energy determination.
Refuses to silently guess missing `electron_count`, `charge`, `spin_mode`, or `kweights`.
"""
function validate_fermi_inputs(;
    electron_count::Union{Nothing,Real}=nothing,
    species::Union{Nothing,AbstractVector}=nothing,
    valence_electrons_per_species::Union{Nothing,AbstractDict}=nothing,
    charge::Union{Nothing,Real}=nothing,
    spin_mode::Union{Nothing,AbstractString,Symbol}=nothing,
    kweights::Union{Nothing,AbstractVector{<:Real}}=nothing,
    nk::Union{Nothing,Int}=nothing,
    n_ao::Union{Nothing,Int}=nothing,
    spinful::Union{Nothing,Bool}=nothing,
    has_both_collinear_channels::Bool=true,
    channel_electron_count::Union{Nothing,Real}=nothing,
    smearing_K::Real=0.0,
    smearing_eV::Union{Nothing,Real}=nothing,
    normalize_kweights::Bool=false,
)
    missing = String[]
    inconsistencies = String[]

    # 1. Electron count (explicit nelec OR species + pseudopotential valence map; NEVER guessed)
    nelec_neutral = nothing
    if !isnothing(electron_count)
        v = Float64(electron_count)
        if !isfinite(v) || v <= 0.0
            push!(inconsistencies, "electron_count must be finite and > 0 (got $electron_count)")
        else
            nelec_neutral = v
        end
    elseif !isnothing(species) && !isempty(species) && !isnothing(valence_electrons_per_species)
        missing_sp = String[]
        tot = 0.0
        for sp in species
            key_str = string(sp)
            val = if haskey(valence_electrons_per_species, sp)
                valence_electrons_per_species[sp]
            elseif haskey(valence_electrons_per_species, key_str)
                valence_electrons_per_species[key_str]
            else
                nothing
            end
            if isnothing(val)
                !(key_str in missing_sp) && push!(missing_sp, key_str)
            else
                fv = Float64(val)
                if !isfinite(fv) || fv < 0.0
                    push!(inconsistencies, "valence_electrons_per_species[$key_str] must be finite and >= 0")
                else
                    tot += fv
                end
            end
        end
        if !isempty(missing_sp)
            for s in missing_sp
                push!(missing, "valence_electrons_per_species:$s")
            end
        elseif tot <= 0.0
            push!(inconsistencies, "sum of valence_electrons_per_species must be > 0 (got $tot)")
        else
            nelec_neutral = tot
        end
    else
        push!(missing, "electron_count")
        if isnothing(valence_electrons_per_species)
            push!(missing, "valence_electrons_per_species")
        end
    end

    # 2. Net system charge (must be explicitly supplied, e.g. 0.0 for neutral)
    charge_f = nothing
    if isnothing(charge)
        push!(missing, "charge")
    else
        cf = Float64(charge)
        if !isfinite(cf)
            push!(inconsistencies, "charge must be finite (got $charge)")
        else
            charge_f = cf
        end
    end

    # 3. Spin mode & degeneracy consistency
    canon_spin = nothing
    g_s = nothing
    if isnothing(spin_mode)
        push!(missing, "spin_mode")
    else
        canon_spin = normalize_spin_mode(spin_mode)
        if isnothing(canon_spin)
            push!(inconsistencies, "unsupported spin_mode='$spin_mode' (expected non_spin, collinear, or soc)")
        else
            g_s = spin_degeneracy_factor(canon_spin)
            if !isnothing(spinful)
                if canon_spin == "non_spin" && spinful
                    push!(inconsistencies, "spin_mode='non_spin' conflicts with spinful=true Hamiltonian")
                elseif canon_spin == "soc" && !spinful
                    push!(inconsistencies, "spin_mode='soc' requires spinful=true Hamiltonian")
                elseif canon_spin == "collinear" && !spinful && !has_both_collinear_channels && isnothing(channel_electron_count)
                    push!(missing, "collinear_partner_channel_or_channel_electron_count")
                end
            elseif canon_spin == "collinear" && !has_both_collinear_channels && isnothing(channel_electron_count)
                push!(missing, "collinear_partner_channel_or_channel_electron_count")
            end
        end
    end

    # 4. k-point weights
    kw_out = nothing
    if isnothing(kweights)
        push!(missing, "kweights")
    else
        kw = Float64.(collect(kweights))
        if isempty(kw)
            push!(inconsistencies, "kweights is empty")
        elseif !isnothing(nk) && length(kw) != nk
            push!(inconsistencies, "kweights length ($(length(kw))) != nk ($nk)")
        elseif any(w -> !isfinite(w) || w <= 0.0, kw)
            push!(inconsistencies, "all kweights must be finite and strictly positive")
        else
            sw = sum(kw)
            if normalize_kweights
                kw_out = kw ./ sw
            elseif abs(sw - 1.0) > 1e-6
                push!(inconsistencies, "kweights must sum to 1.0 (got $sw; pass normalize_kweights=true to normalize)")
            else
                kw_out = kw ./ sw
            end
        end
    end

    # 5. Smearing temperature / energy
    sm_K = Float64(smearing_K)
    sm_eV = isnothing(smearing_eV) ? sm_K * KB_EV_PER_K : Float64(smearing_eV)
    if isnothing(smearing_eV) && (!isfinite(sm_K) || sm_K < 0.0)
        push!(inconsistencies, "smearing_K must be finite and >= 0 (got $smearing_K)")
    elseif !isnothing(smearing_eV)
        if !isfinite(sm_eV) || sm_eV < 0.0
            push!(inconsistencies, "smearing_eV must be finite and >= 0 (got $smearing_eV)")
        else
            sm_K = sm_eV / KB_EV_PER_K
        end
    end

    # 6. Effective electron count and basis capacity check
    nelec_eff = nothing
    if !isnothing(channel_electron_count) && canon_spin == "collinear" && !has_both_collinear_channels
        cv = Float64(channel_electron_count)
        if !isfinite(cv) || cv <= 0.0
            push!(inconsistencies, "channel_electron_count must be finite and > 0 (got $channel_electron_count)")
        else
            nelec_eff = cv
        end
    elseif !isnothing(nelec_neutral) && !isnothing(charge_f)
        nelec_eff = nelec_neutral - charge_f
        if nelec_eff <= 0.0
            push!(inconsistencies, "effective electron count nelec_neutral - charge = $nelec_eff <= 0")
        end
    end

    if !isnothing(nelec_eff) && !isnothing(g_s) && !isnothing(n_ao)
        max_cap = g_s * Float64(n_ao)
        if nelec_eff >= max_cap
            push!(inconsistencies, "effective electron count ($nelec_eff) >= basis electron capacity g_s*n_ao ($max_cap)")
        end
    end

    if !isempty(missing)
        msg = "Refusing to guess E_F: missing required physical input(s): $(join(missing, ", "))"
        return (; ok=false, status=:missing_physics_inputs, missing_fields=missing,
                inconsistency_reasons=inconsistencies, nelec_neutral, charge=charge_f,
                nelec_effective=nelec_eff, spin_mode=canon_spin, spin_degeneracy=g_s,
                kweights=kw_out, smearing_K=sm_K, smearing_eV=sm_eV, message=msg)
    end
    if !isempty(inconsistencies)
        msg = "Refusing to compute E_F: inconsistent physical input(s): $(join(inconsistencies, "; "))"
        return (; ok=false, status=:inconsistent_physics_inputs, missing_fields=missing,
                inconsistency_reasons=inconsistencies, nelec_neutral, charge=charge_f,
                nelec_effective=nelec_eff, spin_mode=canon_spin, spin_degeneracy=g_s,
                kweights=kw_out, smearing_K=sm_K, smearing_eV=sm_eV, message=msg)
    end
    return (; ok=true, status=:ok, missing_fields=String[], inconsistency_reasons=String[],
            nelec_neutral, charge=charge_f, nelec_effective=nelec_eff,
            spin_mode=canon_spin, spin_degeneracy=g_s, kweights=kw_out,
            smearing_K=sm_K, smearing_eV=sm_eV, message="ok")
end

"""
    read_metadata_physics_inputs(dir::AbstractString) -> Dict{String,Any}

Inspect a DeepH directory (`info.json`, `POSCAR` or `element.dat`) for explicitly recorded
electron count / charge / species / spin metadata. Never fabricates missing fields.
"""
function read_metadata_physics_inputs(dir::AbstractString)
    out = Dict{String,Any}(
        "electron_count" => nothing,
        "charge" => nothing,
        "species" => nothing,
        "valence_electrons_per_species" => nothing,
        "spinful" => nothing,
        "info_fermi_eV" => nothing,
    )
    info_path = joinpath(dir, "info.json")
    if isfile(info_path)
        info = JSON.parsefile(info_path)
        out["info_fermi_eV"] = get(info, "fermi_energy_eV", get(info, "fermi_level", nothing))
        if haskey(info, "spinful")
            out["spinful"] = Bool(info["spinful"])
        elseif haskey(info, "isspinful")
            out["spinful"] = Bool(info["isspinful"])
        end
        for k in ("electron_count", "nelec", "num_electrons", "n_electrons", "total_electrons")
            if haskey(info, k) && !isnothing(info[k])
                out["electron_count"] = Float64(info[k])
                break
            end
        end
        for k in ("charge", "net_charge", "system_charge")
            if haskey(info, k) && !isnothing(info[k])
                out["charge"] = Float64(info[k])
                break
            end
        end
        for k in ("valence_electrons_per_species", "valence_electrons", "zval")
            if haskey(info, k) && info[k] isa AbstractDict
                out["valence_electrons_per_species"] = Dict{String,Float64}(
                    string(ek) => Float64(ev) for (ek, ev) in info[k]
                )
                break
            end
        end
    end

    poscar_path = joinpath(dir, "POSCAR")
    elem_path = joinpath(dir, "element.dat")
    if isfile(poscar_path)
        lines = readlines(poscar_path)
        if length(lines) >= 7
            elems = split(lines[6])
            cnts = parse.(Int, split(lines[7]))
            if length(elems) == length(cnts)
                sp = String[]
                for (e, m) in zip(elems, cnts)
                    for _ in 1:m
                        push!(sp, String(e))
                    end
                end
                out["species"] = sp
            end
        end
    elseif isfile(elem_path)
        sp = [strip(l) for l in readlines(elem_path) if !isempty(strip(l))]
        !isempty(sp) && (out["species"] = sp)
    end
    return out
end

"""
    extract_openmx_electron_count(out_path::AbstractString) -> NamedTuple

Explicitly parse total neutral valence electron count (`ideal(neutral)`), total electron
count (`total`), and OpenMX chemical potential (eV) from an OpenMX `.out` file.
"""
function extract_openmx_electron_count(out_path::AbstractString)
    isfile(out_path) || error("OpenMX output file not found: $out_path")
    nelec_ideal = nothing
    nelec_total = nothing
    chemp_eV = nothing
    spin_pol = nothing
    temp_K = nothing
    HARTREE_TO_EV = 27.211386245988
    for line in eachline(out_path)
        if occursin("ideal(neutral)=", line)
            m1 = match(r"total=\s*([0-9.+\-eEdD]+)", line)
            m2 = match(r"ideal\(neutral\)=\s*([0-9.+\-eEdD]+)", line)
            !isnothing(m1) && (nelec_total = parse(Float64, m1.captures[1]))
            !isnothing(m2) && (nelec_ideal = parse(Float64, m2.captures[1]))
        elseif occursin("Chemical Potential (Hartree)", line) || occursin("Chemical potential (Hartree)", line)
            m = match(r"([\-+]?[0-9]+\.[0-9]+)", line)
            !isnothing(m) && (chemp_eV = parse(Float64, m.captures[1]) * HARTREE_TO_EV)
        elseif startswith(strip(line), "scf.SpinPolarization")
            parts = split(strip(line))
            length(parts) >= 2 && (spin_pol = lowercase(parts[2]))
        elseif startswith(strip(line), "scf.ElectronicTemperature")
            parts = split(strip(line))
            length(parts) >= 2 && (temp_K = tryparse(Float64, parts[2]))
        end
    end
    charge = (!isnothing(nelec_ideal) && !isnothing(nelec_total)) ? round(nelec_ideal - nelec_total; digits=6) : nothing
    return (; nelec_neutral=nelec_ideal, nelec_total, charge, chemp_eV, spin_pol, temp_K)
end

@inline function _fermi_dirac(e::Float64, mu::Float64, kT::Float64)
    if kT <= 0.0
        return e < mu ? 1.0 : (e > mu ? 0.0 : 0.5)
    end
    x = (e - mu) / kT
    x > 60.0 && return 0.0
    x < -60.0 && return 1.0
    return 1.0 / (1.0 + exp(x))
end

@inline function _neg_df_de(e::Float64, mu::Float64, kT::Float64)
    x = (e - mu) / (2.0 * kT)
    abs(x) > 30.0 && return 0.0
    c = cosh(x)
    return 1.0 / (4.0 * kT * c * c)
end

function _gaussian_dos(E_k, kw::Vector{Float64}, g_s::Float64, ef::Float64, sigma::Float64)
    pref = g_s / (sigma * sqrt(2.0 * Float64(pi)))
    inv2s2 = 1.0 / (2.0 * sigma * sigma)
    dos = 0.0
    @inbounds for ik in eachindex(E_k)
        wk = kw[ik]
        for e in E_k[ik]
            d = Float64(e) - ef
            dos += wk * exp(-d * d * inv2s2)
        end
    end
    return pref * dos
end

"""
    determine_fermi_level_spectrum(E_k; n_ao=nothing, n_below_window=nothing, ...) -> FermiResult

Determine exact Fermi level from full (or inertia-verified) k-resolved eigenvalues `E_k`.
Refuses to compute if any required physical input is missing or if `E_k` is an unverified
partial spectrum. Distinguishes insulator mid-gap `[VBM, CBM]` vs metallic `E_F` + `DOS(E_F)`.
"""
function determine_fermi_level_spectrum(
    E_k::AbstractVector{<:AbstractVector{<:Real}};
    n_ao::Union{Nothing,Int}=nothing,
    n_below_window::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    electron_count::Union{Nothing,Real}=nothing,
    species::Union{Nothing,AbstractVector}=nothing,
    valence_electrons_per_species::Union{Nothing,AbstractDict}=nothing,
    charge::Union{Nothing,Real}=nothing,
    spin_mode::Union{Nothing,AbstractString,Symbol}=nothing,
    kweights::Union{Nothing,AbstractVector{<:Real}}=nothing,
    spinful::Union{Nothing,Bool}=nothing,
    has_both_collinear_channels::Bool=true,
    channel_electron_count::Union{Nothing,Real}=nothing,
    smearing_K::Real=0.0,
    smearing_eV::Union{Nothing,Real}=nothing,
    gap_tol_eV::Float64=1e-3,
    dos_sigma_eV::Float64=0.05,
    tol_eV::Float64=1e-11,
    normalize_kweights::Bool=false,
    E_k_up::Union{Nothing,AbstractVector{<:AbstractVector{<:Real}}}=nothing,
    E_k_dn::Union{Nothing,AbstractVector{<:AbstractVector{<:Real}}}=nothing,
)
    nk = length(E_k)
    v = validate_fermi_inputs(;
        electron_count, species, valence_electrons_per_species, charge,
        spin_mode, kweights, nk, n_ao, spinful,
        has_both_collinear_channels, channel_electron_count,
        smearing_K, smearing_eV, normalize_kweights,
    )
    if !v.ok
        return _fail_result(
            v.status;
            missing_fields=v.missing_fields,
            inconsistency_reasons=v.inconsistency_reasons,
            message=v.message,
            nelec_neutral=v.nelec_neutral,
            charge=v.charge,
            nelec_effective=v.nelec_effective,
            spin_mode=v.spin_mode,
            spin_degeneracy=v.spin_degeneracy,
            smearing_K=v.smearing_K,
            smearing_eV=v.smearing_eV,
        )
    end

    # Verify spectrum completeness (no unverified partial spectrum!)
    nk > 0 || return _fail_result(:inconsistent_physics_inputs;
        inconsistency_reasons=["E_k is empty"], message="E_k is empty")
    nb_min = minimum(length, E_k)
    nb_max = maximum(length, E_k)
    nb_min > 0 || return _fail_result(:inconsistent_physics_inputs;
        inconsistency_reasons=["E_k contains empty k-point spectrum"],
        message="E_k contains empty k-point spectrum")

    if isnothing(n_below_window)
        if isnothing(n_ao) || nb_min != n_ao || nb_max != n_ao
            return _fail_result(
                :missing_physics_inputs;
                missing_fields=["unverified_partial_spectrum"],
                message="Refusing to guess E_F from partial/unverified spectrum (nb=$(nb_min)..$(nb_max), n_ao=$(n_ao)): supply full spectrum (length(E_k[ik]) == n_ao) or inertia-verified n_below_window.",
                nelec_neutral=v.nelec_neutral,
                charge=v.charge,
                nelec_effective=v.nelec_effective,
                spin_mode=v.spin_mode,
                spin_degeneracy=v.spin_degeneracy,
                smearing_K=v.smearing_K,
                smearing_eV=v.smearing_eV,
            )
        end
        n_below = zeros(Int, nk)
    else
        length(n_below_window) == nk || return _fail_result(
            :inconsistent_physics_inputs;
            inconsistency_reasons=["n_below_window length != nk"],
            message="n_below_window length != nk",
        )
        any(<(0), n_below_window) && return _fail_result(
            :inconsistent_physics_inputs;
            inconsistency_reasons=["n_below_window must be nonnegative"],
            message="n_below_window must be nonnegative",
        )
        n_below = Int.(collect(n_below_window))
    end

    kw = v.kweights
    g_s = v.spin_degeneracy
    nelec_target = v.nelec_effective
    kT = v.smearing_eV

    E_sorted = [issorted(e) ? Float64.(e) : sort(Float64.(e)) for e in E_k]
    n_min_possible = g_s * sum(kw[ik] * n_below[ik] for ik in 1:nk)
    n_max_possible = g_s * sum(kw[ik] * (n_below[ik] + length(E_sorted[ik])) for ik in 1:nk)
    if nelec_target <= n_min_possible || nelec_target >= n_max_possible
        return _fail_result(
            :inconsistent_physics_inputs;
            inconsistency_reasons=[
                "Target electron count ($nelec_target) lies outside spectrum range ($n_min_possible, $n_max_possible)"
            ],
            message="Target electron count lies outside provided spectrum window",
            nelec_neutral=v.nelec_neutral,
            charge=v.charge,
            nelec_effective=nelec_target,
            spin_mode=v.spin_mode,
            spin_degeneracy=g_s,
            smearing_K=v.smearing_K,
            smearing_eV=kT,
        )
    end

    # Step 1: Exact T=0 insulator gap check
    n_occ_real = nelec_target / g_s
    n_occ_int = round(Int, n_occ_real)
    is_integer_filling = abs(n_occ_real - n_occ_int) <= 1e-8
    open_shell_unpolarized = (abs(g_s - 2.0) < 1e-9) && !is_integer_filling
    open_shell_diag = Dict{String,Any}(
        "open_shell_unpolarized" => open_shell_unpolarized,
        "n_occ_bands_real" => n_occ_real,
        "n_full_bands" => floor(Int, n_occ_real),
        "half_occupied_band_1based" => open_shell_unpolarized ? ceil(Int, n_occ_real) : nothing,
        "fractional_band_occupancy_per_spin" => open_shell_unpolarized ? (n_occ_real - floor(Int, n_occ_real)) : 0.0,
        "spin_polarization_warning" => open_shell_unpolarized ?
            "Odd/fractional valence electron count ($(nelec_target)) in non-spin-polarized mode: half-occupied band does NOT model spin polarization, magnetic moments, or zero-field splitting; supply spin-polarized/collinear input for physical spin states." : nothing,
    )
    vbm = nothing
    cbm = nothing
    gap = 0.0
    is_insulator = false
    if is_integer_filling
        vbm_cand = -Inf
        cbm_cand = Inf
        in_range = true
        for ik in 1:nk
            local_v = n_occ_int - n_below[ik]
            local_c = local_v + 1
            if local_v < 1 || local_c > length(E_sorted[ik])
                in_range = false
                break
            end
            vbm_cand = max(vbm_cand, E_sorted[ik][local_v])
            cbm_cand = min(cbm_cand, E_sorted[ik][local_c])
        end
        if in_range
            vbm = vbm_cand
            cbm = cbm_cand
            gap = max(0.0, cbm - vbm)
            if cbm - vbm > gap_tol_eV
                is_insulator = true
            end
        end
    end

    # Step 2: Determine E_F (insulator mid-gap vs metallic Fermi-Dirac / step)
    if is_insulator && !(kT > 0.0 && kT > 0.1 * gap)
        ef_mid = 0.5 * (vbm + cbm)
        dos_ef = kT > 0.0 ?
            g_s * sum(kw[ik] * sum(_neg_df_de(e, ef_mid, kT) for e in E_sorted[ik]) for ik in 1:nk) : 0.0
        n_up_v, n_dn_v, mag_v = _compute_spin_moments(E_k_up, E_k_dn, kw, ef_mid, kT)
        return FermiResult(
            :ok, String[], String[], "Exact insulator mid-gap Fermi energy determined",
            ef_mid, :insulator, vbm, cbm, gap, dos_ef,
            v.nelec_neutral, v.charge, nelec_target, v.spin_mode, g_s,
            v.smearing_K, kT, :spectrum, n_up_v, n_dn_v, mag_v,
            Dict{String,Any}("nk" => nk, "n_occ_bands_per_k" => n_occ_int),
        )
    end

    e_lo = minimum(first, E_sorted) - max(1.0, 20.0 * kT)
    e_hi = maximum(last, E_sorted) + max(1.0, 20.0 * kT)
    ef = NaN
    if kT > 0.0
        function n_fd(mu::Float64)
            tot = 0.0
            @inbounds for ik in 1:nk
                s = Float64(n_below[ik])
                ek = E_sorted[ik]
                for e in ek
                    s += _fermi_dirac(e, mu, kT)
                end
                tot += kw[ik] * s
            end
            return g_s * tot
        end
        lo, hi = e_lo, e_hi
        for _ in 1:120
            mid = 0.5 * (lo + hi)
            if n_fd(mid) < nelec_target
                lo = mid
            else
                hi = mid
            end
            (hi - lo) <= tol_eV && break
        end
        ef = 0.5 * (lo + hi)
        dos_ef = g_s * sum(kw[ik] * sum(_neg_df_de(e, ef, kT) for e in E_sorted[ik]) for ik in 1:nk)
    else
        states = Tuple{Float64,Float64}[]
        sizehint!(states, sum(length, E_sorted))
        for ik in 1:nk
            w_state = g_s * kw[ik]
            for e in E_sorted[ik]
                push!(states, (e, w_state))
            end
        end
        sort!(states; by=first)
        cum = g_s * sum(kw[ik] * n_below[ik] for ik in 1:nk)
        idx_hit = length(states)
        for i in eachindex(states)
            cum += states[i][2]
            if cum >= nelec_target - 1e-12
                idx_hit = i
                break
            end
        end
        if abs(cum - nelec_target) <= 1e-10 && idx_hit < length(states)
            ef = 0.5 * (states[idx_hit][1] + states[idx_hit + 1][1])
        else
            ef = states[idx_hit][1]
        end
        dos_ef = _gaussian_dos(E_sorted, kw, g_s, ef, dos_sigma_eV)
    end

    phase_sym = is_insulator ? :insulator : :metal
    n_up_v, n_dn_v, mag_v = _compute_spin_moments(E_k_up, E_k_dn, kw, ef, kT)
    return FermiResult(
        :ok, String[], String[],
        phase_sym == :insulator ? "Smeared insulator Fermi energy determined" : "Metallic Fermi energy determined",
        ef, phase_sym, vbm, cbm, is_insulator ? gap : 0.0, dos_ef,
        v.nelec_neutral, v.charge, nelec_target, v.spin_mode, g_s,
        v.smearing_K, kT, :spectrum, n_up_v, n_dn_v, mag_v,
        merge(Dict{String,Any}("nk" => nk, "dos_sigma_eV" => kT > 0.0 ? kT : dos_sigma_eV), open_shell_diag),
    )
end

function _compute_spin_moments(E_k_up, E_k_dn, kw::Vector{Float64}, ef::Float64, kT::Float64)
    if isnothing(E_k_up) || isnothing(E_k_dn)
        return nothing, nothing, nothing
    end
    n_up = 0.0
    n_dn = 0.0
    for ik in eachindex(kw)
        wk = kw[ik]
        for e in E_k_up[ik]
            n_up += wk * _fermi_dirac(Float64(e), ef, kT)
        end
        for e in E_k_dn[ik]
            n_dn += wk * _fermi_dirac(Float64(e), ef, kT)
        end
    end
    return n_up, n_dn, n_up - n_dn
end

function _assemble_bloch(blocks::Dict{Vector{Int},<:SparseMatrixCSC}, k::AbstractVector{<:Real})
    a = sum(cis(2.0 * Float64(pi) * dot(k, r)) * v for (r, v) in blocks)
    return 0.5 * (a + a')
end

"""
    determine_fermi_level_inertia(H_R, S_R, ks; ...) -> FermiResult

Determine exact Fermi energy directly via Sylvester inertia (`occupied_below`) bisection
without requiring full dense diagonalization. Distinguishes insulators (`[VBM, CBM]` with
mid-gap `E_F` and gap report) vs metals (`E_F` with finite-difference DOS at `E_F`).
"""
function determine_fermi_level_inertia(
    H_R::Dict{Vector{Int},<:SparseMatrixCSC},
    S_R::Dict{Vector{Int},<:SparseMatrixCSC},
    ks::AbstractMatrix{<:Real};
    n_ao::Union{Nothing,Int}=nothing,
    spinful::Union{Nothing,Bool}=nothing,
    electron_count::Union{Nothing,Real}=nothing,
    species::Union{Nothing,AbstractVector}=nothing,
    valence_electrons_per_species::Union{Nothing,AbstractDict}=nothing,
    charge::Union{Nothing,Real}=nothing,
    spin_mode::Union{Nothing,AbstractString,Symbol}=nothing,
    kweights::Union{Nothing,AbstractVector{<:Real}}=nothing,
    has_both_collinear_channels::Bool=true,
    channel_electron_count::Union{Nothing,Real}=nothing,
    e_lo_init::Float64=-40.0,
    e_hi_init::Float64=20.0,
    tol_eV::Float64=1e-6,
    gap_tol_eV::Float64=1e-3,
    dos_delta_eV::Float64=0.05,
    normalize_kweights::Bool=false,
    fp32::Bool=false,
)
    nk = size(ks, 2)
    n_infer = isnothing(n_ao) ? size(first(values(H_R)), 1) : n_ao
    v = validate_fermi_inputs(;
        electron_count, species, valence_electrons_per_species, charge,
        spin_mode, kweights, nk, n_ao=n_infer, spinful,
        has_both_collinear_channels, channel_electron_count,
        smearing_K=0.0, normalize_kweights,
    )
    if !v.ok
        return _fail_result(
            v.status;
            missing_fields=v.missing_fields,
            inconsistency_reasons=v.inconsistency_reasons,
            message=v.message,
            nelec_neutral=v.nelec_neutral,
            charge=v.charge,
            nelec_effective=v.nelec_effective,
            spin_mode=v.spin_mode,
            spin_degeneracy=v.spin_degeneracy,
            smearing_K=v.smearing_K,
            smearing_eV=v.smearing_eV,
        )
    end

    kw = v.kweights
    g_s = v.spin_degeneracy
    nelec_target = v.nelec_effective

    H_list = [_assemble_bloch(H_R, @view(ks[:, ik])) for ik in 1:nk]
    S_list = [_assemble_bloch(S_R, @view(ks[:, ik])) for ik in 1:nk]

    sym_real = InertiaSymbolicHandle(; fp32=fp32)
    sym_complex = InertiaSymbolicHandle(; fp32=fp32)
    eval_calls = Ref(0)

    function eval_counts(shift::Float64)
        eval_calls[] += 1
        cnts = Vector{Int}(undef, nk)
        for ik in 1:nk
            cnts[ik] = occupied_below(H_list[ik], S_list[ik], shift;
                                      sym_real=sym_real, sym_complex=sym_complex, fp32=fp32)
        end
        ntot = g_s * sum(kw[ik] * cnts[ik] for ik in 1:nk)
        return ntot, cnts
    end

    try
        lo = e_lo_init
        hi = e_hi_init
        n_lo, _ = eval_counts(lo)
        n_hi, _ = eval_counts(hi)
        expand = 0
        while n_lo >= nelec_target && expand < 12
            lo -= 40.0 * (1.5^expand)
            n_lo, _ = eval_counts(lo)
            expand += 1
        end
        expand = 0
        while n_hi < nelec_target && expand < 12
            hi += 40.0 * (1.5^expand)
            n_hi, _ = eval_counts(hi)
            expand += 1
        end
        if !(n_lo < nelec_target && n_hi >= nelec_target)
            return _fail_result(
                :bracket_failed;
                message="Failed to bracket nelec_target=$nelec_target in [$lo, $hi] (N(lo)=$n_lo, N(hi)=$n_hi)",
                nelec_neutral=v.nelec_neutral,
                charge=v.charge,
                nelec_effective=nelec_target,
                spin_mode=v.spin_mode,
                spin_degeneracy=g_s,
            )
        end

        a_lo, b_lo = lo, hi
        while (b_lo - a_lo) > tol_eV
            mid = 0.5 * (a_lo + b_lo)
            n_mid, _ = eval_counts(mid)
            if n_mid < nelec_target - 1e-9
                a_lo = mid
            else
                b_lo = mid
            end
        end
        e_vbm_est = b_lo

        a_hi, b_hi = e_vbm_est, hi
        n_probe, c_probe = eval_counts(e_vbm_est + gap_tol_eV)
        is_insulator = false
        vbm_eV = nothing
        cbm_eV = nothing
        gap_eV = 0.0
        ef_eV = e_vbm_est
        dos_ef = 0.0

        n_occ_real = nelec_target / g_s
        n_occ_int = round(Int, n_occ_real)
        uniform_occ = abs(n_occ_real - n_occ_int) <= 1e-8 &&
                      !isempty(c_probe) && all(==(n_occ_int), c_probe)

        if uniform_occ && abs(n_probe - nelec_target) <= 1e-9
            a_hi = e_vbm_est + gap_tol_eV
            b_hi = hi
            while (b_hi - a_hi) > tol_eV
                mid = 0.5 * (a_hi + b_hi)
                n_mid, _ = eval_counts(mid)
                if n_mid <= nelec_target + 1e-9
                    a_hi = mid
                else
                    b_hi = mid
                end
            end
            vbm_eV = e_vbm_est
            cbm_eV = a_hi
            gap_eV = max(0.0, cbm_eV - vbm_eV)
            is_insulator = gap_eV > gap_tol_eV
            ef_eV = 0.5 * (vbm_eV + cbm_eV)
            dos_ef = 0.0
        else
            while (b_hi - a_hi) > tol_eV
                mid = 0.5 * (a_hi + b_hi)
                n_mid, _ = eval_counts(mid)
                if n_mid <= nelec_target + 1e-9
                    a_hi = mid
                else
                    b_hi = mid
                end
            end
            ef_eV = 0.5 * (e_vbm_est + a_hi)
            n_minus, _ = eval_counts(ef_eV - dos_delta_eV)
            n_plus, _ = eval_counts(ef_eV + dos_delta_eV)
            dos_ef = (n_plus - n_minus) / (2.0 * dos_delta_eV)
        end

        return FermiResult(
            :ok, String[], String[],
            is_insulator ? "Exact insulator mid-gap E_F determined via Sylvester inertia" :
                           "Metallic E_F determined via Sylvester inertia",
            ef_eV, is_insulator ? :insulator : :metal,
            vbm_eV, cbm_eV, gap_eV, dos_ef,
            v.nelec_neutral, v.charge, nelec_target, v.spin_mode, g_s,
            0.0, 0.0, :inertia, nothing, nothing, nothing,
            Dict{String,Any}(
                "nk" => nk,
                "inertia_evaluations" => eval_calls[],
                "tol_eV" => tol_eV,
            ),
        )
    finally
        release!(sym_real)
        release!(sym_complex)
    end
end

"""
    determine_fermi_level(d, ks; method=:auto, dense_max_n=512, kwargs...) -> FermiResult

High-level physics-validated Fermi energy entry point operating on an AutoWannier input
bundle `d` (`(; n, spinful, H, S, counts, ...)`) and fractional k-point matrix `ks` (`3 x nk`).
"""
function determine_fermi_level(
    d,
    ks::AbstractMatrix{<:Real};
    method::Symbol=:auto,
    dense_max_n::Int=512,
    electron_count::Union{Nothing,Real}=nothing,
    species::Union{Nothing,AbstractVector}=nothing,
    valence_electrons_per_species::Union{Nothing,AbstractDict}=nothing,
    charge::Union{Nothing,Real}=nothing,
    spin_mode::Union{Nothing,AbstractString,Symbol}=nothing,
    kweights::Union{Nothing,AbstractVector{<:Real}}=nothing,
    has_both_collinear_channels::Bool=true,
    channel_electron_count::Union{Nothing,Real}=nothing,
    smearing_K::Real=0.0,
    smearing_eV::Union{Nothing,Real}=nothing,
    gap_tol_eV::Float64=1e-3,
    tol_eV::Float64=1e-6,
    normalize_kweights::Bool=false,
    fp32::Bool=false,
)
    nk = size(ks, 2)
    v = validate_fermi_inputs(;
        electron_count, species, valence_electrons_per_species, charge,
        spin_mode, kweights, nk, n_ao=d.n, spinful=d.spinful,
        has_both_collinear_channels, channel_electron_count,
        smearing_K, smearing_eV, normalize_kweights,
    )
    if !v.ok
        return _fail_result(
            v.status;
            missing_fields=v.missing_fields,
            inconsistency_reasons=v.inconsistency_reasons,
            message=v.message,
            nelec_neutral=v.nelec_neutral,
            charge=v.charge,
            nelec_effective=v.nelec_effective,
            spin_mode=v.spin_mode,
            spin_degeneracy=v.spin_degeneracy,
            smearing_K=v.smearing_K,
            smearing_eV=v.smearing_eV,
        )
    end

    chosen = method == :auto ? (d.n <= dense_max_n ? :spectrum : :inertia) : method
    if chosen == :inertia
        return determine_fermi_level_inertia(
            d.H, d.S, ks;
            n_ao=d.n, spinful=d.spinful,
            electron_count, species, valence_electrons_per_species,
            charge, spin_mode, kweights,
            has_both_collinear_channels, channel_electron_count,
            tol_eV, gap_tol_eV, normalize_kweights, fp32,
        )
    elseif chosen == :spectrum
        E_k = Vector{Vector{Float64}}(undef, nk)
        E_k_up = nothing
        E_k_dn = nothing
        do_collinear_split = (v.spin_mode == "collinear" && d.spinful && hasproperty(d, :counts))
        if do_collinear_split
            up_ids = Int[]
            dn_ids = Int[]
            start = 0
            for c in d.counts
                h = c ÷ 2
                append!(up_ids, start .+ (1:h))
                append!(dn_ids, start .+ (h+1:c))
                start += c
            end
            E_k_up = Vector{Vector{Float64}}(undef, nk)
            E_k_dn = Vector{Vector{Float64}}(undef, nk)
            for ik in 1:nk
                kv = @view ks[:, ik]
                Hk = Matrix(_assemble_bloch(d.H, kv))
                Sk = Matrix(_assemble_bloch(d.S, kv))
                eu = real.(eigvals(Hermitian(Hk[up_ids, up_ids]), Hermitian(Sk[up_ids, up_ids])))
                ed = real.(eigvals(Hermitian(Hk[dn_ids, dn_ids]), Hermitian(Sk[dn_ids, dn_ids])))
                E_k_up[ik] = sort!(eu)
                E_k_dn[ik] = sort!(ed)
                E_k[ik] = sort!(vcat(eu, ed))
            end
        else
            for ik in 1:nk
                kv = @view ks[:, ik]
                Hk = Matrix(_assemble_bloch(d.H, kv))
                Sk = Matrix(_assemble_bloch(d.S, kv))
                E_k[ik] = sort!(real.(eigvals(Hermitian(Hk), Hermitian(Sk))))
            end
        end
        return determine_fermi_level_spectrum(
            E_k;
            n_ao=d.n,
            electron_count, species, valence_electrons_per_species,
            charge, spin_mode, kweights, spinful=d.spinful,
            has_both_collinear_channels, channel_electron_count,
            smearing_K, smearing_eV, gap_tol_eV, normalize_kweights,
            E_k_up, E_k_dn,
        )
    else
        throw(ArgumentError("Unsupported method=$method; use :auto, :spectrum, or :inertia"))
    end
end

end # module FermiLevel
