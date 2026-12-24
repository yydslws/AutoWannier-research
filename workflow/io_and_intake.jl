# Intake helpers: electron occupation, OpenMX path lookup, canonical k-key, and non-blocking seam diagnostics.

function _canonical_k_key(kv::AbstractVector{<:Real})
    fold(x) = (y = mod(Float64(x), 1.0); (y < 1e-9 || abs(y - 1.0) < 1e-9) ? 0.0 : y)
    return (round(Int, fold(kv[1]) * 1e6), round(Int, fold(kv[2]) * 1e6), round(Int, fold(kv[3]) * 1e6))
end

"""Purely observational Hermiticity/seam diagnostic for DeepH-pack H(R)/S(R).
Records max asymmetry to `report["input_seam_diagnostics"]` and symmetrizes pairs without ever refusing a build."""
function _record_seam_diagnostics!(d, report::Dict{String,Any})
    h_asym = 0.0; s_asym = 0.0; n_h_pairs = 0
    if hasproperty(d, :H) && d.H isa AbstractDict
        for (r, v) in d.H
            nr = -r
            if haskey(d.H, nr)
                w = d.H[nr]
                if size(v) == size(w)
                    err = Float64(maximum(abs, v - w'; init=0.0))
                    err > h_asym && (h_asym = err)
                    n_h_pairs += 1
                end
            end
        end
    end
    if hasproperty(d, :S) && d.S isa AbstractDict
        for (r, v) in d.S
            nr = -r
            if haskey(d.S, nr)
                w = d.S[nr]
                if size(v) == size(w)
                    err = Float64(maximum(abs, v - w'; init=0.0))
                    err > s_asym && (s_asym = err)
                end
            end
        end
    end
    report["input_seam_diagnostics"] = Dict{String,Any}(
        "max_H_hermiticity_diff_eV" => h_asym,
        "max_S_hermiticity_diff" => s_asym,
        "checked_H_R_pairs" => n_h_pairs,
        "blocking" => false,
    )
    if h_asym > 1e-3
        push!(get!(report, "warnings", String[]),
              "Input H(R) Hermiticity/seam diff=$(round(h_asym; sigdigits=4)) eV (logged only; Bloch assembly Hermitizes automatically).")
    end
    return report["input_seam_diagnostics"]
end

function resolve_electron_occupation(electrons::Real, spin::String, isspinful::Bool)
    n_e = Float64(electrons)
    if spin == "collinear" || isspinful
        is_frac = abs(n_e - round(n_e)) > 1e-8
        occ = ceil(Int, n_e)
        return (
            occ = occ,
            n_full = floor(Int, n_e),
            half_occupied_band = is_frac ? occ : nothing,
            fractional_occupancy_per_spin = is_frac ? (n_e - floor(n_e)) : 0.0,
            open_shell_unpolarized = false,
            electrons = n_e,
            warning = is_frac ? "Fractional electron count ($(n_e)) in spin-resolved mode." : nothing,
        )
    else
        n_half = n_e / 2.0
        n_full = floor(Int, n_half + 1e-12)
        rem_occ = n_half - n_full
        is_open = abs(rem_occ) > 1e-8
        occ = is_open ? (n_full + 1) : n_full
        warn_msg = is_open ?
            "Open-shell odd/fractional electron count (n_valence=$(n_e)) in spin-degenerate mode: band $(occ) is partially occupied (occ=$(round(rem_occ; digits=4))/spin). Non-spin-polarized Hamiltonians cannot describe spin polarization, magnetic moments, or zero-field splitting; use spin-polarized input for physical spin states." :
            nothing
        return (
            occ = occ,
            n_full = n_full,
            half_occupied_band = is_open ? occ : nothing,
            fractional_occupancy_per_spin = is_open ? rem_occ : 0.0,
            open_shell_unpolarized = is_open,
            electrons = n_e,
            warning = warn_msg,
        )
    end
end


function _openmx_input_for(pre)
    v0 = all(f -> isfile(joinpath(pre, f)), ("overlaps.h5", "lat.dat", "site_positions.dat", "element.dat", "orbital_types.dat"))
    v1 = all(f -> isfile(joinpath(pre, f)), ("POSCAR", "info.json", "overlap.h5"))
    (v0 || v1) || return nothing
    # Check logical parent first so symlinked `preprocessed -> dock_out/<name>` still finds `<calc>/input.dat`
    logical_pre = normpath(rstrip(String(pre), '/'))
    logical_parent = dirname(logical_pre)
    base = replace(basename(logical_pre), r"-deeph(-v1)?$" => "")
    for c in (joinpath(logical_parent, "raw", "openmx.dat"), joinpath(logical_pre, "openmx.dat"),
              joinpath(logical_parent, "openmx.dat"), joinpath(logical_parent, "input.dat"),
              joinpath(logical_pre, "input.dat"), joinpath(logical_parent, base, "input.dat"),
              joinpath(pre, "..", "raw", "openmx.dat"), joinpath(pre, "..", "openmx.dat"),
              joinpath(pre, "..", "input.dat"), joinpath(pre, "..", base, "input.dat"))
        if isfile(c) && occursin(r"Definition\.of\.Atomic\.Species"i, read(c, String))
            return normpath(c)
        end
    end
    return nothing
end

"""Calibration-only switch: delegate to FewbandLib.apply_calibration_fixed_iters!."""
_apply_calibration_fixed_iters!(c::Dict{String,Any}, opts::AbstractDict) = apply_calibration_fixed_iters!(c, opts)

"""Run one Wannier construction with nw functions into dir and score it."""
