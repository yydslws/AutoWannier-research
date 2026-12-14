module GatedMDR

using LinearAlgebra
using JSON

if !isdefined(@__MODULE__, :FewbandScore)
    include(joinpath(@__DIR__, "fewband_score.jl"))
end
using .FewbandScore

export VERIFIED_BERRY_METHODS,
       GatedMDRResult,
       read_centres_xyz,
       check_mdr_physical_gates,
       build_mdr_hamiltonian,
       write_hr_dat,
       evaluate_gated_mdr,
       gated_mdr_result_to_dict

const VERIFIED_BERRY_METHODS = Set([
    "marzari_vanderbilt_berry_phase",
    "berry_phase_mv",
    "mv_berry_phase",
])

struct GatedMDRResult
    accepted::Bool
    selected_mode::Symbol
    reject_reasons::Vector{String}
    gate_berry_centers::Bool
    gate_localization::Bool
    gate_hermiticity::Bool
    gate_reference_bands::Bool
    max_sqrt_omega_A::Float64
    min_periodic_L_A::Float64
    localization_ratio::Float64
    alpha::Float64
    ws_rms_meV::Union{Nothing,Float64}
    mdr_rms_meV::Union{Nothing,Float64}
    selected_rms_meV::Union{Nothing,Float64}
    ws_max_meV::Union{Nothing,Float64}
    mdr_max_meV::Union{Nothing,Float64}
    selected_max_meV::Union{Nothing,Float64}
    ws_spurious::Int
    mdr_spurious::Union{Nothing,Int}
    selected_spurious::Int
    rel_rms_improvement_pct::Float64
    hermiticity_residual_eV::Float64
    cells::Matrix{Float64}
    weights::Vector{Float64}
    H_R::Array{ComplexF64,3}
    diagnostics::Dict{String,Any}
end

function gated_mdr_result_to_dict(r::GatedMDRResult)
    return Dict{String,Any}(
        "accepted" => r.accepted,
        "selected_mode" => String(r.selected_mode),
        "reject_reasons" => copy(r.reject_reasons),
        "gate_berry_centers" => r.gate_berry_centers,
        "gate_localization" => r.gate_localization,
        "gate_hermiticity" => r.gate_hermiticity,
        "gate_reference_bands" => r.gate_reference_bands,
        "max_sqrt_omega_A" => r.max_sqrt_omega_A,
        "min_periodic_L_A" => r.min_periodic_L_A,
        "localization_ratio" => r.localization_ratio,
        "alpha" => r.alpha,
        "ws_rms_meV" => r.ws_rms_meV,
        "mdr_rms_meV" => r.mdr_rms_meV,
        "selected_rms_meV" => r.selected_rms_meV,
        "ws_max_meV" => r.ws_max_meV,
        "mdr_max_meV" => r.mdr_max_meV,
        "selected_max_meV" => r.selected_max_meV,
        "ws_spurious" => r.ws_spurious,
        "mdr_spurious" => r.mdr_spurious,
        "selected_spurious" => r.selected_spurious,
        "rel_rms_improvement_pct" => r.rel_rms_improvement_pct,
        "hermiticity_residual_eV" => r.hermiticity_residual_eV,
        "selected_nr" => size(r.cells, 1),
        "diagnostics" => copy(r.diagnostics),
    )
end

"""Read Cartesian Wannier centers (`3 x nw`, Angstrom) from `wannier90_centres.xyz`."""
function read_centres_xyz(path::AbstractString)
    lines = readlines(path)
    length(lines) >= 2 || error("Malformed centres xyz file: $path")
    centers = Vector{NTuple{3,Float64}}()
    for line in lines[3:end]
        parts = split(strip(line))
        length(parts) >= 4 || continue
        parts[1] == "X" || continue
        push!(centers, (parse(Float64, parts[2]), parse(Float64, parts[3]), parse(Float64, parts[4])))
    end
    nw = length(centers)
    mat = Matrix{Float64}(undef, 3, nw)
    for m in 1:nw
        mat[1, m], mat[2, m], mat[3, m] = centers[m]
    end
    return mat
end

function _is_verified_berry_method(centres_method)
    isnothing(centres_method) && return false
    return lowercase(strip(String(centres_method))) in VERIFIED_BERRY_METHODS
end

"""
    check_mdr_physical_gates(; centers, centres_method, spreads, lattice, kmesh,
        periodic_axes=nothing, alpha=0.25, localization_length_mode=:bvk_supercell)

Evaluate pre-construction physical safety gates for Minimal-Distance Replica (`ws_distance`):
1. Exact Marzari-Vanderbilt Berry-phase centers required (strictly rejects Mulliken or unverified centers).
2. Localization safety: `max_n sqrt(Omega_n) < alpha * min_periodic_L`
   where `min_periodic_L` is the minimum periodic Born-von Karman supercell length
   `min_{d periodic} N_d * ||a_d||` (or unit-cell length if `localization_length_mode == :unit_cell`).
"""
function check_mdr_physical_gates(;
    centers::AbstractMatrix{<:Real},
    centres_method,
    spreads::AbstractVector{<:Real},
    lattice::AbstractMatrix{<:Real},
    kmesh::AbstractVector{<:Integer},
    periodic_axes::Union{Nothing,NTuple{3,Bool},AbstractVector{Bool}}=nothing,
    alpha::Float64=0.25,
    localization_length_mode::Symbol=:bvk_supercell,
)
    reasons = String[]
    size(lattice) == (3, 3) || throw(ArgumentError("lattice must be 3x3"))
    length(kmesh) == 3 || throw(ArgumentError("kmesh must have length 3"))
    nw = size(centers, 2)
    size(centers, 1) == 3 || throw(ArgumentError("centers must be 3 x nw"))

    # Gate 1: Exact Marzari-Vanderbilt Berry centers (NEVER Mulliken!)
    berry_ok = _is_verified_berry_method(centres_method) && nw > 0 && all(isfinite, centers)
    if !berry_ok
        push!(reasons, "gate_berry_centers_failed: centres_method=$(repr(centres_method)) is not verified Marzari-Vanderbilt Berry-phase")
    end

    # Gate 2: Localization safety max_n sqrt(Omega_n) < alpha * min_periodic_L
    p_axes = if isnothing(periodic_axes)
        (kmesh[1] > 1, kmesh[2] > 1, kmesh[3] > 1)
    else
        (Bool(periodic_axes[1]), Bool(periodic_axes[2]), Bool(periodic_axes[3]))
    end
    lat_lens = [norm(@view(lattice[:, ax])) for ax in 1:3]
    bvk_lens = [Float64(max(1, kmesh[ax])) * lat_lens[ax] for ax in 1:3]

    p_unit = [lat_lens[ax] for ax in 1:3 if p_axes[ax]]
    p_bvk = [bvk_lens[ax] for ax in 1:3 if p_axes[ax]]
    min_L_unit = isempty(p_unit) ? minimum(lat_lens) : minimum(p_unit)
    min_L_bvk = isempty(p_bvk) ? minimum(bvk_lens) : minimum(p_bvk)
    min_L = if localization_length_mode == :bvk_supercell
        min_L_bvk
    elseif localization_length_mode == :unit_cell
        min_L_unit
    else
        throw(ArgumentError("Unsupported localization_length_mode=$localization_length_mode"))
    end

    spreads_ok = !isempty(spreads) && all(x -> isfinite(x) && x >= 0.0, spreads)
    max_sqrt_omega = spreads_ok ? sqrt(Float64(maximum(spreads))) : Inf
    loc_ratio = (isfinite(max_sqrt_omega) && min_L > 0.0) ? (max_sqrt_omega / min_L) : Inf
    loc_ok = spreads_ok && min_L > 0.0 && (max_sqrt_omega < alpha * min_L)
    if !loc_ok
        push!(reasons, "gate_localization_failed: max_sqrt_omega=$(round(max_sqrt_omega; digits=3)) A >= alpha*min_periodic_L=$(round(alpha * min_L; digits=3)) A (ratio=$(round(loc_ratio; digits=4)), alpha=$alpha, mode=$localization_length_mode)")
    end

    return (;
        berry_ok,
        loc_ok,
        max_sqrt_omega_A=max_sqrt_omega,
        min_periodic_L_A=min_L,
        min_L_unit_A=min_L_unit,
        min_L_bvk_A=min_L_bvk,
        localization_ratio=loc_ratio,
        spread_ratio_unit=min_L_unit > 0.0 ? max_sqrt_omega / min_L_unit : Inf,
        spread_ratio_bvk=min_L_bvk > 0.0 ? max_sqrt_omega / min_L_bvk : Inf,
        periodic_axes=p_axes,
        reasons,
    )
end

"""
    build_mdr_hamiltonian(cells, weights, H_R, lattice, kmesh, centers;
        tie_tol_A=1e-5, search_radius=3)

Construct the Minimal-Distance Replica (`ws_distance`) tight-binding Hamiltonian from
standard Wigner-Seitz `(cells, weights, H_R)` using exact symmetric tie-averaging across
all equidistant supercell lattice shifts `T = (t1*N1, t2*N2, t3*N3)` minimizing
`||A*(R + T) + r_n - r_m||_2`.

Properties guaranteed by construction:
- Exact on-grid invariance: `H_mdr(k_mesh) == H_ws(k_mesh)` to machine precision because
  `exp(2*pi*i * k_mesh . T) == 1`.
- Exact Hermiticity: `T in T_mn(R) <==> -T in T_nm(-R)`, so symmetric tie-averaging
  preserves `H_mdr(-R') == H_mdr(R')'` to machine precision.
"""
function build_mdr_hamiltonian(
    cells::AbstractMatrix{<:Real},
    weights::AbstractVector{<:Real},
    H_R::Array{ComplexF64,3},
    lattice::AbstractMatrix{<:Real},
    kmesh::AbstractVector{<:Integer},
    centers::AbstractMatrix{<:Real};
    tie_tol_A::Float64=1e-5,
    search_radius::Int=3,
)
    nw = size(H_R, 1)
    nr = size(H_R, 3)
    size(H_R, 2) == nw || throw(ArgumentError("H_R must be nw x nw x nr"))
    size(cells, 1) == nr && size(cells, 2) == 3 || throw(ArgumentError("cells must be nr x 3"))
    length(weights) == nr || throw(ArgumentError("weights length must match nr"))
    size(centers) == (3, nw) || throw(ArgumentError("centers must be 3 x nw"))
    size(lattice) == (3, 3) || throw(ArgumentError("lattice must be 3 x 3"))
    length(kmesh) == 3 || throw(ArgumentError("kmesh must have length 3"))

    A = Matrix{Float64}(lattice)
    A_inv = inv(A)
    N1, N2, N3 = Int(kmesh[1]), Int(kmesh[2]), Int(kmesh[3])
    # Precompute fractional centers to center the integer supercell shift search
    c_frac = A_inv * Matrix{Float64}(centers) # 3 x nw
    C_cart = Matrix{Float64}(centers)

    # Supercell lattice vectors A_sc = [N1*a1, N2*a2, N3*a3]
    a1 = @view A[:, 1]
    a2 = @view A[:, 2]
    a3 = @view A[:, 3]
    A1x, A1y, A1z = N1 * a1[1], N1 * a1[2], N1 * a1[3]
    A2x, A2y, A2z = N2 * a2[1], N2 * a2[2], N2 * a2[3]
    A3x, A3y, A3z = N3 * a3[1], N3 * a3[2], N3 * a3[3]

    # Map shifted lattice vector R' = (R1', R2', R3') => nw x nw block
    mdr_blocks = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
    n_shifted = 0
    n_tied = 0
    max_tie_mult = 1

    # Reusable buffer for optimal shifts per (r, m, n)
    best_T = Vector{NTuple{3,Int}}()
    sizehint!(best_T, 16)

    @inbounds for r in 1:nr
        R1 = round(Int, cells[r, 1])
        R2 = round(Int, cells[r, 2])
        R3 = round(Int, cells[r, 3])
        inv_w = 1.0 / Float64(weights[r])
        Rcart_x = a1[1] * R1 + a2[1] * R2 + a3[1] * R3
        Rcart_y = a1[2] * R1 + a2[2] * R2 + a3[2] * R3
        Rcart_z = a1[3] * R1 + a2[3] * R2 + a3[3] * R3

        for n in 1:nw
            rnx, rny, rnz = C_cart[1, n], C_cart[2, n], C_cart[3, n]
            fn1, fn2, fn3 = c_frac[1, n], c_frac[2, n], c_frac[3, n]
            for m in 1:nw
                hval = H_R[m, n, r] * inv_w
                # Base vector d0 = A*R + r_n - r_m
                d0x = Rcart_x + rnx - C_cart[1, m]
                d0y = Rcart_y + rny - C_cart[2, m]
                d0z = Rcart_z + rnz - C_cart[3, m]

                # Center integer search around nearest supercell shift t0
                t1_0 = N1 > 1 ? -round(Int, (R1 + fn1 - c_frac[1, m]) / N1) : 0
                t2_0 = N2 > 1 ? -round(Int, (R2 + fn2 - c_frac[2, m]) / N2) : 0
                t3_0 = N3 > 1 ? -round(Int, (R3 + fn3 - c_frac[3, m]) / N3) : 0

                r1_rng = N1 > 1 ? ((t1_0 - search_radius):(t1_0 + search_radius)) : (0:0)
                r2_rng = N2 > 1 ? ((t2_0 - search_radius):(t2_0 + search_radius)) : (0:0)
                r3_rng = N3 > 1 ? ((t3_0 - search_radius):(t3_0 + search_radius)) : (0:0)

                min_d2 = Inf
                for t1 in r1_rng, t2 in r2_rng, t3 in r3_rng
                    dx = d0x + t1 * A1x + t2 * A2x + t3 * A3x
                    dy = d0y + t1 * A1y + t2 * A2y + t3 * A3y
                    dz = d0z + t1 * A1z + t2 * A2z + t3 * A3z
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 < min_d2
                        min_d2 = d2
                    end
                end
                min_d = sqrt(min_d2)
                d_thresh2 = (min_d + tie_tol_A)^2

                empty!(best_T)
                for t1 in r1_rng, t2 in r2_rng, t3 in r3_rng
                    dx = d0x + t1 * A1x + t2 * A2x + t3 * A3x
                    dy = d0y + t1 * A1y + t2 * A2y + t3 * A3y
                    dz = d0z + t1 * A1z + t2 * A2z + t3 * A3z
                    d2 = dx * dx + dy * dy + dz * dz
                    if d2 <= d_thresh2
                        push!(best_T, (t1 * N1, t2 * N2, t3 * N3))
                    end
                end

                mult = length(best_T)
                if mult > 1
                    n_tied += 1
                    mult > max_tie_mult && (max_tie_mult = mult)
                end
                if !(mult == 1 && best_T[1] == (0, 0, 0))
                    n_shifted += 1
                end

                contrib = hval / Float64(mult)
                for (T1, T2, T3) in best_T
                    Rnew = (R1 + T1, R2 + T2, R3 + T3)
                    blk = get!(mdr_blocks, Rnew) do
                        zeros(ComplexF64, nw, nw)
                    end
                    blk[m, n] += contrib
                end
            end
        end
    end

    # Sort R-vectors lexicographically for deterministic output
    R_keys = sort!(collect(keys(mdr_blocks)))
    nr_new = length(R_keys)
    cells_new = Matrix{Float64}(undef, nr_new, 3)
    weights_new = ones(Float64, nr_new)
    H_new = Array{ComplexF64,3}(undef, nw, nw, nr_new)

    herm_res = 0.0
    for (idx, Rk) in enumerate(R_keys)
        cells_new[idx, 1] = Float64(Rk[1])
        cells_new[idx, 2] = Float64(Rk[2])
        cells_new[idx, 3] = Float64(Rk[3])
        blk = mdr_blocks[Rk]
        H_new[:, :, idx] = blk
        neg_R = (-Rk[1], -Rk[2], -Rk[3])
        if haskey(mdr_blocks, neg_R)
            diff = maximum(abs, blk .- adjoint(mdr_blocks[neg_R]))
            diff > herm_res && (herm_res = diff)
        else
            mx = maximum(abs, blk)
            mx > herm_res && (herm_res = mx)
        end
    end

    return (;
        cells=cells_new,
        weights=weights_new,
        H_R=H_new,
        n_shifted_triples=n_shifted,
        n_tied_triples=n_tied,
        max_tie_multiplicity=max_tie_mult,
        hermiticity_residual_eV=herm_res,
    )
end

"""Write `(cells, weights, H_R)` in standard Wannier90 `*_hr.dat` format."""
function write_hr_dat(
    path::AbstractString,
    cells::AbstractMatrix{<:Real},
    weights::AbstractVector{<:Real},
    H_R::Array{ComplexF64,3};
    header::AbstractString="AutoWannier GatedMDR tight-binding Hamiltonian",
)
    nw = size(H_R, 1)
    nr = size(H_R, 3)
    open(path, "w") do io
        println(io, header)
        println(io, " ", nw)
        println(io, " ", nr)
        for i in 1:nr
            print(io, lpad(string(round(Int, weights[i])), 5))
            if i % 15 == 0 || i == nr
                println(io)
            end
        end
        for r in 1:nr
            r1 = round(Int, cells[r, 1])
            r2 = round(Int, cells[r, 2])
            r3 = round(Int, cells[r, 3])
            for n in 1:nw, m in 1:nw
                v = H_R[m, n, r]
                println(io,
                    lpad(r1, 5), lpad(r2, 5), lpad(r3, 5),
                    lpad(m, 5), lpad(n, 5),
                    "  ", real(v), "  ", imag(v))
            end
        end
    end
    return path
end

"""
    evaluate_gated_mdr(cells, weights, H_R, lattice, kmesh, centers, spreads, ref_data;
        centres_method, periodic_axes=nothing, alpha=0.25,
        localization_length_mode=:bvk_supercell, tie_tol_A=1e-5, search_radius=3,
        hermiticity_tol_eV=1e-10, min_rel_improvement=0.0,
        max_error_tol_ratio=1.05, max_error_abs_slack_meV=0.05,
        compute_shadow_metrics=false) -> GatedMDRResult

Strictly gated Minimal-Distance Replica (`ws_distance`) evaluator.
Fail-closed to standard Wigner-Seitz whenever ANY of the 4 physical gates triggers:
  1. Exact Marzari-Vanderbilt Berry centers required (never Mulliken).
  2. Localization safety: `max_n sqrt(Omega_n) < alpha * min_periodic_L`.
  3. Exact symmetric tie-averaging & Hermiticity residual `<= hermiticity_tol_eV`.
  4. Off-grid / high-symmetry reference band verification: MDR must not introduce
     spurious states, must not worsen target RMS (`mdr_rms <= ws_rms * (1 - min_rel_improvement)`),
     and must not degrade max error beyond `max(ws_max * max_error_tol_ratio, ws_max + max_error_abs_slack_meV)`.
"""
function evaluate_gated_mdr(
    cells::AbstractMatrix{<:Real},
    weights::AbstractVector{<:Real},
    H_R::Array{ComplexF64,3},
    lattice::AbstractMatrix{<:Real},
    kmesh::AbstractVector{<:Integer},
    centers::AbstractMatrix{<:Real},
    spreads::AbstractVector{<:Real},
    ref_data::AbstractDict;
    centres_method=nothing,
    periodic_axes::Union{Nothing,NTuple{3,Bool},AbstractVector{Bool}}=nothing,
    alpha::Float64=0.25,
    localization_length_mode::Symbol=:bvk_supercell,
    tie_tol_A::Float64=1e-5,
    search_radius::Int=3,
    hermiticity_tol_eV::Float64=1e-10,
    min_rel_improvement::Float64=1e-6,
    max_error_tol_ratio::Float64=1.05,
    max_error_abs_slack_meV::Float64=0.05,
    compute_shadow_metrics::Bool=false,
)
    ws_cells = Matrix{Float64}(cells)
    ws_weights = Float64.(collect(weights))
    ws_metrics = score_hr(ws_cells, ws_weights, H_R, ref_data)
    ws_rms = ws_metrics["target_rms_meV"]
    ws_max = ws_metrics["target_max_meV"]
    ws_spur = Int(ws_metrics["spurious_count"])

    pg = check_mdr_physical_gates(;
        centers, centres_method, spreads, lattice, kmesh,
        periodic_axes, alpha, localization_length_mode,
    )
    reasons = copy(pg.reasons)

    # Short-circuit if pre-construction physical gates failed (unless shadow benchmarking requested)
    if !(pg.berry_ok && pg.loc_ok) && !compute_shadow_metrics
        return GatedMDRResult(
            false, :standard_ws, reasons,
            pg.berry_ok, pg.loc_ok, false, false,
            pg.max_sqrt_omega_A, pg.min_periodic_L_A, pg.localization_ratio, alpha,
            ws_rms, nothing, ws_rms,
            ws_max, nothing, ws_max,
            ws_spur, nothing, ws_spur,
            0.0, NaN,
            ws_cells, ws_weights, H_R,
            Dict{String,Any}(
                "min_L_unit_A" => pg.min_L_unit_A,
                "min_L_bvk_A" => pg.min_L_bvk_A,
                "spread_ratio_unit" => pg.spread_ratio_unit,
                "spread_ratio_bvk" => pg.spread_ratio_bvk,
                "short_circuited" => true,
            ),
        )
    end

    # Build candidate MDR Hamiltonian with exact symmetric tie-averaging
    mdr = build_mdr_hamiltonian(ws_cells, ws_weights, H_R, lattice, kmesh, centers;
                                tie_tol_A, search_radius)
    herm_ok = isfinite(mdr.hermiticity_residual_eV) && (mdr.hermiticity_residual_eV <= hermiticity_tol_eV)
    if !herm_ok
        push!(reasons, "gate_hermiticity_failed: residual=$(mdr.hermiticity_residual_eV) eV > $hermiticity_tol_eV eV")
    end

    mdr_metrics = score_hr(mdr.cells, mdr.weights, mdr.H_R, ref_data)
    mdr_rms = mdr_metrics["target_rms_meV"]
    mdr_max = mdr_metrics["target_max_meV"]
    mdr_spur = Int(mdr_metrics["spurious_count"])

    ref_ok = true
    if isnothing(ws_rms) || isnothing(mdr_rms)
        ref_ok = false
        push!(reasons, "gate_reference_bands_failed: incomplete target matching (ws_rms=$ws_rms, mdr_rms=$mdr_rms)")
    else
        if mdr_spur > ws_spur
            ref_ok = false
            push!(reasons, "gate_reference_bands_failed: spurious states increased ($ws_spur -> $mdr_spur)")
        end
        rms_limit = ws_rms * (1.0 - min_rel_improvement)
        if mdr_rms > rms_limit + 1e-12
            ref_ok = false
            push!(reasons, "gate_reference_bands_failed: target RMS did not improve/hold ($(round(ws_rms; digits=5)) -> $(round(mdr_rms; digits=5)) meV)")
        end
        if !isnothing(ws_max) && !isnothing(mdr_max)
            max_limit = max(ws_max * max_error_tol_ratio, ws_max + max_error_abs_slack_meV)
            if mdr_max > max_limit + 1e-12
                ref_ok = false
                push!(reasons, "gate_reference_bands_failed: max error degraded ($(round(ws_max; digits=5)) -> $(round(mdr_max; digits=5)) meV > limit $(round(max_limit; digits=5)) meV)")
            end
        end
    end

    accepted = pg.berry_ok && pg.loc_ok && herm_ok && ref_ok
    rel_gain_pct = (!isnothing(ws_rms) && !isnothing(mdr_rms) && ws_rms > 0.0) ?
        100.0 * (ws_rms - mdr_rms) / ws_rms : 0.0

    diag = Dict{String,Any}(
        "min_L_unit_A" => pg.min_L_unit_A,
        "min_L_bvk_A" => pg.min_L_bvk_A,
        "spread_ratio_unit" => pg.spread_ratio_unit,
        "spread_ratio_bvk" => pg.spread_ratio_bvk,
        "short_circuited" => false,
        "mdr_nr" => size(mdr.cells, 1),
        "ws_nr" => size(ws_cells, 1),
        "n_shifted_triples" => mdr.n_shifted_triples,
        "n_tied_triples" => mdr.n_tied_triples,
        "max_tie_multiplicity" => mdr.max_tie_multiplicity,
        "shadow_rel_rms_improvement_pct" => rel_gain_pct,
    )

    if accepted
        return GatedMDRResult(
            true, :gated_mdr, String[],
            pg.berry_ok, pg.loc_ok, herm_ok, ref_ok,
            pg.max_sqrt_omega_A, pg.min_periodic_L_A, pg.localization_ratio, alpha,
            ws_rms, mdr_rms, mdr_rms,
            ws_max, mdr_max, mdr_max,
            ws_spur, mdr_spur, mdr_spur,
            rel_gain_pct, mdr.hermiticity_residual_eV,
            mdr.cells, mdr.weights, mdr.H_R, diag,
        )
    else
        return GatedMDRResult(
            false, :standard_ws, reasons,
            pg.berry_ok, pg.loc_ok, herm_ok, ref_ok,
            pg.max_sqrt_omega_A, pg.min_periodic_L_A, pg.localization_ratio, alpha,
            ws_rms, mdr_rms, ws_rms,
            ws_max, mdr_max, ws_max,
            ws_spur, mdr_spur, ws_spur,
            0.0, mdr.hermiticity_residual_eV,
            ws_cells, ws_weights, H_R, diag,
        )
    end
end

end # module GatedMDR
