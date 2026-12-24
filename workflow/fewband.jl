using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, TOML, SHA, Statistics
const ROOT = dirname(@__DIR__)
for file in ("scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl",
             "scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl",
             "workflow/solver_inputs.jl")
    include(joinpath(ROOT,file))
end
include("inertia.jl")
include(joinpath(@__DIR__, "window_bracket.jl"))
include(joinpath(@__DIR__, "inertia_recover.jl"))
include(joinpath(@__DIR__, "subspace_policy.jl"))
include(joinpath(@__DIR__, "outer_buffer_policy.jl"))
include(joinpath(@__DIR__, "ao_window_budget.jl"))
include(joinpath(@__DIR__, "diagnostic_router.jl"))
include(joinpath(@__DIR__, "nw_feasible.jl"))   # tasks 40-42: feasible NW range, NB need, mesh cap
include(joinpath(@__DIR__, "nb_cache_range.jl"))  # task 71: cached-spectrum NB planner
include(joinpath(@__DIR__, "metal_search.jl"))  # tasks 46-47: one metal comparison; NW search on a refined mesh
include(joinpath(@__DIR__, "solver_precision_policy.jl"))  # task 54/57: unified precision & compression helpers
include(joinpath(@__DIR__, "shifted_correction.jl"))
include(joinpath(@__DIR__, "shifted_delivery_io.jl"))
include(joinpath(@__DIR__, "shifted_select.jl"))
isfile(joinpath(@__DIR__, "shifted_probe.jl")) && include(joinpath(@__DIR__, "shifted_probe.jl"))
include(joinpath(@__DIR__, "screening_hr_mem.jl"))
include(joinpath(@__DIR__, "metal_startup_policy.jl"))
include(joinpath(@__DIR__, "defect_guided_select.jl"))
include(joinpath(@__DIR__, "adaptive_nb_coverage.jl"))
include(joinpath(@__DIR__, "incremental_overlap.jl"))
include(joinpath(@__DIR__, "incremental_nb_expand.jl"))
include(joinpath(@__DIR__, "adaptive_nw_svd.jl"))
include(joinpath(@__DIR__, "adaptive_alpha_fit.jl"))
include(joinpath(@__DIR__, "adaptive_selector.jl"))
include(joinpath(@__DIR__, "adaptive_loop_bridge.jl"))
include(joinpath(@__DIR__, "trs_gauge_align.jl"))
include(joinpath(@__DIR__, "discriminative_probe.jl"))
include(joinpath(@__DIR__, "adaptive_pred_select.jl"))
include(joinpath(@__DIR__, "shifted_auto_hook.jl"))
using .SolverPrecisionPolicy
include("fewband_lib.jl")
include(joinpath(@__DIR__, "fewband_score.jl"))
include(joinpath(@__DIR__, "fermi_level.jl"))
include(joinpath(@__DIR__, "atomic_valence.jl"))
include(joinpath(@__DIR__, "physical_predicates.jl"))
include(joinpath(@__DIR__, "mdr_ws.jl"))
include("w90_bridge.jl")
include("reconstruct_w_ao.jl")
include("spin_mode.jl")
include("input_validate.jl")
include(joinpath(@__DIR__, "solver_backend.jl"))
include(joinpath(@__DIR__, "dock_bridge.jl"))
include(joinpath(@__DIR__, "pdwf_shells.jl"))
include(joinpath(@__DIR__, "lcao_projectability.jl"))
include(joinpath(@__DIR__, "unsupervised_gate.jl"))
include(joinpath(@__DIR__, "pdwf_auto_loop.jl"))
include(joinpath(@__DIR__, "subspace_recovery.jl"))
include(joinpath(@__DIR__, "fixed_basis_compress.jl"))
include(joinpath(@__DIR__, "joint_compress.jl"))
include(joinpath(@__DIR__, "residual_wiring.jl"))
include(joinpath(@__DIR__, "analytic_velocity.jl"))
using .LCAOProjectability
using .UnsupervisedGate
using .PDWFAutoLoop
using .FewbandLib
using .FewbandScore
using .FermiLevel
using .AtomicValence
import .PhysicalPredicates
using .GatedMDR
using .AOWindowBudget
using .DiagnosticRouter
const job = job_scdm_entanglement
include(joinpath(ROOT, "continuous_gauge.jl"))
include(joinpath(@__DIR__, "incremental_wannier.jl"))
include(joinpath(@__DIR__, "primitive_unfold.jl"))
include(joinpath(@__DIR__, "supercell_guard.jl"))
include(joinpath(@__DIR__, "defect_extract.jl"))
include(joinpath(@__DIR__, "adaptive_kmesh.jl"))
include(joinpath(@__DIR__, "config_derivatives.jl"))
Core.eval(job_scdm_entanglement, :(isdefined(@__MODULE__, :near_fermi_mixed_precision) || include(joinpath($(ROOT), "workflow", "mixed_precision_solver.jl"))))
using .continuous_gauge
using .IncrementalWannier
using .PrimitiveUnfold
using .DefectExtract
using .AdaptiveKMesh
using .ConfigDerivatives

"""Resolve band occupation and open-shell spin-degeneracy diagnostics for integer or odd electron counts.
Never silently treats an odd-electron non-spin-polarized system as closed-shell: returns exact full-band count,
half-occupied band index, fractional occupancy per spin, and an explicit warning string."""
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

function _bloch_pos_sparse(blocks::Dict{Vector{Int}, <:SparseMatrixCSC}, k)
    first_val = first(values(blocks))
    n = size(first_val, 1)
    acc = spzeros(ComplexF64, n, n)
    for (r, v) in blocks
        acc = acc + cis(2π * dot(k, r)) * v
    end
    return acc
end

"""Exact polar-unitary matrix logarithm L = log(U_M) where U_M = M (M'M)^(-1/2).
Uses SVD + Schur decomposition (exact anti-Hermitian to machine precision, strips positive-definite
quantum-metric shrinkage exp(-1/2 b^2 g) from both diagonal and off-diagonal Berry connection terms)."""
function _unitary_polar_log(M::AbstractMatrix{ComplexF64})
    F = svd(M)
    U_M = F.U * F.Vt
    S_schur = schur(U_M)
    Z = S_schur.Z
    vals = diag(S_schur.T)
    L = Z * (Diagonal(im .* angle.(vals)) * Z')
    return 0.5 .* (L .- L'), minimum(F.S)
end

function _apply_bloch_rpos_taylor(S_R::Dict{Vector{Int}, <:SparseMatrixCSC},
                                  R_pos, orb_pos::AbstractMatrix{Float64}, lattice::AbstractMatrix{Float64},
                                  kfull::AbstractVector{Float64}, b_vec::AbstractVector{Float64},
                                  Wk::AbstractMatrix{ComplexF64}, Wkb::AbstractMatrix{ComplexF64})
    # Streaming sparse midpoint-phased 1st-order Taylor expansion of <0 mu| e^{-i b.r} |R nu>:
    #   I_R(b) ≈ exp(-i b.r_mid) * [ S(R) - i b.(X(R) - r_mid * S(R)) ]
    # exact to O(b^2) and strictly gauge-covariant, without ever allocating dense n_ao x n_ao!
    n_ao, nw = size(Wkb)
    b3 = zeros(Float64, 3)
    b3[1:length(b_vec)] .= b_vec
    ph_orb = cis.(-0.5 .* (transpose(orb_pos) * b3)) # exp(-i/2 b.tau_mu)
    dot_orb = 0.5 .* (transpose(orb_pos) * b3)       # 0.5 * (b.tau_mu)
    V_kb = ph_orb .* Wkb
    Vd_kb = (dot_orb .* ph_orb) .* Wkb
    acc = zeros(ComplexF64, n_ao, nw)
    acc_d = zeros(ComplexF64, n_ao, nw)
    # Accumulate S(R) terms: exp(-i/2 b.R) * (1 + i b.r_mid) S(R)
    # Using r_mid = 0.5*(tau_i + tau_j + R):
    #   ph_mid = ph_orb[i] * ph_orb[j] * cis(-0.5 * b.R)
    #   S_term = ph_mid * (1 + i*(0.5*b.R + dot_orb[i] + dot_orb[j])) * S(R)
    for (R, Sblk) in S_R
        R_c = lattice * Float64.(R)
        bR = dot(b3, R_c)
        c_ph = cis(2π * dot(kfull, R) - 0.5 * bR)
        # (1 + i * 0.5 * bR) * Sblk * V_kb + i * Sblk * Vd_kb
        mul!(acc, Sblk, V_kb, c_ph * complex(1.0, 0.5 * bR), one(ComplexF64))
        mul!(acc, Sblk, Vd_kb, c_ph * im, one(ComplexF64))
        mul!(acc_d, Sblk, V_kb, c_ph * im, one(ComplexF64))
    end
    # Accumulate -i * sum_a b_a X_a(R) terms with ph_mid = ph_orb[i] * ph_orb[j] * cis(-0.5 * b.R)
    for ax in 1:3
        abs(b3[ax]) <= 1e-15 && continue
        for (R, Xblk) in R_pos[ax]
            R_c = lattice * Float64.(R)
            bR = dot(b3, R_c)
            c_ph = (-im * b3[ax]) * cis(2π * dot(kfull, R) - 0.5 * bR)
            mul!(acc, Xblk, V_kb, c_ph, one(ComplexF64))
        end
    end
    # Apply left factor ph_orb[i] (and dot_orb[i] for acc_d)
    @inbounds for j in 1:nw, i in 1:n_ao
        acc[i, j] = ph_orb[i] * (acc[i, j] + dot_orb[i] * acc_d[i, j])
    end
    return Wk' * acc
end

function _extract_S_R_dict(S_store)
    if hasproperty(S_store, :S_R)
        return S_store.S_R
    end
    return nothing
end

# Write wannier90_tb.dat using exact PAO polar-logm (zero Gibbs oscillation, zero dense allocation)
# or sparse covariant R_pos+S(R) Richardson 4th-order polar-logm when R_pos is provided without exact_pao.
function write_tb(out, lattice, data, frames, mesh; R_pos=nothing, overlap_mode::AbstractString="midpoint",
                  orb_pos=nothing, S_R_dict=nothing)
    _, nw, nk = size(frames)
    lines = readlines(joinpath(out, "wannier90_hr.dat"))
    nr = parse(Int, strip(lines[3]))
    nw_lines = cld(nr, 15)
    weights = parse.(Int, split(join(lines[4:3+nw_lines], " ")))
    cells = NTuple{3,Int}[]
    hr = zeros(ComplexF64, nw, nw, nr)
    idx = 4 + nw_lines
    for r in 1:nr
        for _ in 1:nw^2
            p = split(lines[idx]); idx += 1
            length(cells) < r && push!(cells, (parse(Int, p[1]), parse(Int, p[2]), parse(Int, p[3])))
            hr[parse(Int, p[4]), parse(Int, p[5]), r] = complex(parse(Float64, p[6]), parse(Float64, p[7]))
        end
    end
    connection = zeros(ComplexF64, nw, nw, 3, nk)
    tb_mode = get(ENV, "AW_TB_DERIVATIVE", "auto")
    S_dict = !isnothing(S_R_dict) ? S_R_dict : _extract_S_R_dict(data.S)
    use_exact_pao_logm = (overlap_mode == "exact_pao" && tb_mode in ("auto", "polar_logm"))
    use_rpos_cov = (!isnothing(R_pos) && !isnothing(S_dict) && !isnothing(orb_pos) &&
                    (!use_exact_pao_logm || tb_mode == "richardson_polar") && tb_mode != "dsw_spectral")

    if use_exact_pao_logm
        # Exact PAO finite-b overlaps are already stored in data.K[k].neighbors (from exact_pao_blocks).
        # Polar-unitary matrix log strips metric shrinkage exp(-1/2 b^2 g) and completely avoids S(k)^{-1}
        # ill-conditioning / spectral-dW Gibbs oscillations (hBN 36x36 Berry L2: 15.0% -> 1.14%).
        for k in 1:nk
            Fk = @view frames[:, :, k]
            for b in data.K[k].neighbors
                M = Fk' * (b.overlap * @view(frames[:, :, b.k_index]))
                L, _ = _unitary_polar_log(M)
                for axis in eachindex(b.b_vector)
                    connection[:, :, axis, k] .+= (im * b.weight * b.b_vector[axis]) .* L
                end
            end
            for axis in 1:3
                A = @view connection[:, :, axis, k]
                A .= 0.5 .* (A .+ A')
            end
        end
        header = "AutoWannier Wannier90 tb (exact PAO covariant polar-logm)"
    elseif use_rpos_cov
        # Sparse streamed covariant midpoint-Taylor polar-logm from R_pos + S(R), with 4th-order Richardson
        # extrapolation (b, 2b) whenever every active mesh axis >= 4 and sigma_min(M(2b)) >= 0.5.
        # Achieves 0.56% K-peak / 1.07% path / 1.17% 36x36 Berry L2 on hBN with zero dense n_ao x n_ao matrices!
        n_ao = size(data.C[1], 1)
        W_list = [data.C[k] * @view(frames[:, :, k]) for k in 1:nk]
        rlat = 2π * inv(Matrix{Float64}(lattice))'
        # Build wrapped k-index lookup for 2b neighbor lookup
        kmap = Dict{NTuple{3,Int}, Int}()
        for k in 1:nk
            ki = (mod(round(Int, data.ks[1, k] * mesh[1]), mesh[1]),
                  mod(round(Int, data.ks[2, k] * mesh[2]), mesh[2]),
                  mod(round(Int, data.ks[3, k] * mesh[3]), mesh[3]))
            kmap[ki] = k
        end
        active_meshes = [m for m in mesh if m > 1]
        can_rich = !isempty(active_meshes) && minimum(active_meshes) >= 4
        conn_1b = zeros(ComplexF64, nw, nw, 3, nk)
        conn_2b = can_rich ? zeros(ComplexF64, nw, nw, 3, nk) : nothing
        rich_ok = can_rich
        for k in 1:nk
            Wk = W_list[k]
            kv = data.ks[:, k]
            for b in data.K[k].neighbors
                dim = length(b.b_vector)
                bf = zeros(Float64, 3)
                bf[1:dim] .= rlat[1:dim, 1:dim] \ b.b_vector
                kfull = kv .+ bf
                M1 = _apply_bloch_rpos_taylor(S_dict, R_pos, orb_pos, lattice, kfull, b.b_vector, Wk, W_list[b.k_index])
                L1, _ = _unitary_polar_log(M1)
                for axis in eachindex(b.b_vector)
                    conn_1b[:, :, axis, k] .+= (im * b.weight * b.b_vector[axis]) .* L1
                end
                if rich_ok
                    kf2 = kv .+ 2.0 .* bf
                    ki2 = (mod(round(Int, kf2[1] * mesh[1]), mesh[1]),
                           mod(round(Int, kf2[2] * mesh[2]), mesh[2]),
                           mod(round(Int, kf2[3] * mesh[3]), mesh[3]))
                    k2 = get(kmap, ki2, 0)
                    if k2 == 0
                        rich_ok = false
                    else
                        M2 = _apply_bloch_rpos_taylor(S_dict, R_pos, orb_pos, lattice, kf2, 2.0 .* b.b_vector, Wk, W_list[k2])
                        L2, smin2 = _unitary_polar_log(M2)
                        if smin2 < 0.5
                            rich_ok = false
                        else
                            for axis in eachindex(b.b_vector)
                                # Weight for 2b shell is b.weight / 4, vector is 2 * b.b_vector -> factor 0.5 * b.weight * b_vector
                                conn_2b[:, :, axis, k] .+= (0.5 * im * b.weight * b.b_vector[axis]) .* L2
                            end
                        end
                    end
                end
            end
        end
        for k in 1:nk, axis in 1:3
            A = rich_ok ? ((4.0 / 3.0) .* @view(conn_1b[:, :, axis, k]) .- (1.0 / 3.0) .* @view(conn_2b[:, :, axis, k])) :
                          @view(conn_1b[:, :, axis, k])
            connection[:, :, axis, k] .= 0.5 .* (A .+ A')
        end
        header = rich_ok ?
            "AutoWannier Wannier90 tb (exact AO position_matrix.h5, covariant polar-logm Richardson-4)" :
            "AutoWannier Wannier90 tb (exact AO position_matrix.h5, covariant polar-logm)"
    elseif !isnothing(R_pos)
        # Fallback when S_R_dict/orb_pos unavailable or d(SW) spectral explicitly requested:
        # Differentiate SW(k) = S(k)W(k) (avoids S(k)^{-1} amplification) and use S dW = d(SW) - dS W.
        n_ao = size(data.C[1], 1)
        W_arr = Array{ComplexF64,3}(undef, n_ao, nw, nk)
        SW_arr = Array{ComplexF64,3}(undef, n_ao, nw, nk)
        for k in 1:nk
            Wk = data.C[k] * @view(frames[:, :, k])
            W_arr[:, :, k] .= Wk
            SW_arr[:, :, k] .= _apply_bloch_S(data.S, data.ks, k, Wk)
        end
        use_spectral = (Int64(n_ao) * Int64(nw) * Int64(nr) <= 50_000_000) && tb_mode != "fd"
        dSW_spec = nothing
        if use_spectral
            phase_inv = [cis(-2π * (cells[r][1] * data.ks[1, k] + cells[r][2] * data.ks[2, k] + cells[r][3] * data.ks[3, k])) / nk
                         for k in 1:nk, r in 1:nr]
            SW_R = reshape(SW_arr, n_ao * nw, nk) * phase_inv
            dSW_spec = Vector{Array{ComplexF64,3}}(undef, 3)
            for axis in 1:3
                R_a = [(lattice[axis, 1] * cells[r][1] + lattice[axis, 2] * cells[r][2] + lattice[axis, 3] * cells[r][3]) for r in 1:nr]
                phase_da = [(im * R_a[r] / weights[r]) * cis(2π * (cells[r][1] * data.ks[1, k] + cells[r][2] * data.ks[2, k] + cells[r][3] * data.ks[3, k]))
                            for r in 1:nr, k in 1:nk]
                dSW_spec[axis] = reshape(SW_R * phase_da, n_ao, nw, nk)
            end
        end
        for k in 1:nk
            Wk = @view W_arr[:, :, k]
            SWk = @view SW_arr[:, :, k]
            kv = data.ks[:, k]
            for axis in 1:3
                rk = _bloch_pos_sparse(R_pos[axis], kv)
                if use_spectral && !isnothing(S_dict)
                    dSWk = @view dSW_spec[axis][:, :, k]
                    # Compute dS_a(k) * Wk cleanly by streaming S_R
                    dSk_Wk = zeros(ComplexF64, n_ao, nw)
                    for (R, Sblk) in S_dict
                        Ra = lattice[axis, 1] * R[1] + lattice[axis, 2] * R[2] + lattice[axis, 3] * R[3]
                        ph = cis(2π * (kv[1] * R[1] + kv[2] * R[2] + kv[3] * R[3]))
                        mul!(dSk_Wk, Sblk, Wk, 0.5 * im * Ra * ph, one(ComplexF64))
                        mul!(dSk_Wk, adjoint(Sblk), Wk, -0.5 * im * Ra * conj(ph), one(ComplexF64))
                    end
                    gt = im .* (Wk' * (dSWk .- dSk_Wk))
                else
                    gt = zeros(ComplexF64, nw, nw)
                    for b in data.K[k].neighbors
                        axis <= length(b.b_vector) || continue
                        O_kb = SWk' * @view(W_arr[:, :, b.k_index])
                        gt .+= (im * b.weight * b.b_vector[axis]) .* O_kb
                    end
                end
                A_raw = Wk' * (rk' * Wk) .+ gt
                connection[:, :, axis, k] .= 0.5 .* (A_raw .+ A_raw')
            end
        end
        header = "AutoWannier Wannier90 tb (exact AO position_matrix.h5, dSW spectral derivative)"
    else
        for k in 1:nk
            Fk = @view frames[:, :, k]
            for b in data.K[k].neighbors
                M = Fk' * (b.overlap * @view(frames[:, :, b.k_index]))
                L, _ = _unitary_polar_log(M)
                for axis in eachindex(b.b_vector)
                    connection[:, :, axis, k] .+= (im * b.weight * b.b_vector[axis]) .* L
                end
            end
            for axis in 1:3
                A = @view connection[:, :, axis, k]
                A .= 0.5 .* (A .+ A')
            end
        end
        header = "AutoWannier Wannier90 tb (finite-difference overlap approx; spectra/DOS only)"
    end
    open(joinpath(out, "wannier90_tb.dat"), "w") do io
        println(io, header)
        for col in eachcol(lattice)
            println(io, join(col, " "))
        end
        println(io, nw)
        println(io, nr)
        for g in Iterators.partition(weights, 15)
            println(io, join(g, " "))
        end
        for (r, cell) in enumerate(cells)
            println(io)
            println(io, join(cell, " "))
            for n in 1:nw, m in 1:nw
                v = hr[m, n, r]
                println(io, "$m $n $(real(v)) $(imag(v))")
            end
        end
        for cell in cells
            println(io)
            println(io, join(cell, " "))
            rr = [sum(cis(-2π * sum(cell[a] * data.ks[a, k] for a in 1:3)) * connection[:, :, axis, k] for k in 1:nk) / nk for axis in 1:3]
            for n in 1:nw, m in 1:nw
                v = (rr[1][m, n], rr[2][m, n], rr[3][m, n])
                println(io, "$m $n $(real(v[1])) $(imag(v[1])) $(real(v[2])) $(imag(v[2])) $(real(v[3])) $(imag(v[3]))")
            end
        end
    end
end

"""Apply AO spinor Pauli matrix Sigma_axis (1=x, 2=y, 3=z) in atom-local [orb_up; orb_dn] basis, O(n_ao * ncols)."""
function _apply_pauli_ao!(dst::Matrix{ComplexF64}, src::AbstractMatrix{ComplexF64}, counts::AbstractVector{Int}, axis::Int)
    ncols = size(src, 2)
    off = 0
    @inbounds for c in counts
        h = c ÷ 2
        if axis == 1
            for j in 1:ncols, p in 1:h
                dst[off + p, j]     = src[off + h + p, j]
                dst[off + h + p, j] = src[off + p, j]
            end
        elseif axis == 2
            for j in 1:ncols, p in 1:h
                dst[off + p, j]     = -im * src[off + h + p, j]
                dst[off + h + p, j] =  im * src[off + p, j]
            end
        else
            for j in 1:ncols, p in 1:h
                dst[off + p, j]     =  src[off + p, j]
                dst[off + h + p, j] = -src[off + h + p, j]
            end
        end
        off += c
    end
    return dst
end

"""Write Wannier90 formatted `.spn` (3 lines per upper-triangular m <= n pair, matching postw90.x get_oper.F90).
Stores Pauli matrices sigma_alpha = 2 * S_alpha when input_is_spin_half=true."""
function _write_spn_file(path::AbstractString, S_k::Array{ComplexF64, 4};
                         header::AbstractString="AutoWannier spin matrices (Pauli sigma_alpha)",
                         input_is_spin_half::Bool=true)
    nb, _, _, nk = size(S_k)
    scale = input_is_spin_half ? 2.0 : 1.0
    hdr = length(header) > 60 ? header[1:60] : String(header)
    open(path, "w") do io
        println(io, hdr)
        println(io, "$nb $nk")
        @inbounds for ik in 1:nk
            for n in 1:nb
                for m in 1:n
                    for ax in 1:3
                        v = scale * S_k[m, n, ax, ik]
                        println(io, "$(real(v)) $(imag(v))")
                    end
                end
            end
        end
    end
    return path
end

"""Compute and export exact S-metric Wannier spin operators (`spin_R.h5` + `wannier90.spn`) reusing streaming S(k)W.
For SOC/non-collinear inputs, evaluates S_alpha(k) = 1/4 * [W_k' Sigma_alpha (S_k W_k) + h.c.] in hbar/2 units
(exact 1/2 W_k' Sigma_alpha S_k W_k when S is spin-independent spatial overlap).
For collinear single-channel inputs, exports exact diagonal S_z(R=0) = +/- 0.5 * I_nw."""
function write_spin_outputs(out::AbstractString, data, frames, d, spin_mode::AbstractString; spin_channel=nothing)
    spin_mode in ("noncollinear", "noncollinear_magnetic", "collinear") || return nothing
    hr_path = joinpath(out, "wannier90_hr.dat")
    isfile(hr_path) || return nothing
    _, nw, nk = size(frames)
    lines = readlines(hr_path)
    nr = parse(Int, strip(lines[3]))
    nw_lines = cld(nr, 15)
    weights = parse.(Int, split(join(lines[4:3+nw_lines], " ")))
    cells = Matrix{Int}(undef, 3, nr)
    idx = 4 + nw_lines
    for r in 1:nr
        p = split(lines[idx])
        cells[1, r] = parse(Int, p[1]); cells[2, r] = parse(Int, p[2]); cells[3, r] = parse(Int, p[3])
        idx += nw * nw
    end
    S_k = zeros(ComplexF64, nw, nw, 3, nk)
    op_mode = "missing"
    if spin_mode == "collinear"
        sgn = (spin_channel == "dn") ? -0.5 : 0.5
        for ik in 1:nk, m in 1:nw
            S_k[m, m, 3, ik] = sgn
        end
        op_mode = "collinear_diagonal"
    else
        # SOC / non-collinear magnetic: spinful atom-local [orb_up; orb_dn] ordering
        all(iseven, d.counts) || return nothing
        n_ao = size(data.C[1], 1)
        tmp = Matrix{ComplexF64}(undef, n_ao, nw)
        for ik in 1:nk
            Wk = data.C[ik] * @view(frames[:, :, ik])
            SWk = _apply_bloch_S(data.S, data.ks, ik, Wk)
            for ax in 1:3
                _apply_pauli_ao!(tmp, SWk, d.counts, ax)
                A = 0.5 .* (Wk' * tmp)
                S_k[:, :, ax, ik] .= 0.5 .* (A .+ A')
            end
        end
        op_mode = "exact_ao_projected"
    end
    # Fourier transform S_k -> S_R matching wannier90_hr.dat R-cells & weights
    S_R = zeros(ComplexF64, nw, nw, 3, nr)
    for r in 1:nr
        c1, c2, c3 = cells[1, r], cells[2, r], cells[3, r]
        for ik in 1:nk
            ph = cis(-2π * (c1 * data.ks[1, ik] + c2 * data.ks[2, ik] + c3 * data.ks[3, ik])) / nk
            for ax in 1:3
                @. @view(S_R[:, :, ax, r]) += ph * @view(S_k[:, :, ax, ik])
            end
        end
    end
    # Store S_re, S_im transposed in (nw, nw) so Python/h5py reads (nr, 3, nw, nw) directly in [m, n] order!
    S_re_out = Array{Float64, 4}(undef, nw, nw, 3, nr)
    S_im_out = Array{Float64, 4}(undef, nw, nw, 3, nr)
    @inbounds for r in 1:nr, ax in 1:3, n in 1:nw, m in 1:nw
        v = S_R[m, n, ax, r]
        S_re_out[n, m, ax, r] = real(v)
        S_im_out[n, m, ax, r] = imag(v)
    end
    h5_path = joinpath(out, "spin_R.h5")
    h5open(h5_path, "w") do f
        f["R"] = cells
        f["deg"] = weights
        f["S_re"] = S_re_out
        f["S_im"] = S_im_out
        attributes(f)["units"] = "hbar/2"
        attributes(f)["spin_operator_mode"] = op_mode
        attributes(f)["layout"] = "row_major_nr_3_nw_nw"
        attributes(f)["julia_column_major"] = false
    end
    spn_path = joinpath(out, "wannier90.spn")
    _write_spn_file(spn_path, S_k; header="AutoWannier Wannier-gauge spin (Pauli sigma_alpha)", input_is_spin_half=true)
    return Dict("spin_R_h5" => basename(h5_path), "spn" => basename(spn_path), "spin_operator_mode" => op_mode)
end

"""Write Bloch-basis `wannier90/aw.spn` (nb x nb Pauli sigma_alpha) matching `aw.win`/`aw.chk` for postw90.x."""
function write_w90_bloch_spn(out::AbstractString, data, d, spin_mode::AbstractString; spin_channel=nothing)
    spin_mode in ("noncollinear", "noncollinear_magnetic", "collinear") || return nothing
    w90_dir = joinpath(out, "wannier90")
    isdir(w90_dir) || return nothing
    nb = size(data.C[1], 2)
    nk = length(data.C)
    S_bloch = zeros(ComplexF64, nb, nb, 3, nk)
    if spin_mode == "collinear"
        sgn = (spin_channel == "dn") ? -0.5 : 0.5
        for ik in 1:nk, m in 1:nb
            S_bloch[m, m, 3, ik] = sgn
        end
    else
        all(iseven, d.counts) || return nothing
        n_ao = size(data.C[1], 1)
        tmp = Matrix{ComplexF64}(undef, n_ao, nb)
        for ik in 1:nk
            Ck = data.C[ik]
            SCk = _apply_bloch_S(data.S, data.ks, ik, Ck)
            for ax in 1:3
                _apply_pauli_ao!(tmp, SCk, d.counts, ax)
                A = 0.5 .* (Ck' * tmp)
                S_bloch[:, :, ax, ik] .= 0.5 .* (A .+ A')
            end
        end
    end
    spn_p = joinpath(w90_dir, "aw.spn")
    _write_spn_file(spn_p, S_bloch; header="AutoWannier Bloch-basis spin (Pauli sigma_alpha)", input_is_spin_half=true)
    win_p = joinpath(w90_dir, "aw.win")
    if isfile(win_p)
        wtxt = read(win_p, String)
        if !occursin("spn_formatted", lowercase(wtxt))
            open(win_p, "a") do io
                println(io, "spn_formatted = .true.")
            end
        end
    end
    return spn_p
end

"""Write Wannier function centres in XYZ format (Angstrom), derived from AO orbital weights."""
function _apply_bloch_S(S_store, ks, k::Int, W::AbstractMatrix{ComplexF64})
    if hasproperty(S_store, :S_R)
        kv = @view ks[:, k]
        SW = zeros(ComplexF64, size(W))
        # Stream S(k) * W = 0.5 * sum_R [exp(i 2pi k.R) S_R W + exp(-i 2pi k.R) S_R' W]
        # without ever allocating a dense or assembled sparse S(k) matrix!
        if kmesh.is_hermitian_R_dict(S_store.S_R)
            for (r, v) in S_store.S_R
                ph = cis(2π * (kv[1] * r[1] + kv[2] * r[2] + kv[3] * r[3]))
                mul!(SW, v, W, ph, one(ComplexF64))
            end
        else
            for (r, v) in S_store.S_R
                ph = cis(2π * (kv[1] * r[1] + kv[2] * r[2] + kv[3] * r[3]))
                mul!(SW, v, W, 0.5 * ph, one(ComplexF64))
                mul!(SW, adjoint(v), W, 0.5 * conj(ph), one(ComplexF64))
            end
        end
        return SW
    end
    return S_store[k] * W
end

"""Compute exact Marzari-Vanderbilt Berry-phase Wannier centers (Cartesian Angstrom)
from `data.K` and `frames` (U(k)), identical to `r_mean` in `spread_functional.get_Omega`.
Eliminates negative Mulliken weight artifacts (e.g. Fe_dn) and reduces cost from O(nk*nnz(S)*nw)
to O(nk*nn*nb*nw) (<0.01 s on TBG11164). For lower-dimensional slabs/chains where `b_vectors` do
not span all 3 Cartesian axes, the non-periodic vacuum component(s) are projected from strictly
nonnegative `|W(k=1)|^2` orbital weights (no S(k) SpMM)."""
function compute_mv_centres(data, frames, pos)
    nb, nw, nk = size(frames)
    K = data.K
    centres = zeros(Float64, 3, nw)
    if !isnothing(K) && !isempty(K)
        dim = length(K[1].neighbors[1].b_vector)
        MU = Matrix{ComplexF64}(undef, nb, nw)
        for ik in 1:nk
            U_i = @view frames[:, :, ik]
            for nei in K[ik].neighbors
                mul!(MU, nei.overlap, @view(frames[:, :, nei.k_index]))
                w_nk = nei.weight / nk
                bv = nei.b_vector
                @inbounds for n in 1:nw
                    Nnn = dot(@view(U_i[:, n]), @view(MU[:, n]))
                    ph = angle(Nnn)
                    for a in 1:dim
                        centres[a, n] -= w_nk * ph * bv[a]
                    end
                end
            end
        end
        P_b = zeros(Float64, 3, 3)
        for nei in K[1].neighbors
            bv = nei.b_vector
            b3 = (bv[1], dim >= 2 ? bv[2] : 0.0, dim >= 3 ? bv[3] : 0.0)
            for a in 1:3, c in 1:3
                P_b[a, c] += nei.weight * b3[a] * b3[c]
            end
        end
        P_perp = Matrix{Float64}(I, 3, 3) - P_b
    else
        P_perp = Matrix{Float64}(I, 3, 3)
    end
    if norm(P_perp) > 1e-6 && !isnothing(pos)
        W1 = data.C[1] * @view(frames[:, :, 1])
        pos_mean = vec(sum(pos; dims=2)) ./ size(pos, 2)
        for m in 1:nw
            wm = @view W1[:, m]
            denom = sum(abs2, wm)
            r_np = if denom > 1e-12
                rt = zeros(Float64, 3)
                @inbounds for μ in axes(pos, 2)
                    wt = abs2(wm[μ])
                    rt[1] += pos[1, μ] * wt
                    rt[2] += pos[2, μ] * wt
                    rt[3] += pos[3, μ] * wt
                end
                rt ./ denom
            else
                pos_mean
            end
            centres[:, m] .+= P_perp * r_np
        end
    end
    return centres
end

function write_centres_xyz(path, data, frames, pos)
    centres = compute_mv_centres(data, frames, pos)
    nw = size(centres, 2)
    open(path, "w") do io
        println(io, nw)
        println(io, "AutoWannier Wannier centres (Angstrom)")
        for m in 1:nw
            println(io, "X $(centres[1, m]) $(centres[2, m]) $(centres[3, m])")
        end
    end
    return centres
end

"""Read back wannier90_hr.dat and verify on-grid eigenvalues match the in-memory Wannier H(k)."""
function verify_hr_roundtrip(hr_path, data, frames)
    lines = readlines(hr_path)
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    n_w = cld(nr, 15)
    weights = parse.(Float64, split(join(lines[4:3+n_w], " ")))
    cells = Matrix{Int}(undef, 3, nr)
    hr = zeros(ComplexF64, nw, nw, nr)
    idx = 4 + n_w
    for r in 1:nr
        for _ in 1:nw^2
            p = split(lines[idx]); idx += 1
            cells[1, r] = parse(Int, p[1]); cells[2, r] = parse(Int, p[2]); cells[3, r] = parse(Int, p[3])
            hr[parse(Int, p[4]), parse(Int, p[5]), r] = complex(parse(Float64, p[6]), parse(Float64, p[7]))
        end
    end
    nk = size(frames, 3)
    max_diff = 0.0
    for ik in 1:nk
        k = @view data.ks[:, ik]
        Hk_rt = zeros(ComplexF64, nw, nw)
        for r in 1:nr
            phase = cis(2π * (cells[1, r] * k[1] + cells[2, r] * k[2] + cells[3, r] * k[3])) / weights[r]
            Hk_rt .+= phase .* @view(hr[:, :, r])
        end
        ev_rt = eigvals(Hermitian(0.5 .* (Hk_rt .+ Hk_rt')))
        Hk_mem = frames[:, :, ik]' * Diagonal(data.E[ik]) * frames[:, :, ik]
        ev_mem = eigvals(Hermitian(0.5 .* (Hk_mem .+ Hk_mem')))
        max_diff = max(max_diff, maximum(abs.(ev_rt .- ev_mem)))
    end
    return max_diff
end

"""Count globally disconnected deep semi-core / sub-valence bands separated by a global indirect gap
> gap_eV below win_lo - margin_eV across all sampled k-points."""
function _count_deep_semicore(E::Vector{Vector{Float64}}, win_lo::Float64;
                              gap_eV::Union{Nothing,Float64}=nothing, margin_eV::Float64=2.5, spinful::Bool=false)
    isempty(E) && return 0
    g_thr = isnothing(gap_eV) ? (spinful ? 2.8 : 4.5) : gap_eV
    nb = minimum(length, E)
    cut = 0
    for b in 1:(nb - 1)
        top_b = maximum(e -> e[b], E)
        bot_next = minimum(e -> e[b + 1], E)
        if top_b < win_lo - margin_eV && (bot_next - top_b) > g_thr
            cut = b
        end
    end
    spinful && (cut = (cut ÷ 2) * 2)
    return max(0, cut)
end

"""Count trailing high-energy virtual bands that lie well above `win_hi` and suffer severe
non-orthogonal overlap ill-conditioning (max_k ||C_{:,b}||_2^2 > norm2_thr), which otherwise
causes the midpoint overlap M(k,b) to exceed unitarity (sigma_max >> 1, Omega_I < 0)."""
function _count_ill_conditioned_virtual(E::Vector{Vector{Float64}}, C::Vector{Matrix{ComplexF64}},
                                        win_hi::Float64; norm2_thr::Float64=30.0,
                                        min_margin_eV::Float64=10.0, spinful::Bool=false)
    isempty(E) && return 0
    nb = minimum(length, E)
    first_bad = nb + 1
    for b in 1:nb
        bot_b = minimum(e -> e[b], E)
        max_n2 = maximum(c -> sum(abs2, @view(c[:, b])), C)
        if (bot_b > win_hi + min_margin_eV && max_n2 > norm2_thr) ||
           (bot_b > win_hi + 3.0 && max_n2 > max(100.0, norm2_thr))
            first_bad = b
            break
        end
    end
    n_keep = first_bad - 1
    spinful && (n_keep = min(nb, cld(n_keep, 2) * 2))
    return nb - n_keep
end

"""Audit (and optionally enforce) the physical Cauchy-Schwarz contraction bound ||M(k,b)||_2 <= 1
on neighbor overlaps in `data.K` while preserving exact reciprocity M(k+b,-b) = M(k,b)'."""
function _contract_overlaps(data; apply::Bool=false)
    K = data.K
    nk = length(K)
    smax_all = 0.0
    n_viol = 0
    if !apply
        for ik in 1:nk
            for nb in K[ik].neighbors
                s0 = opnorm(nb.overlap, 2)
                s0 > smax_all && (smax_all = s0)
                s0 > 1.0 + 1e-9 && (n_viol += 1)
            end
        end
        return data, smax_all, 0, n_viol
    end
    new_K = Vector{kmesh.KPoint}(undef, nk)
    for ik in 1:nk
        new_K[ik] = kmesh.KPoint(K[ik].k_index, K[ik].n_neighbors,
            [kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, copy(nb.overlap)) for nb in K[ik].neighbors])
    end
    done = Set{Tuple{Int,Int}}()
    n_clamped = 0
    for ik in 1:nk
        for (j, nb) in enumerate(new_K[ik].neighbors)
            (ik, j) in done && continue
            jk = nb.k_index
            F = svd(nb.overlap)
            s0 = isempty(F.S) ? 0.0 : F.S[1]
            s0 > smax_all && (smax_all = s0)
            if s0 > 1.0 + 1e-9
                n_viol += 1
                n_clamped += 1
                M_c = F.U * Diagonal(min.(F.S, 1.0)) * F.Vt
                new_K[ik].neighbors[j] = kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, M_c)
                for (j2, nb2) in enumerate(new_K[jk].neighbors)
                    if nb2.k_index == ik && norm(nb2.b_vector + nb.b_vector) < 1e-8
                        new_K[jk].neighbors[j2] = kmesh.Neighbor(nb2.k_index, nb2.b_vector, nb2.weight, Matrix(M_c'))
                        push!(done, (jk, j2))
                        break
                    end
                end
            end
            push!(done, (ik, j))
        end
    end
    return merge(data, (; K=new_K)), smax_all, n_clamped, n_viol
end

"""Compute dominant atomic-orbital shell character (Lowdin |S^{1/2} c|^2) of the worst-error
validation target state so automated diagnostic/agent tuners know which shell is missing."""
function _worst_band_ao_character(pre::AbstractString, d, worst_states; isspinful::Bool=false)
    (isempty(worst_states) || !PhysicalPredicates.use_dense_eigensolver(d.H, d.n; min_dense_n=512)) && return nothing
    try
        ws = first(worst_states)
        k = Float64.(ws["k_frac"])
        e_ref = Float64(ws["ref_eV"])
        Hk = Matrix(job.bloch_sparse(d.H, k))
        Sk = Matrix(job.bloch_sparse(d.S, k))
        Hk = 0.5 .* (Hk .+ Hk')
        Sk = 0.5 .* (Sk .+ Sk')
        F = eigen(Hermitian(Hk), Hermitian(Sk))
        b_idx = argmin(abs.(F.values .- e_ref))
        c = F.vectors[:, b_idx]
        Fs = eigen(Hermitian(Sk))
        S_half = Fs.vectors * Diagonal(sqrt.(max.(Fs.values, 0.0))) * Fs.vectors'
        v = S_half * c
        w_orb = abs2.(v)
        tot = sum(w_orb)
        tot > 1e-12 && (w_orb ./= tot)
        shells = parse_orbital_shells(pre, d.counts; spinful=isspinful)
        isempty(shells) && return nothing
        l_names = Dict(0 => "s", 1 => "p", 2 => "d", 3 => "f", 4 => "g")
        ranked = map(shells) do sh
            wt = sum(w_orb[sh.orbs])
            Dict{String,Any}(
                "atom_idx" => sh.atom,
                "species" => sh.species,
                "l" => sh.l,
                "shell" => get(l_names, sh.l, "l=$(sh.l)"),
                "n_orbitals" => length(sh.orbs),
                "weight" => round(wt; digits=4),
            )
        end
        sort!(ranked; by=x -> x["weight"], rev=true)
        return Dict{String,Any}(
            "k_frac" => k,
            "ref_eV" => e_ref,
            "err_meV" => ws["err_meV"],
            "band_index_1based" => b_idx,
            "norm2" => round(sum(abs2, c); digits=3),
            "top_shells" => ranked[1:min(5, length(ranked))],
        )
    catch
        return nothing
    end
end

"""Drop `n_drop` lowest bands consistently across data.E, data.full_E, data.C, and data.K neighbor overlaps."""
function _slice_prepared_drop_low(data, n_drop::Int)
    n_drop <= 0 && return data
    new_E = [e[(n_drop + 1):end] for e in data.E]
    new_full_E = [e[(n_drop + 1):end] for e in data.full_E]
    new_C = [c[:, (n_drop + 1):end] for c in data.C]
    new_K = map(data.K) do kp
        new_nb = [kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, nb.overlap[(n_drop + 1):end, (n_drop + 1):end]) for nb in kp.neighbors]
        kmesh.KPoint(kp.k_index, kp.n_neighbors, new_nb)
    end
    return merge(data, (; E=new_E, full_E=new_full_E, C=new_C, K=new_K))
end

"""Keep only the first `n_keep` bands (used for exact globally isolated prefix manifolds)."""
function _slice_prepared_take_first(data, n_keep::Int)
    n_keep >= length(data.E[1]) && return data
    new_E = [e[1:n_keep] for e in data.E]
    new_full_E = [e[1:n_keep] for e in data.full_E]
    new_C = [c[:, 1:n_keep] for c in data.C]
    new_K = map(data.K) do kp
        new_nb = [kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, nb.overlap[1:n_keep, 1:n_keep]) for nb in kp.neighbors]
        kmesh.KPoint(kp.k_index, kp.n_neighbors, new_nb)
    end
    return merge(data, (; E=new_E, full_E=new_full_E, C=new_C, K=new_K))
end

"""Find prefix band counts `w` in [min_nw, max_nw] separated from band w+1 by a global gap >= gap_eV."""
function _isolated_prefix_counts(E::Vector{Vector{Float64}}, min_nw::Int, max_nw::Int;
                                 gap_eV::Float64=0.25, spinful::Bool=false)
    isempty(E) && return Int[]
    nb = minimum(length, E)
    hi = min(max_nw, nb - 1)
    out = Int[]
    for w in max(1, min_nw):hi
        spinful && !iseven(w) && continue
        top_w = maximum(e -> e[w], E)
        bot_next = minimum(e -> e[w + 1], E)
        if bot_next - top_w >= gap_eV
            push!(out, w)
        end
    end
    return out
end

"""Reference spectra at the validation points, through the shared solve & inertia cache.
Returns `(ref_target, ref_ef2, ref_full)` where `ref_ef2` holds all reference states in `true_ef ± 2 eV`
and `ref_full` holds the solved spectrum at each point (for exact band-gap error diagnostics).
When an explicit window `[wlo, whi]` is provided and `ef` is offset from the window center,
validation shifts are centered on `0.5 * (wlo + whi)` so sparse shift-invert brackets the target
states cleanly, remembers `nb_hint` across k-points, and uses memory-aware multi-k packing for `n >= 8000`."""
function reference_spectra(d, points, ef, hw, cfg, directory; trs::Bool=false, dense::Bool=false, win=nothing,
                           true_ef::Float64=ef, deeph::Union{Nothing,AbstractString}=nothing,
                           cache_root::Union{Nothing,AbstractString}=nothing, channel=nothing,
                           use_fp32::Bool=false)
    wlo = isnothing(win) ? (isnothing(hw) ? nothing : ef - hw) : win[1]
    whi = isnothing(win) ? (isnothing(hw) ? nothing : ef + hw) : win[2]
    win_mid = isnothing(wlo) ? Float64(ef) : 0.5 * (Float64(wlo) + Float64(whi))
    win_half = isnothing(wlo) ? 0.0 : 0.5 * (Float64(whi) - Float64(wlo))
    # Center sparse shift-invert on the target window when ef lies off-center (e.g., wide-gap mid-gap ef vs valence flat bands).
    solve_ef = (!isnothing(wlo) && !dense && abs(Float64(ef) - win_mid) > max(0.05, 0.5 * win_half)) ? win_mid : Float64(ef)
    inertia_at(k, shift, get_hs) = job.cached_inertia(directory, k, shift; trs) do
        H, S = get_hs(); occupied_below(H, S, shift; fp32=use_fp32)
    end
    lo_ok(e, k, get_hs) = WindowBracket.lo_edge_bracketed(e, wlo, solve_ef, InertiaRecover.window_counter(s -> inertia_at(k, s, get_hs), e, wlo, whi))
    hi_ok(e, k, get_hs) = WindowBracket.hi_edge_bracketed(e, whi, solve_ef, InertiaRecover.window_counter(s -> inertia_at(k, s, get_hs), e, wlo, whi))
    brackets(e, k, get_hs) = WindowBracket.brackets_window(e, wlo, whi, d.n, solve_ef, InertiaRecover.window_counter(s -> inertia_at(k, s, get_hs), e, wlo, whi))
    brackets_safe(e, k, get_hs) = brackets(e, k, get_hs) || (use_fp32 && d.n <= 40_000 && WindowBracket.brackets_window(e, wlo, whi, d.n, solve_ef, s -> begin H, S = get_hs(); occupied_below(H, S, s; fp32=false) end))
    ref_target = Vector{Vector{Float64}}(undef, length(points))
    ref_ef2 = Vector{Vector{Float64}}(undef, length(points))
    ref_full = Vector{Vector{Float64}}(undef, length(points))
    nnz_ref = PhysicalPredicates.bloch_union_nnz(d.H, d.n)
    dense_full_ref = dense && PhysicalPredicates.use_dense_eigensolver(d.n, nnz_ref; min_dense_n=512, max_dense_n=DEFAULT_MAX_DENSE_N, density_threshold=DEFAULT_DENSE_DENSITY_THRESHOLD)
    lu_ref_gb = PhysicalPredicates.estimate_lu_memory_gb(d.n, nnz_ref)
    nb_max = dense_full_ref ? d.n : Int(cfg["num_band"])
    nb_ref_cap = dense_full_ref ? d.n : ((!isnothing(wlo) && d.n >= 256 && nb_max >= 16) ? min(d.n - 2, max(nb_max, min(256, 2 * nb_max))) : nb_max)
    nb_seed_h = max(32, Int(get(cfg, "max_target_count_hint", 0)) + 16)
    nb_hint = Ref(dense_full_ref ? d.n : min(nb_seed_h, nb_ref_cap))
    sym_pool = job.PardisoSymbolicPool()
    try
        function solve_at(k, nb; lu_peak_ref=nothing)
            H_box = Ref{Any}(nothing)
            S_box = Ref{Any}(nothing)
            function get_hs()
                if isnothing(H_box[])
                    H_box[] = job.bloch_sparse(d.H, k)
                    S_box[] = job.bloch_sparse(d.S, k)
                end
                return H_box[], S_box[]
            end
            inertia_ref = Ref(-1)
            res = job.cached_eigenpairs(directory, k, solve_ef, nb, dense; trs) do
                if !dense && trs && job._nf_is_trim_k(k)
                    H_r = job.bloch_sparse_real(d.H, k)
                    S_r = job.bloch_sparse_real(d.S, k)
                    if use_fp32 && nb <= d.n - 2
                        e_mp, c_mp, mp_info = job.near_fermi_mixed_precision(
                            H_r, S_r, solve_ef, nb;
                            mode=:fp32_ir_gmres, eig_tol=1e-8,
                            allow_fallback=(lu_ref_gb <= 0.35 * Float64(get(cfg, "ram_budget_gb", 64.0))),
                        )
                        !isnothing(lu_peak_ref) && (lu_peak_ref[] = max(lu_peak_ref[], Int(get(mp_info, "lu_peak_bytes", 0))))
                        (e_mp, c_mp)
                    else
                        job.near_fermi(H_r, S_r, solve_ef, nb; dense=false, sym_pool=sym_pool,
                                       inertia_out=inertia_ref, peak_lu_out=lu_peak_ref)
                    end
                else
                    H, S = get_hs()
                    if !dense && use_fp32 && nb <= d.n - 2
                        e_mp, c_mp, mp_info = job.near_fermi_mixed_precision(
                            H, S, solve_ef, nb;
                            mode=:fp32_ir_gmres, eig_tol=1e-8,
                            allow_fallback=(lu_ref_gb <= 0.35 * Float64(get(cfg, "ram_budget_gb", 64.0))),
                        )
                        !isnothing(lu_peak_ref) && (lu_peak_ref[] = max(lu_peak_ref[], Int(get(mp_info, "lu_peak_bytes", 0))))
                        (e_mp, c_mp)
                    else
                        job.near_fermi(H, S, solve_ef, nb; dense=dense, sym_pool=sym_pool,
                                       inertia_out=inertia_ref, peak_lu_out=lu_peak_ref)
                    end
                end
            end
            if inertia_ref[] >= 0 && !isnothing(directory)
                job.cached_inertia(() -> inertia_ref[], directory, k, solve_ef; trs=trs)
            end
            return res, get_hs
        end

        function cache_hit_at(k)
            isnothing(directory) && return nothing
            if !isnothing(wlo)
                return job.find_bracketing_eigenpairs(directory, k, win_mid, win_half, dense; trs)
            end
            return nothing
        end

        # Memory-aware multi-k packing for large sparse models (mirrors prepare_interior).
        disable_packing = lowercase(strip(get(ENV, "AW_DISABLE_K_PACKING", "0"))) in ("1", "true", "yes")
        deeph_str = isnothing(deeph) ? nothing : String(deeph)
        if !dense && !disable_packing && !isnothing(deeph_str) && !isnothing(directory) && lu_ref_gb >= 0.25 && length(points) >= 2
            seen_keys = Set{NTuple{3,Int64}}()
            miss_pts = Vector{Float64}[]
            for k_raw in points
                kn = job._normalize_k(k_raw)
                ki = job._k_ints(kn)
                ki_canon = if trs
                    ki_neg = job._k_ints(job._trs_k(kn))
                    ki <= ki_neg ? ki : ki_neg
                else
                    ki
                end
                ki_canon in seen_keys && continue
                push!(seen_keys, ki_canon)
                if !isnothing(wlo)
                    isnothing(cache_hit_at(k_raw)) || continue
                else
                    st = job.probe_eigenpair(directory, k_raw, solve_ef, nb_max, dense; trs=trs)
                    (st in (:exact, :trs, :superset, :superset_trs)) && continue
                end
                push!(miss_pts, Float64.(collect(kn)))
            end

            if length(miss_pts) >= 2
                cpus = Int(get(cfg, "node_cpus", 24))
                peak_cfg = get(cfg, "single_k_peak_bytes", nothing)
                budget = Int(get(cfg, "node_memory_bytes", 93 * 2^30))
                max_k_workers = Int(get(cfg, "max_k_workers", cpus))

                # Solve 1 uncached probe point first (preferring TRIM) to lock sticky nb and measure LU memory.
                probe_pos = if isnothing(peak_cfg)
                    pos1 = findfirst(kp -> job._nf_is_trim_k(kp) &&
                        job.probe_eigenpair(directory, kp, solve_ef, nb_hint[], dense; trs=trs) == :missing, miss_pts)
                    if isnothing(pos1)
                        pos2 = findfirst(kp -> job.probe_eigenpair(directory, kp, solve_ef, nb_hint[], dense; trs=trs) == :missing, miss_pts)
                        isnothing(pos2) ? 1 : pos2
                    else
                        pos1
                    end
                else
                    something(findfirst(kp -> job._nf_is_trim_k(kp), miss_pts), 1)
                end
                k_probe = popat!(miss_pts, probe_pos)
                rss_before = Sys.maxrss()
                lu_peak_ref = Ref(0)
                if !isnothing(wlo)
                    nb = min(nb_hint[], nb_ref_cap)
                    if nb < nb_max && !isnothing(directory) &&
                       job.probe_eigenpair(directory, k_probe, solve_ef, nb, dense; trs=trs) == :missing &&
                       job.probe_eigenpair(directory, k_probe, solve_ef, nb_max, dense; trs=trs) in (:exact, :trs, :superset, :superset_trs)
                        nb = nb_max
                    end
                    (e_p, _), get_hs_p = solve_at(k_probe, nb; lu_peak_ref=lu_peak_ref)
                    while !brackets_safe(e_p, k_probe, get_hs_p) && nb < nb_ref_cap
                        nb = min(max(2nb, nb + 16), nb_ref_cap)
                        (e_p, _), get_hs_p = solve_at(k_probe, nb; lu_peak_ref=lu_peak_ref)
                    end
                    nb_hint[] = max(nb_hint[], nb)
                else
                    solve_at(k_probe, nb_max; lu_peak_ref=lu_peak_ref)
                end

                if !isempty(miss_pts) && (!isnothing(peak_cfg) || lu_peak_ref[] > 0)
                    was_real = trs && job._nf_is_trim_k(k_probe)
                    est_worker_bytes = if !isnothing(peak_cfg)
                        Int(peak_cfg)
                    else
                        est_complex_lu = was_real ? 2 * lu_peak_ref[] : lu_peak_ref[]
                        base_bytes = max(rss_before, 512 * 2^20)
                        round(Int, 1.15 * (base_bytes + est_complex_lu))
                    end
                    ram_b_ref = Float64(get(cfg, "ram_budget_gb", 64.0))
                    workers = (use_fp32 && lu_ref_gb > 0.20 * ram_b_ref) ? 1 :
                              job._choose_packed_workers(d.n, length(miss_pts), cpus, budget, est_worker_bytes, max_k_workers)
                    if workers >= 2 && length(miss_pts) >= workers
                        job.release!(sym_pool)
                        nb_pack = isnothing(wlo) ? nb_max : nb_hint[]
                        ks_sub = reduce(hcat, miss_pts)
                        req = job.shard_request(deeph_str, ks_sub, solve_ef, nb_pack; channel=channel)
                        croot = !isnothing(cache_root) ? String(cache_root) : dirname(abspath(directory))
                        mktempdir() do dir
                            job.local_shards(dir, req, workers, cpus; cache=croot)
                            job.read_shards(dir, req)
                        end
                    end
                end
            end
        end

        for (idx, k) in enumerate(points)
            if !isnothing(wlo)
                hit = cache_hit_at(k)
                if !isnothing(hit)
                    e = hit[1]
                else
                    nb = dense_full_ref ? d.n : min(nb_hint[], nb_ref_cap)
                    if nb < nb_max && !isnothing(directory) &&
                       job.probe_eigenpair(directory, k, solve_ef, nb, dense; trs=trs) == :missing &&
                       job.probe_eigenpair(directory, k, solve_ef, nb_max, dense; trs=trs) in (:exact, :trs, :superset, :superset_trs)
                        nb = nb_max
                    end
                    (e, _), get_hs = solve_at(k, nb)
                    while !brackets_safe(e, k, get_hs) && nb < nb_ref_cap
                        nb = min(max(2nb, nb + 16), nb_ref_cap)
                        (e, _), get_hs = solve_at(k, nb)
                    end
                    nb_hint[] = max(nb_hint[], nb)
                    if !brackets_safe(e, k, get_hs)
                        lo_flag = lo_ok(e, k, get_hs)
                        hi_flag = hi_ok(e, k, get_hs)
                        n_win_k = count(x -> wlo <= x <= whi, e)
                        error("Validation spectrum does not bracket target " *
                              "(k=$(round.(k; digits=4)), solve_ef=$(round(solve_ef; digits=4)), " *
                              "win=($(round(wlo; digits=4)), $(round(whi; digits=4))), " *
                              "nb=$(length(e))/$(nb_ref_cap), E_range=" * (isempty(e) ? "(empty spectrum)" : "($(round(first(e); digits=4)), $(round(last(e); digits=4)))") * ", " *
                              "n_in_win=$(n_win_k), lo_ok=$(lo_flag), hi_ok=$(hi_flag)). " *
                              "Hint: increase num_band (> $(nb_max)) or narrow target_window_eV.")
                    end
                end
                ref_target[idx] = filter(x -> wlo <= x <= whi, e)
            else
                nb_ref = dense_full_ref ? d.n : nb_max
                (e, _), _ = solve_at(k, nb_ref)
            end
            ref_ef2[idx] = filter(x -> (true_ef - 2.0) <= x <= (true_ef + 2.0), e)
            ref_full[idx] = collect(Float64, e)
            if d.n >= 50_000
                GC.gc(false)
            end
        end
        if isnothing(wlo) && !isempty(points)
            ks_val = reduce(hcat, [Float64.(collect(k)) for k in points])
            below_val = if all(e -> length(e) == d.n, ref_full)
                [count(<(ef), e) for e in ref_full]
            else
                occupied_below_all(
                    d.H, d.S, ks_val, ref_full, ef;
                    bloch_fn=job.bloch_sparse,
                    cached_inertia_fn=(solve_k, k, e_val) -> job.cached_inertia(solve_k, directory, k, e_val; trs=trs),
                    store_inertia_fn=(k, e_val, val) -> isnothing(directory) ? nothing : job.cached_inertia(() -> val, directory, k, e_val; trs=trs),
                    fp32=use_fp32,
                )
            end
            for idx in eachindex(points)
                offset = below_val[idx] - count(<(ef), ref_full[idx])
                ref_target[idx] = ref_full[idx][cfg["selection"]["bands"] .- offset]
            end
        end
    finally
        job.release!(sym_pool)
    end
    return ref_target, ref_ef2, ref_full
end

"""Propose physics-based outer-window band cuts around `nb_cur` by detecting natural virtual-band
norm cliffs (`max_k ||C_{:,b}||_2^2` jump > 2.5x or > 260) instead of a single brittle threshold."""
function _propose_norm_cliff_cuts(E::Vector{Vector{Float64}}, C::Vector{Matrix{ComplexF64}},
                                  win_hi::Float64, nb_cur::Int, min_keep::Int; spinful::Bool=false)
    isempty(E) && return Tuple{String,Int,Bool}[]
    nb_full = minimum(length, E)
    n2 = [maximum(c -> sum(abs2, @view(c[:, b])), C) for b in 1:nb_full]
    bot = [minimum(e -> e[b], E) for b in 1:nb_full]
    cuts = Tuple{String,Int,Bool}[]
    seen = Set{Int}([nb_cur])
    # 1. Tight cut: strip steep virtual cliffs near the window (e.g. AgSc b=23, Fe_up b=16+)
    nd_tight = _count_ill_conditioned_virtual(E, C, win_hi; norm2_thr=18.0, min_margin_eV=3.5, spinful=spinful)
    nb_tight = clamp(nb_full - nd_tight, min_keep, nb_full)
    if !(nb_tight in seen) && nb_tight >= min_keep
        push!(cuts, ("tight", nb_tight, true))
        push!(seen, nb_tight)
    end
    # 1b. Relaxed cut (norm2 <= 200, >= 12 eV above the window): more disentanglement room without the far
    # ill-conditioned virtuals. Cu4Sc2 needs it (relaxed nb=54: 3.80 meV vs cliff nb=56: 6.03, step2 nb=50: 13.8);
    # the selection set decides between the cuts.
    nd_relax = _count_ill_conditioned_virtual(E, C, win_hi; norm2_thr=200.0, min_margin_eV=12.0, spinful=spinful)
    nb_relax = clamp(nb_full - nd_relax, min_keep, nb_full)
    if !(nb_relax in seen) && nb_relax >= min_keep
        push!(cuts, ("relaxed", nb_relax, true))
        push!(seen, nb_relax)
    end
    # 2. Natural norm-cliff cut above nb_cur: stop right before the first >2.5x norm jump or >260 cliff
    b_cliff = nb_full + 1
    for b in (nb_cur + 1):nb_full
        if bot[b] > win_hi + 2.0 && (n2[b] > 260.0 || (b > 1 && n2[b] > max(120.0, 2.5 * n2[b - 1])))
            b_cliff = b
            break
        end
    end
    nb_cliff = clamp(min(b_cliff - 1, nb_cur + 8), min_keep, nb_full)
    spinful && (nb_cliff = min(nb_full, cld(nb_cliff, 2) * 2))
    # Also propose a compact +2 band step (e.g. Fe_up nb=18 -> 20) whenever nb_cliff skips past it or equals nb_cur
    nb_step2 = min(nb_cur + 2, nb_full)
    spinful && (nb_step2 = min(nb_full, cld(nb_step2, 2) * 2))
    if !(nb_step2 in seen) && nb_step2 > nb_cur && n2[nb_step2] <= 260.0 && (nb_cliff == nb_cur || nb_cliff > nb_cur + 3)
        push!(cuts, ("step2", nb_step2, true))
        push!(seen, nb_step2)
    end
    if !(nb_cliff in seen) && nb_cliff > nb_cur
        push!(cuts, ("cliff", nb_cliff, true))
        push!(seen, nb_cliff)
    end
    return cuts
end

"""Audit real-space decay of wannier90_hr.dat (outermost 25% of |R_cart| vs |H(R=0)|) so
report.json flags long-range tails (like bcc W free-electron s/p tails) that need dense transport grids."""
function _audit_hr_decay(hr_path::AbstractString, lattice::AbstractMatrix{<:Real})
    isfile(hr_path) || return nothing
    lines = readlines(hr_path)
    length(lines) < 4 && return nothing
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    n_w = cld(nr, 15)
    idx = 4 + n_w
    r_norms = Vector{Float64}(undef, nr)
    h_max = zeros(Float64, nr)
    h0 = 0.0
    for r in 1:nr
        rx = ry = rz = 0
        mval = 0.0
        for _ in 1:nw^2
            p = split(lines[idx]); idx += 1
            rx = parse(Int, p[1]); ry = parse(Int, p[2]); rz = parse(Int, p[3])
            v = hypot(parse(Float64, p[6]), parse(Float64, p[7]))
            v > mval && (mval = v)
        end
        rc = lattice * Float64[rx, ry, rz]
        rn = norm(rc)
        r_norms[r] = rn
        h_max[r] = mval
        (rx == 0 && ry == 0 && rz == 0) && (h0 = mval)
    end
    max_r = isempty(r_norms) ? 0.0 : maximum(r_norms)
    edge_ids = findall(x -> x >= 0.75 * max_r && x > 1e-6, r_norms)
    h_edge = isempty(edge_ids) ? 0.0 : maximum(h_max[edge_ids])
    ratio = h0 > 1e-12 ? (h_edge / h0) : 0.0
    return Dict{String,Any}(
        "num_R" => nr,
        "max_R_angstrom" => round(max_r; digits=3),
        "max_H0_eV" => round(h0; digits=5),
        "max_H_edge_eV" => round(h_edge; digits=6),
        "edge_to_origin_ratio" => round(ratio; sigdigits=4),
    )
end

"""Restore full production optimization budgets on `cfg_f` (for winner polish and Phase 3 k-mesh refinement)
unless explicitly pinned by the user in `opts`."""
function _restore_full_budget!(cfg_f::Dict{String,Any}, opts::AbstractDict)
    mode = get(cfg_f, "subspace_opt_mode", "none")
    haskey(opts, "mlwf_optimizer") || (cfg_f["mlwf_optimizer"] = "lbfgs")
    if mode == "damped_smv"
        haskey(opts, "subspace_opt_iters") || (cfg_f["subspace_opt_iters"] = max(Int(get(cfg_f, "subspace_opt_iters", 0)), 1000))
        haskey(opts, "subspace_opt_seconds") || (cfg_f["subspace_opt_seconds"] = max(Float64(get(cfg_f, "subspace_opt_seconds", 0.0)), 300.0))
        haskey(opts, "mlwf_iterations") || (cfg_f["mlwf_iterations"] = max(Int(get(cfg_f, "mlwf_iterations", 0)), 2000))
        haskey(opts, "mlwf_seconds") || (cfg_f["mlwf_seconds"] = max(Float64(get(cfg_f, "mlwf_seconds", 0.0)), 240.0))
    elseif mode in ("joint_manifold", "split_joint_manifold")
        haskey(opts, "subspace_opt_iters") || (cfg_f["subspace_opt_iters"] = max(Int(get(cfg_f, "subspace_opt_iters", 0)), 1000))
        haskey(opts, "subspace_opt_seconds") || (cfg_f["subspace_opt_seconds"] = max(Float64(get(cfg_f, "subspace_opt_seconds", 0.0)), 300.0))
        haskey(opts, "subspace_opt_post_mlwf_iters") || (cfg_f["subspace_opt_post_mlwf_iters"] = max(Int(get(cfg_f, "subspace_opt_post_mlwf_iters", 0)), 2000))
        haskey(opts, "subspace_opt_post_mlwf_seconds") || (cfg_f["subspace_opt_post_mlwf_seconds"] = max(Float64(get(cfg_f, "subspace_opt_post_mlwf_seconds", 0.0)), 300.0))
    else
        haskey(opts, "mlwf_iterations") || (cfg_f["mlwf_iterations"] = max(Int(get(cfg_f, "mlwf_iterations", 0)), 1500))
        haskey(opts, "mlwf_seconds") || (cfg_f["mlwf_seconds"] = max(Float64(get(cfg_f, "mlwf_seconds", 0.0)), 240.0))
    end
    return cfg_f
end

"""Materialize full heavy deliverables (H_k_wann.h5, W_AO.h5, wannier90_tb.dat, wannier90_centres.xyz,
hr_roundtrip verification, and real-space H(R) decay audit) ONCE for the single winning candidate."""
function _materialize_winner_deliverables!(out::AbstractString, d, chosen_data, chosen_mesh, report::Dict{String,Any};
                                           policy_cfg=nothing, pre=nothing, cache_dir=nothing, channel=nothing,
                                           trs::Bool=false, chosen_cfg=Dict{String,Any}(),
                                           semicore_dropped::Int=0, virtual_dropped::Int=0,
                                           win=nothing, ef=nothing, spin_mode=nothing,
                                           skip_heavy_hr_text::Bool=false)
    need_hk = !isfile(joinpath(out, "H_k_wann.h5"))
    save_wao_opt = isnothing(policy_cfg) ? false : (hasproperty(policy_cfg, :save_w_ao) ? policy_cfg.save_w_ao : (policy_cfg.policy == "debug"))
    need_wao = save_wao_opt && !isfile(joinpath(out, "W_AO.h5"))
    need_tb = !skip_heavy_hr_text && !isfile(joinpath(out, "wannier90_tb.dat"))
    need_xyz = !isfile(joinpath(out, "wannier90_centres.xyz"))
    need_rt = !skip_heavy_hr_text && isnothing(get(report, "hr_roundtrip_max_diff_eV", nothing))
    lat_mat = 2π * inv(d.B)'
    U = h5read(joinpath(out, "U_optimized.h5"), "U_optimized")
    _, nw, nk = size(U)
    # Measure the final gauge using standard quadratic spreads even for log optimization.
    spreads = spread_functional.get_Omega(chosen_data.K, eachslice(U; dims=3);
                                          per_orbital=true)
    report["spread_mean"] = sum(spreads) / nw
    report["spread_max"] = maximum(spreads)
    report["spread_per_orbital"] = collect(Float64, spreads)
    # Audit cross-k Wannier subspace overlap M_sub(k,b) = U(k)' M(k,b) U(k+b) singular values:
    # sigma_min -> 0 diagnoses a subspace discontinuity / band jump across neighboring k-points.
    m_min_sv = Inf
    m_max_sv = 0.0
    for i in eachindex(chosen_data.K), nb in chosen_data.K[i].neighbors
        sv = svdvals(@view(U[:, :, i])' * nb.overlap * @view(U[:, :, nb.k_index]))
        isempty(sv) && continue
        m_min_sv = min(m_min_sv, minimum(sv))
        m_max_sv = max(m_max_sv, maximum(sv))
    end
    if isfinite(m_min_sv)
        report["m_min_sv"] = round(m_min_sv; digits=6)
        report["m_max_sv"] = round(m_max_sv; digits=6)
        if m_min_sv < 0.1
            wmsg = "Cross-k Wannier overlap has near-zero singular value sigma_min(M(k,b))=$(round(m_min_sv; digits=5)) (< 0.1), indicating a subspace discontinuity / band jump that degrades real-space localization and off-grid interpolation; increase num_wann or widen/shift the target window."
            report["subspace_discontinuity_warning"] = wmsg
            push!(get!(report, "warnings", String[]), wmsg)
        end
    end
    if is_hexagonal_plane(d.B, [Int(chosen_mesh[a]) > 1 for a in 1:3])
        per_h = findall(a -> Int(chosen_mesh[a]) > 1, 1:3)
        if length(per_h) >= 2 && (Int(chosen_mesh[per_h[1]]) % 3 != 0 || Int(chosen_mesh[per_h[2]]) % 3 != 0)
            wmsg = "Hexagonal in-plane kmesh $(chosen_mesh[per_h[1]])x$(chosen_mesh[per_h[2]]) is not divisible by 3 and omits the Brillouin-zone Dirac K-point; Fourier interpolation across K can spuriously split Dirac degeneracies (prefer multiples of 3 or 6)."
            report["hexagonal_kmesh_missing_K_warning"] = wmsg
            push!(get!(report, "warnings", String[]), wmsg)
        end
    end

    if need_hk || (!skip_heavy_hr_text && !isfile(joinpath(out, "wannier90_hr.dat")))
        H_w = Array{ComplexF64,3}(undef, nw, nw, nk)
        for ik in 1:nk
            Uk = @view U[:, :, ik]
            H_w[:, :, ik] .= Uk' * Diagonal(chosen_data.E[ik]) * Uk
        end
        if need_hk
            h5open(joinpath(out, "H_k_wann.h5"), "w") do f
                f["H_k_wann"] = H_w
            end
        end
        if !skip_heavy_hr_text && !isfile(joinpath(out, "wannier90_hr.dat"))
            job.write_wannier_hr(joinpath(out, "wannier90_hr.dat"), H_w, chosen_data.ks, chosen_mesh; lattice=lat_mat)
        end
    end
    if need_wao
        n_ao = size(chosen_data.C[1], 1)
        W_ao = Array{ComplexF64,3}(undef, n_ao, nw, nk)
        for ik in 1:nk
            mul!(@view(W_ao[:, :, ik]), chosen_data.C[ik], @view(U[:, :, ik]))
        end
        h5open(joinpath(out, "W_AO.h5"), "w") do f
            f["W_AO"] = W_ao
        end
    end
    if need_tb
        R_pos = hasproperty(d, :R_pos) ? d.R_pos : nothing
        ov_mode = String(get(report, "overlap_mode", "midpoint"))
        write_tb(out, lat_mat, chosen_data, U, chosen_mesh; R_pos, overlap_mode=ov_mode, orb_pos=d.pos, S_R_dict=d.S)
    end
    spin_m = String(get(report, "spin_mode", "spinless"))
    if spin_m in ("noncollinear", "noncollinear_magnetic", "collinear")
        sp_meta = write_spin_outputs(out, chosen_data, U, d, spin_m; spin_channel=get(report, "spin_channel", nothing))
        if !isnothing(sp_meta)
            report["spin_operator_mode"] = sp_meta["spin_operator_mode"]
            report["spin_files"] = sp_meta
        end
    end
    if need_xyz
        write_centres_xyz(joinpath(out, "wannier90_centres.xyz"), chosen_data, U, d.pos)
    end
    report["wannier_centres_method"] = "marzari_vanderbilt_berry_phase"
    w_ao_saved = isfile(joinpath(out, "W_AO.h5"))
    report["w_ao_saved"] = w_ao_saved
    try
        manifest_summary = write_w_ao_reconstruction_manifest!(
            out, chosen_data, U, chosen_mesh, report;
            pre=pre, cache_dir=cache_dir, channel=channel, trs=trs,
            chosen_cfg=chosen_cfg, semicore_dropped=semicore_dropped,
            virtual_dropped=virtual_dropped, win=win, ef=ef,
            spin_mode=spin_mode, w_ao_saved=w_ao_saved,
        )
        report["w_ao_reconstruction_manifest"] = manifest_summary
    catch err
        push!(get!(report, "warnings", String[]), "Failed to write w_ao_reconstruction_manifest.json: $(sprint(showerror, err))")
    end
    if need_rt
        report["hr_roundtrip_max_diff_eV"] = verify_hr_roundtrip(joinpath(out, "wannier90_hr.dat"), chosen_data, U)
    end
    decay = skip_heavy_hr_text ? nothing : _audit_hr_decay(joinpath(out, "wannier90_hr.dat"), lat_mat)
    if !isnothing(decay)
        report["hr_realspace_decay"] = decay
        if decay["max_H_edge_eV"] > 0.05
            push!(get!(report, "warnings", String[]),
                  "Real-space H(R) tail at boundary R >= $(round(0.75 * decay["max_R_angstrom"]; digits=1)) A is $(round(decay["max_H_edge_eV"]*1000; digits=1)) meV; use dense incommensurate k-meshes for downstream Fermi-surface transport.")
        end
    end
end

"""Read `wannier90_hr.dat` and export `bands_overlay.csv` + `bands_overlay_ticks.json` containing
both exact original AO eigenvalues (`ao_b*`) and Wannier-interpolated eigenvalues (`wann_b*`)
along the identical high-symmetry k-path for direct visual & quantitative verification."""
function _write_kpath_band_overlay!(out::AbstractString, kpath_meta, ref_full, ef::Float64, win)
    hr_path = joinpath(out, "wannier90_hr.dat")
    isfile(hr_path) || return
    lines = readlines(hr_path)
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    deg = Int[]
    idx = 4
    while length(deg) < nr
        append!(deg, parse.(Int, split(lines[idx])))
        idx += 1
    end
    Rlist = Vector{NTuple{3,Int}}()
    Ridx = Dict{NTuple{3,Int},Int}()
    Hblocks = Vector{Matrix{ComplexF64}}()
    for l in @view(lines[idx:end])
        s = strip(l)
        isempty(s) && continue
        toks = split(s)
        length(toks) < 7 && continue
        r = (parse(Int, toks[1]), parse(Int, toks[2]), parse(Int, toks[3]))
        m = parse(Int, toks[4]); n = parse(Int, toks[5])
        ri = get!(Ridx, r) do
            push!(Rlist, r)
            push!(Hblocks, zeros(ComplexF64, nw, nw))
            length(Rlist)
        end
        Hblocks[ri][m, n] = ComplexF64(parse(Float64, toks[6]), parse(Float64, toks[7]))
    end
    kpts = kpath_meta.kpoints
    sdist = kpath_meta.s_dist
    n_ao_b = isempty(ref_full) ? 0 : minimum(length, ref_full)
    H = zeros(ComplexF64, nw, nw)
    open(joinpath(out, "bands_overlay.csv"), "w") do io
        hdr = vcat(["k_idx", "s_dist", "kx", "ky", "kz"],
                   ["ao_b$(b)" for b in 0:(n_ao_b - 1)],
                   ["wann_b$(b)" for b in 0:(nw - 1)])
        println(io, join(hdr, ","))
        for i in eachindex(kpts)
            k = kpts[i]
            fill!(H, zero(ComplexF64))
            for ri in eachindex(Rlist)
                r = Rlist[ri]
                ph = cis(2π * (r[1] * k[1] + r[2] * k[2] + r[3] * k[3])) / deg[ri]
                @. H += ph * Hblocks[ri]
            end
            ew = eigvals(Hermitian(0.5 * (H + H')))
            ea = ref_full[i]
            row = vcat([string(i - 1), string(round(sdist[i]; digits=6)),
                        string(round(k[1]; digits=6)), string(round(k[2]; digits=6)), string(round(k[3]; digits=6))],
                       [string(round(ea[b]; digits=6)) for b in 1:n_ao_b],
                       [string(round(ew[b]; digits=6)) for b in 1:nw])
            println(io, join(row, ","))
        end
    end
    meta = Dict{String,Any}(
        "path_name" => kpath_meta.path_name,
        "tick_labels" => kpath_meta.tick_labels,
        "tick_positions" => kpath_meta.tick_positions,
        "fermi_energy_eV" => ef,
        "target_window_eV" => isnothing(win) ? nothing : [win[1], win[2]],
        "n_kpts" => length(kpts),
        "n_ao_bands" => n_ao_b,
        "n_wann_bands" => nw,
    )
    open(io -> JSON.print(io, meta, 2), joinpath(out, "bands_overlay_ticks.json"), "w")
end

"""OpenMX input that produced a DeepH v0/v1 directory (needed for exact PAO overlaps), or nothing."""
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
function construct(dir, pre, d, cfg, data, nw, mesh, points, ref, ef, hw;
                   win=nothing, isspinful::Bool=false, opts::Dict{String,Any}=Dict{String,Any}(),
                   auto_erfc_mu::Bool=false, true_ef::Float64=ef, ref_ef2=nothing, ref_full=nothing,
                   screening::Bool=false)
    mkpath(dir)
    c = deepcopy(cfg)
    c["num_wann"] = nw
    screening && (c["screening_mode"] = true)
    use_data = data
    if !(get(c, "init_method", "scdm") in ("pdwf", "pdwf_seed")) && !haskey(opts, "scdm_mu")
        if !isnothing(win)
            # Fast exact path if bands 1..nw form a globally isolated manifold covering all window targets
            nb_cur = length(data.E[1])
            is_iso = nw < nb_cur &&
                (minimum(e -> e[nw + 1], data.E) - maximum(e -> e[nw], data.E) >= 0.25) &&
                all(e -> count(x -> win[1] <= x <= win[2], e[1:nw]) == count(x -> win[1] <= x <= win[2], e), data.E)
            if is_iso && !haskey(opts, "subspace_opt_mode") && !haskey(opts, "num_wann")
                use_data = _slice_prepared_take_first(data, nw)
                c["num_band"] = nw
                c["scdm_entanglement"] = "isolated"
                c["scdm_frozen"] = false
                c["subspace_opt_mode"] = "none"
                c["use_MLWF"] = true
                c["mlwf_iterations"] = max(1500, Int(get(c, "mlwf_iterations", 1500)))
                c["mlwf_seconds"] = max(180.0, Float64(get(c, "mlwf_seconds", 180.0)))
            elseif is_iso && !haskey(opts, "subspace_opt_mode") && c["scdm_entanglement"] == "erfc"
                use_data = _slice_prepared_take_first(data, nw)
                c["num_band"] = nw
                c["scdm_entanglement"] = "isolated"
                c["scdm_frozen"] = false
                c["subspace_opt_mode"] = "none"
                c["use_MLWF"] = true
                c["mlwf_iterations"] = max(1500, Int(get(c, "mlwf_iterations", 1500)))
                c["mlwf_seconds"] = max(180.0, Float64(get(c, "mlwf_seconds", 180.0)))
            elseif auto_erfc_mu && c["scdm_entanglement"] == "erfc"
                # Vitale (2020) automated SCDM-k center/width anchored to the nw-th band
                e_nw = sort([e[min(nw, length(e))] for e in data.E])
                med_nw = e_nw[cld(length(e_nw), 2)]
                c["scdm_mu"] = max(win[2], med_nw)
                if !haskey(opts, "scdm_sigma")
                    span = max(1.0, maximum(e_nw) - minimum(first.(data.E)))
                    c["scdm_sigma"] = clamp(0.35 * span, 2.5, 6.0)
                end
            end
        elseif haskey(c, "target_local_ids")
            nb_cur = length(data.E[1])
            is_iso_ids = nw < nb_cur &&
                all(v -> !isempty(v) && first(v) == 1 && last(v) <= nw, c["target_local_ids"]) &&
                (minimum(e -> e[nw + 1], data.E) - maximum(e -> e[nw], data.E) >= 0.25)
            if is_iso_ids && !haskey(opts, "subspace_opt_mode") && !haskey(opts, "num_wann")
                use_data = _slice_prepared_take_first(data, nw)
                c["num_band"] = nw
                c["scdm_entanglement"] = "isolated"
                c["scdm_frozen"] = false
                c["subspace_opt_mode"] = "none"
                c["use_MLWF"] = true
                c["mlwf_iterations"] = max(1500, Int(get(c, "mlwf_iterations", 1500)))
                c["mlwf_seconds"] = max(180.0, Float64(get(c, "mlwf_seconds", 180.0)))
            elseif auto_erfc_mu && c["scdm_entanglement"] == "erfc"
                e_nw = sort([e[min(nw, length(e))] for e in data.E])
                med_nw = e_nw[cld(length(e_nw), 2)]
                t_hi = maximum(maximum(e[ids_k]) for (e, ids_k) in zip(data.E, c["target_local_ids"]))
                c["scdm_mu"] = max(t_hi, med_nw)
                if !haskey(opts, "scdm_sigma")
                    span = max(1.0, maximum(e_nw) - minimum(first.(data.E)))
                    c["scdm_sigma"] = clamp(0.35 * span, 2.5, 6.0)
                end
            end
        end
    end
    # Frozen-window margin: states at the edge of a frozen window are the least accurate (O2Pb2: largest
    # errors sit on the upper target edge). Freeze [lo - m, hi + m] but keep scoring on [lo, hi]; m is the
    # largest of 0.5 / 0.3 / 0.15 eV that leaves at least one free direction at every k.
    fm = 0.0
    ob_active = (Bool(get(c, "outer_buffer_enabled", get(opts, "outer_buffer_enabled", false))) ||
                 Float64(get(c, "subspace_opt_ghost_weight", get(opts, "subspace_opt_ghost_weight", 0.0))) > 0.0 ||
                 Float64(get(c, "subspace_opt_energy_weight", get(opts, "subspace_opt_energy_weight", 0.0))) > 0.0 ||
                 Float64(get(c, "subspace_opt_coverage_miss_weight", get(opts, "subspace_opt_coverage_miss_weight", 0.0))) > 0.0 ||
                 Float64(get(c, "subspace_opt_coverage_spur_weight", get(opts, "subspace_opt_coverage_spur_weight", 0.0))) > 0.0) &&
                !isnothing(win) && OuterBufferPolicy.is_entangled_window(use_data.E, win)
    if !isnothing(win) && get(c, "scdm_frozen", false) && get(c, "scdm_entanglement", "") != "isolated" &&
       !haskey(opts, "scdm_frozen_bounds") && get(opts, "frozen_margin", true) != false &&
       get(c, "init_method", "scdm") in ("scdm", "pdwf_seed")
        req_m = haskey(opts, "frozen_margin_eV") ? Float64(opts["frozen_margin_eV"]) : nothing
        fm = if ob_active
            OuterBufferPolicy.choose_adaptive_frozen_margin(use_data.E, win, nw; requested_margin=req_m)
        else
            SubspacePolicy.choose_frozen_margin(use_data.E, win, nw; requested_margin=req_m)
        end
        fm > 0 && (c["scdm_frozen_bounds"] = [win[1] - fm - ef, win[2] + fm - ef])
    end
    global_offsets_sp = nothing
    side_w = Float64(get(c, "subspace_opt_side_weight", get(opts, "subspace_opt_side_weight", 0.0)))
    if side_w > 0.0 && !isnothing(win)
        c["subspace_opt_side_weight"] = side_w
        c["subspace_opt_side_q"] = String(get(c, "subspace_opt_side_q", get(opts, "subspace_opt_side_q", "given")))
        haskey(c, "subspace_opt_target_window_eV") || (c["subspace_opt_target_window_eV"] = [Float64(win[1]), Float64(win[2])])
    end
    split_explicit = String(get(opts, "subspace_opt_mode", "")) == "split_joint_manifold"
    if ((!ob_active || split_explicit) && get(c, "subspace_opt_mode", "none") == "split_joint_manifold" ||
        side_w > 0.0) && !Bool(get(opts, "force_split_joint_manifold", false))
        if length(use_data.E[1]) == d.n
            global_offsets_sp = fill(0, length(use_data.E))
        else
            # Check if quick resolution already keeps legacy isolated_constant_nf without inertia cost
            _, pre_reason, _ = SubspacePolicy.resolve_subspace_opt_mode(
                "split_joint_manifold", use_data.E, win, get(c, "scdm_frozen_bounds", nothing), ef;
                target_local_ids=get(c, "target_local_ids", nothing),
            )
            if pre_reason != "isolated_constant_nf"
                cache_sp = get(c, "inertia_cache_dir", get(c, "eigen_cache_dir", nothing))
                trs_sp = !isspinful && job.is_real_hs(d.H, d.S)
                ram_lim_auto = Float64(get(opts, "ram_budget_gb", max(8.0, Sys.total_memory() / (1024.0^3))))
                allow_fresh_inertia = (String(get(c, "solver_precision", "fp64")) == "fp64") && (PhysicalPredicates.estimate_lu_memory_gb(d.n, PhysicalPredicates.bloch_union_nnz(d.H, d.n)) <= 0.35 * ram_lim_auto)
                offs_memo = NWFeasible.cached_offsets(use_data.E, ef)   # task 44: once per AO data set
                offs = isnothing(offs_memo) ? Vector{Int}(undef, length(use_data.E)) : copy(offs_memo)
                ok_off = true
                c_sp = Float64(get(c, "fermi_level", ef))   # task 49: AO solve centre of this data set
                isnothing(offs_memo) && for ik in eachindex(use_data.E)
                    ek = use_data.E[ik]
                    n_c = try job.cached_inertia(() -> error("miss"), cache_sp, use_data.ks[:, ik], c_sp; trs=trs_sp) catch; nothing end
                    o_c = NWFeasible.offset_from_center(ek, c_sp, n_c)
                    if !isnothing(o_c)
                        offs[ik] = o_c
                        continue
                    end
                    piv = WindowBracket.interior_inertia_pivot(ek, ef)
                    piv_use = isnothing(piv) ? Float64(ef) : Float64(piv)
                    k_vec = use_data.ks[:, ik]
                    try
                        n_bel = job.cached_inertia(cache_sp, k_vec, piv_use; trs=trs_sp) do
                            allow_fresh_inertia || error("skip fresh FP64 inertia on d.n=$(d.n) precision=$(get(c, "solver_precision", "fp64"))")
                            occupied_below(job.bloch_sparse(d.H, k_vec), use_data.S[ik], piv_use)
                        end
                        offs[ik] = Int(n_bel) - count(<(piv_use), ek)
                    catch
                        ok_off = false
                        break
                    end
                end
                ok_off && (global_offsets_sp = offs; isnothing(offs_memo) && NWFeasible.store_offsets!(use_data.E, ef, offs))
            end
        end
    end
    resolved_mode, mode_reason, split_plan = SubspacePolicy.resolve_subspace_opt_mode(
        String(get(c, "subspace_opt_mode", "none")),
        use_data.E,
        win,
        get(c, "scdm_frozen_bounds", nothing),
        ef;
        target_local_ids=get(c, "target_local_ids", nothing),
        global_offsets=global_offsets_sp,
        nw=nw,
        force_split=Bool(get(opts, "force_split_joint_manifold", false)),
        b_min_shift_frac=Float64(get(c, "subspace_opt_split_bmin_shift_frac", get(opts, "subspace_opt_split_bmin_shift_frac", 0.0))),
        explicit_B_min=(haskey(c, "subspace_opt_split_explicit_bmin") ? Int(c["subspace_opt_split_explicit_bmin"]) : nothing),
    )
    if side_w > 0.0 && String(get(c, "subspace_opt_mode", "none")) == "joint_manifold" && get(c, "subspace_opt_side_q", "given") == "given"
        _, _, side_plan = SubspacePolicy.resolve_subspace_opt_mode("split_joint_manifold", use_data.E, win,
            get(c, "scdm_frozen_bounds", nothing), ef; target_local_ids=get(c, "target_local_ids", nothing),
            global_offsets=global_offsets_sp, nw=nw)
        if isnothing(side_plan)
            @info "Joint side constraint skipped: no reliable index-consistent side assignment for nw=$(nw)"
        else
            c["subspace_opt_side_nlo"] = side_plan.nrv
            @info "Joint side constraint (weight $(side_w)): lower-side extra dims nrv=$(minimum(side_plan.nrv))..$(maximum(side_plan.nrv))"
        end
    end
    if !isnothing(split_plan)
        c["subspace_opt_split_nrv"] = split_plan.nrv
        c["subspace_opt_split_nrc"] = split_plan.nrc
        c["subspace_opt_mode_resolved_reason"] = mode_reason
        c["subspace_opt_split_plan"] = Dict("B_min" => split_plan.B_min, "B0" => split_plan.B0, "B_lo" => split_plan.B_lo, "B_hi" => split_plan.B_hi, "n_span" => split_plan.n_span, "policy" => split_plan.policy)
        @info "SubspacePolicy index-consistent split pools ($(mode_reason)) for nw=$(nw): B=[$(split_plan.B_min)..$(split_plan.B_max)] (default B0=$(split_plan.B0), legal [$(split_plan.B_lo)..$(split_plan.B_hi)], N_span=$(split_plan.n_span)), nrv=$(minimum(split_plan.nrv))..$(maximum(split_plan.nrv)), nrc=$(minimum(split_plan.nrc))..$(maximum(split_plan.nrc))"
    elseif resolved_mode != get(c, "subspace_opt_mode", "none")
        @info "SubspacePolicy switched subspace_opt_mode $(c["subspace_opt_mode"]) -> $(resolved_mode) ($(mode_reason)) for nw=$(nw)"
        c["subspace_opt_mode"] = resolved_mode
        c["subspace_opt_mode_resolved_reason"] = mode_reason
    end
    if ob_active
        if get(c, "subspace_opt_mode", "none") == "split_joint_manifold" && !Bool(get(opts, "force_split_joint_manifold", false))
            if split_explicit
                @info "Outer-buffer/ghost settings active but subspace_opt_mode=split_joint_manifold was set explicitly: keeping Split"
            else
                c["subspace_opt_mode"] = "joint_manifold"
            end
        end
        c["subspace_opt_target_window_eV"] = [Float64(win[1]), Float64(win[2])]
        haskey(c, "subspace_opt_ghost_weight") || (c["subspace_opt_ghost_weight"] = Float64(get(opts, "subspace_opt_ghost_weight", 5.0)))
        haskey(c, "subspace_opt_ghost_guard_eV") || (c["subspace_opt_ghost_guard_eV"] = Float64(get(opts, "subspace_opt_ghost_guard_eV", 0.02)))
        haskey(c, "subspace_opt_energy_weight") || (c["subspace_opt_energy_weight"] = Float64(get(opts, "subspace_opt_energy_weight", 0.5)))
        haskey(c, "subspace_opt_energy_tau_eV") || (c["subspace_opt_energy_tau_eV"] = OuterBufferPolicy.recommend_energy_tau(use_data.E, (Float64(win[1]), Float64(win[2])), nw))
        haskey(c, "subspace_opt_coverage_miss_weight") || (c["subspace_opt_coverage_miss_weight"] = Float64(get(opts, "subspace_opt_coverage_miss_weight", 0.0)))
        haskey(c, "subspace_opt_coverage_spur_weight") || (c["subspace_opt_coverage_spur_weight"] = Float64(get(opts, "subspace_opt_coverage_spur_weight", 0.0)))
        haskey(c, "subspace_opt_coverage_tau_eV") || (c["subspace_opt_coverage_tau_eV"] = Float64(get(opts, "subspace_opt_coverage_tau_eV", 0.025)))
        haskey(c, "subspace_opt_fermi_level_eV") || (c["subspace_opt_fermi_level_eV"] = Float64(ef))
    end
    v7_spec_active = (Float64(get(c, "subspace_opt_dos_weight", get(opts, "subspace_opt_dos_weight", 0.0))) > 0.0 ||
                      Float64(get(c, "subspace_opt_proj_miss_weight", get(opts, "subspace_opt_proj_miss_weight", 0.0))) > 0.0) &&
                     !isnothing(win)
    if v7_spec_active
        haskey(c, "subspace_opt_target_window_eV") || (c["subspace_opt_target_window_eV"] = [Float64(win[1]), Float64(win[2])])
        haskey(c, "subspace_opt_fermi_level_eV") || (c["subspace_opt_fermi_level_eV"] = Float64(ef))
        haskey(c, "subspace_opt_dos_weight") || (c["subspace_opt_dos_weight"] = Float64(get(opts, "subspace_opt_dos_weight", 0.0)))
        haskey(c, "subspace_opt_dos_n_samples") || (c["subspace_opt_dos_n_samples"] = Int(get(opts, "subspace_opt_dos_n_samples", 7)))
        haskey(c, "subspace_opt_dos_tau_eV") || (c["subspace_opt_dos_tau_eV"] = Float64(get(opts, "subspace_opt_dos_tau_eV", 0.03)))
        haskey(c, "subspace_opt_proj_miss_weight") || (c["subspace_opt_proj_miss_weight"] = Float64(get(opts, "subspace_opt_proj_miss_weight", 0.0)))
    end
    cal_active = _apply_calibration_fixed_iters!(c, opts)
    budget_plan = if cal_active
        Dict{String,Any}("mode" => "calibration", "enabled" => false, "any_fallback_hit" => false, "stages" => Dict{String,Any}())
    else
        apply_deterministic_budget!(c, opts, d.n, length(use_data.E), use_data.K[1].n_neighbors, length(use_data.E[1]), nw)
    end
    t_cand_start = time()
    # Task 85 Step 2: Skip 700-900 MB ASCII wannier_hr.dat write/read during screening; score in memory via BLAS FT
    use_mem_screen = screening && Bool(get(opts, "in_memory_screening_hr", true))
    use_mem_screen && (c["write_hr"] = false)
    args = Dict("deeph_dir" => pre, "scdm_dir" => dir)
    stats = job.run(c, args, d.H, d.S, d.B, d.pos, d.counts, d.n, isspinful; prepared=use_data)
    isfile(joinpath(dir, "wannier_hr.dat")) && mv(joinpath(dir, "wannier_hr.dat"), joinpath(dir, "wannier90_hr.dat"); force=true)
    U = h5read(joinpath(dir, "U_optimized.h5"), "U_optimized")
    hr_rt_diff = nothing
    lat_cand = Matrix{Float64}(2π * inv(d.B)')
    if !screening
        R_pos = hasproperty(d, :R_pos) ? d.R_pos : nothing
        ov_mode = String(get(c, "overlap_mode", "midpoint"))
        write_tb(dir, lat_cand, use_data, U, mesh; R_pos, overlap_mode=ov_mode, orb_pos=d.pos, S_R_dict=d.S)
        write_centres_xyz(joinpath(dir, "wannier90_centres.xyz"), use_data, U, d.pos)
        hr_rt_diff = verify_hr_roundtrip(joinpath(dir, "wannier90_hr.dat"), use_data, U)
    end
    win_json = isnothing(win) ? nothing : [win[1], win[2]]
    open(io -> JSON.print(io, (; points=vec(points), ref, ef, true_ef, hw, window=win_json, ref_ef2, ref_full,
                                evaluation_set="selection", evaluation=get(opts, "evaluation", Dict()))), joinpath(dir, "reference.json"), "w")
    ref_once = JSON.parsefile(joinpath(dir, "reference.json"))
    _ent_em = FewbandLib.EdgeMatch.is_window_entangled_in_E(use_data.E, win)
    need_em = FewbandLib.EdgeMatch.metal_select_active(get(opts, "metal_select", "auto"), win, true_ef; entangled=_ent_em)
    tol_em = haskey(opts, "tolerance_meV") ? Float64(opts["tolerance_meV"]) : nothing
    if use_mem_screen && !isfile(joinpath(dir, "wannier90_hr.dat"))
        p_ax_c = Tuple(Bool[Int(mesh[a]) > 1 for a in 1:3])
        metrics = ScreeningHRMem.score_candidate_in_memory(
            FewbandScore, FewbandLib.EdgeMatch, U, use_data.E, use_data.ks, mesh, ref_once;
            lattice=lat_cand, periodic_axes=p_ax_c, compute_edge_match=need_em, tol_meV=tol_em,
        )
    else
        # Task 85 Step 1: Read HR once and evaluate wann_all ONCE for both FewbandScore and EdgeMatch
        hr_once = FewbandScore.read_hr_dat(joinpath(dir, "wannier90_hr.dat"))
        metrics, _ = ScreeningHRMem.score_candidate_once_from_hr(
            FewbandScore, FewbandLib.EdgeMatch, hr_once.cells, hr_once.weights, hr_once.H_R, ref_once;
            compute_edge_match=need_em, tol_meV=tol_em,
        )
    end
    metrics["candidate_seconds"] = round(time() - t_cand_start; digits=2)
    open(io -> JSON.print(io, metrics), joinpath(dir, "metrics.json"), "w")
    metrics["num_wann"] = nw
    metrics["subspace_opt_mode_effective"] = String(get(c, "subspace_opt_mode", "none"))
    haskey(c, "subspace_opt_split_plan") && (metrics["split_plan"] = c["subspace_opt_split_plan"])
    metrics["effective_nb"] = length(use_data.E[1])
    metrics["nk"] = length(use_data.E)
    metrics["nbvec"] = use_data.K[1].n_neighbors
    metrics["frozen_margin_eV"] = fm
    metrics["convergence_stages"] = stats["convergence_stages"]
    budget_warnings = finalize_iteration_budget!(budget_plan, stats["convergence_stages"])
    metrics["iteration_budget"] = budget_plan
    !isempty(budget_warnings) && (metrics["budget_warnings"] = budget_warnings)
    metrics["Omega"] = stats["Omega"]
    metrics["hr_roundtrip_max_diff_eV"] = hr_rt_diff
    cand_m_min, cand_m_max = compute_subspace_overlap_sv(use_data.K, U)
    if !isnothing(cand_m_min)
        metrics["m_min_sv"] = round(cand_m_min; digits=6)
        metrics["m_max_sv"] = round(cand_m_max; digits=6)
        metrics["subspace_discontinuous"] = (cand_m_min < SUBSPACE_DISCONTINUITY_SV_MIN)
    end
    # Cross-gap training-grid #(E < ef) conservation diagnostic (catches intermediate-value ghost bands)
    if !isnothing(win) && win[1] < ef < win[2] && all(e -> minimum(abs.(e .- ef)) > 0.05, use_data.E)
        occ_w = Int[]
        for ik in 1:size(U, 3)
            Hk = U[:, :, ik]' * Diagonal(use_data.E[ik]) * U[:, :, ik]
            ev = eigvals(Hermitian(0.5 .* (Hk .+ Hk')))
            push!(occ_w, count(<(ef), ev))
        end
        metrics["cross_gap_occ_range"] = [minimum(occ_w), maximum(occ_w)]
        if minimum(occ_w) != maximum(occ_w)
            metrics["cross_gap_occ_warning"] = "Training-grid #(E < Ef) varies across k-points ($(minimum(occ_w))..$(maximum(occ_w))); Fourier interpolation will pull bands across the gap. Model isolated defect/valence manifolds separately."
        end
    end
    if isspinful
        for k in ("kramers_trim_max_splitting_meV", "trs_k_minus_k_ongrid_max_diff_meV",
                  "trs_k_minus_k_offgrid_max_diff_meV", "frozen_counts_all_even",
                  "trs_optimization_constrained", "trs_subspace_defect", "spin_moment_vector_muB")
            haskey(stats, k) && (metrics[k] = stats[k])
        end
    end
    return metrics, U, use_data
end

"""Automatically select a physically appropriate target (near-Fermi window or isolated
flat/defect/valence manifold) from the prepared band spectrum `data.E` around `ef`.
Supports `auto_mode`:
  - `"smart"` (default): isolated flat/defect manifold for supercells -> metal near-Fermi window ->
    cross-gap semiconductor near-Fermi window (VBM+CBM).
  - `"fermi"`: always prefer a near-Fermi energy window around Ef (or VBM..CBM when wider).
  - `"valence"`: legacy isolated-valence / largest-boundary-gap band-index selector."""
function _auto_select_target(data, ef::Float64, d, opts, spin::String, isspinful::Bool,
                             directory, trs::Bool, auto_mode::String; use_fp32::Bool=false)
    nk = length(data.E)
    vbm = -Inf
    cbm = Inf
    for e in data.E
        for x in e
            x <= ef && (vbm = max(vbm, x))
            x > ef && (cbm = min(cbm, x))
        end
    end
    fund_gap = (isfinite(vbm) && isfinite(cbm)) ? (cbm - vbm) : 0.0
    full_dense = all(e -> length(e) == d.n, data.E)
    e_lo_avail = maximum(first, data.E)
    e_hi_avail = minimum(last, data.E)

    # Compute occupation counts below Ef (free when full dense spectrum is present).
    inertia_seconds = 0.0
    if full_dense
        below = [count(<(ef), e) for e in data.E]
    else
        inertia_seconds = @elapsed begin
            below = occupied_below_all(
                d.H, d.S, data.ks, data.E, ef;
                S_list=data.S,
                bloch_fn=job.bloch_sparse,
                cached_inertia_fn=(solve_k, k, e_val) -> job.cached_inertia(solve_k, directory, k, e_val; trs=trs),
                store_inertia_fn=(k, e_val, val) -> isnothing(directory) ? nothing : job.cached_inertia(() -> val, directory, k, e_val; trs=trs),
                fp32=use_fp32,
            )
        end
    end
    offsets = below .- [count(<(ef), e) for e in data.E]

    # Helper: scan globally aligned isolated narrow clusters near Ef (for flat-band Moire & defect supercells).
    function _find_isolated_near_ef_cluster()
        b_min = maximum(off + 1 for off in offsets)
        b_max = minimum(off + length(e) for (e, off) in zip(data.E, offsets))
        b_max - b_min < 2 && return nothing
        band_lo = Dict{Int,Float64}()
        band_hi = Dict{Int,Float64}()
        for b in b_min:b_max
            band_lo[b] = minimum(e[b - off] for (e, off) in zip(data.E, offsets))
            band_hi[b] = maximum(e[b - off] for (e, off) in zip(data.E, offsets))
        end
        best = nothing
        best_score = -Inf
        max_k = isspinful ? 8 : 6
        for b1 in (b_min + 1):(b_max - 1)
            lo_gap = band_lo[b1] - band_hi[b1 - 1]
            dir_lo = minimum(e[b1 - off] - e[b1 - off - 1] for (e, off) in zip(data.E, offsets))
            (lo_gap > 0.0 || dir_lo > 1e-4) || continue
            for b2 in b1:min(b_max - 1, b1 + max_k - 1)
                hi_gap = band_lo[b2 + 1] - band_hi[b2]
                dir_hi = minimum(e[b2 - off + 1] - e[b2 - off] for (e, off) in zip(data.E, offsets))
                (hi_gap > 0.0 || dir_hi > 1e-4) || continue
                k_cnt = b2 - b1 + 1
                (spin == "noncollinear") && !iseven(k_cnt) && continue
                c_lo = band_lo[b1]
                c_hi = band_hi[b2]
                width = max(0.0, c_hi - c_lo)
                w_eff = max(width, 1e-3)
                straddles = (c_lo <= ef <= c_hi)
                near_ef = (c_hi >= ef - 0.8 && c_lo <= ef + 1.0)
                near_ef || continue
                min_g = min(lo_gap, hi_gap)
                min_dir = min(dir_lo, dir_hi)
                gap_ratio = min_g / w_eff
                if straddles
                    is_global_iso = (min_g >= 0.015 && gap_ratio >= 0.03)
                    is_direct_iso = (!is_global_iso && min_dir > 1e-4 &&
                                     max(dir_lo, dir_hi) / w_eff >= 0.05 &&
                                     min_g >= -0.25 * w_eff)
                    (is_global_iso || is_direct_iso) || continue
                    kind = (minimum(below) != maximum(below) || fund_gap < 0.15) ? "flat_manifold" : "defect_ingap"
                    score = is_global_iso ? (min(gap_ratio, 5.0) * 0.25 + min_g + 0.5 - 0.02 * k_cnt) :
                                            (min_dir + 0.45 - 0.02 * k_cnt - 0.5 * width)
                else
                    # Strictly in-gap defect manifold separated from host continua by dimensionless gap/width >= 0.50.
                    # Exclude bulk valence blocks of full-dense primitive insulators (those take the cross-gap semiconductor path).
                    (!full_dense || c_lo > ef) || continue
                    (min_g > 0.0 && gap_ratio >= 0.50) || continue
                    kind = "defect_ingap"
                    score = min(gap_ratio, 5.0) * 0.25 + min_g + 0.25 - 0.02 * k_cnt
                end
                if score > best_score
                    best_score = score
                    best = (bands=b1:b2, kind=kind, lo_gap=lo_gap, hi_gap=hi_gap, width=width, gap_ratio=gap_ratio)
                end
            end
        end
        return best
    end

    # Helper: resolve integer occupation occ for band-index selectors.
    function _resolve_occ()
        infofile = joinpath(d.dir, "info.json")
        info = isfile(infofile) ? JSON.parsefile(infofile) : Dict()
        electrons = get(opts, "n_valence", get(info, "n_valence", get(info, "occupation", nothing)))
        if isnothing(electrons)
            votes = [below[i] for (i, e) in enumerate(data.E) if minimum(abs.(e .- ef)) > 1e-8]
            isempty(votes) && return nothing, "unavailable"
            modes = unique(votes)
            freq = [count(==(v), votes) for v in modes]
            if count(==(maximum(freq)), freq) != 1
                occ_tie = round(Int, sum(votes) / length(votes))
                @warn "Occupation vote tied across k-points (modes=$(modes)); using mean occ=$(occ_tie) for partially filled manifold."
                return occ_tie, "Ef count mean (tied)"
            end
            return modes[argmax(freq)], "Ef count mode"
        else
            occ_info = resolve_electron_occupation(electrons, spin, isspinful)
            if occ_info.open_shell_unpolarized && !isnothing(occ_info.warning)
                @warn occ_info.warning
            end
            return occ_info.occ, (haskey(opts, "n_valence") ? "config" : "DeepH")
        end
    end

    # Helper: validate that a proposed energy window is bracketed by data.E and non-empty.
    function _fit_bracketed_window(lo::Float64, hi::Float64)
        wlo, whi = lo, hi
        if !full_dense
            if !(e_lo_avail < wlo && whi < e_hi_avail)
                wlo = max(wlo, e_lo_avail + 0.05)
                whi = min(whi, e_hi_avail - 0.05)
            end
        end
        wlo < whi || return nothing
        has_states = any(e -> any(x -> wlo <= x <= whi, e), data.E)
        has_states || return nothing
        return (wlo, whi)
    end

    # 1. Isolated near-Ef flat-band or in-gap defect manifold (dimensionless gap/bandwidth ratio, smart mode)
    if auto_mode == "smart"
        iso = _find_isolated_near_ef_cluster()
        if !isnothing(iso)
            occ, occ_src = _resolve_occ()
            occ_val = isnothing(occ) ? round(Int, sum(below) / length(below)) : occ
            return (kind=:bands, bands=iso.bands, occ=occ_val, occ_source=occ_src,
                    below=below, offsets=offsets, gaps=Union{Float64,Nothing}[],
                    best_kind=iso.kind,
                    target_source="auto ($(iso.kind), isolated near-Ef cluster)",
                    inertia_seconds=inertia_seconds,
                    selection_info=Dict{String,Any}("material_class" => iso.kind,
                                                    "fundamental_gap_eV" => fund_gap))
        end
    end

    # 2. Near-Fermi energy windows for metals and gapped semiconductors/insulators ("smart" or "fermi")
    if auto_mode in ("smart", "fermi")
        occ_varies = (minimum(below) != maximum(below))
        if fund_gap < 0.05 || occ_varies
            # Metal (or gapless system without an isolated flat manifold): honor Ef +/- 2.0 eV contract.
            # Never silently shrink the target window width to dodge memory; warn explicitly if the solved
            # spectrum bracket is narrower than Ef +/- 2.0 eV so the user can raise num_band or use tiled/active mode.
            req_lo, req_hi = ef - 2.0, ef + 2.0
            full_bracketed = full_dense || (e_lo_avail < req_lo && req_hi < e_hi_avail)
            w = full_bracketed ? (req_lo, req_hi) : _fit_bracketed_window(req_lo, req_hi)
            if !isnothing(w)
                sel_meta = Dict{String,Any}(
                    "material_class" => "metal",
                    "fundamental_gap_eV" => fund_gap,
                    "requested_window_relative_eV" => [-2.0, 2.0],
                    "auto_window_relative_eV" => [w[1] - ef, w[2] - ef],
                    "window_bracket_limited" => !full_bracketed,
                    "occupied_below_Ef" => below,
                )
                if !full_bracketed
                    bwarn = "Solved spectrum [$(round(e_lo_avail - ef; digits=3)), $(round(e_hi_avail - ef; digits=3))] eV relative to Ef does not bracket the full metal Ef +/- 2.0 eV window (using solved bracket [$(round(w[1] - ef; digits=3)), $(round(w[2] - ef; digits=3))] eV). Increase num_band, specify --target-window explicitly, or use tiled/active-region mode."
                    @warn bwarn
                    sel_meta["window_bracket_warning"] = bwarn
                end
                t_src = full_bracketed ? "auto (metal_fermi_window, Ef-2.0..Ef+2.0 eV)" :
                                         "auto (metal_fermi_window, bracket-limited; increase num_band or use tiled/active-region mode)"
                return (kind=:window, win=w,
                        target_source=t_src,
                        inertia_seconds=inertia_seconds,
                        selection_info=sel_meta)
            end
        elseif full_dense || auto_mode == "fermi"
            # Semiconductor / insulator with complete spectrum (or explicit auto:fermi):
            # cross-gap near-Fermi window anchored to Ef +/- 2.0 eV and VBM/CBM so Ef+/-2 eV
            # evaluation has zero unmodeled edge states.
            pad = 0.5
            w = _fit_bracketed_window(min(ef - 2.0, vbm - pad), max(ef + 2.0, cbm + pad))
            if !isnothing(w) && w[1] < vbm && w[2] > cbm
                return (kind=:window, win=w,
                        target_source="auto (semiconductor_fermi_window, cross-gap VBM+CBM)",
                        inertia_seconds=inertia_seconds,
                        selection_info=Dict{String,Any}(
                            "material_class" => "semiconductor_or_insulator",
                            "fundamental_gap_eV" => fund_gap,
                            "vbm_relative_eV" => vbm - ef,
                            "cbm_relative_eV" => cbm - ef,
                            "auto_window_relative_eV" => [w[1] - ef, w[2] - ef],
                            "occupied_below_Ef" => below,
                        ))
            end
            # Tighter fallback if user explicitly capped num_band tightly around the gap
            w2 = _fit_bracketed_window(min(ef - 2.0, vbm - 0.15), max(ef + 2.0, cbm + 0.15))
            if !isnothing(w2) && w2[1] < vbm && w2[2] > cbm
                return (kind=:window, win=w2,
                        target_source="auto (semiconductor_fermi_window, bracket-fitted VBM+CBM)",
                        inertia_seconds=inertia_seconds,
                        selection_info=Dict{String,Any}(
                            "material_class" => "semiconductor_or_insulator",
                            "fundamental_gap_eV" => fund_gap,
                            "vbm_relative_eV" => vbm - ef,
                            "cbm_relative_eV" => cbm - ef,
                            "auto_window_relative_eV" => [w2[1] - ef, w2[2] - ef],
                            "occupied_below_Ef" => below,
                        ))
            end
        end
    end

    # 3. Isolated valence / symmetric largest-boundary-gap fallback (also explicit auto:valence)
    occ, occ_src = _resolve_occ()
    isnothing(occ) && error("Set n_valence: could not determine occupation automatically ($occ_src)")
    gaps = Union{Float64,Nothing}[]
    for m in 1:8
        ok = all(((e, off),) -> 1 <= occ - off - m && occ - off + m < length(e), zip(data.E, offsets))
        ok || break
        push!(gaps, minimum(min(e[occ - off - m + 1] - e[occ - off - m], e[occ - off + m + 1] - e[occ - off + m]) for (e, off) in zip(data.E, offsets)))
    end
    best_gap = -1.0
    best_bands = nothing
    best_kind = "symmetric"
    if !isempty(gaps)
        m_best = argmax(gaps)
        best_gap = gaps[m_best]
        best_bands = (occ - m_best + 1):(occ + m_best)
    end
    val_hi_ok = all(((e, off),) -> 1 <= occ - off && occ - off < length(e), zip(data.E, offsets))
    if val_hi_ok
        val_hi_gap = minimum(e[occ - off + 1] - e[occ - off] for (e, off) in zip(data.E, offsets))
        if val_hi_gap > 0.15
            for k in 1:min(16, occ)
                lo_in = all(((e, off),) -> 1 <= occ - off - k + 1, zip(data.E, offsets))
                lo_in || break
                lo_g = if occ - k == 0
                    val_hi_gap
                elseif all(((e, off),) -> 1 <= occ - off - k, zip(data.E, offsets))
                    minimum(e[occ - off - k + 1] - e[occ - off - k] for (e, off) in zip(data.E, offsets))
                else
                    -1.0
                end
                g_k = min(lo_g, val_hi_gap)
                if g_k > best_gap + 1e-6
                    best_gap = g_k
                    best_bands = (occ - k + 1):occ
                    best_kind = "isolated_valence"
                end
            end
        end
    end
    if !full_dense && fund_gap >= 0.05 && isfinite(vbm) && (isnothing(best_bands) || best_gap < 0.015)
        v_span = max(0.05, vbm - e_lo_avail)
        gap_pad = min(0.25 * fund_gap, 0.10 * v_span)
        w_ve = _fit_bracketed_window(e_lo_avail + 0.15 * v_span, vbm + gap_pad)
        if !isnothing(w_ve)
            return (kind=:window, win=w_ve,
                    target_source="auto (semiconductor_valence_edge, VBM-anchored window)",
                    inertia_seconds=inertia_seconds,
                    selection_info=Dict{String,Any}(
                        "material_class" => "semiconductor_valence_edge",
                        "fundamental_gap_eV" => fund_gap,
                        "vbm_relative_eV" => vbm - ef,
                        "auto_window_relative_eV" => [w_ve[1] - ef, w_ve[2] - ef],
                        "occupied_below_Ef" => below,
                    ))
        end
    end
    if !full_dense && !isfinite(vbm) && isfinite(cbm) && (isnothing(best_bands) || best_gap < 0.015)
        c_span = max(0.05, e_hi_avail - cbm)
        c_gap = max(0.05, cbm - ef)
        gap_pad = min(0.25 * c_gap, 0.10 * c_span)
        w_ce = _fit_bracketed_window(cbm - gap_pad, e_hi_avail - 0.15 * c_span)
        if !isnothing(w_ce)
            return (kind=:window, win=w_ce,
                    target_source="auto (semiconductor_conduction_edge, CBM-anchored window)",
                    inertia_seconds=inertia_seconds,
                    selection_info=Dict{String,Any}(
                        "material_class" => "semiconductor_conduction_edge",
                        "fundamental_gap_eV" => c_gap,
                        "cbm_relative_eV" => cbm - ef,
                        "auto_window_relative_eV" => [w_ce[1] - ef, w_ce[2] - ef],
                        "occupied_below_Ef" => below,
                    ))
        end
    end
    isnothing(best_bands) && error("Increase num_band to resolve boundary gaps")
    return (kind=:bands, bands=best_bands, occ=occ, occ_source=occ_src,
            below=below, offsets=offsets, gaps=gaps, best_kind=best_kind,
            target_source="auto ($best_kind, largest boundary gap)",
            inertia_seconds=inertia_seconds,
            selection_info=Dict{String,Any}("material_class" => best_kind, "fundamental_gap_eV" => fund_gap))
end


# ==============================================================================
# Wave 3 Unified Production Wiring Helpers (Issue 1, A4, A1, Rank 8, N3, N4)
# ==============================================================================

"""Parse a standard wannier90_hr.dat file into Dict{NTuple{3,Int},Matrix{ComplexF64}}
(already divided by Wigner-Seitz degeneracy ndegen for direct Fourier evaluation)."""
function _read_hr_dat_dict(path::AbstractString)
    lines = readlines(path)
    length(lines) >= 4 || error("Invalid wannier90_hr.dat: $path")
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    degen = Int[]
    li = 4
    while length(degen) < nr && li <= length(lines)
        for tok in split(lines[li])
            push!(degen, parse(Int, tok))
        end
        li += 1
    end
    length(degen) == nr || error("Could not parse $nr degeneracies from $path")
    HR = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
    r_order = NTuple{3,Int}[]
    r_idx = Dict{NTuple{3,Int},Int}()
    while li <= length(lines)
        ln = strip(lines[li])
        li += 1
        isempty(ln) && continue
        toks = split(ln)
        length(toks) >= 7 || continue
        r = (parse(Int, toks[1]), parse(Int, toks[2]), parse(Int, toks[3]))
        m = parse(Int, toks[4])
        n = parse(Int, toks[5])
        re = parse(Float64, toks[6])
        imv = parse(Float64, toks[7])
        if !haskey(HR, r)
            HR[r] = zeros(ComplexF64, nw, nw)
            push!(r_order, r)
            r_idx[r] = length(r_order)
        end
        HR[r][m, n] = complex(re, imv)
    end
    for (idx, r) in enumerate(r_order)
        deg = idx <= length(degen) ? max(1, degen[idx]) : 1
        if deg > 1
            HR[r] ./= Float64(deg)
        end
    end
    return HR
end

"""Write Dict{NTuple{3,Int},Matrix{ComplexF64}} to standard wannier90_hr.dat (ndegen=1)."""
function _write_hr_dict_dat(path::AbstractString,
                            HR::AbstractDict{NTuple{3,Int},Matrix{ComplexF64}};
                            header::AbstractString="AutoWannier Wannier Hamiltonian")
    r_keys = sort!(collect(keys(HR)))
    nr = length(r_keys)
    nw = size(first(values(HR)), 1)
    open(path, "w") do io
        println(io, header)
        println(io, lpad(string(nw), 12))
        println(io, lpad(string(nr), 12))
        for i in 1:nr
            print(io, lpad("1", 5))
            if i % 15 == 0 || i == nr
                println(io)
            end
        end
        for r in r_keys
            blk = HR[r]
            for n in 1:nw, m in 1:nw
                v = blk[m, n]
                println(io, lpad(r[1], 5), lpad(r[2], 5), lpad(r[3], 5),
                        lpad(m, 5), lpad(n, 5),
                        lpad(string(round(real(v); digits=12)), 18),
                        lpad(string(round(imag(v); digits=12)), 18))
            end
        end
    end
    return path
end

function _sym_report_to_dict(sr::PrimitiveUnfold.SymmetryReport)
    return Dict{String,Any}(
        "is_pristine" => sr.is_pristine,
        "status" => String(sr.status),
        "reason" => sr.reason,
        "n_cells" => sr.n_cells,
        "supercell_matrix" => [collect(sr.M[r, :]) for r in 1:3],
        "n_atoms_pc" => sr.n_atoms_pc,
        "n_ao_pc" => sr.n_ao_pc,
        "max_pos_err_A" => isfinite(sr.max_pos_err_A) ? sr.max_pos_err_A : nothing,
        "max_H_err_eV" => isfinite(sr.max_H_err_eV) ? sr.max_H_err_eV : nothing,
        "rms_H_err_eV" => isfinite(sr.rms_H_err_eV) ? sr.rms_H_err_eV : nothing,
        "max_S_err" => isfinite(sr.max_S_err) ? sr.max_S_err : nothing,
        "rms_S_err" => isfinite(sr.rms_S_err) ? sr.rms_S_err : nothing,
        "tol_pos_A" => sr.tol_pos_A,
        "tol_H_eV" => sr.tol_H_eV,
        "tol_S" => sr.tol_S,
    )
end

function _resolve_mode_routing(pre::AbstractString, cli, opts::AbstractDict, d; tol_H::Float64=1e-4, solver_precision::Symbol=:fp64)
    req_mode = something(
        hasproperty(cli, :mode) ? cli.mode : nothing,
        String(get(opts, "mode", DEFAULT_EXECUTION_MODE)),
    )
    target_defect = Bool(get(opts, "target_defect", false))
    has_explicit_target = any(k -> haskey(cli.overrides, k),
        ("target_count", "target_bands", "target_halfwidth_eV", "target_window_eV", "target_window_relative_eV"))
    has_inc = !isnothing(hasproperty(cli, :incremental_from) ? cli.incremental_from : nothing) ||
              haskey(opts, "incremental_from")

    routing = Dict{String,Any}(
        "requested_mode" => req_mode,
        "tol_H_eV" => tol_H,
        "has_explicit_target" => has_explicit_target,
        "target_defect" => target_defect,
        "has_incremental_from" => has_inc,
    )

    req_nw_list = SupercellGuard.extract_requested_nw(opts)
    allow_sc_fold = Bool(get(opts, "allow_supercell_folding", false))

    if req_mode == "wannier"
        routing["selected_mode"] = "wannier"
        routing["reason"] = "explicit_or_default_wannier_mode"
        if !allow_sc_fold && !isempty(req_nw_list)
            guard = SupercellGuard.inspect_supercell_guard(pre, req_nw_list; tol_H=tol_H)
            if guard.checked && (guard.is_pristine || guard.is_near_pristine)
                routing["supercell_guard"] = SupercellGuard.guard_to_dict(guard)
                if guard.folding_trap_any && !isnothing(guard.warning)
                    @warn guard.warning
                end
            end
        end
        return "wannier", routing, nothing, nothing
    elseif req_mode == "primitive-unfold"
        routing["selected_mode"] = "primitive-unfold"
        routing["reason"] = "explicit_primitive_unfold_mode"
        return "primitive-unfold", routing, nothing, nothing
    elseif req_mode == "defect-extract"
        routing["selected_mode"] = "defect-extract"
        routing["reason"] = "explicit_defect_extract_mode"
        return "defect-extract", routing, nothing, nothing
    end

    # req_mode == "auto": inspect translational symmetry & mid-gap defect physics
    # NEVER silently alter an explicit user physical target or incremental Wannierization!
    if target_defect
        routing["selected_mode"] = "defect-extract"
        routing["reason"] = "explicit_target_defect_routed_to_defect_extract"
        return "defect-extract", routing, nothing, nothing
    end
    if has_inc
        routing["selected_mode"] = "wannier"
        routing["reason"] = "incremental_from_requires_wannier_mode"
        return "wannier", routing, nothing, nothing
    end

    loaded = try
        meta_pu = PrimitiveUnfold.load_structure_meta(pre)
        (meta_pu, d.H, d.S)
    catch err
        routing["selected_mode"] = "wannier"
        routing["reason"] = "symmetry_inspection_unavailable_fallback_wannier"
        routing["inspection_note"] = first(sprint(showerror, err), 200)
        return "wannier", routing, nothing, nothing
    end
    meta, H_R_pu, S_R_pu = loaded
    sym_rep = PrimitiveUnfold.analyze_translational_symmetry(meta, H_R_pu, S_R_pu; tol_H=tol_H)
    routing["symmetry_audit"] = _sym_report_to_dict(sym_rep)

    guard = SupercellGuard.assess_supercell_folding_trap(sym_rep, req_nw_list)
    routing["supercell_guard"] = SupercellGuard.guard_to_dict(guard)

    if has_explicit_target
        if guard.is_pristine && guard.folding_trap_all && !allow_sc_fold
            !isnothing(guard.warning) && @warn guard.warning
            routing["selected_mode"] = "primitive-unfold"
            routing["reason"] = "pristine_supercell_folding_trap_nw_lt_ncells_routed_to_primitive_unfold"
            return "primitive-unfold", routing, loaded, sym_rep
        end
        if guard.folding_trap_any && !isnothing(guard.warning)
            @warn guard.warning
        end
        routing["selected_mode"] = "wannier"
        routing["reason"] = "explicit_user_target_preserved_in_wannier_mode"
        return "wannier", routing, loaded, sym_rep
    end

    if sym_rep.is_pristine && sym_rep.n_cells >= 2
        routing["selected_mode"] = "primitive-unfold"
        routing["reason"] = "pristine_periodic_supercell_N_cells_$(sym_rep.n_cells)_routed_to_primitive_unfold"
        return "primitive-unfold", routing, loaded, sym_rep
    end

    if !sym_rep.is_pristine && length(meta.elements) >= 16
        audit = DefectExtract.detect_defect_and_host_sublattice(meta, H_R_pu, S_R_pu; tol_H=tol_H)
        routing["defect_audit"] = Dict{String,Any}(
            "defect_type" => String(audit.defect_type),
            "has_host_lattice" => audit.has_host_lattice,
            "host_n_cells" => audit.n_cells,
            "host_match_frac" => audit.host_match_fraction,
            "n_defects" => length(audit.defect_sites),
        )
        if audit.has_host_lattice && !isempty(audit.defect_sites) && audit.host_match_fraction >= 0.85
            ef_probe = something(get(opts, "fermi_energy_eV", meta.fermi_energy_eV), 0.0)
            man = try
                DefectExtract.extract_defect_manifold(meta, H_R_pu, S_R_pu, audit; ef=ef_probe, n_probe=min(24, sum(meta.counts)), solver_precision=solver_precision)
            catch
                nothing
            end
            if !isnothing(man) && !isempty(man.defect_probe_positions)
                routing["selected_mode"] = "defect-extract"
                routing["reason"] = "localized_midgap_defect_detected_$(length(man.defect_probe_positions))_states"
                return "defect-extract", routing, loaded, (sym_rep, audit, man)
            end
        end
    end

    routing["selected_mode"] = "wannier"
    routing["reason"] = sym_rep.status == :already_primitive ?
        "already_primitive_cell_routed_to_wannier" :
        "general_non_periodic_or_moire_system_routed_to_wannier"
    return "wannier", routing, loaded, sym_rep
end

function _run_primitive_unfold_mode(pre::AbstractString, out::AbstractString, cli, opts::AbstractDict,
                                    d, report::Dict{String,Any}, state::Dict{Symbol,Any};
                                    tol_H::Float64=1e-4, loaded=nothing, sym_rep_in=nothing, start::Float64=time())
    t0 = time()
    meta, H_R, S_R = isnothing(loaded) ? PrimitiveUnfold.load_deeph_pack_system(pre) : loaded
    sym_rep = isnothing(sym_rep_in) ? PrimitiveUnfold.analyze_translational_symmetry(meta, H_R, S_R; tol_H=tol_H) : sym_rep_in
    sym_dict = _sym_report_to_dict(sym_rep)
    report["execution_mode"] = "primitive-unfold"
    report["primitive_unfold"] = sym_dict
    if !sym_rep.is_pristine
        open(f -> JSON.print(f, sym_dict, 2), joinpath(out, "primitive_symmetry.json"), "w")
        error("[ERR_SYMMETRY_BROKEN] Primitive unfolding strictly refused: $(sym_rep.reason) " *
              "(status=$(sym_rep.status), max_H_err=$(sym_rep.max_H_err_eV) eV, max_S_err=$(sym_rep.max_S_err)). " *
              "Use --mode defect-extract for localized defect supercells or --mode wannier for general/moire cells.")
    end

    pm = PrimitiveUnfold.collapse_to_primitive(meta, H_R, S_R; tol_H=tol_H)
    p_axes = report["input_validation"]["periodic_axes"]
    nb_pc = sum(pm.meta_pc.counts)
    kpath = high_symmetry_kpath(pm.meta_pc.B, p_axes; n_ao=nb_pc)
    n_kp = length(kpath.kpoints)
    E_pc_path = Matrix{Float64}(undef, nb_pc, n_kp)
    for (ik, kp) in enumerate(kpath.kpoints)
        H_p = PrimitiveUnfold.assemble_bloch(pm.H_pc, kp; dense=true)
        S_p = PrimitiveUnfold.assemble_bloch(pm.S_pc, kp; dense=true)
        E_pc_path[:, ik] .= Float64.(eigvals(Hermitian(H_p), Hermitian(S_p)))
    end

    # Spot-check exact supercell vs primitive band parity at 2 representative k-points near Ef
    ef_chk = something(get(opts, "fermi_energy_eV", meta.fermi_energy_eV), 0.0)
    spot_kps = [Float64[0.0, 0.0, 0.0], Float64[0.25, 0.125, 0.0]]
    diffs_meV = Float64[]
    ku_sum_err = 0.0
    for kp in spot_kps
        k_sc = PrimitiveUnfold.fold_kpoint(pm.M, kp)
        H_p = PrimitiveUnfold.assemble_bloch(pm.H_pc, kp; dense=true)
        S_p = PrimitiveUnfold.assemble_bloch(pm.S_pc, kp; dense=true)
        e_p = Float64.(eigvals(Hermitian(H_p), Hermitian(S_p)))

        dense_sc = PhysicalPredicates.use_dense_eigensolver(d.n, PhysicalPredicates.bloch_union_nnz(H_R, d.n))
        H_sc = PrimitiveUnfold.assemble_bloch(H_R, k_sc; dense=dense_sc)
        S_sc = PrimitiveUnfold.assemble_bloch(S_R, k_sc; dense=dense_sc)
        if dense_sc
            F_sc = eigen(Hermitian(Matrix(H_sc)), Hermitian(Matrix(S_sc)))
            e_sc = Float64.(F_sc.values)
            C_sc = Matrix{ComplexF64}(F_sc.vectors)
            w_ku = PrimitiveUnfold.unfold_spectral_weights(C_sc, S_sc, pm, kp; method=:projector)
            ku_sum_err = max(ku_sum_err, abs(sum(w_ku) - nb_pc))
            # Compare every primitive eigenvalue to nearest folded supercell eigenvalue
            for ev in e_p
                push!(diffs_meV, 1000.0 * minimum(abs.(e_sc .- ev)))
            end
        else
            nb_chk = min(24, d.n - 2)
            e_sc, _ = job.near_fermi(H_sc, S_sc, ef_chk, nb_chk; dense=false)
            # Compare primitive eigenvalues strictly inside the solved supercell energy bracket
            e_lo, e_hi = minimum(e_sc) + 0.05, maximum(e_sc) - 0.05
            e_p_in = filter(x -> e_lo <= x <= e_hi, e_p)
            for ev in e_p_in
                push!(diffs_meV, 1000.0 * minimum(abs.(e_sc .- ev)))
            end
        end
    end
    parity_rms_meV = isempty(diffs_meV) ? 0.0 : sqrt(sum(abs2, diffs_meV) / length(diffs_meV))
    parity_max_meV = isempty(diffs_meV) ? 0.0 : maximum(diffs_meV)
    tol_meV = Float64(get(opts, "tolerance_meV", 5.0))

    # Write deliverables
    open(f -> JSON.print(f, sym_dict, 2), joinpath(out, "primitive_symmetry.json"), "w")
    open(joinpath(out, "primitive_bands.csv"), "w") do io
        println(io, "k_index,s_dist,kx,ky,kz," * join(["band_$b" for b in 1:nb_pc], ","))
        for (ik, kp) in enumerate(kpath.kpoints)
            println(io, "$ik,$(kpath.s_dist[ik]),$(kp[1]),$(kp[2]),$(kp[3])," *
                    join([string(E_pc_path[b, ik]) for b in 1:nb_pc], ","))
        end
    end
    pu_rep = Dict{String,Any}(
        "mode" => "primitive-unfold",
        "symmetry" => sym_dict,
        "n_ao_supercell" => d.n,
        "n_ao_primitive" => nb_pc,
        "compression_ratio" => Float64(sym_rep.n_cells),
        "n_kpath_points" => n_kp,
        "kpath_name" => kpath.path_name,
        "parity_rms_meV" => parity_rms_meV,
        "parity_max_meV" => parity_max_meV,
        "ku_sum_rule_err" => ku_sum_err,
        "elapsed_seconds" => time() - t0,
    )
    open(f -> JSON.print(f, pu_rep, 2), joinpath(out, "primitive_unfold_report.json"), "w")

    passed = parity_rms_meV <= tol_meV
    reasons = passed ? String[] : ["Primitive vs supercell parity RMS $(round(parity_rms_meV; digits=4)) meV > $(tol_meV) meV"]
    report["primitive_unfold"] = pu_rep
    report["input_dimension"] = d.n
    report["model_dimension"] = nb_pc
    report["dimension_ratio"] = d.n / nb_pc
    report["fermi_energy_eV"] = ef_chk
    report["elapsed_seconds"] = time() - start
    report["required_files"] = ["primitive_unfold_report.json", "primitive_symmetry.json", "primitive_bands.csv"]
    report["mode_quality"] = Dict{String,Any}(
        "status" => passed ? "passed" : "failed",
        "tolerance_meV" => tol_meV,
        "parity_rms_meV" => parity_rms_meV,
        "parity_max_meV" => parity_max_meV,
        "compression_ratio" => Float64(sym_rep.n_cells),
        "reasons" => reasons,
    )
    return report
end

function _run_defect_extract_mode(pre::AbstractString, out::AbstractString, cli, opts::AbstractDict,
                                  d, report::Dict{String,Any}, state::Dict{Symbol,Any};
                                  tol_H::Float64=1e-4, loaded=nothing, cached_defect=nothing, start::Float64=time(), solver_precision::Symbol=:fp64)
    t0 = time()
    meta, H_R, S_R = isnothing(loaded) ? PrimitiveUnfold.load_deeph_pack_system(pre) : loaded
    audit = if !isnothing(cached_defect) && cached_defect isa Tuple && length(cached_defect) >= 2
        cached_defect[2]
    else
        DefectExtract.detect_defect_and_host_sublattice(meta, H_R, S_R; tol_H=tol_H)
    end
    report["execution_mode"] = "defect-extract"
    if audit.is_pristine
        error("[ERR_NO_DEFECT_STATES] System is a pristine periodic supercell (N_cells=$(audit.n_cells)); " *
              "use --mode primitive-unfold or --mode auto instead of --mode defect-extract.")
    end
    ef_use = something(get(opts, "fermi_energy_eV", meta.fermi_energy_eV), 0.0)
    n_probe = Int(get(opts, "defect_n_probe", min(24, d.n)))
    manifold = if !isnothing(cached_defect) && cached_defect isa Tuple && length(cached_defect) >= 3
        cached_defect[3]
    else
        DefectExtract.extract_defect_manifold(meta, H_R, S_R, audit; ef=ef_use, n_probe=n_probe, solver_precision=solver_precision)
    end
    if isempty(manifold.defect_probe_positions)
        error("[ERR_NO_DEFECT_STATES] No localized mid-gap defect states detected around Ef=$ef_use eV (defect_type=$(audit.defect_type)).")
    end

    p_axes = report["input_validation"]["periodic_axes"]
    def_mesh = haskey(opts, "kmesh") ? Int.(opts["kmesh"]) : (count(p_axes) >= 3 ? [3, 3, 3] : [3, 3, 1])
    tb = DefectExtract.build_defect_tb_model(meta, H_R, S_R, audit, manifold; kmesh=def_mesh, solver_precision=solver_precision)
    DefectExtract.write_defect_hr(joinpath(out, "defect_hr.dat"), tb)
    cp(joinpath(out, "defect_hr.dat"), joinpath(out, "wannier90_hr.dat"); force=true)

    kp_sc = high_symmetry_kpath(meta.B, p_axes; n_ao=d.n)
    step_sc = max(1, length(kp_sc.kpoints) ÷ 12)
    sel_sc = unique(vcat(collect(1:step_sc:length(kp_sc.kpoints)), [length(kp_sc.kpoints)]))
    kpath_sc_frac = reduce(hcat, [Float64.(kp_sc.kpoints[i]) for i in sel_sc])
    kpath_sc_dist = Float64[kp_sc.s_dist[i] for i in sel_sc]
    ov = DefectExtract.verify_defect_tb_overlay(meta, H_R, S_R, manifold, tb, kpath_sc_frac, kpath_sc_dist; audit=audit, solver_precision=solver_precision)
    open(joinpath(out, "defect_overlay.csv"), "w") do io
        println(io, "k_index,s_dist,kx,ky,kz,band_idx,E_ao_eV,E_tb_eV,err_meV")
        for ik in 1:size(ov.kpath_frac, 2)
            kv = ov.kpath_frac[:, ik]
            for b in 1:size(ov.E_tb_eV, 1)
                e_ao = ov.E_ao_eV[b, ik]
                e_tb = ov.E_tb_eV[b, ik]
                println(io, "$ik,$(ov.kpath_dist[ik]),$(kv[1]),$(kv[2]),$(kv[3]),$b,$e_ao,$e_tb,$(1000.0 * abs(e_tb - e_ao))")
            end
        end
    end

    req_files = ["defect_hr.dat", "wannier90_hr.dat", "defect_overlay.csv", "defect_extract_report.json"]
    unfold_info = Dict{String,Any}("performed" => false)
    if audit.has_host_lattice
        try
            kp_p = high_symmetry_kpath(audit.B_pc, p_axes; n_ao=sum(audit.host_counts))
            # Subsample host k-path to keep CLI latency crisp while covering full BZ segments
            step_k = max(1, length(kp_p.kpoints) ÷ 16)
            sel_k = unique(vcat(collect(1:step_k:length(kp_p.kpoints)), [length(kp_p.kpoints)]))
            kpath_p_frac = reduce(hcat, [Float64.(kp_p.kpoints[i]) for i in sel_k])
            kpath_p_dist = Float64[kp_p.s_dist[i] for i in sel_k]
            unf = DefectExtract.compute_defect_unfolded_spectrum(
                meta, H_R, S_R, audit, kpath_p_frac, kpath_p_dist;
                ef=ef_use, n_bands=min(24, d.n), solver_precision=solver_precision,
            )
            open(joinpath(out, "defect_unfolded.csv"), "w") do io
                println(io, "k_index,s_dist,kp_x,kp_y,kp_z,band_idx,E_eV,weight_W")
                for ik in 1:size(unf.kpath_p_frac, 2)
                    kp = unf.kpath_p_frac[:, ik]
                    for b in eachindex(unf.energies[ik])
                        println(io, "$ik,$(unf.kpath_p_dist[ik]),$(kp[1]),$(kp[2]),$(kp[3]),$b,$(unf.energies[ik][b]),$(unf.weights[ik][b])")
                    end
                end
            end
            push!(req_files, "defect_unfolded.csv")
            unfold_info = Dict{String,Any}(
                "performed" => true,
                "n_kpath_points" => size(unf.kpath_p_frac, 2),
                "mean_defect_weight" => unf.mean_defect_weight,
                "max_host_weight" => unf.max_host_weight,
            )
        catch err
            unfold_info = Dict{String,Any}("performed" => false, "warning" => first(sprint(showerror, err), 200))
        end
    end

    nw_def = length(manifold.defect_probe_positions)
    tol_meV = Float64(get(opts, "tolerance_meV", 10.0))
    passed = ov.rms_meV <= tol_meV
    reasons = passed ? String[] : ["Defect TB overlay RMS $(round(ov.rms_meV; digits=4)) meV > $(tol_meV) meV"]

    def_env = isempty(ov.E_ao_eV) ? Float64[minimum(manifold.defect_energies_gamma_eV), maximum(manifold.defect_energies_gamma_eV)] : Float64[minimum(ov.E_ao_eV), maximum(ov.E_ao_eV)]
    def_rep = Dict{String,Any}(
        "mode" => "defect-extract",
        "defect_type" => String(audit.defect_type),
        "has_host_lattice" => audit.has_host_lattice,
        "host_n_cells" => audit.n_cells,
        "host_match_frac" => audit.host_match_fraction,
        "n_defects" => length(audit.defect_sites),
        "defect_center_cart_A" => collect(audit.defect_center_cart),
        "n_defect_states" => nw_def,
        "defect_energies_gamma_eV" => collect(manifold.defect_energies_gamma_eV),
        "defect_energy_envelope_eV" => def_env,
        "host_vbm_eV" => isfinite(manifold.host_vbm_eV) ? manifold.host_vbm_eV : nothing,
        "host_cbm_eV" => isfinite(manifold.host_cbm_eV) ? manifold.host_cbm_eV : nothing,
        "host_gap_eV" => isfinite(manifold.host_gap_eV) ? manifold.host_gap_eV : nothing,
        "kmesh" => def_mesh,
        "min_subspace_sv" => tb.sigma_min_gauge,
        "overlay_rms_meV" => ov.rms_meV,
        "overlay_max_meV" => ov.max_meV,
        "compression_ratio" => d.n / nw_def,
        "host_bz_unfolding" => unfold_info,
        "elapsed_seconds" => time() - t0,
    )
    open(f -> JSON.print(f, def_rep, 2), joinpath(out, "defect_extract_report.json"), "w")

    report["defect_extract"] = def_rep
    report["input_dimension"] = d.n
    report["model_dimension"] = nw_def
    report["dimension_ratio"] = d.n / nw_def
    report["fermi_energy_eV"] = ef_use
    report["elapsed_seconds"] = time() - start
    report["required_files"] = req_files
    report["mode_quality"] = Dict{String,Any}(
        "status" => passed ? "passed" : "failed",
        "tolerance_meV" => tol_meV,
        "overlay_rms_meV" => ov.rms_meV,
        "overlay_max_meV" => ov.max_meV,
        "n_defect_states" => nw_def,
        "reasons" => reasons,
    )
    return report
end

function _resolve_solver_precision(cli, opts::AbstractDict, backend::AbstractString,
                                   lu_mem_gb::Float64, ram_budget_gb::Float64;
                                   quota_source::AbstractString="opts_or_job_quota",
                                   n_ao::Int=0, nb::Int=0,
                                   decision_cache::Union{Nothing,Base.RefValue{Any}}=nothing)
    if !isnothing(decision_cache) && !isnothing(decision_cache[])
        eff_c, info_c = decision_cache[]
        return eff_c, info_c
    end
    req = something(
        hasproperty(cli, :solver_precision) ? cli.solver_precision : nothing,
        String(get(opts, "solver_precision", DEFAULT_SOLVER_PRECISION)),
    )
    thr_env = strip(get(ENV, "AW_AUTO_RAM_RELIEF_THRESHOLD_GB", ""))
    override_thr = !isempty(thr_env) ? tryparse(Float64, thr_env) : nothing
    eff, info = decide_solver_precision(
        req, backend, lu_mem_gb, ram_budget_gb;
        quota_source=quota_source, n_ao=n_ao, nb=nb, nthreads=Threads.nthreads(),
        override_thr_gb=override_thr,
    )
    info["avail_ram_gb"] = round(max(1.0, Float64(Sys.free_memory()) / (1024.0^3)); digits=2)
    !isnothing(decision_cache) && (decision_cache[] = (eff, info))
    return eff, info
end

function _run_mixed_precision_into_cache!(d, cfg::Dict{String,Any}, eff_ef::Float64, nb::Int,
                                          mesh::Vector{Int}, directory, trs::Bool,
                                          eff_prec::Symbol, out::AbstractString,
                                          sp_info::Dict{String,Any};
                                          direct_solver::Symbol=:pardiso)
    t0 = time()
    cache_dir = if !isnothing(directory)
        directory
    else
        cdir = joinpath(out, "temp", "mp_eigen_cache")
        mkpath(cdir)
        cfg["eigen_cache_dir"] = cdir
        cdir
    end
    ks = kmesh.constructmeshkpts(mesh)
    nk = size(ks, 2)

    # Canonical TRS grouping
    seen = Set{NTuple{3,Int}}()
    unique_ks = Int[]
    for ik in 1:nk
        kv = ks[:, ik]
        k1 = IncrementalWannier._iw_k_key(kv)
        if trs
            k2 = IncrementalWannier._iw_k_key(-kv)
            if k2 in seen
                continue
            end
        end
        push!(seen, k1)
        push!(unique_ks, ik)
    end

    n_solved = 0
    n_fb = 0
    fb_reasons = String[]
    max_eig_res = 0.0
    max_lin_res = 0.0
    peak_lu = 0

    for ik in unique_ks
        kv = ks[:, ik]
        job.cached_eigenpairs(cache_dir, kv, eff_ef, nb, false; trs=trs) do
            use_real_trim = trs && job._nf_is_trim_k(kv)
            H_k = use_real_trim ? job.bloch_sparse_real(d.H, kv) : job.bloch_sparse(d.H, kv)
            S_k = use_real_trim ? job.bloch_sparse_real(d.S, kv) : job.bloch_sparse(d.S, kv)
            ds_sym = direct_solver
            e, c, mp_info = if nb <= d.n - 2
                lu_mp_gb = Float64(get(sp_info, "lu_memory_gb", 0.0))
                ram_mp_gb = Float64(get(sp_info, "ram_budget_gb", 64.0))
                job.near_fermi_mixed_precision(
                    H_k, S_k, eff_ef, nb;
                    mode=eff_prec, eig_tol=1e-8,
                    allow_fallback=(lu_mp_gb <= 0.35 * ram_mp_gb),
                    direct_solver=ds_sym,
                )
            else
                e_d, c_d = job.near_fermi(H_k, S_k, eff_ef, nb; dense=true)
                (e_d, c_d, Dict{String,Any}("fallback_triggered" => true, "fallback_reason" => "nb_ge_n_minus_1_dense_fallback", "eig_residual" => 0.0, "max_linear_res" => 0.0, "lu_peak_bytes" => 0))
            end
            if d.n >= 50_000
                H_k = nothing
                S_k = nothing
                GC.gc(false)
            end
            n_solved += 1
            if Bool(get(mp_info, "fallback_triggered", false))
                n_fb += 1
                r = String(get(mp_info, "fallback_reason", ""))
                !isempty(r) && push!(fb_reasons, r)
            end
            eig_r = Float64(get(mp_info, "eig_residual", get(mp_info, "final_eig_res", 0.0)))
            max_eig_res = (!isfinite(eig_r) || !isfinite(max_eig_res)) ? Inf : max(max_eig_res, eig_r)
            max_lin_res = max(max_lin_res, Float64(get(mp_info, "max_linear_res", 0.0)))
            lu_b = max(Int(get(mp_info, "lu_peak_bytes", 0)), Int(get(mp_info, "fp64_fallback_lu_peak_bytes", 0)))
            peak_lu = max(peak_lu, lu_b)
            (e, c)
        end
    end

    sp_info["cache_dir"] = cache_dir
    sp_info["kpoints_solved"] = n_solved
    sp_info["fallbacks_triggered"] = n_fb
    sp_info["fallback_reasons"] = unique(fb_reasons)
    sp_info["max_eig_residual"] = isfinite(max_eig_res) ? max_eig_res : nothing
    sp_info["max_linear_res"] = isfinite(max_lin_res) ? max_lin_res : nothing
    sp_info["peak_lu_bytes"] = peak_lu
    sp_info["solve_seconds"] = time() - t0
    push!(get!(sp_info, "solve_log", Any[]), Dict{String,Any}("nb" => nb, "mesh" => collect(Int, mesh),
        "kpoints_solved" => n_solved, "seconds" => round(time() - t0; digits=1)))   # task 45: AO time per full-mesh solve
    return cache_dir
end

function _export_csr_h5(path::AbstractString, H_k::SparseMatrixCSC{ComplexF64,Int},
                        S_k::SparseMatrixCSC{ComplexF64,Int}, ef::Float64, nb::Int)
    n = size(H_k, 1)
    # Transpose CSC of Hermitian matrix = CSR of complex conjugate -> take conj(nzval) for exact CSR!
    Ht = SparseMatrixCSC{ComplexF64,Int}(transpose(H_k))
    St = SparseMatrixCSC{ComplexF64,Int}(transpose(S_k))
    h5open(path, "w") do f
        f["n"] = Int64(n)
        f["ef"] = Float64(ef)
        f["nb"] = Int64(nb)
        f["H_indptr"] = Int32.(Ht.colptr .- 1)
        f["H_indices"] = Int32.(Ht.rowval .- 1)
        f["H_data"] = ComplexF64.(Ht.nzval)
        f["S_indptr"] = Int32.(St.colptr .- 1)
        f["S_indices"] = Int32.(St.rowval .- 1)
        f["S_data"] = ComplexF64.(St.nzval)
    end
    return path
end

function _run_distributed_solve_into_cache!(d, cfg::Dict{String,Any}, cli, opts::AbstractDict,
                                            eff_ef::Float64, nb::Int, mesh::Vector{Int},
                                            directory, trs::Bool, out::AbstractString,
                                            report::Dict{String,Any})
    t0 = time()
    nodes = Int(something(hasproperty(cli, :distributed_nodes) ? cli.distributed_nodes : nothing,
                          get(opts, "distributed_nodes", 1)))
    rpn = Int(something(hasproperty(cli, :distributed_ranks_per_node) ? cli.distributed_ranks_per_node : nothing,
                        get(opts, "distributed_ranks_per_node", 4)))
    dsolver = String(something(hasproperty(cli, :distributed_solver) ? cli.distributed_solver : nothing,
                               get(opts, "distributed_solver", "superlu_dist")))
    total_ranks = max(1, nodes * rpn)

    cache_dir = if !isnothing(directory)
        directory
    else
        cdir = joinpath(out, "temp", "dist_eigen_cache")
        mkpath(cdir)
        cfg["eigen_cache_dir"] = cdir
        cdir
    end

    ks = kmesh.constructmeshkpts(mesh)
    nk = size(ks, 2)
    seen = Set{NTuple{3,Int}}()
    unique_ks = Int[]
    for ik in 1:nk
        kv = ks[:, ik]
        k1 = IncrementalWannier._iw_k_key(kv)
        if trs && (IncrementalWannier._iw_k_key(-kv) in seen)
            continue
        end
        push!(seen, k1)
        push!(unique_ks, ik)
    end

    custom_cmd = strip(get(ENV, "AW_DISTRIBUTED_CMD", ""))
    mpirun_exe = strip(get(ENV, "AW_MPIRUN", something(Sys.which("mpirun"), Sys.which("mpiexec"), "")))
    py_exe = strip(get(ENV, "AW_PETSC_PYTHON", get(ENV, "AW_PYTHON", something(Sys.which("python3"), ""))))
    solver_py = joinpath(ROOT, "workflow", "petsc_slepc_solver.py")
    hostfile = strip(get(ENV, "PBS_NODEFILE", get(ENV, "AW_MPI_HOSTFILE", "")))

    n_solved = 0
    max_res = 0.0
    bundle_dir = joinpath(out, "temp", "dist_bundles")
    mkpath(bundle_dir)

    for ik in unique_ks
        kv = ks[:, ik]
        job.cached_eigenpairs(cache_dir, kv, eff_ef, nb, false; trs=trs) do
            H_k = job.bloch_sparse(d.H, kv)
            S_k = job.bloch_sparse(d.S, kv)
            in_h5 = joinpath(bundle_dir, "k_$(ik)_in.h5")
            out_h5 = joinpath(bundle_dir, "k_$(ik)_out.h5")
            _export_csr_h5(in_h5, H_k, S_k, eff_ef, nb)

            cmd = if !isempty(custom_cmd)
                Cmd(String.(vcat(split(custom_cmd), [in_h5, out_h5, "-pc_factor_mat_solver_type", dsolver])))
            else
                isempty(mpirun_exe) && error("[ERR_DISTRIBUTED_SOLVE] --distributed-nodes requires mpirun/mpiexec (or AW_MPIRUN / AW_DISTRIBUTED_CMD)")
                isempty(py_exe) && error("[ERR_DISTRIBUTED_SOLVE] --distributed-nodes requires python3 with petsc4py/slepc4py (set AW_PETSC_PYTHON)")
                argv = String[mpirun_exe, "-np", string(total_ranks)]
                if !isempty(hostfile) && isfile(hostfile)
                    append!(argv, ["-hostfile", hostfile])
                end
                append!(argv, [py_exe, solver_py, in_h5, out_h5, "-pc_factor_mat_solver_type", dsolver])
                Cmd(argv)
            end
            try
                run(cmd)
            catch err
                error("[ERR_DISTRIBUTED_SOLVE] Distributed MPI solve failed on k=$ik: $(sprint(showerror, err))")
            end
            isfile(out_h5) || error("[ERR_DISTRIBUTED_SOLVE] Distributed solver did not write $out_h5")
            e_raw, c_raw = h5open(out_h5, "r") do f
                Float64.(read(f, "energy")), Matrix{ComplexF64}(read(f, "vectors"))
            end
            # h5py stores row-major (n, nb) -> HDF5.jl reads transposed (nb, n) if needed
            C_mat = size(c_raw, 1) == d.n ? c_raw : Matrix{ComplexF64}(transpose(c_raw))
            e_orth, c_orth = job.s_orthonormal_eigenpairs(e_raw, C_mat, S_k)
            SC = S_k * c_orth
            HC = H_k * c_orth
            res_k = maximum(norm(@view(HC[:, j]) .- e_orth[j] .* @view(SC[:, j])) / max(norm(@view(SC[:, j])), eps()) for j in eachindex(e_orth))
            max_res = max(max_res, res_k)
            n_solved += 1
            (e_orth, c_orth)
        end
    end

    report["distributed_solve"] = Dict{String,Any}(
        "enabled" => true,
        "nodes" => nodes,
        "ranks_per_node" => rpn,
        "total_ranks" => total_ranks,
        "solver" => dsolver,
        "hostfile" => isempty(hostfile) ? nothing : hostfile,
        "kpoints_solved" => n_solved,
        "cache_dir" => cache_dir,
        "max_residual" => max_res,
        "wall_seconds" => time() - t0,
    )
    return cache_dir
end

function _run_adaptive_k_audit!(out::AbstractString, d, ef::Float64, mesh::Vector{Int}, report::Dict{String,Any})
    t0 = time()
    hr_path = joinpath(out, "wannier90_hr.dat")
    isfile(hr_path) || return nothing
    HR = _read_hr_dat_dict(hr_path)
    lat_mat = Matrix{Float64}(2π * inv(d.B)')
    p_axes = report["input_validation"]["periodic_axes"]
    audit_grid = [p_axes[a] ? max(6, min(16, 2 * Int(mesh[a]))) : 1 for a in 1:3]
    ks_audit = kmesh.constructmeshkpts(audit_grid)
    kpts_audit = [collect(Float64, ks_audit[:, ik]) for ik in 1:size(ks_audit, 2)]
    scored = AdaptiveKMesh.score_bz_hotspots(HR, kpts_audit, lat_mat; ef=ef)
    n_sel = min(12, length(scored))
    selected = AdaptiveKMesh.select_adaptive_kpoints(scored, n_sel)
    top_spots = [Dict{String,Any}(
        "k_frac" => collect(Float64, s["k_frac"]),
        "score" => Float64(s["score"]),
        "min_gap_eV" => Float64(get(s, "min_gap_eV", NaN)),
        "berry_abs_A2" => Float64(get(s, "berry_abs_A2", 0.0)),
        "velocity_eVA" => Float64(get(s, "velocity_eVA", 0.0)),
    ) for s in selected[1:min(8, length(selected))]]

    audit_dict = Dict{String,Any}(
        "enabled" => true,
        "audit_grid" => audit_grid,
        "n_scored" => length(scored),
        "n_selected_hotspots" => length(selected),
        "max_score" => isempty(scored) ? 0.0 : maximum(Float64(s["score"]) for s in scored),
        "min_gap_eV" => isempty(scored) ? NaN : minimum(Float64(get(s, "min_gap_eV", Inf)) for s in scored),
        "max_berry_abs_A2" => isempty(scored) ? 0.0 : maximum(abs(Float64(get(s, "berry_abs_A2", 0.0))) for s in scored),
        "max_velocity_eVA" => isempty(scored) ? 0.0 : maximum(Float64(get(s, "velocity_eVA", 0.0)) for s in scored),
        "top_hotspots" => top_spots,
        "elapsed_seconds" => time() - t0,
    )
    open(f -> JSON.print(f, audit_dict, 2), joinpath(out, "adaptive_k_audit.json"), "w")
    report["adaptive_k_audit"] = audit_dict
    return audit_dict
end

function _load_incremental_reference(ref_dir::AbstractString, d_new, mesh_new::Vector{Int},
                                     nb_new::Int, eff_ef::Float64, trs::Bool)
    isdir(ref_dir) || error("[ERR_INCREMENTAL_REF] Reference model directory not found: $ref_dir")
    ref_rep_path = joinpath(ref_dir, "report.json")
    ref_u_path = joinpath(ref_dir, "U_optimized.h5")
    isfile(ref_rep_path) || error("[ERR_INCREMENTAL_REF] Missing report.json in reference directory: $ref_dir")
    isfile(ref_u_path) || error("[ERR_INCREMENTAL_REF] Missing U_optimized.h5 in reference directory: $ref_dir")

    ref_rep = JSON.parsefile(ref_rep_path)
    U_ref_arr = h5read(ref_u_path, "U_optimized")
    nb_ref, nw_ref, nk_ref = size(U_ref_arr)
    U_ref = [Matrix{ComplexF64}(U_ref_arr[:, :, k]) for k in 1:nk_ref]

    HR_ref = isfile(joinpath(ref_dir, "wannier90_hr.dat")) ?
             _read_hr_dat_dict(joinpath(ref_dir, "wannier90_hr.dat")) : nothing

    ref_mesh = if haskey(ref_rep, "parameters") && haskey(ref_rep["parameters"], "kmesh")
        Int.(ref_rep["parameters"]["kmesh"])
    else
        copy(mesh_new)
    end
    prod(ref_mesh) == nk_ref || error("[ERR_INCREMENTAL_REF] Reference kmesh $ref_mesh (prod=$(prod(ref_mesh))) != nk=$nk_ref")

    W_ref = nothing
    C_ref = nothing
    wao_path = joinpath(ref_dir, "W_AO.h5")
    if isfile(wao_path)
        W_arr = h5read(wao_path, "W_AO")
        if size(W_arr, 1) == d_new.n && size(W_arr, 2) == nw_ref && size(W_arr, 3) == nk_ref
            W_ref = [Matrix{ComplexF64}(W_arr[:, :, k]) for k in 1:nk_ref]
        end
    end

    # Try reconstructing C_ref (and W_ref if not materialized) from reference input directory
    ref_in = String(get(ref_rep, "input", ""))
    if (isnothing(W_ref) || isnothing(C_ref)) && !isempty(ref_in) && isdir(ref_in)
        try
            d_ref = solver_inputs(ref_in)
            if d_ref.n == d_new.n
                ks_ref = kmesh.constructmeshkpts(ref_mesh)
                ref_ef = Float64(get(ref_rep, "fermi_energy_eV", eff_ef))
                ref_cache = get(ref_rep, "cache", nothing)
                E_ref_v = Vector{Vector{Float64}}(undef, nk_ref)
                C_ref_v = Vector{Matrix{ComplexF64}}(undef, nk_ref)
                dense_ref = d_ref.n <= 512
                all_ok = true
                for ik in 1:nk_ref
                    kv = ks_ref[:, ik]
                    e_r, c_r = job.cached_eigenpairs(ref_cache, kv, ref_ef, nb_ref, dense_ref; trs=trs) do
                        if dense_ref
                            H_r = Matrix(job.bloch_sparse(d_ref.H, kv))
                            S_r = Matrix(job.bloch_sparse(d_ref.S, kv))
                            F = eigen(Hermitian(0.5 .* (H_r .+ H_r')), Hermitian(0.5 .* (S_r .+ S_r')))
                            ord = sortperm(abs.(Float64.(F.values) .- ref_ef))[1:min(nb_ref, d_ref.n)]
                            sort!(ord)
                            (Float64.(F.values[ord]), Matrix{ComplexF64}(F.vectors[:, ord]))
                        else
                            H_r = job.bloch_sparse(d_ref.H, kv)
                            S_r = job.bloch_sparse(d_ref.S, kv)
                            job.near_fermi(H_r, S_r, ref_ef, nb_ref; dense=false)
                        end
                    end
                    if size(c_r, 2) >= nb_ref
                        E_ref_v[ik] = e_r[1:nb_ref]
                        C_ref_v[ik] = c_r[:, 1:nb_ref]
                    else
                        all_ok = false; break
                    end
                end
                if all_ok
                    C_ref = C_ref_v
                    isnothing(W_ref) && (W_ref = [C_ref[ik] * U_ref[ik] for ik in 1:nk_ref])
                end
            end
        catch
        end
    end

    isnothing(W_ref) && error("[ERR_INCREMENTAL_REF] Could not load W_AO.h5 or reconstruct W_ref from $ref_dir (re-run reference with --save-w-ao or ensure reference input path is accessible)")
    return (; ref_rep, ref_mesh, nw_ref, nb_ref, U_ref, W_ref, C_ref, HR_ref)
end

function _run_incremental_build!(pre::AbstractString, out::AbstractString, cli, opts::AbstractDict,
                                 d, cfg::Dict{String,Any}, params::Dict{String,Any},
                                 spec, ef::Float64, eff_ef::Float64, win, hw, mesh::Vector{Int},
                                 directory, trs::Bool, spin::AbstractString, isspinful::Bool,
                                 policy_cfg, report::Dict{String,Any}, state::Dict{Symbol,Any},
                                 start::Float64)
    t_inc0 = time()
    ref_dir = something(
        hasproperty(cli, :incremental_from) ? cli.incremental_from : nothing,
        String(get(opts, "incremental_from", "")),
    )
    gamma = Float64(something(
        hasproperty(cli, :gauge_anchor_gamma) ? cli.gauge_anchor_gamma : nothing,
        get(opts, "gauge_anchor_gamma", 0.0),
    ))
    warm_solve = Bool(something(
        hasproperty(cli, :warm_solve) ? cli.warm_solve : nothing,
        get(opts, "warm_solve", true),
    ))

    ref = _load_incremental_reference(ref_dir, d, mesh, params["num_band"], eff_ef, trs)
    mesh_use = haskey(opts, "kmesh") ? Int.(mesh) : ref.ref_mesh
    if mesh_use != ref.ref_mesh
        error("[ERR_INCREMENTAL_REF] Incremental kmesh $mesh_use must match reference kmesh $(ref.ref_mesh)")
    end
    nb_use = max(Int(params["num_band"]), ref.nb_ref)
    nb_use = min(nb_use, d.n)
    cfg["kmesh"] = mesh_use
    cfg["num_band"] = nb_use
    params["kmesh"] = mesh_use
    params["num_band"] = nb_use

    ks = kmesh.constructmeshkpts(mesh_use)
    nk = size(ks, 2)
    is_dense = (cfg["eigensolver"] == "dense_interior") || PhysicalPredicates.use_dense_eigensolver(d.n, PhysicalPredicates.bloch_union_nnz(d.H, d.n))

    # Step 1: Eigensolve (Phase A2 warm-started incremental_solve_kmesh when warm_solve=true)
    t_eig0 = time()
    eig_summary = Dict{String,Any}()
    if warm_solve
        V_seed = !isnothing(ref.C_ref) ? ref.C_ref : ref.W_ref
        E_new, C_new, eig_summary = IncrementalWannier.incremental_solve_kmesh(
            d.H, d.S, ks, eff_ef, nb_use;
            V_init_k=V_seed, trs=trs, dense=is_dense,
            residual_tol=1e-8,
            max_k_workers=Int(get(opts, "max_k_workers", 1)),
        )
        # Populate eigen cache if active
        if !isnothing(directory)
            for ik in 1:nk
                job.cached_eigenpairs(() -> (E_new[ik], C_new[ik]), directory, ks[:, ik], eff_ef, nb_use, is_dense; trs=trs)
            end
        end
        S_new = [job.bloch_sparse(d.S, ks[:, ik]) for ik in 1:nk]
        solve_seconds = time() - t_eig0
        overlap_seconds = @elapsed K_new = kmesh.get_kpoints(mesh_use, d.B, C_new, d.S, d.pos; config=cfg, deeph_dir=pre)
        data = (; E=E_new, C=C_new, S=S_new, K=K_new, ks=ks, offset=0, full_E=E_new,
                  solve_seconds=solve_seconds, overlap_seconds=overlap_seconds)
    else
        data = job.prepare(cfg, d.H, d.S, d.B, d.pos, pre)
        S_new = [data.S[ik] for ik in 1:nk]
        eig_summary = Dict{String,Any}("method" => "cold_prepare", "wall_seconds" => data.solve_seconds, "max_residual" => 0.0)
    end

    # Step 2: Determine frozen indices & selection metadata (both window and count modes)
    subspace_mode = "ref_direct"
    fidx = nothing
    if !isnothing(win)
        fidx_cand = [findall(x -> win[1] <= x <= win[2], data.E[ik]) for ik in 1:nk]
        max_nf = maximum(length, fidx_cand)
        if 0 < max_nf <= ref.nw_ref
            subspace_mode = "ref_fixed_frozen"
            fidx = fidx_cand
        end
    elseif !isnothing(get(opts, "target_bands", nothing)) || !isnothing(get(opts, "target_count", nothing))
        below_tr = if all(e -> length(e) == d.n, data.E)
            [count(<(eff_ef), e) for e in data.E]
        else
            occupied_below_all(d.H, d.S, data.ks, data.E, eff_ef; bloch_fn=job.bloch_sparse)
        end
        n_occ = Int(round(median(below_tr)))
        tb = get(opts, "target_bands", nothing)
        tc = Int(something(get(opts, "target_count", isnothing(tb) ? 0 : (Int(tb[2]) - Int(tb[1]) + 1))))
        bands_rng = if !isnothing(tb)
            Int(tb[1]):Int(tb[2])
        elseif haskey(ref.ref_rep, "selection") && haskey(ref.ref_rep["selection"], "bands")
            bs = Int.(ref.ref_rep["selection"]["bands"])
            first(bs):last(bs)
        elseif tc > 0 && tc <= n_occ
            (n_occ - tc + 1):n_occ
        else
            lo_b = max(1, n_occ - div(abs(tc), 2) + 1)
            lo_b:min(d.n, lo_b + abs(tc) - 1)
        end
        cfg["selection"] = Dict{String,Any}("bands" => bands_rng)
        fidx_cand = [begin
            off_k = below_tr[ik] - count(<(eff_ef), data.E[ik])
            filter(i -> 1 <= i <= length(data.E[ik]), collect(bands_rng .- off_k))
        end for ik in 1:nk]
        max_nf = maximum(length, fidx_cand)
        if 0 < max_nf <= ref.nw_ref
            subspace_mode = "ref_fixed_frozen"
            fidx = fidx_cand
        end
    end

    # Step 3: Matrix-free S-metric Incremental Wannierization
    t_wan0 = time()
    U_new, W_new, HR_new, iw_rep = IncrementalWannier.incremental_wannierize(
        data.K, data.E, data.C, [data.S[ik] for ik in 1:nk], ref.W_ref, data.ks, mesh_use;
        HR_ref=ref.HR_ref,
        subspace_mode=subspace_mode,
        frozen_indices=fidx,
        gamma=gamma,
        spread_form="log",
        iterations=Int(get(opts, "mlwf_iterations", 1000)),
        g_tol=Float64(get(opts, "mlwf_g_tol", 1e-6)),
        seconds=Float64(get(opts, "mlwf_seconds", 180.0)),
    )
    wan_seconds = time() - t_wan0

    if isnothing(U_new) || Bool(get(iw_rep, "used_cold_fallback", false))
        report["incremental"] = Dict{String,Any}(
            "enabled" => true,
            "ref_dir" => ref_dir,
            "gamma" => gamma,
            "warm_solve" => warm_solve,
            "used_cold_fallback" => true,
            "fallback_reason" => String(get(iw_rep, "fallback_reason", "low_subspace_fidelity")),
            "eigensolve" => eig_summary,
            "wannier_seconds" => wan_seconds,
        )
        return false
    end

    nw = ref.nw_ref
    # Materialize standard deliverables into `out`
    U_arr = Array{ComplexF64,3}(undef, size(U_new[1], 1), nw, nk)
    for ik in 1:nk
        U_arr[:, :, ik] .= U_new[ik]
    end
    h5open(joinpath(out, "U_optimized.h5"), "w") do f
        f["U_optimized"] = U_arr
    end
    _write_hr_dict_dat(joinpath(out, "wannier90_hr.dat"), HR_new;
                       header="AutoWannier incremental wannier90_hr.dat (gamma=$gamma)")
    _materialize_winner_deliverables!(out, d, data, mesh_use, report;
                                      policy_cfg=policy_cfg, pre=pre, cache_dir=directory,
                                      trs=trs, chosen_cfg=cfg, win=win, ef=ef, spin_mode=spin)

    # Evaluate exact AO reference band accuracy (k-path or holdout)
    p_axes = report["input_validation"]["periodic_axes"]
    kpath_meta = high_symmetry_kpath(d.B, p_axes; n_ao=d.n)
    val_pts = kpath_meta.kpoints
    inc_cache_root = get(cfg, "eigen_cache_dir", get(ENV, "AW_EIGEN_CACHE", nothing))
    ref_seconds = @elapsed (ref_target, ref_ef2, ref_full) = reference_spectra(
        d, val_pts, eff_ef, hw, cfg, (is_dense ? nothing : directory);
        trs=trs, dense=is_dense, win=win, true_ef=ef,
        deeph=pre, cache_root=inc_cache_root, channel=(spin == "collinear" ? get(opts, "spin_channel", nothing) : nothing),
    )
    win_json = isnothing(win) ? nothing : [win[1], win[2]]
    open(io -> JSON.print(io, (; points=val_pts, ref=ref_target, ef=eff_ef, true_ef=ef, hw=hw,
                               window=win_json, ref_ef2=ref_ef2, ref_full=ref_full,
                               evaluation_set="high_symmetry_kpath",
                               path_name=kpath_meta.path_name,
                               tick_labels=kpath_meta.tick_labels,
                               tick_positions=kpath_meta.tick_positions,
                               s_dist=kpath_meta.s_dist,
                               evaluation=get(opts, "evaluation", Dict()))),
         joinpath(out, "reference.json"), "w")
    metrics = FewbandScore.score_directory(out, "wannier90_hr.dat"; write_metrics=true)
    merge!(report, metrics)

    # Write minimal candidates_summary.json for CLI contract completeness
    cand_sum = Dict{String,Any}(
        "chosen_candidate_id" => "incremental_nw$(nw)",
        "chosen_num_wann" => nw,
        "selection_rationale" => "Incremental Wannierization from $ref_dir (gamma=$gamma)",
        "candidates" => [merge(Dict{String,Any}("id" => "incremental_nw$(nw)", "num_wann" => nw, "phase" => "incremental"), metrics)],
        "failed_candidates" => Any[],
    )
    open(f -> JSON.print(f, cand_sum, 2), joinpath(out, "candidates_summary.json"), "w")

    cont = get(iw_rep, "continuity", Dict{String,Any}())
    sub_r = get(iw_rep, "subspace", Dict{String,Any}())
    report["incremental"] = Dict{String,Any}(
        "enabled" => true,
        "ref_dir" => ref_dir,
        "gamma" => isfinite(gamma) ? gamma : "Inf",
        "warm_solve" => warm_solve,
        "subspace_mode" => subspace_mode,
        "used_cold_fallback" => false,
        "min_sv" => Float64(get(sub_r, "min_raw_projection_sv", get(iw_rep, "min_sv", NaN))),
        "Omega" => Float64(get(iw_rep, "Omega", NaN)),
        "iterations" => Int(get(iw_rep, "iterations", 0)),
        "continuity" => cont,
        "eigensolve" => Dict{String,Any}(k => v for (k, v) in eig_summary if k != "per_k"),
        "wannier_seconds" => wan_seconds,
        "total_incremental_seconds" => time() - t_inc0,
    )

    if (hasproperty(cli, :adaptive_k_audit) && cli.adaptive_k_audit === true) || Bool(get(opts, "adaptive_k_audit", false))
        _run_adaptive_k_audit!(out, d, ef, mesh_use, report)
    end

    merge!(report, Dict(
        "execution_mode" => "wannier",
        "fermi_energy_eV" => ef,
        "input_dimension" => d.n,
        "model_dimension" => nw,
        "target_policy" => "incremental_s_metric",
        "max_target_count" => isnothing(fidx) ? nw : maximum(length, fidx),
        "dimension_ratio" => d.n / nw,
        "elapsed_seconds" => time() - start,
        "peak_julia_rss_bytes" => Sys.maxrss(),
        "solve_seconds" => data.solve_seconds,
        "overlap_seconds" => data.overlap_seconds,
        "reference_seconds" => ref_seconds,
    ))
    return true
end

function _safe_rm(path::AbstractString)
    isempty(path) && return nothing
    for attempt in 1:2
        try
            rm(path; recursive=true, force=true)
            return nothing
        catch err
            attempt == 1 ? sleep(0.2) : @warn "Failed to clean up temporary path $(path): $(sprint(showerror, err))"
        end
    end
    return nothing
end

function build(pre_in, out, cli, report, state)
    start = time()
    pre = pre_in
    dock_tmp = nothing
    ephemeral_cache_dir = nothing
    keep_ephemeral_cache = false
    if !isnothing(cli.from_dft)
        dock_tmp = mktempdir()
        pre = dock_convert_to_deeph(pre_in, joinpath(dock_tmp, "deeph"), cli.from_dft)
        report["dock_convert"] = Dict("format" => cli.from_dft, "source" => pre_in, "converted_dir" => pre, "status" => "ok")
    elseif is_legacy_deeph_e3_dir(pre_in) && !isnothing(resolve_dock_exe())
        dock_tmp = mktempdir()
        pre = dock_convert_to_deeph(pre_in, joinpath(dock_tmp, "deeph"), "deeph-v0")
        report["dock_convert"] = Dict("format" => "deeph-v0 (auto-upgraded to DeepH-pack)", "source" => pre_in, "converted_dir" => pre, "status" => "ok")
    end
    try
        d = solver_inputs(pre)
        d_raw = d
        report["input_validation"] = validate_ao_inputs(d)
        opts, path, source = load_options(pre; config_path=cli.config_path)
        policy_cfg = resolve_output_policy(opts;
            cli_policy=hasproperty(cli, :output_policy) ? cli.output_policy : nothing,
            cli_keep_cache=hasproperty(cli, :keep_cache) ? cli.keep_cache : nothing,
            cli_keep_temp=hasproperty(cli, :keep_temp) ? cli.keep_temp : nothing,
            cli_save_w_ao=hasproperty(cli, :save_w_ao) ? cli.save_w_ao : nothing)
        state[:policy_cfg] = policy_cfg
        keep_ephemeral_cache = Bool(policy_cfg.keep_temp)
        state[:explicit_export_w90] = (haskey(opts, "export_wannier90") && opts["export_wannier90"] == true)
        report["output_policy"] = output_policy_to_dict(policy_cfg)
        report["software_version"] = detect_software_version(ROOT)
        if !isnothing(dock_tmp) && policy_cfg.keep_temp
            temp_dest = joinpath(out, "temp", "dock_converted")
            mkpath(dirname(temp_dest))
            cp(pre, temp_dest; force=true)
            report["dock_convert"]["retained_temp_dir"] = "temp/dock_converted"
        end
        if haskey(opts, "max_match_delta_meV")
            policy = get!(opts, "evaluation", Dict{String,Any}())
            haskey(policy, "max_match_delta_meV") && error("Specify max_match_delta_meV only once")
            policy["max_match_delta_meV"] = opts["max_match_delta_meV"]
        end
        if !isempty(cli.overrides)
            # Clear conflicting target keys from TOML if user supplied --target on CLI
            target_keys = ("target_count", "target_bands", "target_halfwidth_eV", "target_window_eV", "target_window_relative_eV", "auto_target", "auto_target_mode")
            if any(k -> haskey(cli.overrides, k), target_keys)
                for k in target_keys
                    delete!(opts, k)
                end
            end
            merge!(opts, cli.overrides)
            report["cli_overrides"] = sort!(collect(keys(cli.overrides)))
        end
        report["config"] = Dict("path" => path, "source" => source)
        spin, coupling = detect_spin_mode(d)
        report["spin_mode"] = spin
        report["spin_coupling_max_eV"] = coupling
        isspinful = (spin in ("noncollinear", "noncollinear_magnetic"))
        is_soc_trs = (spin == "noncollinear")
        is_nc_mag = (spin == "noncollinear_magnetic")
        report["trs_breaking_max_eV"] = isspinful ? trs_breaking_norm(d) : 0.0

        lat_pre = Matrix{Float64}(2π * inv(d.B)')
        nnz_H_pre = PhysicalPredicates.bloch_union_nnz(d.H, d.n)
        p_axes_pre = PhysicalPredicates.detect_periodic_axes(lat_pre, collect(keys(d.H)); H_R=d.H, S_R=d.S, n=d.n)
        lu_mem_pre = PhysicalPredicates.estimate_lu_memory_gb(d.n, nnz_H_pre; is_real=false, dim=count(p_axes_pre))
        ram_budget_pre, ram_qsrc_pre = detect_ram_quota_gb(opts)
        sp_decision_ref = Ref{Any}(nothing)
        eff_prec_pre, _ = _resolve_solver_precision(cli, opts, resolve_eigensolver_backend(opts, d.n; H_R=d.H), lu_mem_pre, ram_budget_pre;
                                                    quota_source=ram_qsrc_pre, n_ao=d.n, nb=Int(get(opts, "num_band", 0)),
                                                    decision_cache=sp_decision_ref)
        use_fp32_pre = (eff_prec_pre in (:fp32_ir, :fp32_ir_gmres))

        if spin != "collinear" && AtomicValence.should_verify_placeholder_ef(pre, d.fermi_energy_eV, opts)
            av = AtomicValence.infer_species_valence_from_hamiltonian(pre, d)
            if av.ok
                trs_pre = !isspinful && job.is_real_hs(d.H, d.S)
                H0_g = trs_pre ? job.bloch_sparse_real(d.H, [0.0, 0.0, 0.0]) : job.bloch_sparse(d.H, [0.0, 0.0, 0.0])
                S0_g = trs_pre ? job.bloch_sparse_real(d.S, [0.0, 0.0, 0.0]) : job.bloch_sparse(d.S, [0.0, 0.0, 0.0])
                n_bel0 = try
                    occupied_below(H0_g, S0_g, 0.0; fp32=use_fp32_pre)
                catch
                    nothing
                end
                g_s_pre = isspinful ? 1.0 : 2.0
                if !isnothing(n_bel0) && !isnothing(d.fermi_energy_eV) &&
                   abs(g_s_pre * n_bel0 - av.nelec_neutral) <= max(8.0, 0.02 * av.nelec_neutral)
                    report["fermi_energy_source"] = "info_json_verified_zero"
                elseif !isnothing(n_bel0) || isnothing(d.fermi_energy_eV)
                    !isnothing(n_bel0) && @info "Detected placeholder fermi_energy_eV=0.0 (nelec_below_0=$(g_s_pre * n_bel0) vs neutral=$(av.nelec_neutral)); bisecting true E_F via Gamma Sylvester inertia (fp32=$(use_fp32_pre))..."
                    ef_auto = FermiLevel.determine_fermi_level_inertia(
                        d.H, d.S, zeros(3, 1);
                        n_ao=d.n, spinful=isspinful,
                        electron_count=av.nelec_neutral,
                        charge=Float64(get(opts, "charge", 0.0)),
                        spin_mode=spin, kweights=[1.0],
                        tol_eV=1e-2, fp32=use_fp32_pre,
                    )
                    if ef_auto.status === :ok && !isnothing(ef_auto.ef_eV)
                        opts["fermi_energy_eV"] = ef_auto.ef_eV
                        report["auto_fermi"] = FermiLevel.fermi_result_to_dict(ef_auto)
                        report["fermi_energy_source"] = "auto_inertia_atomic_valence"
                        report["atomic_valence_map"] = av.valence_map
                        @info "Resolved true E_F = $(round(ef_auto.ef_eV; digits=4)) eV (phase=$(ef_auto.phase), neutral_nelec=$(av.nelec_neutral))"
                    else
                        @warn "Auto E_F bisection failed (status=$(ef_auto.status)): $(ef_auto.message)"
                    end
                end
            end
        end

        # A4 Automatic Physical-Goal Mode Routing (--mode auto|wannier|primitive-unfold|defect-extract)
        unfold_tol_H = Float64(something(
            hasproperty(cli, :unfold_tol_H) ? cli.unfold_tol_H : nothing,
            get(opts, "unfold_tol_H", 1e-4),
        ))
        eff_mode, routing_info, routed_loaded, routed_sym = _resolve_mode_routing(pre, cli, opts, d; tol_H=unfold_tol_H, solver_precision=eff_prec_pre)
        report["mode_routing"] = routing_info
        report["execution_mode"] = eff_mode
        if haskey(routing_info, "supercell_guard")
            sg = routing_info["supercell_guard"]
            report["supercell_guard"] = sg
            if get(sg, "folding_trap_any", false) && !isnothing(get(sg, "warning", nothing))
                push!(get!(report, "warnings", String[]), String(sg["warning"]))
            end
        end
        if eff_mode == "primitive-unfold"
            return _run_primitive_unfold_mode(pre, out, cli, opts, d, report, state;
                                              tol_H=unfold_tol_H, loaded=routed_loaded,
                                              sym_rep_in=(routed_sym isa PrimitiveUnfold.SymmetryReport ? routed_sym : nothing),
                                              start=start)
        elseif eff_mode == "defect-extract"
            return _run_defect_extract_mode(pre, out, cli, opts, d, report, state;
                                            tol_H=unfold_tol_H, loaded=routed_loaded,
                                            cached_defect=routed_sym, start=start, solver_precision=eff_prec_pre)
        end
        spec = target_spec(opts; auto_target=cli.auto_target, spinful=is_soc_trs)
        ef = get(opts, "fermi_energy_eV", d.fermi_energy_eV)
        if isnothing(ef)
            # Physics-validated Auto-Ef via FermiLevel (never silently defaults to 0.0 eV!)
            meta_ef = FermiLevel.read_metadata_physics_inputs(pre)
            ef_nelec = get(opts, "electron_count", meta_ef["electron_count"])
            ef_charge = get(opts, "charge", meta_ef["charge"])
            ef_val_map = get(opts, "valence_electrons_per_species", meta_ef["valence_electrons_per_species"])
            ef_species = get(opts, "species", meta_ef["species"])
            ef_smear_K = Float64(get(opts, "smearing_K", 300.0))
            lat_ef_k = Matrix{Float64}(2π * inv(d.B)')
            xi_ef_k = PhysicalPredicates.estimate_localization_radius(d.H, lat_ef_k; orb_pos=d.pos)
            ef_mesh = haskey(opts, "kmesh") ? Int.(opts["kmesh"]) : recommend_kmesh(report["input_validation"]["periodic_axes"], d.B, d.n; xi_angstrom=xi_ef_k, lattice=lat_ef_k)
            ks_ef = kmesh.constructmeshkpts(ef_mesh)
            kw_ef = fill(1.0 / size(ks_ef, 2), size(ks_ef, 2))
            ef_res = FermiLevel.determine_fermi_level(
                d, ks_ef;
                electron_count=ef_nelec,
                species=ef_species,
                valence_electrons_per_species=ef_val_map,
                charge=ef_charge,
                spin_mode=spin,
                kweights=kw_ef,
                smearing_K=ef_smear_K,
            )
            report["auto_fermi"] = FermiLevel.fermi_result_to_dict(ef_res)
            if ef_res.status === :missing_physics_inputs
                report["missing_fields"] = ef_res.missing_fields
                error("[ERR_MISSING_PHYSICS_INPUTS] $(ef_res.message) (set fermi_energy_eV or provide $(join(ef_res.missing_fields, ", ")))")
            elseif ef_res.status !== :ok
                error("[ERR_INCONSISTENT_PHYSICS_INPUTS] $(ef_res.message)")
            end
            ef = ef_res.ef_eV
        end
        if spin == "collinear"
            haskey(opts, "spin_channel") || error("Collinear magnetic input: set spin_channel = \"up\", \"dn\", or \"both\" (or pass --spin up|dn|both)")
            if !spec.auto && !(haskey(opts, "target_halfwidth_eV") || haskey(opts, "target_window_eV") || haskey(opts, "target_window_relative_eV") || haskey(opts, "target_bands") || haskey(opts, "n_valence"))
                error("Collinear index targets need n_valence = electrons in the chosen channel")
            end
            d = channel_inputs(d, opts["spin_channel"])
            report["spin_channel"] = opts["spin_channel"]
        end
        win = !isnothing(spec.rel_window) ? (ef + spec.rel_window[1], ef + spec.rel_window[2]) : spec.window
        if !isnothing(win)
            report["target_window_eV"] = [win[1], win[2]]
            mid = 0.5 * (win[1] + win[2])
            hw = 0.5 * (win[2] - win[1])
            eff_ef = abs(mid - ef) <= min(0.5, max(0.05, 0.5 * hw)) ? ef : mid
        else
            eff_ef = ef
            hw = spec.halfwidth
            win = isnothing(hw) ? nothing : (ef - hw, ef + hw)
        end
        tgt_cnt_hint = haskey(opts, "target_bands") ? (Int(opts["target_bands"][2]) - Int(opts["target_bands"][1]) + 1) : get(opts, "target_count", nothing)
        params, sources, manual = resolve_parameters(opts, d.n; target_hint=tgt_cnt_hint, spinful=is_soc_trs)
        backend = resolve_eigensolver_backend(opts, d.n; H_R=d.H)
        lat_phys = Matrix{Float64}(2π * inv(d.B)')
        nnz_H_bloch = PhysicalPredicates.bloch_union_nnz(d.H, d.n)
        nnz_S_bloch = PhysicalPredicates.bloch_union_nnz(d.S, d.n)
        p_axes_phys = PhysicalPredicates.detect_periodic_axes(lat_phys, collect(keys(d.H)); H_R=d.H, S_R=d.S, n=d.n)
        tol_eV_phys = Float64(params["tolerance_meV"]) / 1000.0
        xi_phys = PhysicalPredicates.estimate_localization_radius(d.H, lat_phys; orb_pos=d.pos, tol_eV=tol_eV_phys)
        if !haskey(opts, "kmesh")
            params["kmesh"] = recommend_kmesh(report["input_validation"]["periodic_axes"], d.B, d.n;
                                              xi_angstrom=xi_phys, tol_eV=tol_eV_phys, lattice=lat_phys)
            sources["kmesh"] = "controller"
        end
        is_dense_cell = PhysicalPredicates.use_dense_eigensolver(d.n, nnz_H_bloch; min_dense_n=512, max_dense_n=DEFAULT_MAX_DENSE_N, density_threshold=DEFAULT_DENSE_DENSITY_THRESHOLD)
        lu_mem_gb = PhysicalPredicates.estimate_lu_memory_gb(d.n, nnz_H_bloch; is_real=false, dim=count(p_axes_phys))
        ram_budget_gb, ram_qsrc_g = detect_ram_quota_gb(opts)
        eff_prec_g, sp_info_g = _resolve_solver_precision(cli, opts, backend, lu_mem_gb, ram_budget_gb;
                                                          quota_source=ram_qsrc_g, n_ao=d.n, nb=Int(get(params, "num_band", 0)),
                                                          decision_cache=sp_decision_ref)
        k_worker_cap = max(1, Int(get(sp_info_g, "recommended_k_workers",
                                      PhysicalPredicates.max_concurrent_k_workers(lu_mem_gb, ram_budget_gb, Threads.nthreads()))))
        pos_op_dec = PhysicalPredicates.position_operator_decision(hasproperty(d, :R_pos) && !isnothing(d.R_pos), d.n, nnz_S_bloch; ram_budget_gb=ram_budget_gb)
        gamma_disp_meV = nothing
        use_fp32_g = !is_dense_cell && (eff_prec_g in (:fp32_ir, :fp32_ir_gmres))
        if !haskey(opts, "kmesh") && any(ax -> Bool(p_axes_phys[ax]) && Int(params["kmesh"][ax]) == 1, 1:3) && lu_mem_gb <= (use_fp32_g ? 0.70 : 0.35) * ram_budget_gb
            try
                trs_g = !isspinful && job.is_real_hs(d.H, d.S)
                hex_p = FewbandLib.is_hexagonal_plane(d.B, p_axes_phys)
                per_idx = [ax for ax in 1:3 if Bool(p_axes_phys[ax])]
                nb_pr = is_dense_cell ? d.n : min(12, max(4, d.n - 2))
                allow_fb_g = (lu_mem_gb <= 0.35 * ram_budget_gb)
                function _probe_k_eigs(kv)
                    use_r = trs_g && job._nf_is_trim_k(kv)
                    Hp = use_r ? job.bloch_sparse_real(d.H, kv) : job.bloch_sparse(d.H, kv)
                    Sp = use_r ? job.bloch_sparse_real(d.S, kv) : job.bloch_sparse(d.S, kv)
                    ep = if use_fp32_g
                        e_mp, _, _ = job.near_fermi_mixed_precision(Hp, Sp, eff_ef, nb_pr; mode=eff_prec_g, eig_tol=1e-8, allow_fallback=allow_fb_g)
                        e_mp
                    else
                        e_d, _ = job.near_fermi(Hp, Sp, eff_ef, nb_pr; dense=is_dense_cell)
                        e_d
                    end
                    Hp = nothing; Sp = nothing
                    d.n >= 50_000 && GC.gc(false)
                    return ep
                end
                k_g = [0.0, 0.0, 0.0]
                eg = _probe_k_eigs(k_g)
                # Probe real TRIM edge point first (0.5x LU memory vs complex K!)
                k_e_list = Vector{Vector{Float64}}()
                if hex_p && length(per_idx) >= 2 && Int(params["kmesh"][per_idx[1]]) == 1 && Int(params["kmesh"][per_idx[2]]) == 1
                    km_t = [0.0, 0.0, 0.0]; km_t[per_idx[1]] = 0.5
                    push!(k_e_list, km_t)
                    if lu_mem_gb <= 0.55 * ram_budget_gb
                        kk_t = [0.0, 0.0, 0.0]; kk_t[per_idx[1]] = 1.0 / 3.0; kk_t[per_idx[2]] = 1.0 / 3.0
                        push!(k_e_list, kk_t)
                    end
                else
                    ke_t = [0.0, 0.0, 0.0]
                    for ax in per_idx
                        Int(params["kmesh"][ax]) == 1 && (ke_t[ax] = 0.5)
                    end
                    push!(k_e_list, ke_t)
                end
                disp_eV = 0.0
                for k_e in k_e_list
                    ee = _probe_k_eigs(k_e)
                    n_cmp = min(4, length(eg), length(ee))
                    eg_c = sort(eg[sortperm(abs.(eg .- eff_ef))[1:n_cmp]])
                    ee_c = sort(ee[sortperm(abs.(ee .- eff_ef))[1:n_cmp]])
                    disp_eV = max(disp_eV, maximum(abs.(ee_c .- eg_c)))
                    disp_eV > tol_eV_phys && break
                end
                gamma_disp_meV = round(disp_eV * 1000.0; digits=3)
                if disp_eV > tol_eV_phys
                    old_km = copy(Int.(params["kmesh"]))
                    new_km = copy(old_km)
                    per_h2 = (hex_p && length(per_idx) >= 2) ? per_idx[1:2] : Int[]
                    for ax in per_idx
                        if new_km[ax] == 1
                            new_km[ax] = (ax in per_h2) ? 3 : 2
                        end
                    end
                    params["kmesh"] = new_km
                    @info "Gamma dispersion probe found ΔE=$(gamma_disp_meV) meV > $(round(tol_eV_phys*1000; digits=1)) meV; promoting kmesh $(old_km) -> $(new_km)"
                else
                    @info "Gamma dispersion probe certified ΔE=$(gamma_disp_meV) meV <= $(round(tol_eV_phys*1000; digits=1)) meV; keeping kmesh=$(params["kmesh"])"
                end
            catch err
                @warn "Gamma dispersion probe skipped ($(sprint(showerror, err))); keeping Nyquist kmesh=$(params["kmesh"])"
            end
        end
        report["physical_predicates"] = Dict{String,Any}(
            "use_dense_eigensolver" => is_dense_cell,
            "bloch_nnz_H" => nnz_H_bloch,
            "bloch_nnz_S" => nnz_S_bloch,
            "lu_memory_gb" => lu_mem_gb,
            "ram_budget_gb" => ram_budget_gb,
            "max_concurrent_k_workers" => k_worker_cap,
            "periodic_axes" => collect(p_axes_phys),
            "position_operator_mode" => String(pos_op_dec.mode),
            "xi_angstrom" => round(xi_phys; digits=3),
            "gamma_dispersion_probe_meV" => gamma_disp_meV,
        )
        nk_plan = max(1, prod(Int.(params["kmesh"])))
        ao_budget_info = Dict{String,Any}("probed" => false, "bracket_expansions" => 0)
        nf_probe, n_span_probe, nf_min_probe = 0, 0, 0; entangled_probe = false
        probe_memo = Dict{Tuple{NTuple{3,Float64},Float64},Int}()
        trs_probe = !isspinful && job.is_real_hs(d.H, d.S)
        inertia_pr = (kv, sh) -> get!(probe_memo, (Tuple(Float64.(kv)), Float64(sh))) do
            use_real_pr = trs_probe && job._nf_is_trim_k(kv)
            H_p = use_real_pr ? job.bloch_sparse_real(d.H, kv) : job.bloch_sparse(d.H, kv)
            S_p = use_real_pr ? job.bloch_sparse_real(d.S, kv) : job.bloch_sparse(d.S, kv)
            occupied_below(H_p, S_p, sh; fp32=use_fp32_g)
        end
        if !haskey(opts, "num_band") && !is_dense_cell && !isnothing(win) && lu_mem_gb <= 0.45 * ram_budget_gb
            try
                hex_pr = FewbandLib.is_hexagonal_plane(d.B, p_axes_phys)
                pr_res = AOWindowBudget.probe_window_state_counts(win, p_axes_phys, inertia_pr; hex_plane=hex_pr)
                nf_probe = pr_res.nf_est
                n_span_probe = pr_res.n_span_est
                ao_budget_info["probed"] = true
                nf_min_probe = hasproperty(pr_res, :nf_min) ? Int(pr_res.nf_min) : nf_probe
                _lo_gap_p = hasproperty(pr_res, :lo_gap) ? pr_res.lo_gap : nothing
                _hi_gap_p = hasproperty(pr_res, :hi_gap) ? pr_res.hi_gap : nothing
                entangled_probe = FewbandLib.EdgeMatch.target_bands_entangled(nf_min_probe, nf_probe, n_span_probe; lo_gap=_lo_gap_p, hi_gap=_hi_gap_p)
                _ent_stat = FewbandLib.EdgeMatch.entanglement_status(nf_min_probe, nf_probe, n_span_probe; lo_gap=_lo_gap_p, hi_gap=_hi_gap_p)
                ao_budget_info["nf_est"] = nf_probe; ao_budget_info["nf_min"] = nf_min_probe; ao_budget_info["n_span_est"] = n_span_probe
                ao_budget_info["lo_gap"] = _lo_gap_p; ao_budget_info["hi_gap"] = _hi_gap_p
                ao_budget_info["entanglement_status"] = String(_ent_stat)
                ao_budget_info["target_entangled_probe"] = entangled_probe
                ao_budget_info["window_crosses_ef"] = FewbandLib.EdgeMatch.window_crosses_ef(win, ef)
                ao_budget_info["probe_kpts"] = pr_res.probe_kpts
            catch err
                ao_budget_info["probe_warning"] = first(sprint(showerror, err), 160)
            end
        end
        if !haskey(opts, "num_band")
            nf_hint_b = Int(something(tgt_cnt_hint, max(nf_probe, 4)))
            nb_rec = AOWindowBudget.recommend_initial_num_band(
                d.n, nf_probe, n_span_probe;
                is_dense=(backend == "dense_interior" && is_dense_cell),
                lu_mem_gb=lu_mem_gb,
                ram_budget_gb=ram_budget_gb,
                nk=nk_plan,
                nf_hint=nf_hint_b,
                is_3d_periodic=(count(p_axes_phys) == 3),
            )
            params["num_band"] = max(nb_rec, nf_hint_b)
            params["num_band"] = min(backend == "dense_interior" && is_dense_cell ? d.n : d.n - 2, params["num_band"])
            if haskey(opts, "num_band_start")   # start NB (e.g. an existing cache); expansion stays allowed
                params["num_band"] = Int(opts["num_band_start"])
                sources["num_band"] = "config_start"
            elseif ao_budget_info["probed"] && count(p_axes_phys) == 3 && Bool(get(opts, "metal_nb_probe", true)) &&
                   FewbandLib.EdgeMatch.metal_select_active(get(opts, "metal_select", "auto"), win, ef; entangled=entangled_probe)
                try   # Task 114.1: demand-driven inertia-bracketed NB covering requested global slab
                    est = IncrementalNBExpand.demand_driven_initial_nb(
                        AdaptiveNBCoverage, inertia_pr, ao_budget_info["probe_kpts"], win, eff_ef, d.n;
                    )
                    ao_budget_info["metal_nb_probe"] = Dict{String,Any}(string(k) => v for (k, v) in pairs(est))
                    ao_budget_info["nb_old_rule"] = Int(params["num_band"])
                    params["num_band"] = min(d.n - 2, est.nb)
                    sources["num_band"] = "demand_driven_nb_probe"
                    @info "Task 114 demand-driven NB $(est.nb) covering [$(est.req_lo),$(est.req_hi)] (rho=$(round(est.rho_final; digits=3)), old rule $(ao_budget_info["nb_old_rule"]))"
                catch err
                    ao_budget_info["metal_nb_probe_warning"] = first(sprint(showerror, err), 160)
                end
            end
            get(sources, "num_band", "") == "demand_driven_nb_probe" || (sources["num_band"] = ao_budget_info["probed"] ? "ao_window_budget_probe" : "ao_window_budget")
        end
        ao_budget_info["initial_num_band"] = Int(params["num_band"])
        report["ao_window_budget"] = ao_budget_info
        # Task 104.1: Geometry + entanglement/dispersion startup mesh decision before first job.prepare
        ms_active = !isnothing(win) && FewbandLib.EdgeMatch.metal_select_active(get(opts, "metal_select", "auto"), win, ef; entangled=entangled_probe)
        if haskey(opts, "metal_startup_route")
            ms_route = Symbol(replace(lowercase(strip(String(opts["metal_startup_route"]))), "-" => "_"))
            ms_dec = MetalStartupPolicy.decide_startup_kmesh(Int.(params["kmesh"]); periodic_axes=collect(Bool, p_axes_phys),
                user_specified_kmesh=haskey(opts, "kmesh"), is_dense_cell=is_dense_cell, metal_active=ms_active,
                n_ao=d.n, nf_probe=nf_probe, n_span_probe=n_span_probe, lu_mem_gb=lu_mem_gb, ram_budget_gb=ram_budget_gb, route=ms_route)
            report["metal_startup_policy"] = Dict{String,Any}("route"=>String(ms_dec.route), "promoted"=>ms_dec.promoted, "mesh_before"=>Int.(params["kmesh"]), "mesh_after"=>ms_dec.mesh, "reason"=>ms_dec.reason)
            ms_dec.promoted && (params["kmesh"] = copy(ms_dec.mesh); @isdefined(mesh) && (mesh = copy(ms_dec.mesh)); sources["kmesh"] = "metal_startup_policy")
        else
            _gm_hits = Dict{NTuple{3,Int},Int}(); _gm_nirr = Dict{NTuple{3,Int},Int}()
            _dir_gm = try job.eigen_cache_directory(cache_root, pre; channel) catch; nothing end
            _gm0 = AdaptiveAlphaFit.propose_initial_mesh_from_geometry(d.B, p_axes_phys)
            _nb_pr = Int(params["num_band"])
            for _cm in unique(Vector{Int}[_gm0.coarse, _gm0.mesh])
                _ks_c = kmesh.constructmeshkpts(Int64.(_cm))
                _grps = NBCacheRange.irreducible_k_groups(_ks_c; trs=trs_probe)
                _gm_nirr[Tuple(_cm)] = length(_grps)
                if !isnothing(_dir_gm) && isdir(_dir_gm)
                    _gm_hits[Tuple(_cm)] = count(g -> job.probe_eigenpair(_dir_gm, _ks_c[:, first(g)], eff_ef, _nb_pr, (backend == "dense_interior"); trs=trs_probe) in (:exact, :trs, :superset, :superset_trs), _grps)
                end
            end
            _gm_dec = AdaptiveAlphaFit.choose_startup_mesh_adaptive(d.B, p_axes_phys, Int.(params["kmesh"]);
                user_specified_kmesh=haskey(opts, "kmesh"), is_dense_cell=is_dense_cell, target_entangled=ms_active,
                nf_min=nf_min_probe, nf_max=nf_probe, n_span=n_span_probe, lu_mem_gb=lu_mem_gb, ram_budget_gb=ram_budget_gb,
                cached_hits_by_mesh=_gm_hits, n_irr_by_mesh=_gm_nirr)
            report["adaptive_geometry_mesh"] = Dict{String,Any}("proposed_mesh"=>_gm_dec.geometry.mesh, "coarse_mesh"=>_gm_dec.geometry.coarse,
                "fine_mesh"=>_gm_dec.geometry.fine, "sym_groups"=>_gm_dec.geometry.sym_groups, "chosen_mesh"=>_gm_dec.mesh, "promoted"=>_gm_dec.promoted, "reason"=>_gm_dec.reason, "stage"=>"pre_prepare")
            if _gm_dec.promoted
                @info "AdaptiveGeometryMesh: pre-prepare kmesh $(params["kmesh"]) -> $(_gm_dec.mesh) ($(_gm_dec.reason))"
                params["kmesh"] = copy(_gm_dec.mesh); @isdefined(mesh) && (mesh = copy(_gm_dec.mesh)); sources["kmesh"] = "adaptive_geometry_mesh"
            end
        end
        recommend_large_supercell_defaults!(params, sources, opts, d.n)
        val_mode_pre = replace(lowercase(strip(String(get(opts, "validation_mode", DEFAULT_VALIDATION_MODE)))), "-" => "_")
        val_mode_pre == "none" && (val_mode_pre = "unsupervised")
        pdwf_auto_loop_active = Bool(get(opts, "pdwf_auto_loop", false)) || (spec.auto && val_mode_pre == "unsupervised")
        if pdwf_auto_loop_active && !haskey(opts, "num_band") && backend != "dense_interior"
            nb_base_loop = max(Int(params["num_band"]), lu_mem_gb <= 2.0 ? 64 : 48)
            nb_buf = UnsupervisedGate.recommend_buffered_nb(
                nb_base_loop, d.n, length(d.counts);
                is_metal=false, buffer_ratio=1.65, is_dense=is_dense_cell,
                ram_budget_gb=ram_budget_gb, lu_gb=lu_mem_gb, nk=nk_plan
            )
            if nb_buf > Int(params["num_band"])
                @info "PDWFAutoLoop lifted initial num_band $(params["num_band"]) -> $(nb_buf) (RAM-budgeted outer buffer)"
                params["num_band"] = nb_buf
                sources["num_band"] = "pdwf_auto_loop"
            end
        end
        manual_audit = audit_manual_parameters(opts, manual)
        for k in manual_audit.all
            sources[k] = haskey(cli.overrides, k) ? "cli" : "config"
        end
        state[:params] = params
        report["parameters"] = params
        report["parameter_sources"] = sources
        report["manual_parameters"] = manual_audit.all
        report["manual_parameter_count"] = manual_audit.count
        report["manual_target_parameters"] = manual_audit.target
        report["manual_target_parameter_count"] = manual_audit.target_count
        report["manual_solver_parameters"] = manual_audit.solver
        report["manual_solver_parameter_count"] = manual_audit.solver_count
        report["manual_input_overrides"] = manual_audit.input_overrides
        report["manual_input_override_count"] = manual_audit.input_override_count
        mesh = params["kmesh"]
        scdm_basis = String(get(opts, "scdm_basis", (!is_dense_cell && lu_mem_gb > 0.25) ? "mulliken" : "lowdin"))
        cfg = Dict{String,Any}("kmesh" => mesh, "num_band" => params["num_band"], "fermi_level" => eff_ef, "eigensolver" => backend,
            "scdm_entanglement" => params["scdm_entanglement_kernel"], "scdm_basis" => scdm_basis, "scdm_anchor" => "optimal",
            "scdm_mu" => eff_ef, "scdm_sigma" => params["scdm_sigma"], "scdm_frozen" => true, "scdm_allow_rank_deficient_init" => (params["subspace_opt_mode"] != "none"),
            "target_policy" => "frozen_window", "scdm_frozen_policy" => "window",
            "subspace_opt_mode" => params["subspace_opt_mode"], "subspace_opt_optimizer" => params["subspace_opt_optimizer"], "subspace_opt_prox" => params["subspace_opt_prox"],
            "spread_form" => "log", "subspace_opt_iters" => params["subspace_opt_iters"], "subspace_opt_seconds" => params["subspace_opt_seconds"],
            "subspace_opt_post_mlwf_iters" => params["subspace_opt_post_mlwf_iters"], "subspace_opt_post_mlwf_seconds" => params["subspace_opt_post_mlwf_seconds"],
            "methods" => Dict("scdm_entanglement" => true), "write_hr" => true)
        if is_soc_trs
            cfg["soc_degeneracy_tol_eV"] = Float64(get(opts, "soc_degeneracy_tol_eV", 0.005))
            cfg["soc_kramers_trs"] = true
            cfg["soc_trs_enforce"] = Bool(get(opts, "soc_trs_enforce", true))
            # Non-magnetic SOC: unconstrained split_joint_manifold can break Kramers pairs and
            # inflate spread; default to Kramers-safe paired-QR SCDM + strict TRS-constrained MLWF.
            if !haskey(opts, "subspace_opt_mode")
                cfg["subspace_opt_mode"] = "none"
                cfg["use_MLWF"] = true
                cfg["mlwf_iterations"] = Int(get(opts, "mlwf_iterations", 1500))
                cfg["mlwf_seconds"] = Float64(get(opts, "mlwf_seconds", 300.0))
                cfg["scdm_allow_rank_deficient_init"] = true
            end
            if !haskey(opts, "scdm_entanglement_kernel")
                cfg["scdm_entanglement"] = "erfc"
            end
            if !haskey(opts, "scdm_sigma")
                cfg["scdm_sigma"] = 3.5
            end
        elseif is_nc_mag
            # Non-collinear magnetism (broken TRS + SOC): disable Kramers-even constraints so
            # spin-split bands use general spinor SCDM / PDWF / SMV / joint disentanglement.
            cfg["soc_kramers_trs"] = false
            cfg["soc_trs_enforce"] = false
        end
        if cfg["subspace_opt_mode"] == "none" && !haskey(cfg, "use_MLWF")
            cfg["use_MLWF"] = true
            cfg["mlwf_iterations"] = Int(get(opts, "mlwf_iterations", 1500))
            cfg["mlwf_seconds"] = Float64(get(opts, "mlwf_seconds", 180.0))
            cfg["scdm_allow_rank_deficient_init"] = Bool(get(opts, "scdm_allow_rank_deficient_init", true))
        end
        if haskey(opts, "fixed_orbital_columns")
            cols = opts["fixed_orbital_columns"]
            allunique(cols) && all(i -> 1 <= i <= d.n, cols) || error("Invalid fixed orbital columns")
            cfg["scdm_fixed_columns"] = cols
            cfg["scdm_fixed_anchor_index"] = 1
        end
        for key in ("mlwf_g_tol", "mlwf_optimizer", "subspace_opt_warmstart_iters", "subspace_opt_warmstart_seconds", "pre_joint_smv_iters", "pre_joint_smv_seconds", "eigen_cache_dir", "node_cpus", "max_k_workers", "single_k_peak_bytes", "node_memory_bytes", "k_selective_smooth_freeze", "smooth_freeze_gap_eV", "smooth_freeze_leak_thr", "subspace_opt_lambda_scale", "subspace_opt_tail_weight", "subspace_opt_omega_weight", "subspace_opt_tail_split", "subspace_opt_ghost_weight", "subspace_opt_ghost_guard_eV", "subspace_opt_energy_weight", "subspace_opt_energy_tau_eV", "subspace_opt_coverage_miss_weight", "subspace_opt_coverage_spur_weight", "subspace_opt_coverage_tau_eV", "subspace_opt_dos_weight", "subspace_opt_dos_n_samples", "subspace_opt_dos_tau_eV", "subspace_opt_proj_miss_weight", "subspace_opt_target_window_eV", "subspace_opt_fermi_level_eV", "outer_buffer_enabled", "warm_start_U_path", "subspace_opt_post_mlwf", "subspace_opt_side_weight", "subspace_opt_side_q", "subspace_opt_split_bmin_shift_frac")
            haskey(opts, key) && (cfg[key] = opts[key])
        end
        cal_fixed_opt = get(opts, "calibration_fixed_iters", nothing)
        report["budget_mode"] = (!isnothing(cal_fixed_opt) && cal_fixed_opt !== false) ? "calibration" :
            (resolve_deterministic_budget(opts, d.n) ? "deterministic" : "wall_clock")
        report["budget_constants"] = deterministic_budget_constants_dict()
        channel = spin == "collinear" ? opts["spin_channel"] : nothing
        isnothing(channel) || (cfg["spin_channel"] = channel)
        trs = job.is_real_hs(d.H, d.S)
        report["trs_cache_folding"] = trs
        cache_root = get(cfg, "eigen_cache_dir", get(ENV, "AW_EIGEN_CACHE", nothing))
        directory = job.eigen_cache_directory(cache_root, pre; channel)
        if isnothing(directory)
            ephemeral_cache_dir = joinpath(out, "temp", "run_eigen_cache")
            mkpath(ephemeral_cache_dir)
            directory = ephemeral_cache_dir
            cfg["eigen_cache_dir"] = directory
        end
        report["cache"] = isnothing(ephemeral_cache_dir) ? directory : nothing
        report["intra_run_cache"] = !isnothing(ephemeral_cache_dir)
        state[:external_cache_dir] = directory
        # Task 49: inertia counts are cached in the resolved per-input directory. "eigen_cache_dir" is a
        # cache ROOT for job.prepare and is unset when the root comes from AW_EIGEN_CACHE, so the offset
        # paths read this key instead (it was nothing there: every run recomputed and never stored them).
        cfg["inertia_cache_dir"] = directory
        # Exact finite-b overlaps from the OpenMX PAOs when the run that produced the input is at hand.
        # The midpoint approximation leaves M(k,b) far from unitary for high AO states (Fe: max singular
        # value 2.6 at the 18 bands an spd model needs, CaO: 157 at +36 eV), which forces tight outer
        # windows; the exact integrals keep it <= 1 for every band.
        ox = _openmx_input_for(pre)
        ov_req = get(opts, "overlap_mode", "auto")
        pao_max_n_ao = Int(get(opts, "exact_pao_max_n_ao", 8192))
        if !isnothing(ox) && d.n <= pao_max_n_ao && ov_req in ("auto", "exact_pao")
            ex_cache = isnothing(directory) ? joinpath(out, "exact_pao") : directory
            use_sparse_csr = !is_dense_cell || Bool(get(opts, "exact_pao_sparse_csr", false))
            # For sparse supercells under "auto", compute pure-geometry sparse X_pao (nb=0) to avoid
            # expensive multi-b quadrature while still delivering exact sparse PAO position operator R_pos!
            pos_only_large = !is_dense_cell && (ov_req == "auto")
            try
                spin_counts = isspinful ? d.counts .÷ 2 : nothing     # SOC: spinor basis, atom-local [up; dn]
                b_list = pos_only_large ? Vector{Vector{Float64}}() : kmesh.stencil(Int.(mesh), d.B)[1]
                _, X_pao = kmesh.exact_pao_blocks(pre, ox, b_list; cache_dir=ex_cache, position=true,
                                                  spin_counts, sparse_csr=use_sparse_csr, pure_geometry=pos_only_large)
                isnothing(spin_counts) || (cfg["exact_pao_spin_counts"] = spin_counts)
                if !hasproperty(d, :R_pos) || isnothing(d.R_pos)
                    d = merge(d, (; R_pos=X_pao))
                    report["position_matrix_source"] = use_sparse_csr ? "exact_pao_sparse_csr" : "exact_pao"
                end
                if !pos_only_large
                    cfg["overlap_mode"] = "exact_pao"
                    cfg["exact_pao_openmx"] = ox
                    cfg["exact_pao_cache"] = ex_cache
                    cfg["exact_pao_sparse_csr"] = use_sparse_csr
                    report["overlap_mode"] = "exact_pao"
                    report["exact_pao_openmx"] = ox
                else
                    report["overlap_mode"] = get(cfg, "overlap_mode", "midpoint")
                    report["exact_pao_openmx"] = ox
                end
            catch err
                report["overlap_mode"] = "midpoint"
                push!(get!(report, "warnings", String[]),
                      "Exact PAO overlaps unavailable, using midpoint overlaps: $(first(sprint(showerror, err), 300))")
            end
        else
            report["overlap_mode"] = get(cfg, "overlap_mode", "midpoint")
        end
        Random.seed!(1206)
        # Rank 8 Mixed-Precision Sparse Solver (--solver-precision fp64|fp32-ir|fp32-ir-gmres|auto-ram-relief)
        eff_prec, sp_info = _resolve_solver_precision(cli, opts, backend, lu_mem_gb, ram_budget_gb;
                                                      quota_source=ram_qsrc_g, n_ao=d.n, nb=Int(get(params, "num_band", 0)),
                                                      decision_cache=sp_decision_ref)
        # Task 58: recompute allowed k-point concurrency once actual NB is known and pass into solver cfg
        _, sp_nb_check = decide_solver_precision(
            String(get(sp_info, "requested", DEFAULT_SOLVER_PRECISION)), backend, lu_mem_gb, ram_budget_gb;
            quota_source=ram_qsrc_g, n_ao=d.n, nb=Int(get(params, "num_band", 0)), nthreads=Threads.nthreads(),
        )
        k_worker_cap = max(1, Int(get(sp_nb_check, "recommended_k_workers", k_worker_cap)))
        sp_info["nb_for_concurrency"] = Int(get(params, "num_band", 0))
        sp_info["recommended_k_workers"] = k_worker_cap
        sp_info["resident_est_gb"] = sp_nb_check["resident_est_gb"]
        sp_info["usable_ram_gb"] = sp_nb_check["usable_ram_gb"]
        if !haskey(opts, "max_k_workers")
            cfg["max_k_workers"] = k_worker_cap
        end
        report["solver_precision"] = sp_info

        if Bool(get(opts, "outer_buffer_enabled", false)) ||
           Float64(get(opts, "subspace_opt_ghost_weight", 0.0)) > 0.0 ||
           Float64(get(opts, "subspace_opt_energy_weight", 0.0)) > 0.0
            req_nws = SupercellGuard.extract_requested_nw(opts)
            if !isempty(req_nws) && (!haskey(opts, "num_band") || Bool(get(opts, "outer_buffer_override_nb", false)))
                ob_ratio = Float64(get(opts, "outer_buffer_ratio", 1.4))
                nb_lifted = OuterBufferPolicy.recommend_outer_buffer_nb(Int(params["num_band"]), maximum(req_nws), d.n; ratio=ob_ratio)
                if nb_lifted > Int(params["num_band"])
                    @info "OuterBufferPolicy lifted num_band $(params["num_band"]) -> $(nb_lifted) (ratio=$(ob_ratio), nw_max=$(maximum(req_nws)))"
                    params["num_band"] = nb_lifted
                    cfg["num_band"] = nb_lifted
                end
            end
        end
        # N4 Distributed MPI PETSc/SLEPc Solve Entry (--distributed-nodes <N>)
        has_dist = (!isnothing(hasproperty(cli, :distributed_nodes) ? cli.distributed_nodes : nothing)) ||
                   haskey(opts, "distributed_nodes")
        if has_dist
            directory = _run_distributed_solve_into_cache!(d, cfg, cli, opts, eff_ef, params["num_band"],
                                                           Int.(mesh), directory, trs, out, report)
            isnothing(ephemeral_cache_dir) && (report["cache"] = directory)
        end

        # A1 Production Incremental Wannierization (--incremental-from <ref_dir>)
        has_inc = (!isnothing(hasproperty(cli, :incremental_from) ? cli.incremental_from : nothing)) ||
                  haskey(opts, "incremental_from")
        if has_inc
            inc_done = _run_incremental_build!(pre, out, cli, opts, d, cfg, params, spec, ef, eff_ef,
                                               win, hw, Int.(mesh), directory, trs, spin, isspinful,
                                               policy_cfg, report, state, start)
            inc_done && return report
        end

        if eff_prec in (:fp32_ir, :fp32_ir_gmres) && backend == "sparse_interior"
            ds_sym = resolve_direct_solver(opts)
            directory = _run_mixed_precision_into_cache!(d, cfg, eff_ef, params["num_band"],
                                                         Int.(mesh), directory, trs, eff_prec, out, sp_info;
                                                         direct_solver=ds_sym)
            isnothing(ephemeral_cache_dir) && (report["cache"] = directory)
        end
        data = job.prepare(cfg, d.H, d.S, d.B, d.pos, pre)
        use_fp32_prec = (eff_prec in (:fp32_ir, :fp32_ir_gmres))
        function brackets_train(ik)
            e = data.E[ik]
            k = data.ks[:, ik]
            return WindowBracket.brackets_window(
                e, win[1], win[2], d.n, eff_ef,
                shift -> job.cached_inertia(directory, k, shift; trs) do
                    occupied_below(job.bloch_sparse(d.H, k), data.S[ik], shift; fp32=use_fp32_prec)
                end,
            )
        end
        inertia_seconds = 0.0
        semicore_dropped = 0
        virtual_dropped = 0
        data_pre_virt = nothing
        virt_thr = Float64(get(opts, "virtual_norm2_threshold", 30.0))
        auto_sel = nothing
        if spec.auto
            d_with_dir = merge(d, (; dir=pre))
            auto_sel = _auto_select_target(data, ef, d_with_dir, opts, spin, isspinful, directory, trs, spec.auto_mode; use_fp32=use_fp32_prec)
            inertia_seconds = auto_sel.inertia_seconds
            if auto_sel.kind == :window
                win = auto_sel.win
                mid = 0.5 * (win[1] + win[2])
                eff_ef = abs(mid - ef) <= 0.5 ? ef : mid
                hw = 0.5 * (win[2] - win[1])
                cfg["fermi_level"] = eff_ef
                cfg["scdm_mu"] = eff_ef
                report["target_window_eV"] = [win[1], win[2]]
                report["target_window_relative_eV"] = [win[1] - ef, win[2] - ef]
                cfg["selection"] = merge(Dict{String,Any}(
                    "target_source" => auto_sel.target_source,
                    "auto_target_mode" => spec.auto_mode,
                ), auto_sel.selection_info)
            end
        end
        if isnothing(hw)
            if !isnothing(auto_sel) && auto_sel.kind == :bands
                below = auto_sel.below
                offsets = auto_sel.offsets
                occ = auto_sel.occ
                source = auto_sel.occ_source
                gaps = auto_sel.gaps
                bands = auto_sel.bands
                best_kind = auto_sel.best_kind
                target_src_str = auto_sel.target_source
                nf = length(bands)
            elseif !isnothing(spec.bands)
                inertia_seconds = @elapsed begin
                    below = [job.cached_inertia(directory, data.ks[:, ik], ef; trs) do
                        use_real_b = trs && job._nf_is_trim_k(data.ks[:, ik])
                        H_b = use_real_b ? job.bloch_sparse_real(d.H, data.ks[:, ik]) : job.bloch_sparse(d.H, data.ks[:, ik])
                        S_b = use_real_b ? job.bloch_sparse_real(d.S, data.ks[:, ik]) : job.bloch_sparse(d.S, data.ks[:, ik])
                        occupied_below(H_b, S_b, ef; fp32=use_fp32_prec)
                    end for ik in 1:size(data.ks, 2)]
                end
                offsets = below .- [count(<(ef), e) for e in data.E]
                bands = spec.bands[1]:spec.bands[2]
                nf = length(bands)
                occ = last(bands)
                source = "config"
                gaps = Union{Float64,Nothing}[]
                best_kind = "config"
                target_src_str = "config"
            else
                inertia_seconds = @elapsed begin
                    below = [job.cached_inertia(directory, data.ks[:, ik], ef; trs) do
                        use_real_b = trs && job._nf_is_trim_k(data.ks[:, ik])
                        H_b = use_real_b ? job.bloch_sparse_real(d.H, data.ks[:, ik]) : job.bloch_sparse(d.H, data.ks[:, ik])
                        S_b = use_real_b ? job.bloch_sparse_real(d.S, data.ks[:, ik]) : job.bloch_sparse(d.S, data.ks[:, ik])
                        occupied_below(H_b, S_b, ef; fp32=use_fp32_prec)
                    end for ik in 1:size(data.ks, 2)]
                end
                offsets = below .- [count(<(ef), e) for e in data.E]
                infofile = joinpath(pre, "info.json")
                info = isfile(infofile) ? JSON.parsefile(infofile) : Dict()
                electrons = get(opts, "n_valence", get(info, "n_valence", get(info, "occupation", nothing)))
                if isnothing(electrons)
                    votes = [below[i] for (i, e) in enumerate(data.E) if minimum(abs.(e .- ef)) > 1e-8]
                    isempty(votes) && error("Set n_valence: all sampled spectra touch Ef")
                    modes = unique(votes)
                    freq = [count(==(v), votes) for v in modes]
                    count(==(maximum(freq)), freq) == 1 || error("Set n_valence: tied Ef counts")
                    occ = modes[argmax(freq)]
                    source = "Ef count mode"
                else
                    # Spin-degenerate inputs hold two electrons per band; spinful/collinear one.
                    occ_info = resolve_electron_occupation(electrons, spin, isspinful)
                    occ = occ_info.occ
                    source = haskey(opts, "n_valence") ? "config" : "DeepH"
                    if occ_info.open_shell_unpolarized && !isnothing(occ_info.warning)
                        @warn occ_info.warning
                    end
                    report["occupation_diagnostics"] = Dict{String,Any}(
                        "electrons" => occ_info.electrons,
                        "occ_band_1based" => occ_info.occ,
                        "n_full_bands" => occ_info.n_full,
                        "half_occupied_band_1based" => occ_info.half_occupied_band,
                        "fractional_occupancy_per_spin" => occ_info.fractional_occupancy_per_spin,
                        "open_shell_unpolarized" => occ_info.open_shell_unpolarized,
                        "warning" => occ_info.warning,
                    )
                end
                gaps = Union{Float64,Nothing}[]
                for m in 1:8
                    ok = all(((e, off),) -> 1 <= occ - off - m && occ - off + m < length(e), zip(data.E, offsets))
                    ok || break
                    push!(gaps, minimum(min(e[occ - off - m + 1] - e[occ - off - m], e[occ - off + m + 1] - e[occ - off + m]) for (e, off) in zip(data.E, offsets)))
                end
                nf = opts["target_count"]
                bands = select_gap_isolated_count_bands(data.E, offsets, occ, nf, ef)
                best_kind = "config"
                target_src_str = "config"
            end
            req_bands = bands
            snap_info = nothing
            if isnothing(spec.bands) && get(opts, "snap_degenerate_target", true) != false && isnothing(auto_sel)
                snap_thr = Float64(get(opts, "cluster_snap_gap_eV", 0.002))
                snap_max = Int(get(opts, "cluster_snap_max_expand", 8))
                sn = snap_target_bands_to_gap(data.E, offsets, bands; min_gap_eV=snap_thr, max_expand=snap_max)
                if sn.snapped
                    bands = sn.bands
                    nf = length(bands)
                    snap_info = Dict{String,Any}(
                        "requested_bands" => collect(req_bands),
                        "snapped_bands" => collect(bands),
                        "requested_count" => length(req_bands),
                        "snapped_count" => nf,
                        "lower_gap_before_meV" => isfinite(sn.lo_gap_before) ? round(sn.lo_gap_before * 1000; digits=3) : nothing,
                        "upper_gap_before_meV" => isfinite(sn.hi_gap_before) ? round(sn.hi_gap_before * 1000; digits=3) : nothing,
                        "lower_gap_after_meV" => isfinite(sn.lo_gap_after) ? round(sn.lo_gap_after * 1000; digits=3) : nothing,
                        "upper_gap_after_meV" => isfinite(sn.hi_gap_after) ? round(sn.hi_gap_after * 1000; digits=3) : nothing,
                        "gap_threshold_meV" => round(snap_thr * 1000; digits=3),
                    )
                    report["target_cluster_snap"] = snap_info
                end
            end
            ids = [collect(bands .- off) for off in offsets]
            idx_ok = all(all(i -> 1 <= i <= length(e), v) for (e, v) in zip(data.E, ids))
            if !idx_ok && !haskey(opts, "num_band")
                for exp_i in 1:2
                    nb_next_br = AOWindowBudget.next_bracket_num_band(
                        length(data.E[1]), d.n;
                        lu_mem_gb=lu_mem_gb, ram_budget_gb=ram_budget_gb,
                        nk=length(data.E), is_dense=is_dense_cell,
                        is_3d_periodic=(count(p_axes_phys) == 3),
                    )
                    isnothing(nb_next_br) && break
                    @info "Band target $(first(bands))..$(last(bands)) outside num_band=$(length(data.E[1])); auto-expanding to $(nb_next_br) (round $(exp_i)/2)"
                    cfg["num_band"] = nb_next_br
                    params["num_band"] = nb_next_br
                    sources["num_band"] = "ao_bracket_expand"
                    if eff_prec in (:fp32_ir, :fp32_ir_gmres) && backend == "sparse_interior"
                        ds_sym = resolve_direct_solver(opts)
                        directory = _run_mixed_precision_into_cache!(d, cfg, eff_ef, nb_next_br, Int.(mesh), directory, trs, eff_prec, out, sp_info; direct_solver=ds_sym)
                        cfg["eigen_cache_dir"] = directory
                    end
                    data = job.prepare(cfg, d.H, d.S, d.B, d.pos, pre)
                    below = [job.cached_inertia(directory, data.ks[:, ik], ef; trs) do
                        use_real_b = trs && job._nf_is_trim_k(data.ks[:, ik])
                        H_b = use_real_b ? job.bloch_sparse_real(d.H, data.ks[:, ik]) : job.bloch_sparse(d.H, data.ks[:, ik])
                        S_b = use_real_b ? job.bloch_sparse_real(d.S, data.ks[:, ik]) : job.bloch_sparse(d.S, data.ks[:, ik])
                        occupied_below(H_b, S_b, ef; fp32=use_fp32_prec)
                    end for ik in 1:size(data.ks, 2)]
                    offsets = below .- [count(<(ef), e) for e in data.E]
                    ids = [collect(bands .- off) for off in offsets]
                    report["ao_window_budget"]["bracket_expansions"] = exp_i
                    report["ao_window_budget"]["expanded_num_band"] = nb_next_br
                    idx_ok = all(all(i -> 1 <= i <= length(e), v) for (e, v) in zip(data.E, ids))
                    idx_ok && break
                end
            end
            idx_ok || error("Increase num_band")
            cfg["target_local_ids"] = ids
            cfg["target_policy"] = cfg["scdm_frozen_policy"] = "global_band_indices"
            ef_min_dist = minimum(e -> minimum(abs.(e .- ef)), data.E)
            # Check whether count:N boundaries slice through a degenerate multiplet (e.g. GaP 3-fold VBM at Gamma)
            lo_gap = minimum(zip(data.E, ids)) do (e, v)
                first(v) > 1 ? (e[first(v)] - e[first(v) - 1]) : Inf
            end
            hi_gap = minimum(zip(data.E, ids)) do (e, v)
                last(v) < length(e) ? (e[last(v) + 1] - e[last(v)]) : Inf
            end
            cfg["selection"] = Dict("n_occ" => occ, "n_occ_source" => source, "bands" => collect(bands),
                                    "target_source" => target_src_str,
                                    "min_gap_eV_m1_to_8" => gaps, "occupied_below_Ef" => below,
                                    "ef_min_distance_eV" => ef_min_dist,
                                    "lower_boundary_min_gap_eV" => isfinite(lo_gap) ? lo_gap : nothing,
                                    "upper_boundary_min_gap_eV" => isfinite(hi_gap) ? hi_gap : nothing)
            !isnothing(snap_info) && (cfg["selection"]["cluster_snap"] = snap_info)
            if !isnothing(auto_sel)
                merge!(cfg["selection"], auto_sel.selection_info)
                cfg["selection"]["auto_target_mode"] = spec.auto_mode
            end
            if min(lo_gap, hi_gap) < 1e-3
                warn_deg = "Target band count boundary splits a near-degenerate state (min lower gap $(round(lo_gap*1000; digits=2)) meV, upper gap $(round(hi_gap*1000; digits=2)) meV); consider an energy window or full degenerate manifold."
                cfg["selection"]["boundary_degeneracy_warning"] = warn_deg
                push!(get!(report, "warnings", String[]), warn_deg)
            end
            if source == "Ef count mode" && ef_min_dist < 0.01
                push!(get!(report, "warnings", String[]),
                      "n_valence omitted and Ef lies within $(round(ef_min_dist*1000; digits=2)) meV of a band; verify fermi_energy_eV or set n_valence explicitly.")
            end
            # Apply the same deep semi-core & ill-conditioned virtual band filters to count:N small cells
            t_e_lo = minimum(minimum(e[v]) for (e, v) in zip(data.E, ids))
            t_e_hi = maximum(maximum(e[v]) for (e, v) in zip(data.E, ids))
            if is_dense_cell || lu_mem_gb <= 1.0
                n_drop = min(_count_deep_semicore(data.E, t_e_lo; spinful=isspinful), minimum(first, ids) - 1)
                if spec.auto && best_kind == "isolated_valence" && minimum(first, ids) > 1 && lo_gap >= 0.25
                    n_drop = max(n_drop, minimum(first, ids) - 1)
                end
                min_keep = max(nf, isspinful ? 8 : 4)
                if n_drop > 0 && length(data.E[1]) - n_drop >= min_keep
                    data = _slice_prepared_drop_low(data, n_drop)
                    ids = [v .- n_drop for v in ids]
                    cfg["target_local_ids"] = ids
                    cfg["num_band"] = length(data.E[1])
                    params["num_band"] = length(data.E[1])
                    semicore_dropped = n_drop
                end
                max_t_idx = maximum(last, ids)
                data_pre_virt = data
                n_drop_hi = min(_count_ill_conditioned_virtual(data.E, data.C, t_e_hi; norm2_thr=virt_thr, spinful=isspinful),
                                length(data.E[1]) - max(max_t_idx, nf + (isspinful ? 4 : 2)))
                if n_drop_hi > 0 && length(data.E[1]) - n_drop_hi >= max(nf + (isspinful ? 4 : 2), isspinful ? 8 : 6)
                    data = _slice_prepared_take_first(data, length(data.E[1]) - n_drop_hi)
                    cfg["num_band"] = length(data.E[1])
                    params["num_band"] = length(data.E[1])
                    virtual_dropped = n_drop_hi
                end
            end
            if !haskey(opts, "scdm_sigma") && !isspinful
                sig_auto = recommend_sigma(t_e_hi - t_e_lo)
                cfg["scdm_sigma"] = sig_auto
                params["scdm_sigma"] = sig_auto
                sources["scdm_sigma"] = "controller"
            end
        else
            br_ok = all(brackets_train, 1:length(data.E))
            if !br_ok && !haskey(opts, "num_band")
                for exp_i in 1:2
                    nb_next_br = AOWindowBudget.next_bracket_num_band(
                        length(data.E[1]), d.n;
                        lu_mem_gb=lu_mem_gb, ram_budget_gb=ram_budget_gb,
                        nk=length(data.E), is_dense=is_dense_cell,
                        is_3d_periodic=(count(p_axes_phys) == 3),
                    )
                    isnothing(nb_next_br) && break
                    @info "WindowBracket failed at num_band=$(length(data.E[1])); auto-expanding to $(nb_next_br) (round $(exp_i)/2)"
                    cfg["num_band"] = nb_next_br
                    params["num_band"] = nb_next_br
                    sources["num_band"] = "ao_bracket_expand"
                    if eff_prec in (:fp32_ir, :fp32_ir_gmres) && backend == "sparse_interior"
                        ds_sym = resolve_direct_solver(opts)
                        directory = _run_mixed_precision_into_cache!(d, cfg, eff_ef, nb_next_br, Int.(mesh), directory, trs, eff_prec, out, sp_info; direct_solver=ds_sym)
                        cfg["eigen_cache_dir"] = directory
                    end
                    data = job.prepare(cfg, d.H, d.S, d.B, d.pos, pre)
                    report["ao_window_budget"]["bracket_expansions"] = exp_i
                    report["ao_window_budget"]["expanded_num_band"] = nb_next_br
                    br_ok = all(brackets_train, 1:length(data.E))
                    br_ok && break
                end
            end
            br_ok || error("Increase num_band to bracket target window")
            cfg["scdm_frozen_bounds"] = [win[1] - eff_ef, win[2] - eff_ef]
            nf = maximum(e -> count(x -> win[1] <= x <= win[2], e), data.E)
            if nf == 0
                mid_w = 0.5 * (win[1] + win[2])
                distances = [minimum(abs.(e .- mid_w)) for e in data.E]
                k = argmin(distances)
                error("Empty target window. Closest k=$(data.ks[:, k]), |E-Ef|=$(distances[k]) eV. Refine kmesh, widen target_halfwidth_eV, or set target_count instead.")
            end
            # Automatically drop globally disconnected deep semi-core bands (e.g. As 3d at -41 eV, W 5p at -43 eV)
            # that otherwise hijack spread minimization at empty-frozen k-points.
            if is_dense_cell || lu_mem_gb <= 1.0
                n_drop = _count_deep_semicore(data.E, win[1]; spinful=isspinful)
                min_keep = max(2 * nf, isspinful ? 8 : 6)
                if n_drop > 0 && length(data.E[1]) - n_drop >= min_keep
                    data = _slice_prepared_drop_low(data, n_drop)
                    cfg["num_band"] = length(data.E[1])
                    params["num_band"] = length(data.E[1])
                    semicore_dropped = n_drop
                end
                data_pre_virt = data
                n_drop_hi = _count_ill_conditioned_virtual(data.E, data.C, win[2]; norm2_thr=virt_thr, spinful=isspinful)
                min_keep_hi = max(nf + (isspinful ? 4 : 2), isspinful ? 8 : 6)
                if n_drop_hi > 0 && length(data.E[1]) - n_drop_hi >= min_keep_hi
                    data = _slice_prepared_take_first(data, length(data.E[1]) - n_drop_hi)
                    cfg["num_band"] = length(data.E[1])
                    params["num_band"] = length(data.E[1])
                    virtual_dropped = n_drop_hi
                end
            end
            if !haskey(opts, "scdm_sigma") && !isspinful
                sig_auto = recommend_sigma(win[2] - win[1])
                cfg["scdm_sigma"] = sig_auto
                params["scdm_sigma"] = sig_auto
                sources["scdm_sigma"] = "controller"
            end
        end
        report["semicore_excluded_bands"] = semicore_dropped
        report["ill_conditioned_virtual_excluded_bands"] = virtual_dropped
        base_contract = Bool(get(opts, "contract_overlaps", false))
        data, ov_max_sv, ov_clamped, ov_viol = _contract_overlaps(data; apply=base_contract)
        report["overlap_max_sv"] = ov_max_sv
        report["overlap_blocks_exceeding_1"] = ov_viol
        report["overlap_blocks_contracted"] = ov_clamped
        # Detect sparse-frozen window (empty frozen states at some k-points, typical of 3D wide-band
        # semiconductors/oxides/metals under narrow Ef windows). Unanchored joint_manifold drifts at
        # empty-frozen k-points, so switch to smooth erfc SCDM + MLWF unless user explicitly pinned mode.
        sparse_frozen = false
        min_nw_auto = nf
        isolated_nws = Int[]
        if !isnothing(win)
            empty_frozen_k = count(e -> count(x -> win[1] <= x <= win[2], e) == 0, data.E)
            sparse_frozen = empty_frozen_k > 0
            if sparse_frozen && !haskey(opts, "subspace_opt_mode")
                cfg["subspace_opt_mode"] = "none"
                cfg["use_MLWF"] = true
                cfg["mlwf_iterations"] = Int(get(opts, "mlwf_iterations", 1500))
                cfg["mlwf_seconds"] = Float64(get(opts, "mlwf_seconds", 180.0))
                cfg["scdm_allow_rank_deficient_init"] = true
                if !haskey(opts, "scdm_entanglement_kernel")
                    cfg["scdm_entanglement"] = "erfc"
                end
            end
            if cfg["scdm_entanglement"] == "erfc" || is_dense_cell
                n_below_hi = maximum(e -> count(<=(win[2]), e), data.E)
                if cfg["scdm_entanglement"] == "erfc"
                    min_nw_auto = max(nf, n_below_hi)
                end
                iso_cap = min(length(data.E[1]) - 1, max(4 * nf, n_below_hi + (is_soc_trs ? 16 : 8)))
                isolated_nws = _isolated_prefix_counts(data.E, max(nf, n_below_hi), iso_cap; spinful=is_soc_trs)
            end
        elseif haskey(cfg, "target_local_ids") && all(v -> !isempty(v) && first(v) == 1, cfg["target_local_ids"])
            max_id = maximum(last, cfg["target_local_ids"])
            iso_cap = min(length(data.E[1]) - 1, max(4 * nf, max_id + (is_soc_trs ? 16 : 8)))
            isolated_nws = _isolated_prefix_counts(data.E, max(nf, max_id), iso_cap; spinful=is_soc_trs)
        end
        report["sparse_frozen_fallback"] = sparse_frozen
        if !haskey(report, "occupation_diagnostics")
            infofile_od = joinpath(pre, "info.json")
            info_od = isfile(infofile_od) ? JSON.parsefile(infofile_od) : Dict()
            el_od = get(opts, "n_valence", get(info_od, "n_valence", get(info_od, "occupation", nothing)))
            if !isnothing(el_od)
                oi = resolve_electron_occupation(el_od, spin, isspinful)
                report["occupation_diagnostics"] = Dict{String,Any}(
                    "electrons" => oi.electrons,
                    "occ_band_1based" => oi.occ,
                    "n_full_bands" => oi.n_full,
                    "half_occupied_band_1based" => oi.half_occupied_band,
                    "fractional_occupancy_per_spin" => oi.fractional_occupancy_per_spin,
                    "open_shell_unpolarized" => oi.open_shell_unpolarized,
                    "warning" => oi.warning,
                )
            end
        end
        p_axes_m3d = report["input_validation"]["periodic_axes"]
        _vbm_m3d = maximum((e -> any(<(ef), e) ? maximum(filter(<(ef), e)) : -Inf).(data.E))
        _cbm_m3d = minimum((e -> any(>=(ef), e) ? minimum(filter(>=(ef), e)) : Inf).(data.E))
        _gap_m3d = (isfinite(_vbm_m3d) && isfinite(_cbm_m3d)) ? max(0.0, _cbm_m3d - _vbm_m3d) : 0.0
        is_3d_entangled_metal = (!is_dense_cell && count(Bool, p_axes_m3d) == 3 && _gap_m3d < 0.05)
        if is_3d_entangled_metal
            if !haskey(opts, "subspace_opt_post_mlwf_iters")
                params["subspace_opt_post_mlwf_iters"] = max(Int(params["subspace_opt_post_mlwf_iters"]), 2000)
                cfg["subspace_opt_post_mlwf_iters"] = params["subspace_opt_post_mlwf_iters"]
            end
            if !haskey(opts, "subspace_opt_post_mlwf_seconds")
                params["subspace_opt_post_mlwf_seconds"] = max(Float64(params["subspace_opt_post_mlwf_seconds"]), 240.0)
                cfg["subspace_opt_post_mlwf_seconds"] = params["subspace_opt_post_mlwf_seconds"]
            end
            target_min_m = lu_mem_gb <= 0.02 * ram_budget_gb ? 4 : 3
            # Task 110.2: Do not unconditionally force a second prepare if adaptive_geometry_mesh already chose the startup mesh
            if !haskey(opts, "kmesh") && get(sources, "kmesh", "") != "adaptive_geometry_mesh" && any(ax -> Bool(p_axes_m3d[ax]) && mesh[ax] < target_min_m, 1:3) && lu_mem_gb <= 0.15 * ram_budget_gb
                old_m3d = copy(mesh)
                for ax in 1:3
                    Bool(p_axes_m3d[ax]) && mesh[ax] < target_min_m && (mesh[ax] = target_min_m)
                end
                params["kmesh"] = copy(mesh)
                cfg["kmesh"] = copy(mesh)
                @info "Upfront 3D metal kmesh promotion $(old_m3d) -> $(mesh) (lu_mem_gb=$(round(lu_mem_gb; digits=2)))"
                if eff_prec in (:fp32_ir, :fp32_ir_gmres) && backend == "sparse_interior"
                    ds_sym = resolve_direct_solver(opts)
                    directory = _run_mixed_precision_into_cache!(d, cfg, eff_ef, Int(cfg["num_band"]), Int.(mesh), directory, trs, eff_prec, out, sp_info; direct_solver=ds_sym)
                    cfg["eigen_cache_dir"] = directory
                end
                data = job.prepare(cfg, d.H, d.S, d.B, d.pos, pre)
                if isnothing(hw) && haskey(cfg, "selection") && haskey(cfg["selection"], "bands")
                    b_sel_m = cfg["selection"]["bands"]
                    below_m = occupied_below_all(
                        d.H, d.S, data.ks, data.E, eff_ef;
                        S_list=data.S, bloch_fn=job.bloch_sparse,
                        cached_inertia_fn=(solve_k, k, e_val) -> job.cached_inertia(solve_k, directory, k, e_val; trs=trs),
                        store_inertia_fn=(k, e_val, val) -> isnothing(directory) ? nothing : job.cached_inertia(() -> val, directory, k, e_val; trs=trs),
                        fp32=use_fp32_prec,
                    )
                    offs_m = below_m .- [count(<(eff_ef), e) for e in data.E]
                    cfg["target_local_ids"] = [collect(b_sel_m .- off) for off in offs_m]
                end
            end
        end
        if is_3d_entangled_metal && prod(mesh) <= 27
            m3d_warn = "3D gapless entangled metallic supercell (n_ao=$(d.n)) using coarse kmesh=$(mesh): steep folded s/p/d bands typically require kmesh >= [4,4,4] and expanded Wannier capacity (>= 48 W) for meV-level interpolation."
            @warn m3d_warn
            report["metallic_kmesh_warning"] = m3d_warn
        end
        auto_esc = !haskey(opts, "num_wann") && !haskey(params, "num_wann_candidates")
        if auto_esc && !isnothing(win)
            n_span_init = maximum(e -> count(<=(win[2]), e), data.E) - minimum(e -> count(<(win[1]), e), data.E)
            if n_span_init > nf
                span_cap = min(max(nf, floor(Int, 0.75 * cfg["num_band"])), n_span_init)
                min_nw_auto = max(Int(min_nw_auto), is_soc_trs && isodd(span_cap) ? span_cap + 1 : span_cap)
            end
        end
        candidates = num_wann_candidates(opts, params, nf; auto_escalate=auto_esc, spinful=is_soc_trs,
                                         min_nw=min_nw_auto, isolated_nws=isolated_nws, n_ao=d.n,
                                         metal_3d=is_3d_entangled_metal)
        nw_range_memo = Dict{Tuple{UInt,Int},Any}()
        nw_fresh_ok = String(get(cfg, "solver_precision", "fp64")) == "fp64" &&
            PhysicalPredicates.estimate_lu_memory_gb(d.n, PhysicalPredicates.bloch_union_nnz(d.H, d.n)) <= 0.35 * ram_budget_gb
        nw_trs = !isspinful && job.is_real_hs(d.H, d.S)
        _nw_range_for(data_p, cfg_p) = NWFeasible.range_for_data(nw_range_memo, data_p, win, eff_ef;
            active=is_3d_entangled_metal && Bool(get(opts, "nw_feasible", true)),
            pivot_fn=WindowBracket.interior_inertia_pivot,
            inertia_fn=(kv, piv, ik) -> job.cached_inertia(get(cfg_p, "inertia_cache_dir", directory), kv, piv; trs=nw_trs) do
                nw_fresh_ok || error("no cached inertia at k=$(kv)")
                occupied_below(job.bloch_sparse(d.H, kv), data_p.S[ik], piv)
            end,
            center_fn=(kv, ik) -> begin   # task 49: stored count at the AO solve centre, no factorisation
                c_ctr = Float64(get(cfg_p, "fermi_level", eff_ef))
                (c_ctr, try job.cached_inertia(() -> error("miss"), get(cfg_p, "inertia_cache_dir", directory), kv, c_ctr; trs=nw_trs) catch; nothing end)
            end)
        metal_desc_screen = Ref(false); svd_active_proposals = NamedTuple[]
        if auto_esc && is_3d_entangled_metal && d.n > 512 && isempty(isolated_nws) && !isnothing(win)
            rng0 = _nw_range_for(data, cfg); svd_used = false
            try
                _frz0 = NWFeasible.frozen_sets(data.E, win[1], win[2])
                _offs0 = (!isnothing(rng0) && hasproperty(rng0, :offsets) && !isnothing(rng0.offsets)) ? Int.(rng0.offsets) : NWFeasible.cached_offsets(data.E, eff_ef)
                if !isnothing(_offs0) && length(_offs0) == length(data.E)
                    _tb_svd0 = haskey(opts, "time_budget_s") ? Float64(opts["time_budget_s"]) : nothing
                    _svd0 = AdaptiveNWSVD.propose_active_subspace_candidates(data, _frz0, rng0, _offs0, win; spinful=is_soc_trs, step=4, max_cands=3, time_budget_s=_tb_svd0)
                    report["adaptive_nw_svd"] = Dict{String,Any}("active_used"=>Bool(get(opts, "adaptive_svd_candidates", true)) && !isempty(_svd0.proposals),
                        "svd_nws"=>_svd0.nws, "svd_bmins"=>Dict(string(k)=>v for (k,v) in _svd0.bmins), "svd_modes"=>Dict(string(k)=>String(v) for (k,v) in _svd0.modes),
                        "proposals"=>[Dict("mode"=>String(pr.mode), "nw"=>pr.nw, "start_l"=>pr.start_l, "ritz_sp"=>pr.ritz_spurious, "cross_coupling"=>round(Float64(get(pr, :cross_coupling, 0.0)); digits=4), "max_res"=>round(pr.max_res; digits=5), "outer_nb_deficit"=>pr.outer_nb_deficit) for pr in _svd0.proposals],
                        "split_feasible"=>_svd0.split_feasible, "joint_feasible"=>_svd0.joint_feasible)
                    if Bool(get(opts, "adaptive_svd_candidates", true)) && !isempty(_svd0.proposals)
                        svd_active_proposals = collect(NamedTuple, _svd0.proposals)
                        candidates = Int[pr.nw for pr in svd_active_proposals]
                        svd_used = true; metal_desc_screen[] = true
                        @info "AdaptiveNWSVD (Task 108) active proposals=$([(pr.mode, pr.nw, pr.start_l) for pr in svd_active_proposals])"
                    end
                end
            catch _sv_err; @warn "AdaptiveNWSVD skipped: $(sprint(showerror, _sv_err))"; end
            if !isnothing(rng0) && rng0.ok
                leg_c = NWFeasible.metal_initial_candidates(nf, Int(min_nw_auto), rng0; spinful=is_soc_trs)
                report["nw_feasible_initial"] = Dict{String,Any}("nb"=>length(data.E[1]), "nw_lo"=>rng0.nw_lo, "nw_hi"=>rng0.nw_hi, "A"=>rng0.A, "B"=>rng0.B, "C"=>rng0.C, "D"=>rng0.D, "candidates"=>(svd_used ? candidates : leg_c), "legacy_candidates"=>leg_c)
                if !svd_used
                    candidates = Bool(get(opts, "metal_screen_top_down", true)) ? (metal_desc_screen[] = true; MetalSearch.screen_order(leg_c; lo=Int(rng0.nw_lo))) : leg_c
                end
            end
            if Bool(get(opts, "stop_after_nw_range", false))   # task 49 timing probe: AO load, offsets and range only
                report["stopped_after"] = "nw_range"
                return report
            end
        end
        nb_cfg = cfg["num_band"]
        if (!all(w -> nf <= w <= nb_cfg, candidates) || isempty(candidates)) && Bool(get(opts, "auto_adapt", false)) && nf <= nb_cfg
            req_nw = get(params, "num_wann_candidates", Int[])
            adapted_cands, did_adapt = auto_adapt_num_wann_candidates(req_nw, nf, nb_cfg; spinful=is_soc_trs)
            if did_adapt && !isempty(adapted_cands)
                @warn "Auto-adapting num_wann_candidates from $(req_nw) to $(adapted_cands) because target manifold has nf=$(nf) <= num_band=$(nb_cfg)."
                report["auto_adapted_candidates"] = Dict{String,Any}(
                    "requested" => collect(Int, req_nw),
                    "adapted" => adapted_cands,
                    "nf" => nf,
                    "num_band" => nb_cfg,
                )
                candidates = adapted_cands
            end
        end
        if !(all(w -> nf <= w <= nb_cfg, candidates) && !isempty(candidates))
            k_cnts = if !isnothing(win)
                [count(x -> win[1] <= x <= win[2], e) for e in data.E]
            elseif haskey(cfg, "target_local_ids")
                [length(v) for v in cfg["target_local_ids"]]
            else
                [nf]
            end
            peak_ik = argmax(k_cnts)
            peak_k = round.(data.ks[:, min(peak_ik, size(data.ks, 2))]; digits=4)
            req_nw = get(params, "num_wann_candidates", candidates)
            hint = nf > nb_cfg ?
                "Hint: raise num_band above $(max(nb_cfg, 2 * nf)) or narrow target_window_eV." :
                "Hint: set num_wann_candidates >= $(nf) (e.g. [$(nf), $(min(nb_cfg, ceil(Int, 1.5 * nf)))]) or pass --auto-adapt."
            error("Invalid num_wann for target and outer dimensions " *
                  "(nf=$(nf), num_band=$(nb_cfg), requested=$(req_nw), filtered=$(candidates), " *
                  "per_k_target_range=$(minimum(k_cnts))..$(maximum(k_cnts)), peak_k=$(peak_k)). " * hint)
        end
        holdout_mesh = holdout_mesh_for(mesh, d.n)
        val_mode = replace(lowercase(strip(String(get(opts, "validation_mode", DEFAULT_VALIDATION_MODE)))), "-" => "_")
        val_mode == "none" && (val_mode = "unsupervised")
        val_mode in VALIDATION_MODES || error("[ERR_USAGE] Invalid validation_mode='$val_mode'; expected kpath, legacy_split, or unsupervised")
        report["validation_mode"] = val_mode
        kpath_meta = nothing
        dense_selection = false
        if val_mode == "unsupervised"
            points = Vector{Float64}[]
            init_val_source = "unsupervised_internal_gate"
        elseif haskey(opts, "validation_points_file")
            points = JSON.parsefile(joinpath(pre, opts["validation_points_file"]))
            init_val_source = "custom_file"
        elseif val_mode == "kpath"
            p_axes_kp = report["input_validation"]["periodic_axes"]
            pps_opt = haskey(opts, "kpath_points_per_segment") ? Int(opts["kpath_points_per_segment"]) : nothing
            kp = high_symmetry_kpath(d.B, p_axes_kp; n_ao=d.n, points_per_segment=pps_opt)
            points = kp.kpoints
            kpath_meta = kp
            init_val_source = "high_symmetry_kpath"
            report["kpath_info"] = Dict{String,Any}(
                "path_name" => kp.path_name,
                "tick_labels" => kp.tick_labels,
                "tick_positions" => kp.tick_positions,
                "n_points" => length(kp.kpoints),
            )
        else
            points = [(collect(I.I) .- 0.5) ./ mesh for I in CartesianIndices(Tuple(mesh))]
            for k in points
                k[mesh .== 1] .= 0
            end
            init_val_source = "initial_halfgrid"
            dense_selection = is_dense_cell && get(opts, "dense_selection", true) != false
            if dense_selection
                sel_mesh = holdout_mesh_for(mesh, d.n)
                points = [(collect(I.I) .- 0.5) ./ sel_mesh for I in CartesianIndices(Tuple(sel_mesh))]
                for k in points
                    for ax in 1:3
                        k[ax] = sel_mesh[ax] > 1 ? mod(k[ax] + sqrt(2.0) / 100.0, 1.0) : 0.0
                    end
                end
                init_val_source = "dense_irrational_offset"
            elseif !haskey(opts, "kmesh") && is_dense_cell
                shift = [mesh[ax] > 1 ? sqrt(2.0) / 100.0 : 0.0 for ax in 1:3]
                points = [mod.(k .+ shift, 1.0) for k in points]
                init_val_source = "fixed_irrational_offset"
            end
        end
        _ent_data = FewbandLib.EdgeMatch.is_window_entangled_in_E(data.E, win)
        if val_mode == "kpath" && !haskey(opts, "validation_points_file") &&
           FewbandLib.EdgeMatch.metal_select_active(get(opts, "metal_select", "auto"), win, ef; entangled=_ent_data)
            # Tasks 36/39: the high-symmetry path alone misses true defects in metals; add scattered internal points
            n_gen = Int(get(opts, "metal_general_points", 8))
            if n_gen > 0
                gen_pts = FewbandLib.EdgeMatch.general_points(mesh, n_gen; periodic=report["input_validation"]["periodic_axes"])
                points = vcat(vec(points), gen_pts)
                report["metal_general_points"] = length(gen_pts)
                @info "Metal window: $(length(gen_pts)) scattered internal selection points added to the high-symmetry path"
            end
        end
        dense_backend = cfg["eigensolver"] == "dense_interior"
        report["eigensolver_backend"] = cfg["eigensolver"]
        if val_mode == "unsupervised"
            reference_seconds = 0.0
            ref = Vector{Float64}[]; ref_ef2 = Vector{Float64}[]; ref_full = Vector{Float64}[]
        else
            cfg["max_target_count_hint"] = nf
            reference_seconds = @elapsed (ref, ref_ef2, ref_full) = reference_spectra(d, vec(points), eff_ef, hw, cfg,
                                                                                       (dense_selection ? nothing : directory);
                                                                                       trs, dense=dense_backend, win, true_ef=ef,
                                                                                       deeph=pre, cache_root=cache_root, channel=channel,
                                                                                       use_fp32=use_fp32_prec)
            if !isnothing(win)
                empty_val_k = count(isempty, ref)
                report["empty_target_validation_points"] = empty_val_k
                if empty_val_k == length(ref)
                    error("Empty target window at all $(length(ref)) validation points; widen target window or check fermi_energy_eV.")
                elseif empty_val_k > 0
                    push!(get!(report, "warnings", String[]),
                          "Target window is empty at $empty_val_k of $(length(ref)) validation points.")
                end
            end
        end
        if pdwf_auto_loop_active && !is_soc_trs
            p_axes_loop = report["input_validation"]["periodic_axes"]
            is_metal_loop = (get(get(cfg, "selection", Dict()), "material_class", "") == "metal") ||
                            (!isnothing(win) && all(e -> minimum(abs.(e .- ef)) < 0.05, data.E))
            nw_start_loop = isempty(candidates) ? nf : first(candidates)
            tgt_local_loop = get(cfg, "target_local_ids", nothing)
            function _lcao_job_runner(cfg_t, data_t, init_t, cls_t; in_memory::Bool=true, out_dir::String=out)
                bundle = (; U=init_t.U, frozen=cls_t.frozen, outer=cls_t.outer,
                            A_proj=init_t.A_proj, soft_targets=cls_t.soft_targets, mode=init_t.mode)
                return job.run(cfg_t, Dict("deeph_dir" => pre, "scdm_dir" => out_dir),
                               d.H, d.S, d.B, d.pos, d.counts, d.n, isspinful;
                               prepared=data_t, lcao_init=bundle, in_memory=in_memory)
            end
            function _lcao_global_offsets(data_o)
                if length(data_o.E[1]) == d.n
                    return fill(Int(data_o.offset), length(data_o.E))
                end
                # If full-dense data was trimmed by PDWFAutoLoop (data_o.offset > 0 with dense backend), offset is exact!
                if cfg["eigensolver"] == "dense_interior"
                    return fill(Int(data_o.offset), length(data_o.E))
                end
                allow_fresh = use_fp32_prec ? (lu_mem_gb <= 0.85 * ram_budget_gb) : (lu_mem_gb <= 0.35 * ram_budget_gb)
                offs = Vector{Int}(undef, length(data_o.E))
                for ik in eachindex(data_o.E)
                    ek = data_o.E[ik]
                    piv = WindowBracket.interior_inertia_pivot(ek, ef)
                    piv_use = isnothing(piv) ? Float64(ef) : Float64(piv)
                    k_vec = data_o.ks[:, ik]
                    n_bel = job.cached_inertia(directory, k_vec, piv_use; trs=trs) do
                        allow_fresh || error("skip fresh inertia on d.n=$(d.n)")
                        occupied_below(job.bloch_sparse(d.H, k_vec), data_o.S[ik], piv_use; fp32=use_fp32_prec)
                    end
                    offs[ik] = Int(n_bel) - count(<(piv_use), ek)
                end
                return offs
            end
            loop_res = PDWFAutoLoop.run_inmemory_search!(
                pre, d, cfg, data, Int.(mesh), ef, win, tgt_local_loop, opts;
                isspinful=isspinful, periodic_axes=p_axes_loop, is_metal=is_metal_loop,
                nw_init=nw_start_loop, global_offsets_fn=_lcao_global_offsets,
                parse_shells_fn=parse_orbital_shells, job_run_fn=_lcao_job_runner
            )
            # Optional single controlled eigenpool expansion when SVD/complete-shell target_nw exceeds initial nb
            tgt_nw_exp = Int(get(loop_res.shell_summary, "target_nw", get(loop_res.shell_summary, "metal_target_nw", nw_start_loop)))
            if !loop_res.gate_passed && Bool(loop_res.shell_summary["needs_nb_expand"]) && (lu_mem_gb <= 0.65 * ram_budget_gb)
                nb_exp = UnsupervisedGate.recommend_buffered_nb(
                    tgt_nw_exp, d.n, length(d.counts);
                    is_metal=is_metal_loop, is_dense=is_dense_cell,
                    ram_budget_gb=ram_budget_gb, lu_gb=lu_mem_gb, nk=length(data.E)
                )
                if nb_exp > length(data.E[1])
                    @info "PDWFAutoLoop expanding eigenpool $(length(data.E[1])) -> $(nb_exp) for SVD/complete-shell target_nw=$(tgt_nw_exp)"
                    cfg["num_band"] = nb_exp
                    params["num_band"] = nb_exp
                    if eff_prec in (:fp32_ir, :fp32_ir_gmres) && backend == "sparse_interior"
                        ds_sym = resolve_direct_solver(opts)
                        directory = _run_mixed_precision_into_cache!(d, cfg, eff_ef, nb_exp, Int.(mesh), directory, trs, eff_prec, out, sp_info; direct_solver=ds_sym)
                    end
                    data_exp = job.prepare(cfg, d.H, d.S, d.B, d.pos, pre)
                    loop_exp = PDWFAutoLoop.run_inmemory_search!(
                        pre, d, cfg, data_exp, Int.(mesh), ef, win, nothing, opts;
                        isspinful=isspinful, periodic_axes=p_axes_loop, is_metal=is_metal_loop,
                        nw_init=tgt_nw_exp,
                        global_offsets_fn=_lcao_global_offsets,
                        parse_shells_fn=parse_orbital_shells, job_run_fn=_lcao_job_runner
                    )
                    if UnsupervisedGate.is_better_gate(loop_exp.best.gate, loop_res.best.gate)
                        data = data_exp
                        loop_res = loop_exp
                    end
                end
            end
            function _finalize_lcao_loop!(dest_dir::String, cfg_base::Dict{String,Any}, lres, mesh_cur::Vector{Int}, tgt_ids_cur)
                wb = lres.best
                du = lres.data_used
                wc = _restore_full_budget!(deepcopy(wb.cfg), opts)
                wc["screening_mode"] = false
                wc["write_hr"] = true
                mkpath(dest_dir)
                ws = _lcao_job_runner(wc, du, wb.init, wb.cls; in_memory=false, out_dir=dest_dir)
                isfile(joinpath(dest_dir, "wannier_hr.dat")) && mv(joinpath(dest_dir, "wannier_hr.dat"), joinpath(dest_dir, "wannier90_hr.dat"); force=true)
                Uw = h5read(joinpath(dest_dir, "U_optimized.h5"), "U_optimized")
                lw = Matrix{Float64}(2π * inv(Matrix{Float64}(d.B))')
                ipf = Float64(get(lres.shell_summary, "ipr_fraction", 1.0))
                fg = UnsupervisedGate.evaluate_gate(Uw, du, mesh_cur, lw, win, ef;
                                                    periodic_axes=p_axes_loop, target_local_ids=tgt_ids_cur,
                                                    ipr_fraction=ipf, tol_eV=Float64(params["tolerance_meV"]) / 1000.0)
                return wb, du, wc, ws, Uw, lw, fg
            end
            mesh_final = Int.(mesh)
            win_best, data, win_cfg, win_stats, U_win, lat_win, final_gate = _finalize_lcao_loop!(out, cfg, loop_res, mesh_final, tgt_local_loop)
            eta_bvk_cur = Float64(get(get(final_gate, "spread", Dict()), "eta_bvk", 0.0))
            if !haskey(opts, "kmesh") && !final_gate["passed"] && eta_bvk_cur > 0.25
                r_rms_bvk = sqrt(max(Float64(get(final_gate["spread"], "omega_per_w", 0.0)), 0.0))
                hex_bvk = FewbandLib.is_hexagonal_plane(d.B, p_axes_loop)
                per_bvk = [ax for ax in 1:3 if Bool(p_axes_loop[ax])]
                per_h_bvk = (hex_bvk && length(per_bvk) >= 2) ? per_bvk[1:2] : Int[]
                mesh_next = copy(mesh_final)
                for ax in per_bvk
                    L_ax = norm(@view(lat_win[:, ax]))
                    if mesh_next[ax] * L_ax < 4.0 * r_rms_bvk
                        if mesh_next[ax] == 1
                            mesh_next[ax] = (ax in per_h_bvk) ? 3 : 2
                        elseif mesh_next[ax] < 6
                            mesh_next[ax] = (ax in per_h_bvk && mesh_next[ax] == 3) ? 6 : min(6, mesh_next[ax] + 2)
                        end
                    end
                end
                max_k_ref = lu_mem_gb >= 15.0 ? 9 : 36
                if mesh_next != mesh_final && prod(mesh_next) <= max_k_ref
                    @info "UnsupervisedGate eta_bvk=$(round(eta_bvk_cur; digits=3)) > 0.25 on kmesh=$(mesh_final); refining once to $(mesh_next)"
                    cfg_ref = deepcopy(cfg)
                    cfg_ref["kmesh"] = mesh_next
                    cfg_ref["num_band"] = length(data.E[1])
                    if eff_prec in (:fp32_ir, :fp32_ir_gmres) && backend == "sparse_interior"
                        ds_sym = resolve_direct_solver(opts)
                        directory = _run_mixed_precision_into_cache!(d, cfg_ref, eff_ef, cfg_ref["num_band"], mesh_next, directory, trs, eff_prec, out, sp_info; direct_solver=ds_sym)
                        cfg_ref["eigen_cache_dir"] = directory
                    end
                    data_ref = job.prepare(cfg_ref, d.H, d.S, d.B, d.pos, pre)
                    tgt_local_ref = if !isnothing(win)
                        nothing
                    elseif haskey(report, "bands")
                        offs_ref = try
                            _lcao_global_offsets(data_ref)
                        catch
                            nothing
                        end
                        if !isnothing(offs_ref) && length(offs_ref) == length(data_ref.E)
                            [[b - offs_ref[ik] for b in Int.(report["bands"]) if 1 <= b - offs_ref[ik] <= length(data_ref.E[ik])] for ik in eachindex(data_ref.E)]
                        else
                            nothing
                        end
                    else
                        nothing
                    end
                    loop_ref = PDWFAutoLoop.run_inmemory_search!(
                        pre, d, cfg_ref, data_ref, mesh_next, ef, win, tgt_local_ref, opts;
                        isspinful=isspinful, periodic_axes=p_axes_loop, is_metal=is_metal_loop,
                        nw_init=nw_start_loop, global_offsets_fn=_lcao_global_offsets,
                        parse_shells_fn=parse_orbital_shells, job_run_fn=_lcao_job_runner
                    )
                    stage_ref = mktempdir(out)
                    try
                        wb_r, du_r, wc_r, ws_r, Uw_r, lw_r, fg_r = _finalize_lcao_loop!(stage_ref, cfg_ref, loop_ref, mesh_next, tgt_local_ref)
                        bvk_info = Dict{String,Any}(
                            "initial_kmesh" => mesh_final, "refined_kmesh" => mesh_next,
                            "initial_eta_bvk" => eta_bvk_cur, "refined_eta_bvk" => fg_r["spread"]["eta_bvk"],
                            "initial_passed" => final_gate["passed"], "refined_passed" => fg_r["passed"],
                        )
                        if UnsupervisedGate.is_better_gate(fg_r, final_gate)
                            for fn in readdir(stage_ref)
                                cp(joinpath(stage_ref, fn), joinpath(out, fn); force=true)
                            end
                            cfg = cfg_ref
                            mesh = mesh_next
                            mesh_final = mesh_next
                            params["kmesh"] = mesh_next
                            data = du_r
                            loop_res = loop_ref
                            win_best, win_cfg, win_stats, U_win, lat_win, final_gate = wb_r, wc_r, ws_r, Uw_r, lw_r, fg_r
                            bvk_info["adopted"] = true
                        else
                            bvk_info["adopted"] = false
                        end
                        report["kmesh_bvk_refinement"] = bvk_info
                    finally
                        _safe_rm(stage_ref)
                    end
                end
            end
            R_pos = hasproperty(d, :R_pos) ? d.R_pos : nothing
            ov_mode = String(get(win_cfg, "overlap_mode", "midpoint"))
            write_tb(out, lat_win, data, U_win, mesh_final; R_pos, overlap_mode=ov_mode, orb_pos=d.pos, S_R_dict=d.S)
            write_centres_xyz(joinpath(out, "wannier90_centres.xyz"), data, U_win, d.pos)
            hr_rt = verify_hr_roundtrip(joinpath(out, "wannier90_hr.dat"), data, U_win)
            win_json = isnothing(win) ? nothing : [win[1], win[2]]
            open(io -> JSON.print(io, (; points=vec(points), ref, ef, true_ef=ef, hw, window=win_json,
                                        ref_ef2, ref_full, evaluation_set="unsupervised_internal_gate",
                                        evaluation=get(opts, "evaluation", Dict()))), joinpath(out, "reference.json"), "w")
            nw_w = win_best.nw
            gate_clean = Dict{String,Any}(k => v for (k, v) in final_gate if k != "_rank_tuple")
            metrics_w = Dict{String,Any}(
                "num_wann" => nw_w, "effective_nb" => length(data.E[1]), "nk" => length(data.E),
                "nbvec" => data.K[1].n_neighbors, "Omega" => win_stats["Omega"],
                "hr_roundtrip_max_diff_eV" => hr_rt,
                "m_min_sv" => final_gate["spread"]["m_min_sv"],
                "m_max_sv" => final_gate["spread"]["m_max_sv"],
                "subspace_discontinuous" => final_gate["spread"]["m_min_sv"] < SUBSPACE_DISCONTINUITY_SV_MIN,
                "ongrid_rms_meV" => final_gate["ongrid"]["ongrid_rms_meV"],
                "ongrid_max_meV" => final_gate["ongrid"]["ongrid_max_meV"],
                "ongrid_spurious" => final_gate["ongrid"]["ongrid_spurious"],
                "ongrid_missing" => final_gate["ongrid"]["ongrid_missing"],
                "max_H_edge_meV" => final_gate["hr_decay"]["max_H_edge_meV"],
                "unsupervised_gate_passed" => final_gate["passed"],
                "lcao_mode" => win_best.init.mode,
                "pdwf_pmax" => win_best.pmax, "pdwf_pmin" => win_best.pmin,
                "subspace_opt_mode" => win_best.sm,
                "phase" => "lcao_pdwf_auto_loop",
            )
            open(io -> JSON.print(io, metrics_w, 2), joinpath(out, "metrics.json"), "w")
            cand_sum_w = Dict{String,Any}(
                "chosen_candidate_id" => "lcao_pdwf-nw-$(nw_w)",
                "chosen_num_wann" => nw_w,
                "selection_rationale" => final_gate["passed"] ? "passed_unsupervised_3_criterion_gate" : "best_unsupervised_rank_key",
                "candidates" => loop_res.trials,
                "failed_candidates" => Any[],
            )
            open(io -> JSON.print(io, cand_sum_w, 2), joinpath(out, "candidates_summary.json"), "w")
            haskey(cfg, "selection") && merge!(report, cfg["selection"])
            merge!(report, Dict{String,Any}(
                "status" => "passed",
                "fermi_energy_eV" => ef, "input_dimension" => d.n, "model_dimension" => nw_w,
                "dimension_ratio" => d.n / nw_w, "max_target_count" => nf,
                "target_policy" => "lcao_projectability",
                "Omega" => win_stats["Omega"],
                "spread_mean" => final_gate["spread"]["omega_per_w"],
                "m_min_sv" => final_gate["spread"]["m_min_sv"],
                "hr_decay" => final_gate["hr_decay"],
                "unsupervised_gate" => gate_clean,
                "lcao_projectability" => Dict{String,Any}(
                    "shell_summary" => loop_res.shell_summary,
                    "chosen_pmax" => win_best.pmax, "chosen_pmin" => win_best.pmin,
                    "chosen_mode" => win_best.init.mode, "chosen_subspace_opt" => win_best.sm,
                    "n_trials" => length(loop_res.trials),
                    "search_seconds" => loop_res.total_search_seconds,
                ),
                "elapsed_seconds" => time() - start,
                "peak_julia_rss_bytes" => Sys.maxrss(),
                "solve_seconds" => data.solve_seconds,
                "overlap_seconds" => data.overlap_seconds,
                "inertia_seconds" => inertia_seconds,
                "reference_seconds" => 0.0,
                "controller" => Dict{String,Any}(
                    "chosen_candidate_id" => "lcao_pdwf-nw-$(nw_w)",
                    "chosen_num_wann" => nw_w,
                    "chosen_phase" => "lcao_pdwf_auto_loop",
                    "phases_run" => ["lcao_pdwf_auto_loop"],
                    "trials" => loop_res.trials,
                ),
            ))
            return report
        end
        results = Dict{String,Any}[]
        failed_candidates = Dict{String,Any}[]
        cand_ids = String[]
        cand_dirs = String[]
        cand_datas = Any[]
        cand_cfgs = Dict{String,Any}[]
        cand_meshes = Vector{Int}[]
        cand_auto_erfc = Bool[]
        cand_nb_keep = Int[]
        cand_contract = Bool[]
        adaptive_trajectory = Dict{String,Any}[]
        try
            _gm = AdaptiveAlphaFit.propose_initial_mesh_from_geometry(d.B, report["input_validation"]["periodic_axes"])
            report["adaptive_geometry_mesh"] = Dict{String,Any}(
                "proposed_mesh" => _gm.mesh, "coarse_mesh" => _gm.coarse,
                "fine_mesh" => _gm.fine, "sym_groups" => _gm.sym_groups,
            )
        catch; end
        phases_run = String["default"]
        can_auto_recover = auto_esc && !haskey(opts, "subspace_opt_mode") && !haskey(opts, "scdm_entanglement_kernel")

        function _offgrid_eval_slice(pts_p, ref_p, ref_ef2_p, ref_full_p, mesh_p::Vector{Int}, val_source::String)
            vpts = vec(pts_p)
            if val_source == "high_symmetry_kpath" && !isempty(vpts)
                off_idx = [ik for ik in eachindex(vpts)
                           if any(ax -> abs(vpts[ik][ax] * mesh_p[ax] - round(vpts[ik][ax] * mesh_p[ax])) > 1e-6, 1:3)]
                if !isempty(off_idx) && length(off_idx) < length(vpts)
                    r_ef2 = (!isnothing(ref_ef2_p) && length(ref_ef2_p) == length(vpts)) ? ref_ef2_p[off_idx] : ref_ef2_p
                    r_full = (!isnothing(ref_full_p) && length(ref_full_p) == length(vpts)) ? ref_full_p[off_idx] : ref_full_p
                    return vpts[off_idx], ref_p[off_idx], r_ef2, r_full
                end
            end
            return pts_p, ref_p, ref_ef2_p, ref_full_p
        end

        function _run_phase!(phase_tag::String, cfg_p::Dict{String,Any}, data_p, nws::Vector{Int},
                             mesh_p::Vector{Int}, pts_p, ref_p; auto_erfc::Bool=false,
                             val_source::String=init_val_source, ref_ef2_p=ref_ef2, ref_full_p=ref_full,
                             contracted::Bool=base_contract, proposals::Vector{NamedTuple}=NamedTuple[])
            passed_any = false
            last_err = nothing
            single_direct = (phase_tag == "default" && length(candidates) == 1 && !can_auto_recover)
            pts_ev, ref_ev, ref_ef2_ev, ref_full_ev = _offgrid_eval_slice(pts_p, ref_p, ref_ef2_p, ref_full_p, mesh_p, val_source)
            # Small cells: build all nw candidates of a phase concurrently (each writes its own directory;
            # k-loops inside keep their own threading). Every candidate is evaluated, so the winner is the
            # best of the phase rather than the first one under tolerance.
            active_props = !isempty(proposals) ? proposals : (phase_tag == "default" && length(svd_active_proposals) == length(nws) ? svd_active_proposals : NamedTuple[])
            has_dup_nw = length(unique(nws)) < length(nws)
            cand_specs = map(enumerate(nws)) do (cand_pos, nw_try)
                prop_i = (!isempty(active_props) && cand_pos <= length(active_props)) ? active_props[cand_pos] : nothing
                cid_suf = (!isnothing(prop_i) && (has_dup_nw || prop_i.mode == :joint)) ?
                    (prop_i.mode == :joint ? "-joint" : "-split-b$(prop_i.start_l)") :
                    (has_dup_nw ? "-p$(cand_pos)" : "")
                dir_try = single_direct ? out : joinpath(out, "candidates", "$(phase_tag)-nw-$(nw_try)$(cid_suf)")
                cfg_run = AdaptiveLoopBridge.build_candidate_cfg(cfg_p, prop_i, opts)
                (; cand_pos, nw_try, prop_i, cid_suf, dir_try, cfg_run)
            end
            par = (length(nws) > 1 && !single_direct && is_dense_cell && k_worker_cap > 1 &&
                   get(opts, "parallel_candidates", true) != false)
            built = Dict{Int,Any}()
            screen_desc_used = false
            if par
                prev_blas_threads = BLAS.get_num_threads()
                BLAS.set_num_threads(1)
                try
                    tasks = [(sp.cand_pos, Threads.@spawn(try
                                  (construct(sp.dir_try, pre, d, sp.cfg_run, data_p,
                                             sp.nw_try, mesh_p, pts_ev, ref_ev, eff_ef, hw; win, isspinful, opts,
                                             auto_erfc_mu=auto_erfc, true_ef=ef, ref_ef2=ref_ef2_ev, ref_full=ref_full_ev,
                                             screening=true), nothing)
                              catch err
                                  (nothing, err)
                              end)) for sp in cand_specs]
                    for (cpos, t) in tasks
                        built[cpos] = fetch(t)
                    end
                finally
                    BLAS.set_num_threads(prev_blas_threads)
                end
            end
            for sp in cand_specs
                cand_pos, nw_try, prop_i, cid_suf, dir_try, cfg_run = sp.cand_pos, sp.nw_try, sp.prop_i, sp.cid_suf, sp.dir_try, sp.cfg_run
                try
                    metrics, _, used_data = if par
                        res, err_p = built[cand_pos]
                        isnothing(err_p) || throw(err_p)
                        res
                    else
                        construct(dir_try, pre, d, cfg_run, data_p, nw_try, mesh_p, pts_ev, ref_ev, eff_ef, hw;
                                  win, isspinful, opts, auto_erfc_mu=auto_erfc,
                                  true_ef=ef, ref_ef2=ref_ef2_ev, ref_full=ref_full_ev,
                                  screening=!single_direct)
                    end
                    metrics["candidate_id"] = single_direct ? "$(phase_tag)-nw-$(nw_try)$(cid_suf)" : basename(dir_try)
                    metrics["phase"] = phase_tag
                    metrics["kmesh"] = copy(mesh_p)
                    metrics["outer_nb"] = length(data_p.E[1])
                    metrics["contracted_overlaps"] = contracted
                    metrics["_ref_sig"] = AdaptiveLoopBridge.canonical_ref_sig(pts_p, win)
                    metrics["validation_set_source"] = val_source
                    for bw in get(metrics, "budget_warnings", String[])
                        push!(get!(report, "warnings", String[]), "Candidate $(metrics["candidate_id"]): $bw")
                    end
                    push!(results, metrics)
                    push!(cand_ids, metrics["candidate_id"])
                    push!(cand_dirs, dir_try)
                    push!(cand_datas, used_data)
                    push!(cand_cfgs, cfg_run)
                    push!(cand_meshes, copy(mesh_p))
                    push!(cand_auto_erfc, auto_erfc)
                    push!(cand_nb_keep, length(data_p.E[1]))
                    push!(cand_contract, contracted)
                    let _em_t = get(metrics, "edge_match", nothing)
                        push!(adaptive_trajectory, Dict{String,Any}(
                            "t_elapsed_s" => round(time() - start; digits=1),
                            "stage" => phase_tag, "candidate_id" => metrics["candidate_id"],
                            "nw" => nw_try, "nb" => length(data_p.E[1]), "mesh" => copy(mesh_p),
                            "mode" => String(get(metrics, "subspace_opt_mode_effective", get(cfg_p, "subspace_opt_mode", "none"))),
                            "rms_meV" => isnothing(_em_t) ? get(metrics, "target_rms_meV", nothing) : _em_t["rms_meV"],
                            "sp" => isnothing(_em_t) ? nothing : Int(_em_t["true_spurious"]),
                            "ms" => isnothing(_em_t) ? nothing : Int(_em_t["true_missing"]),
                            "near_sp" => isnothing(_em_t) ? nothing : Int(_em_t["near_ef_spurious"]),
                            "near_ms" => isnothing(_em_t) ? nothing : Int(_em_t["near_ef_missing"]),
                        ))
                    end
                    _is_cont = !(something(get(metrics, "m_min_sv", 1.0), 1.0) < SUBSPACE_DISCONTINUITY_SV_MIN)
                    _ref_margin_ok = !startswith(phase_tag, "refined_kmesh") ||
                                     Float64(something(get(metrics, "target_rms_meV", Inf), Inf)) <= 0.85 * Float64(params["tolerance_meV"])
                    # task 47: metals stop on the user's tol with the edge-buffered counts (no 0.85 margin)
                    _pass_now = haskey(metrics, "edge_match") ? FewbandLib.EdgeMatch.metal_passed(metrics, Float64(params["tolerance_meV"])) :
                                (judge_quality(metrics, params)[1] == "passed" && _ref_margin_ok)
                    # task 50: metal Split pools have near-zero cross-k singular values by construction; for them
                    # the edge-buffered internal points decide and the continuity warning stays in the report
                    _metal_c = haskey(metrics, "edge_match")
                    if auto_esc && _pass_now && (_is_cont || _metal_c)
                        passed_any = true
                        par || break
                    end
                    # task 50 + task 53: top-down metal screen; allow one downward probe when upper end is crowded,
                    # both spurious and missing occur, or near-E_F defects appear (non-monotonicity observed on Al5)
                    if _metal_c && !par && phase_tag == "default" && metal_desc_screen[] &&
                       Int(metrics["edge_match"]["true_missing"]) > 0
                        nw_cur_s = Int(get(metrics, "num_wann", 0))
                        r_cur_s = try _nw_range_for(data_p, cfg_p) catch; nothing end
                        if !screen_desc_used && NWFeasible.allow_one_screen_descend(metrics["edge_match"], r_cur_s, nw_cur_s)
                            screen_desc_used = true
                            @info "MetalSearch screen: NW $(nw_cur_s) misses states under crowded/mixed regime, allowing one downward probe"
                        else
                            # Task 115: Only skip strictly smaller NW; allow same-NW alt boundaries / mode switches to execute!
                            has_same_or_larger = any(j -> nws[j] >= nw_cur_s, (cand_pos + 1):length(nws))
                            if !has_same_or_larger
                                @info "MetalSearch screen: NW $(nw_cur_s) misses states, lower candidates skipped"
                                break
                            end
                        end
                    end
                catch err
                    last_err = err
                    err_msg = sprint(showerror, err)
                    bt_str = sprint(showerror, err, catch_backtrace())
                    @warn "Candidate failed" exception=(err, catch_backtrace())
                    push!(failed_candidates, Dict{String,Any}(
                        "candidate_id" => "$(phase_tag)-nw-$(nw_try)",
                        "phase" => phase_tag,
                        "num_wann" => nw_try,
                        "kmesh" => copy(mesh_p),
                        "outer_nb" => length(data_p.E[1]),
                        "parameters" => FewbandLib._extract_candidate_params(cfg_p),
                        "error_type" => string(typeof(err)),
                        "error_message" => err_msg,
                        "backtrace" => bt_str,
                        "candidate_dir" => single_direct ? nothing : joinpath("candidates", "$(phase_tag)-nw-$(nw_try)"),
                    ))
                    push!(get!(report, "warnings", String[]),
                          "Candidate $(phase_tag)-nw-$(nw_try) failed and was skipped: $err_msg")
                end
            end
            isempty(results) && !isnothing(last_err) && throw(last_err)
            return passed_any
        end

        # Concurrent batch runner for heterogeneous (cfg_i, nw_i) shell-set candidates (Phase 2a & 2d),
        # eliminating serial bottlenecks when screening 3-4 complete-shell PDWF sets on small cells.
        function _run_phase_batch!(phase_tag::String, cfg_nws::Vector{Tuple{Dict{String,Any},Int}}, data_p,
                                   mesh_p::Vector{Int}, pts_p, ref_p; auto_erfc::Bool=false,
                                   val_source::String=init_val_source, ref_ef2_p=ref_ef2, ref_full_p=ref_full,
                                   contracted::Bool=base_contract)
            isempty(cfg_nws) && return false
            passed_any = false
            last_err = nothing
            pts_ev, ref_ev, ref_ef2_ev, ref_full_ev = _offgrid_eval_slice(pts_p, ref_p, ref_ef2_p, ref_full_p, mesh_p, val_source)
            par = (length(cfg_nws) > 1 && is_dense_cell && k_worker_cap > 1 &&
                   get(opts, "parallel_candidates", true) != false)
            built = Vector{Any}(undef, length(cfg_nws))
            screen_desc_used = false
            dirs = [joinpath(out, "candidates", "$(phase_tag)-s$(idx)-nw-$(nw_i)") for (idx, (_, nw_i)) in enumerate(cfg_nws)]
            if par
                prev_blas_threads = BLAS.get_num_threads()
                BLAS.set_num_threads(1)
                try
                    tasks = [Threads.@spawn(try
                                 (construct(dirs[idx], pre, d, cfg_i, data_p, nw_i, mesh_p, pts_ev, ref_ev, eff_ef, hw;
                                            win, isspinful, opts, auto_erfc_mu=auto_erfc, true_ef=ef,
                                            ref_ef2=ref_ef2_ev, ref_full=ref_full_ev, screening=true), nothing)
                             catch err
                                 (nothing, err)
                             end) for (idx, (cfg_i, nw_i)) in enumerate(cfg_nws)]
                    for idx in eachindex(tasks)
                        built[idx] = fetch(tasks[idx])
                    end
                finally
                    BLAS.set_num_threads(prev_blas_threads)
                end
            end
            for (idx, (cfg_i, nw_i)) in enumerate(cfg_nws)
                dir_try = dirs[idx]
                try
                    metrics, _, used_data = if par
                        res, err_p = built[idx]
                        isnothing(err_p) || throw(err_p)
                        res
                    else
                        construct(dir_try, pre, d, cfg_i, data_p, nw_i, mesh_p, pts_ev, ref_ev, eff_ef, hw;
                                  win, isspinful, opts, auto_erfc_mu=auto_erfc, true_ef=ef,
                                  ref_ef2=ref_ef2_ev, ref_full=ref_full_ev, screening=true)
                    end
                    metrics["candidate_id"] = basename(dir_try)
                    metrics["phase"] = phase_tag
                    metrics["kmesh"] = copy(mesh_p)
                    metrics["outer_nb"] = length(data_p.E[1])
                    metrics["contracted_overlaps"] = contracted
                    metrics["validation_set_source"] = val_source
                    for bw in get(metrics, "budget_warnings", String[])
                        push!(get!(report, "warnings", String[]), "Candidate $(phase_tag)-s$(idx)-nw-$(nw_i): $bw")
                    end
                    push!(results, metrics)
                    push!(cand_ids, metrics["candidate_id"])
                    push!(cand_dirs, dir_try)
                    push!(cand_datas, used_data)
                    push!(cand_cfgs, cfg_i)
                    push!(cand_meshes, copy(mesh_p))
                    push!(cand_auto_erfc, auto_erfc)
                    push!(cand_nb_keep, length(data_p.E[1]))
                    push!(cand_contract, contracted)
                    _is_cont = !(something(get(metrics, "m_min_sv", 1.0), 1.0) < SUBSPACE_DISCONTINUITY_SV_MIN)
                    _ref_margin_ok = !startswith(phase_tag, "refined_kmesh") ||
                                     Float64(something(get(metrics, "target_rms_meV", Inf), Inf)) <= 0.85 * Float64(params["tolerance_meV"])
                    # task 47: metals stop on the user's tol with the edge-buffered counts (no 0.85 margin)
                    _pass_now = haskey(metrics, "edge_match") ? FewbandLib.EdgeMatch.metal_passed(metrics, Float64(params["tolerance_meV"])) :
                                (judge_quality(metrics, params)[1] == "passed" && _ref_margin_ok)
                    # task 50: metal Split pools have near-zero cross-k singular values by construction; for them
                    # the edge-buffered internal points decide and the continuity warning stays in the report
                    _metal_c = haskey(metrics, "edge_match")
                    if auto_esc && _pass_now && (_is_cont || _metal_c)
                        passed_any = true
                        par || break
                    end
                    # task 50 + task 53: top-down metal screen; allow one downward probe when upper end is crowded,
                    # both spurious and missing occur, or near-E_F defects appear (non-monotonicity observed on Al5)
                    if _metal_c && !par && phase_tag == "default" && metal_desc_screen[] &&
                       Int(metrics["edge_match"]["true_missing"]) > 0
                        nw_cur_s = Int(get(metrics, "num_wann", 0))
                        r_cur_s = try _nw_range_for(data_p, cfg_i) catch; nothing end
                        if !screen_desc_used && NWFeasible.allow_one_screen_descend(metrics["edge_match"], r_cur_s, nw_cur_s)
                            screen_desc_used = true
                            @info "MetalSearch screen: NW $(nw_cur_s) misses states under crowded/mixed regime, allowing one downward probe"
                        else
                            @info "MetalSearch screen: NW $(nw_cur_s) misses states, lower candidates skipped"
                            break
                        end
                    end
                catch err
                    last_err = err
                    err_msg = sprint(showerror, err)
                    bt_str = sprint(showerror, err, catch_backtrace())
                    @warn "Candidate failed" exception=(err, catch_backtrace())
                    push!(failed_candidates, Dict{String,Any}(
                        "candidate_id" => "$(phase_tag)-s$(idx)-nw-$(nw_i)",
                        "phase" => phase_tag,
                        "num_wann" => nw_i,
                        "kmesh" => copy(mesh_p),
                        "outer_nb" => length(data_p.E[1]),
                        "parameters" => FewbandLib._extract_candidate_params(cfg_i),
                        "error_type" => string(typeof(err)),
                        "error_message" => err_msg,
                        "backtrace" => bt_str,
                        "candidate_dir" => joinpath("candidates", "$(phase_tag)-s$(idx)-nw-$(nw_i)"),
                    ))
                    push!(get!(report, "warnings", String[]),
                          "Candidate $(phase_tag)-nw-$(nw_i) failed and was skipped: $err_msg")
                end
            end
            isempty(results) && !isnothing(last_err) && throw(last_err)
            return passed_any
        end

        # Phase 2a as a callable so 3D cells can run it before the default SCDM scan.
        function _phase2a_pdwf!()
            # Phase 2a: Complete-shell S-orthogonal PDWF (small/medium spinless, collinear, or non-collinear magnetic cells)
            if is_dense_cell && !is_soc_trs
              # With exact overlaps the full outer window (no ill-conditioned-virtual cut) is trustworthy and is what
              # transition metals need for an spd model (Fe_up 1.7 meV, nw = 18), while W prefers the cut window
              # (nw = 9: 3.8 meV cut vs 23.7 meV full). Run PDWF on both and let the selection set decide.
              pd_variants = Tuple{String,Any}[("", data)]
              if get(cfg, "overlap_mode", "midpoint") == "exact_pao" && !isnothing(data_pre_virt) &&
                 length(data_pre_virt.E[1]) > length(data.E[1]) && get(opts, "pdwf_full_window", true) != false
                  push!(pd_variants, ("_full", data_pre_virt))
              end
              for (vtag, data_v) in pd_variants
                nb_v = length(data_v.E[1])
                    tgt_ids_k = !isnothing(win) ?
                        [findall(x -> win[1] <= x <= win[2], e) for e in data_v.E] :
                        cfg["target_local_ids"]
                    n_below_pd = isnothing(win) ? nf : maximum(e -> count(<=(win[2]), e), data_v.E)
                    tol_pd = Float64(params["tolerance_meV"])
                    pd_min_nw = max(nf, min(n_below_pd, nb_v - 2))
                    pd_max_nw = tol_pd <= 1.5 ?
                        min(nb_v, max(n_below_pd + 16, 3 * nf + 10, isspinful ? 48 : 26)) :
                        min(nb_v, max(n_below_pd + 8, 2 * nf + 6, isspinful ? 36 : 18))
                    pd_max_sets = tol_pd <= 1.5 ? 6 : 4
                    pdwf_sets = select_pdwf_projector_sets(
                        pre, d.counts, data_v.E, data_v.C, data_v.S, tgt_ids_k;
                        min_nw=pd_min_nw, max_nw=pd_max_nw, max_sets=pd_max_sets, spinful=isspinful)
                    if !isempty(pdwf_sets)
                        push!(phases_run, "recovery_pdwf" * vtag)
                        pd_batch = Tuple{Dict{String,Any},Int}[]   # shell sets run concurrently (upstream batch runner)
                        for proj_ids in pdwf_sets
                            nw_p = length(proj_ids)
                            cfg_pd = deepcopy(cfg)
                            cfg_pd["init_method"] = "pdwf"
                            cfg_pd["scdm_frozen"] = false
                            cfg_pd["pdwf_projector_ids"] = proj_ids
                            # Freeze all bands <= win[2] whenever nw_p > n_below_pd and valence bands lie below win[1]
                            # (prevents lower valence states from drifting up into the target window as ghosts on both
                            # sparse-frozen oxides like CaO and near-Ef metal windows like Fe_up [-2,+2]).
                            has_below_win = !isnothing(win) && (minimum(first.(data_v.E)) < win[1] - 0.5)
                            froz_ids_pd = (!isnothing(win) && nw_p > n_below_pd && (sparse_frozen || has_below_win)) ?
                                [findall(x -> x <= win[2], e) for e in data_v.E] : tgt_ids_k
                            cfg_pd["pdwf_mandatory_frozen_ids"] = froz_ids_pd
                            cfg_pd["pdwf_pmax"] = 0.90
                            cfg_pd["pdwf_pmin"] = 0.01
                            cfg_pd["pdwf_froz_max_eV"] = minimum(first.(data_v.E)) - 1.0
                            cfg_pd["subspace_opt_mode"] = (nw_p < nb_v) ? "damped_smv" : "none"
                            cfg_pd["subspace_opt_alpha"] = 0.5
                            cfg_pd["subspace_opt_lambda"] = 0.0
                            cfg_pd["subspace_opt_prox"] = 0.0
                            cfg_pd["subspace_opt_iters"] = 300
                            cfg_pd["subspace_opt_seconds"] = 300.0
                            cfg_pd["use_MLWF"] = true
                            cfg_pd["mlwf_optimizer"] = get(opts, "mlwf_optimizer", "lbfgs")
                            cfg_pd["mlwf_iterations"] = 400
                            cfg_pd["mlwf_seconds"] = 300.0
                            push!(pd_batch, (cfg_pd, nw_p))
                        end
                        passed = _run_phase_batch!("recovery_pdwf" * vtag, pd_batch, data_v, mesh, points, ref;
                                                   auto_erfc=false, val_source=init_val_source)
                    end

                    # Phase 2a-bis: PDWF-seeded joint manifold refinement on the best PDWF shell set
                    # Skip if we already have a clean 0-ghost candidate within 2.5x tolerance (ready for Phase 3 k-mesh refine)
                    best_2a = choose_candidate(results)
                    strong_2a = !isnothing(best_2a) &&
                        ghost_count(best_2a) == 0 &&
                        something(get(best_2a, "target_rms_meV", Inf), Inf) <= 2.5 * params["tolerance_meV"]
                    pd_only_chk = [r for r in results if get(r, "phase", "") == "recovery_pdwf" * vtag]
                    pd_best_chk = choose_candidate(pd_only_chk)
                    pd_viable = !isnothing(pd_best_chk) && ghost_count(pd_best_chk) <= 4 &&
                                something(get(pd_best_chk, "target_rms_meV", Inf), Inf) <= 30.0
                    if !passed && !strong_2a && pd_viable
                        pd_only = pd_only_chk
                        pd_win = choose_candidate(pd_only)
                        if !isnothing(pd_win)
                            pd_idx = something(findfirst(r -> r === pd_win, results), 1)
                            cfg_pdj = deepcopy(cand_cfgs[pd_idx])
                            cfg_pdj["init_method"] = "pdwf_seed"
                            cfg_pdj["scdm_frozen"] = true
                            cfg_pdj["subspace_opt_mode"] = sparse_frozen ? "joint_manifold" : "split_joint_manifold"
                            cfg_pdj["pre_joint_smv"] = true
                            cfg_pdj["subspace_opt_iters"] = 300
                            cfg_pdj["subspace_opt_seconds"] = 300.0
                            cfg_pdj["subspace_opt_post_mlwf_iters"] = 250
                            cfg_pdj["subspace_opt_post_mlwf_seconds"] = 300.0
                            push!(phases_run, "recovery_pdwf_joint" * vtag)
                            passed = _run_phase!("recovery_pdwf_joint" * vtag, cfg_pdj, data_v, Int[Int(pd_win["num_wann"])],
                                                 mesh, points, ref; auto_erfc=false, val_source=init_val_source)
                        end
                    end
                passed && break
              end
            end

            return passed
        end

        # 3D, nonmagnetic-collinear-or-spinless small cells: PDWF wins far more often than the default SCDM scan
        # (e.g. Fe, W, CaO, InP, AsB), so try it first and skip the scan when it already passes.
        p_axes_1 = report["input_validation"]["periodic_axes"]
        passed = false
        pdwf_done = false
        if can_auto_recover && is_dense_cell && !is_soc_trs && count(p_axes_phys) == 3 && get(opts, "pdwf_first", true) != false
            try
                passed = _phase2a_pdwf!()
            catch err
                push!(get!(report, "warnings", String[]), "PDWF-first skipped due to error: $(sprint(showerror, err))")
            end
            pdwf_done = true
        end

        # Phase 1: default automated strategy (fast screening budgets on multi-candidate scans,
        # followed by Stage 2 warm-started full polish on ONLY the promising Stage 1 winner)
        cfg_p1 = cfg
        use_fast_screen = (!is_soc_trs && can_auto_recover &&
                           !haskey(opts, "subspace_opt_iters") && !haskey(opts, "subspace_opt_seconds") &&
                           !haskey(opts, "mlwf_iterations") && !haskey(opts, "mlwf_seconds"))
        used_fast_screen = false
        if use_fast_screen && length(candidates) > 1
            used_fast_screen = true
            cfg_p1 = deepcopy(cfg)
            cfg_p1["subspace_opt_iters"] = min(Int(get(cfg_p1, "subspace_opt_iters", 120)), 120)
            cfg_p1["subspace_opt_seconds"] = min(Float64(get(cfg_p1, "subspace_opt_seconds", 60.0)), 60.0)
            cfg_p1["subspace_opt_post_mlwf_iters"] = min(Int(get(cfg_p1, "subspace_opt_post_mlwf_iters", 120)), 120)
            cfg_p1["subspace_opt_post_mlwf_seconds"] = min(Float64(get(cfg_p1, "subspace_opt_post_mlwf_seconds", 45.0)), 45.0)
            if get(cfg_p1, "use_MLWF", false)
                cfg_p1["mlwf_iterations"] = min(Int(get(cfg_p1, "mlwf_iterations", 200)), 200)
                cfg_p1["mlwf_seconds"] = min(Float64(get(cfg_p1, "mlwf_seconds", 60.0)), 60.0)
            end
        end
        if passed
            filter!(!=("default"), phases_run)
        else
            passed = _run_phase!("default", cfg_p1, data, candidates, mesh, points, ref;
                                 auto_erfc=sparse_frozen, val_source=init_val_source)
        end

        # Phase 2 & 3: DiagnosticRouter-driven closed-loop controller
        # Diagnoses orthogonal failure cause via DiagnosticRouter.diagnose_failure and executes
        # ONLY the targeted recovery action, tracking progress (RMS, missing, ghosts) and switching
        # strategy cleanly after two consecutive no-gain rounds of the same action family.
        p_axes_ref = report["input_validation"]["periodic_axes"]
        refine_seeds = Int[]
        diagnostic_trace = Dict{String,Any}[]
        function _cand_hr_edges(idx::Int, m_cur::Vector{Int})
            if 1 <= idx <= length(results) && haskey(results[idx], "hr_edge_meV")
                ev = results[idx]["hr_edge_meV"]
                ev isa AbstractVector && length(ev) == 3 && return Float64.(ev)
            end
            cdir = cand_dirs[idx]
            hp = isfile(joinpath(cdir, "wannier90_hr.dat")) ? joinpath(cdir, "wannier90_hr.dat") : joinpath(cdir, "wannier_hr.dat")
            return isfile(hp) ? DiagnosticRouter.axis_hr_edge_meV(hp, nothing, m_cur, p_axes_ref) : zeros(Float64, 3)
        end
        _metric_missing(res) = isnothing(res) ? typemax(Int) :
            (haskey(res, "edge_match") ? Int(res["edge_match"]["true_missing"]) : Int(something(get(res, "unmatched_targets", get(res, "missing_count", 0)), 0)))
        _metric_ghosts(res) = isnothing(res) ? typemax(Int) :
            (haskey(res, "edge_match") ? Int(res["edge_match"]["true_spurious"]) : Int(something(get(res, "spurious_count", ghost_count(res)), 0)))
        function _is_opt_converged(res)
            isnothing(res) && return false
            st = get(res, "convergence_stages", Dict())
            sub_ok = get(get(st, "subspace_opt", Dict()), "converged", false) === true ||
                     get(get(st, "subspace_opt", Dict()), "performed", false) === false
            ml_ok = get(get(st, "pre_mlwf", Dict()), "converged", false) === true ||
                    get(get(st, "post_mlwf", Dict()), "converged", false) === true
            return sub_ok && ml_ok
        end
        function _ao_brackets_data(data_chk, mesh_chk::Vector{Int})
            isnothing(win) && return true
            length(data_chk.E[1]) >= d.n && return true
            trs_chk = !isspinful && job.is_real_hs(d.H, d.S)
            return all(1:length(data_chk.E)) do ik
                e = data_chk.E[ik]
                k = data_chk.ks[:, ik]
                first(e) <= win[1] && last(e) >= win[2] && return true
                try
                    WindowBracket.brackets_window(
                        e, win[1], win[2], d.n, eff_ef,
                        shift -> job.cached_inertia(directory, k, shift; trs=trs_chk) do
                            use_r = trs_chk && job._nf_is_trim_k(k)
                            H_i = use_r ? job.bloch_sparse_real(d.H, k) : job.bloch_sparse(d.H, k)
                            S_i = use_r ? job.bloch_sparse_real(d.S, k) : job.bloch_sparse(d.S, k)
                            occupied_below(H_i, S_i, shift; fp32=use_fp32_prec)
                        end,
                    )
                catch
                    true
                end
            end
        end
        function _recompute_target_ids!(cfg_tgt::Dict{String,Any}, data_tgt)
            if isnothing(hw) && haskey(cfg_tgt, "selection")
                b_sel = cfg_tgt["selection"]["bands"]
                if length(data_tgt.E[1]) < d.n
                    trs_t = !isspinful && job.is_real_hs(d.H, d.S)
                    below_t = [job.cached_inertia(directory, data_tgt.ks[:, ik], ef; trs=trs_t) do
                        use_real_ir = trs_t && job._nf_is_trim_k(data_tgt.ks[:, ik])
                        H_ir = use_real_ir ? job.bloch_sparse_real(d.H, data_tgt.ks[:, ik]) : job.bloch_sparse(d.H, data_tgt.ks[:, ik])
                        S_ir = use_real_ir ? job.bloch_sparse_real(d.S, data_tgt.ks[:, ik]) : job.bloch_sparse(d.S, data_tgt.ks[:, ik])
                        occupied_below(H_ir, S_ir, ef; fp32=use_fp32_prec)
                    end for ik in 1:size(data_tgt.ks, 2)]
                    offs_t = below_t .- [count(<(ef), e) for e in data_tgt.E]
                    cfg_tgt["target_local_ids"] = [collect(b_sel .- off) for off in offs_t]
                else
                    cfg_tgt["target_local_ids"] = [collect(b_sel .- semicore_dropped) for _ in 1:size(data_tgt.ks, 2)]
                end
            end
        end

        cur_data = data
        cur_cfg = deepcopy(cfg)
        cur_mesh = copy(mesh)
        cur_contract = base_contract
        cur_nb_keep = length(data.E[1])

        if used_fast_screen && !passed && !isempty(results)
            best_p1 = choose_candidate(results)
            if !isnothing(best_p1) && !_is_opt_converged(best_p1) &&
               _metric_missing(best_p1) == 0 && _metric_ghosts(best_p1) <= 2 &&
               Float64(something(get(best_p1, "target_rms_meV", Inf), Inf)) <= max(3.0 * Float64(params["tolerance_meV"]), 6.0)
                bidx_p1 = something(findfirst(r -> r === best_p1, results), 1)
                if maximum(_cand_hr_edges(bidx_p1, mesh)) <= max(10.0 * Float64(params["tolerance_meV"]), 10.0)
                    cfg_s2 = _restore_full_budget!(deepcopy(cand_cfgs[bidx_p1]), opts)
                    u_ws_s2 = joinpath(cand_dirs[bidx_p1], "U_optimized.h5")
                    isfile(u_ws_s2) && (cfg_s2["warm_start_U_path"] = u_ws_s2)
                    push!(phases_run, "default_stage2_polish")
                    passed = _run_phase!("default_stage2_polish", cfg_s2, cand_datas[bidx_p1], Int[Int(best_p1["num_wann"])],
                                         cand_meshes[bidx_p1], points, ref;
                                         auto_erfc=cand_auto_erfc[bidx_p1], val_source=init_val_source,
                                         contracted=cand_contract[bidx_p1])
                end
            end
        end

        function _expand_ao_outer_nb!(nb_new::Int, mesh_exp::Vector{Int};
                                      req_lo::Union{Nothing,Int}=nothing, req_hi::Union{Nothing,Int}=nothing)
            cur_cfg["kmesh"] = copy(mesh_exp)
            cur_cfg["num_band"] = nb_new
            params["num_band"] = nb_new
            sources["num_band"] = "diagnostic_router_nb_expand"
            if eff_prec in (:fp32_ir, :fp32_ir_gmres) && backend == "sparse_interior"
                ds_sym = resolve_direct_solver(opts)
                directory = _run_mixed_precision_into_cache!(d, cur_cfg, eff_ef, nb_new, Int.(mesh_exp), directory, trs, eff_prec, out, sp_info; direct_solver=ds_sym)
                cur_cfg["eigen_cache_dir"] = directory
                isnothing(ephemeral_cache_dir) && (report["cache"] = directory)
            end
            _ov_prev_s = (!isnothing(cur_data) && hasproperty(cur_data, :overlap_seconds)) ? Float64(cur_data.overlap_seconds) : 60.0
            inc_exp = IncrementalNBExpand.expand_spectrum_incremental!(
                cur_data, cur_cfg, d, pre, nb_new, mesh_exp;
                job_mod=job, kmesh_mod=kmesh, inc_ov_mod=IncrementalOverlap, nw_feas_mod=NWFeasible,
                eff_ef=eff_ef, trs=trs, directory=directory, win=win, req_lo=req_lo, req_hi=req_hi,
                t_full_ov_s=_ov_prev_s,
            )
            data_exp = inc_exp.data
            be_used = String(get(inc_exp, :overlap_backend_used, inc_exp.incremental_used ? :incremental : :full_vectorized))
            cov_flag = Bool(get(inc_exp, :covered_requested, false))
            @info "IncrementalNBExpand (Task 121): backend=$(be_used) covered=$(cov_flag) solve=$(round(inc_exp.solve_s; digits=1))s ov=$(round(inc_exp.overlap_s; digits=1))s unchanged=$(inc_exp.n_unchanged) rot=$(inc_exp.n_rotated)"
            report["incremental_nb_expand"] = Dict{String,Any}(
                "used"=>inc_exp.incremental_used, "backend"=>be_used,
                "covered_requested"=>cov_flag,
                "width"=>get(inc_exp, :width, length(data_exp.E[1])),
                "solve_s"=>round(inc_exp.solve_s; digits=2), "overlap_s"=>round(inc_exp.overlap_s; digits=2),
                "n_unchanged"=>inc_exp.n_unchanged, "n_rotated"=>inc_exp.n_rotated,
                "n_recomputed"=>inc_exp.n_recomputed,
            )
            semicore_dropped = 0
            if cur_contract
                data_exp, _, _, _ = _contract_overlaps(data_exp; apply=true)
            end
            cur_cfg["num_band"] = length(data_exp.E[1])
            _recompute_target_ids!(cur_cfg, data_exp)
            cur_data = data_exp
            cur_nb_keep = length(data_exp.E[1])
            return data_exp
        end

        # Pre-compute Phase 2d multi-cut candidates via natural virtual-band norm-cliff detection
        alt_cuts = Tuple{String,Int,Bool}[]
        can_multicut = (!isnothing(data_pre_virt) && is_dense_cell && d.n <= 256 && !is_soc_trs &&
                        !haskey(opts, "num_band") && !haskey(opts, "virtual_norm2_threshold"))
        if can_multicut
            nb_pv = length(data.E[1])
            win_hi_pv = !isnothing(win) ? win[2] : maximum(maximum(e[v]) for (e, v) in zip(data_pre_virt.E, cfg["target_local_ids"]))
            min_keep_pv = max(nf + 2, 6)
            append!(alt_cuts, _propose_norm_cliff_cuts(data_pre_virt.E, data_pre_virt.C, win_hi_pv, nb_pv, min_keep_pv; spinful=is_soc_trs))
            if ov_max_sv > 1.05 && !base_contract
                push!(alt_cuts, ("contracted", nb_pv, true))
            end
        end

        function _step_smv_joint!(d_step, cfg_step::Dict{String,Any}, m_step::Vector{Int}, c_step::Bool)
            n_res0 = length(results)
            best_smv = choose_candidate(results)
            best_nw_1 = isnothing(best_smv) ? first(candidates) : Int(best_smv["num_wann"])
            nb_cur = length(d_step.E[1])
            n_below_rec = isnothing(win) ? nf : maximum(e -> count(<=(win[2]), e), d_step.E)
            hi_cap_nw = if !is_dense_cell && nf <= 6 && nb_cur >= 40
                min(max(best_nw_1 + 8, 3 * nf), nb_cur - 2)
            elseif nf <= 6 && nb_cur >= 24
                min(max(best_nw_1 + 8, 3 * nf), nb_cur - 2)
            else
                clamp(max(n_below_rec, nf) + 4, nf, nb_cur)
            end
            rec_nws = unique(filter(w -> nf <= w <= nb_cur && w < nb_cur, Int[
                best_nw_1,
                hi_cap_nw,
                clamp(max(n_below_rec, nf) + 2, nf, nb_cur),
            ]))
            isempty(rec_nws) && (rec_nws = [clamp(best_nw_1, nf, nb_cur)])
            rec_nws = rec_nws[1:min(2, length(rec_nws))]

                    n_smv_res0 = length(results)
                    if is_dense_cell
                        cfg_smv = deepcopy(cfg_step)
                        cfg_smv["scdm_entanglement"] = "erfc"
                        cfg_smv["scdm_allow_rank_deficient_init"] = true
                        cfg_smv["subspace_opt_mode"] = "damped_smv"
                        cfg_smv["subspace_opt_alpha"] = 0.5
                        cfg_smv["subspace_opt_lambda"] = 0.0
                        cfg_smv["subspace_opt_prox"] = 0.0
                        cfg_smv["subspace_opt_iters"] = 200
                        cfg_smv["subspace_opt_seconds"] = 120.0
                        cfg_smv["use_MLWF"] = true
                        cfg_smv["mlwf_iterations"] = 250
                        cfg_smv["mlwf_seconds"] = 120.0
                        push!(phases_run, "recovery_smv")
                        passed = _run_phase!("recovery_smv", cfg_smv, d_step, rec_nws, m_step, points, ref;
                                             auto_erfc=true, val_source=init_val_source, contracted=c_step)
                    end

                    # Phase 2c: SMV-warmstarted joint/split_joint manifold (uses lbfgs & high capacity for medium/large supercells)
                    best_pre_2c = choose_candidate(results)
                    discont_2c = !isnothing(best_pre_2c) && something(get(best_pre_2c, "m_min_sv", 1.0), 1.0) < SUBSPACE_DISCONTINUITY_SV_MIN
                    smv_no_gain = is_dense_cell && kmesh_refine_count > 0 && length(results) > n_smv_res0 &&
                                  !isnothing(best_smv) && (best_pre_2c === best_smv)
                    if !passed && !discont_2c && !smv_no_gain
                        best_2 = best_pre_2c
                        best_nw_2 = isnothing(best_2) ? best_nw_1 : Int(best_2["num_wann"])
                        jm_nws = unique(filter(w -> nf <= w <= nb_cur && w < nb_cur, Int[hi_cap_nw, best_nw_2]))
                        isempty(jm_nws) && (jm_nws = [clamp(best_nw_2, nf, nb_cur)])
                        jm_nws = jm_nws[1:min(2, length(jm_nws))]
                        cfg_jm = deepcopy(cfg_step)
                        if is_dense_cell
                            cfg_jm["scdm_entanglement"] = "erfc"
                            cfg_jm["pre_joint_smv"] = true
                            cfg_jm["subspace_opt_optimizer"] = "lbfgs"
                            cfg_jm["subspace_opt_iters"] = 200
                            cfg_jm["subspace_opt_seconds"] = 120.0
                            cfg_jm["subspace_opt_post_mlwf_iters"] = 150
                            cfg_jm["subspace_opt_post_mlwf_seconds"] = 60.0
                        else
                            cfg_jm["subspace_opt_optimizer"] = "lbfgs"
                            cfg_jm["subspace_opt_iters"] = 200
                            cfg_jm["subspace_opt_seconds"] = 120.0
                            cfg_jm["subspace_opt_post_mlwf_iters"] = 150
                            cfg_jm["subspace_opt_post_mlwf_seconds"] = 60.0
                        end
                        cfg_jm["scdm_allow_rank_deficient_init"] = true
                        cfg_jm["subspace_opt_mode"] = sparse_frozen ? "joint_manifold" : "split_joint_manifold"
                        push!(phases_run, "recovery_joint")
                        passed = _run_phase!("recovery_joint", cfg_jm, d_step, jm_nws, m_step, points, ref;
                                             auto_erfc=is_dense_cell, val_source=init_val_source, contracted=c_step)
                    end
            return length(results) > n_res0
        end

        nw_esc_round = 0
        did_nb_exp_esc = false
        function _step_nw_escalate!(esc_in, can_exp_nb_cur::Bool)
            n_res0 = length(results)
            esc = esc_in
            metal_rng = hasproperty(esc, :range)
            if esc.needs_nb_expand && !did_nb_exp_esc && can_exp_nb_cur && (!metal_rng || isempty(esc.candidates))
                nb_cap_2g = is_dense_cell ? d.n : (d.n - 2)
                _r_esc = metal_rng ? esc.range : _nw_range_for(cur_data, cur_cfg)
                nb_new_2g = if !isnothing(_r_esc) && _r_esc.ok && hasproperty(_r_esc, :offsets) && !isnothing(_r_esc.offsets)
                    _trs_e = trs ? NBCacheRange.trs_group_ids(cur_data.ks; trs=true) : nothing
                    _idir_e = get(cur_cfg, "inertia_cache_dir", directory)
                    _infn_e = (ik, sh) -> job.cached_inertia(() -> occupied_below(job.bloch_sparse(d.H, Float64.(view(cur_data.ks, :, ik))), job.bloch_sparse(d.S, Float64.(view(cur_data.ks, :, ik))), sh), _idir_e, Float64.(view(cur_data.ks, :, ik)), sh; trs=trs)
                    _dp_e = IncrementalNBExpand.plan_nb_expansion_from_demand(
                        AdaptiveNBCoverage, cur_data.E, Int.(_r_esc.offsets),
                        max(1, Int(_r_esc.A) - 8), min(d.n, Int(_r_esc.D) + 8), eff_ef;
                        trs_keys=_trs_e, inertia_fn_by_k=_infn_e, nb_cap=nb_cap_2g)
                    clamp(max(_dp_e.nb_new, metal_rng ? Int(esc.nb_needed) : 0), length(cur_data.E[1]), nb_cap_2g)
                elseif metal_rng
                    clamp(esc.nb_needed, length(cur_data.E[1]), nb_cap_2g)
                else
                    clamp(max(length(cur_data.E[1]) + 24, Int(esc.desired_nw) + 16), length(cur_data.E[1]), nb_cap_2g)
                end
                if nb_new_2g > length(cur_data.E[1])
                    did_nb_exp_esc = true
                    @info "DiagnosticRouter expanding outer num_band $(length(cur_data.E[1])) -> $(nb_new_2g) for desired N_W=$(esc.desired_nw)"
                    _expand_ao_outer_nb!(nb_new_2g, cur_mesh)
                    n_span_2g = isnothing(win) ? nf : max(nf, maximum(e -> count(<=(win[2]), e), cur_data.E) - minimum(e -> count(<(win[1]), e), cur_data.E))
                    tested_2g = Int[Int(r["num_wann"]) for r in results if haskey(r, "num_wann") && get(r, "kmesh", mesh) == cur_mesh]
                    rng_2g = metal_rng ? _nw_range_for(cur_data, cur_cfg) : nothing
                    esc = (!isnothing(rng_2g) && rng_2g.ok) ?
                        NWFeasible.metal_escalation(tested_2g, rng_2g; nb=length(cur_data.E[1]), spinful=is_soc_trs) :
                        DiagnosticRouter.propose_nw_escalation(
                        tested_2g, nf, n_span_2g, length(cur_data.E[1]);
                        is_metal=is_3d_entangled_metal, spinful=is_soc_trs, max_steps=2,
                    )
                end
            end
            isempty(esc.candidates) && return false
            cfg_esc = deepcopy(cur_cfg)
            cfg_esc["scdm_allow_rank_deficient_init"] = true
            cfg_esc["scdm_entanglement"] = "erfc"
            if Bool(get(cfg_esc, "scdm_frozen", true))
                cfg_esc["subspace_opt_mode"] = get(cfg, "subspace_opt_mode", "split_joint_manifold")
                cfg_esc["subspace_opt_optimizer"] = get(cfg, "subspace_opt_optimizer", "cg")
            else
                cfg_esc["subspace_opt_mode"] = sparse_frozen ? "joint_manifold" : "split_joint_manifold"
                cfg_esc["subspace_opt_optimizer"] = "lbfgs"
                cfg_esc["pre_joint_smv"] = true
            end
            if !isnothing(win) && is_3d_entangled_metal && !haskey(opts, "subspace_opt_mode")
                # Task 115: Preserve existing candidate mode instead of forcibly resetting to Split
                cfg_esc["subspace_opt_mode"] = get(cur_cfg, "subspace_opt_mode", get(cfg, "subspace_opt_mode", "split_joint_manifold"))
                cfg_esc["subspace_opt_optimizer"] = get(cur_cfg, "subspace_opt_optimizer", get(cfg, "subspace_opt_optimizer", "cg"))
                cfg_esc["subspace_opt_mode"] == "joint_manifold" && delete!(cfg_esc, "subspace_opt_split_explicit_bmin")
            end
            if is_dense_cell
                cfg_esc["subspace_opt_iters"] = 400
                cfg_esc["subspace_opt_seconds"] = 300.0
                cfg_esc["subspace_opt_post_mlwf_iters"] = 250
                cfg_esc["subspace_opt_post_mlwf_seconds"] = 300.0
            else
                cfg_esc["subspace_opt_iters"] = is_3d_entangled_metal ? 500 : 1500
                cfg_esc["subspace_opt_seconds"] = is_3d_entangled_metal ? 60.0 : (lu_mem_gb >= 0.5 ? 360.0 : 240.0)
                cfg_esc["subspace_opt_post_mlwf_iters"] = is_3d_entangled_metal ? 400 : 500
                cfg_esc["subspace_opt_post_mlwf_seconds"] = is_3d_entangled_metal ? 45.0 : 120.0
            end
            nw_esc_round += 1
            etag_2g = "recovery_nw_esc_$(nw_esc_round)"
            push!(phases_run, etag_2g)
            passed = _run_phase!(etag_2g, cfg_esc, cur_data, esc.candidates, cur_mesh, points, ref;
                                 auto_erfc=true, val_source=init_val_source, contracted=cur_contract)
            return length(results) > n_res0
        end

        function _step_multicut!()
            isempty(alt_cuts) && return false
            n_res0 = length(results)
            best_nw_mc = (b = choose_candidate(results); isnothing(b) ? first(candidates) : Int(b["num_wann"]))
            if true
                best_nw_1 = best_nw_mc
                for (cut_label, nb_alt, do_contract) in alt_cuts
                        passed && break
                        d_alt = _slice_prepared_take_first(data_pre_virt, nb_alt)
                        d_alt, _, _, _ = _contract_overlaps(d_alt; apply=do_contract)
                        tgt_alt = !isnothing(win) ?
                            [findall(x -> win[1] <= x <= win[2], e) for e in d_alt.E] :
                            cfg["target_local_ids"]
                        n_below_alt = isnothing(win) ? nf : maximum(e -> count(<=(win[2]), e), d_alt.E)
                        tol_alt = Float64(params["tolerance_meV"])
                        pd_min_a = max(nf, min(n_below_alt, nb_alt - 2))
                        pd_max_a = tol_alt <= 1.5 ?
                            min(nb_alt - 1, max(n_below_alt + 18, 3 * nf + 10, isspinful ? 48 : 26)) :
                            min(nb_alt - 1, max(n_below_alt + 12, 2 * nf + 6, isspinful ? 36 : 18))
                        pd_sets_a = select_pdwf_projector_sets(
                            pre, d.counts, d_alt.E, d_alt.C, d_alt.S, tgt_alt;
                            min_nw=pd_min_a, max_nw=max(pd_min_a, pd_max_a), max_sets=(tol_alt <= 1.5 ? 5 : 3), spinful=isspinful)
                        ptag_a = "recovery_multicut_$(cut_label)_nb$(nb_alt)"
                        push!(phases_run, ptag_a)
                        has_below_alt = !isnothing(win) && (minimum(first.(d_alt.E)) < win[1] - 0.5)
                        mc_batch = Tuple{Dict{String,Any},Int}[]
                        for proj_ids in pd_sets_a
                            nw_a = length(proj_ids)
                            nw_a <= nb_alt || continue
                            cfg_a = deepcopy(cfg)
                            cfg_a["num_band"] = nb_alt
                            cfg_a["init_method"] = "pdwf"
                            cfg_a["scdm_frozen"] = false
                            cfg_a["pdwf_projector_ids"] = proj_ids
                            froz_a = (!isnothing(win) && nw_a > n_below_alt && (sparse_frozen || has_below_alt)) ?
                                [findall(x -> x <= win[2], e) for e in d_alt.E] : tgt_alt
                            cfg_a["pdwf_mandatory_frozen_ids"] = froz_a
                            cfg_a["pdwf_pmax"] = 0.90
                            cfg_a["pdwf_pmin"] = 0.01
                            cfg_a["pdwf_froz_max_eV"] = minimum(first.(d_alt.E)) - 1.0
                            cfg_a["subspace_opt_mode"] = (nw_a < nb_alt) ? "damped_smv" : "none"
                            cfg_a["subspace_opt_alpha"] = 0.5
                            cfg_a["subspace_opt_lambda"] = 0.0
                            cfg_a["subspace_opt_prox"] = 0.0
                            cfg_a["subspace_opt_iters"] = 300
                            cfg_a["subspace_opt_seconds"] = 300.0
                            cfg_a["use_MLWF"] = true
                            cfg_a["mlwf_optimizer"] = get(opts, "mlwf_optimizer", "lbfgs")
                            cfg_a["mlwf_iterations"] = 400
                            cfg_a["mlwf_seconds"] = 300.0
                            push!(mc_batch, (cfg_a, nw_a))
                        end
                        passed = _run_phase_batch!(ptag_a, mc_batch, d_alt, mesh, points, ref;
                                                   auto_erfc=false, val_source=init_val_source, contracted=do_contract)
                        # Also run PDWF-seeded joint manifold on the best PDWF shell candidate AND (if distinct)
                        # the largest shell set < nb_alt for this cut (e.g. recovers Fe_up nb=20/nw=18 -> 11.7 meV/1g -> 2.41 meV/0g)
                        if !passed
                            pd_cut = [r for r in results if get(r, "phase", "") == ptag_a && Int(r["num_wann"]) < nb_alt]
                            pd_cut_targets = Dict{String,Any}[]
                            pd_cut_win = choose_candidate(pd_cut)
                            isnothing(pd_cut_win) || push!(pd_cut_targets, pd_cut_win)
                            if !isempty(pd_cut)
                                pd_cut_max = argmax(r -> Int(r["num_wann"]), pd_cut)
                                if isnothing(pd_cut_win) || Int(pd_cut_max["num_wann"]) != Int(pd_cut_win["num_wann"])
                                    push!(pd_cut_targets, pd_cut_max)
                                end
                            end
                            for pd_t in pd_cut_targets
                                passed && break
                                pd_c_idx = something(findfirst(r -> r === pd_t, results), 1)
                                cfg_pj = deepcopy(cand_cfgs[pd_c_idx])
                                cfg_pj["init_method"] = "pdwf_seed"
                                cfg_pj["scdm_frozen"] = true
                                cfg_pj["subspace_opt_mode"] = sparse_frozen ? "joint_manifold" : "split_joint_manifold"
                                cfg_pj["pre_joint_smv"] = true
                                cfg_pj["subspace_opt_iters"] = 350
                                cfg_pj["subspace_opt_seconds"] = 300.0
                                cfg_pj["subspace_opt_post_mlwf_iters"] = 250
                                cfg_pj["subspace_opt_post_mlwf_seconds"] = 300.0
                                pj_tag = ptag_a * "_joint"
                                pj_tag in phases_run || push!(phases_run, pj_tag)
                                passed = _run_phase!(pj_tag, cfg_pj, d_alt, Int[Int(pd_t["num_wann"])],
                                                     mesh, points, ref; auto_erfc=false, val_source=init_val_source, contracted=do_contract)
                            end
                        end
                        # Also test 1 Vitale erfc-SMV candidate at the best nw for this cut (e.g. Fe_up nw=14)
                        if !passed && nb_alt > max(nf, n_below_alt)
                            nw_smv_a = clamp(max(n_below_alt + 2, best_nw_1), nf, nb_alt - 1)
                            cfg_sa = deepcopy(cfg)
                            cfg_sa["num_band"] = nb_alt
                            cfg_sa["scdm_entanglement"] = "erfc"
                            cfg_sa["scdm_allow_rank_deficient_init"] = true
                            cfg_sa["subspace_opt_mode"] = "damped_smv"
                            cfg_sa["subspace_opt_alpha"] = 0.5
                            cfg_sa["subspace_opt_lambda"] = 0.0
                            cfg_sa["subspace_opt_prox"] = 0.0
                            cfg_sa["subspace_opt_iters"] = 350
                            cfg_sa["subspace_opt_seconds"] = 300.0
                            cfg_sa["use_MLWF"] = true
                            cfg_sa["mlwf_iterations"] = 400
                            cfg_sa["mlwf_seconds"] = 300.0
                            passed = _run_phase!(ptag_a * "_smv", cfg_sa, d_alt, Int[nw_smv_a], mesh, points, ref;
                                                 auto_erfc=true, val_source=init_val_source, contracted=do_contract)
                        end
                    end
            end
            return length(results) > n_res0
        end

        function _step_smooth_freeze!(d_step, cfg_step::Dict{String,Any}, m_step::Vector{Int}, c_step::Bool)
            n_res0 = length(results)
            nb_cur = length(d_step.E[1])
            mesh_cands = [r for r in results if get(r, "kmesh", mesh) == m_step]
            best_disc = isempty(mesh_cands) ? choose_candidate(results) : choose_candidate(mesh_cands)
            is_discont = !isnothing(best_disc) && something(get(best_disc, "m_min_sv", 1.0), 1.0) < SUBSPACE_DISCONTINUITY_SV_MIN
            gh_sf = isnothing(best_disc) ? 0 : _metric_ghosts(best_disc)
            froz_chk = !isnothing(win) ?
                [findall(x -> win[1] <= x <= win[2], e) for e in d_step.E] :
                (haskey(cfg_step, "target_local_ids") ? cfg_step["target_local_ids"] : [Int[] for _ in d_step.E])
            pinch_aud = any(!isempty, froz_chk) ?
                subspace_opt.band_connectivity_pinch_audit(d_step.K, d_step.E, froz_chk) :
                Dict("has_pinch" => false)
            has_local_pinch = (!is_discont) && Bool(get(pinch_aud, "has_pinch", false)) &&
                              !isnothing(best_disc) && Int(best_disc["num_wann"]) > nf &&
                              something(get(best_disc, "target_max_meV", 0.0), 0.0) > 2.0 * Float64(params["tolerance_meV"])
            has_sf_need = is_discont || gh_sf > 2
            if !passed && !isnothing(best_disc) && (has_sf_need || has_local_pinch)
                nw_disc = Int(best_disc["num_wann"])
                cont_rank = continuous_outer_rank(d_step.K)
                nw_cap = isnothing(cont_rank) ? max(nf, nb_cur - 4) : max(nf, min(nb_cur - 4, cont_rank - 2))
                uf_iters = min(500, Int(get(opts, "subspace_opt_iters", 500)))
                uf_secs = min(120.0, Float64(get(opts, "subspace_opt_seconds", 120.0)))
                uf_post_iters = min(300, Int(get(opts, "subspace_opt_post_mlwf_iters", 300)))
                uf_post_secs = min(60.0, Float64(get(opts, "subspace_opt_post_mlwf_seconds", 60.0)))
                if has_local_pinch
                    cfg_sf = deepcopy(cfg_step)
                    cfg_sf["k_selective_smooth_freeze"] = true
                    cfg_sf["subspace_opt_lambda"] = max(Float64(get(cfg_step, "subspace_opt_lambda", 25.0)), 25.0)
                    cfg_sf["subspace_opt_lambda_scale"] = "omega"
                    cfg_sf["scdm_allow_rank_deficient_init"] = true
                    cfg_sf["subspace_opt_mode"] = "joint_manifold"
                    cfg_sf["subspace_opt_optimizer"] = "lbfgs"
                    cfg_sf["subspace_opt_iters"] = uf_iters
                    cfg_sf["subspace_opt_seconds"] = uf_secs
                    cfg_sf["subspace_opt_post_mlwf_iters"] = uf_post_iters
                    cfg_sf["subspace_opt_post_mlwf_seconds"] = uf_post_secs
                    push!(phases_run, "recovery_k_selective_smooth_freeze")
                    passed = _run_phase!("recovery_k_selective_smooth_freeze", cfg_sf, d_step, Int[nw_disc], m_step, points, ref;
                                         auto_erfc=is_dense_cell, val_source=init_val_source, contracted=c_step)
                end
                if !passed && has_sf_need
                    raw_uf = Int[nw_disc, clamp(nf + 12, nf, nw_cap)]
                    unfreeze_nws = unique(filter(w -> nf <= w <= nw_cap && (!isspinful || iseven(w)),
                                                 [isspinful ? w + (w % 2) : w for w in raw_uf]))
                    isempty(unfreeze_nws) && (unfreeze_nws = Int[min(nb_cur, nf)])
                    unfreeze_nws = unfreeze_nws[1:min(2, length(unfreeze_nws))]
                    if !isnothing(win) && nf >= 8
                        cfg_sp = deepcopy(cfg_step)
                        cfg_sp["scdm_frozen"] = true
                        cfg_sp["k_selective_smooth_freeze"] = true
                        cfg_sp["smooth_freeze_gap_eV"] = max(0.25, 0.15 * (win[2] - win[1]))
                        cfg_sp["smooth_freeze_leak_thr"] = 0.05
                        cfg_sp["subspace_opt_lambda"] = max(Float64(get(cfg_step, "subspace_opt_lambda", 30.0)), 30.0)
                        cfg_sp["subspace_opt_lambda_scale"] = "omega"
                        cfg_sp["scdm_allow_rank_deficient_init"] = true
                        cfg_sp["subspace_opt_mode"] = "joint_manifold"
                        cfg_sp["subspace_opt_optimizer"] = "lbfgs"
                        cfg_sp["subspace_opt_iters"] = uf_iters
                        cfg_sp["subspace_opt_seconds"] = uf_secs
                        cfg_sp["subspace_opt_post_mlwf_iters"] = uf_post_iters
                        cfg_sp["subspace_opt_post_mlwf_seconds"] = uf_post_secs
                        push!(phases_run, "recovery_split_smooth_freeze")
                        passed = _run_phase!("recovery_split_smooth_freeze", cfg_sp, d_step, unfreeze_nws, m_step, points, ref;
                                             auto_erfc=is_dense_cell, val_source=init_val_source, contracted=c_step)
                    end
                        if !passed
                            cfg_uf = deepcopy(cfg_step)
                            cfg_uf["scdm_frozen"] = false
                            cfg_uf["subspace_opt_freeze_targets_when_extra"] = false
                            cfg_uf["subspace_opt_lambda"] = max(Float64(get(cfg_step, "subspace_opt_lambda", 25.0)), 25.0)
                            cfg_uf["subspace_opt_lambda_scale"] = "omega"
                            cfg_uf["scdm_allow_rank_deficient_init"] = true
                            cfg_uf["subspace_opt_mode"] = "joint_manifold"
                            cfg_uf["subspace_opt_optimizer"] = "lbfgs"
                            cfg_uf["subspace_opt_iters"] = uf_iters
                            cfg_uf["subspace_opt_seconds"] = uf_secs
                            cfg_uf["subspace_opt_post_mlwf_iters"] = uf_post_iters
                            cfg_uf["subspace_opt_post_mlwf_seconds"] = uf_post_secs
                            push!(phases_run, "recovery_subspace_unfreeze")
                            passed = _run_phase!("recovery_subspace_unfreeze", cfg_uf, d_step, unfreeze_nws, m_step, points, ref;
                                                 auto_erfc=is_dense_cell, val_source=init_val_source, contracted=c_step)
                        end
                    end
            end
            return length(results) > n_res0
        end

        function _step_tail_ao!()
            n_res0 = length(results)
            best_2f = choose_candidate(results)
            if !passed && is_dense_cell && !isnothing(best_2f)
                b2f_idx = something(findfirst(r -> r === best_2f, results), 1)
                nb_2f = length(cand_datas[b2f_idx].E[1])
                if ghost_count(best_2f) == 0 &&
                   something(get(best_2f, "m_min_sv", 1.0), 1.0) >= 0.3 &&
                   Int(best_2f["num_wann"]) > nf && Int(best_2f["num_wann"]) < nb_2f
                    nw_2f = Int(best_2f["num_wann"])
                    cfg_tf = deepcopy(cand_cfgs[b2f_idx])
                    cfg_tf["subspace_opt_mode"] = "tail_joint_manifold"
                    cfg_tf["subspace_opt_tail_weight"] = Float64(get(opts, "subspace_opt_tail_weight", 1.0))
                    cfg_tf["subspace_opt_omega_weight"] = Float64(get(opts, "subspace_opt_omega_weight", 1.0))
                    cfg_tf["subspace_opt_optimizer"] = "lbfgs"
                    cfg_tf["subspace_opt_iters"] = 500
                    cfg_tf["subspace_opt_seconds"] = 240.0
                    cfg_tf["subspace_opt_post_mlwf_iters"] = 400
                    cfg_tf["subspace_opt_post_mlwf_seconds"] = 120.0
                    push!(phases_run, "recovery_tail_joint")
                    passed = _run_phase!("recovery_tail_joint", cfg_tf, cand_datas[b2f_idx], Int[nw_2f], cand_meshes[b2f_idx], points, ref;
                                         auto_erfc=cand_auto_erfc[b2f_idx], val_source=init_val_source,
                                         contracted=cand_contract[b2f_idx])
                end
            end

                # Phase 2e: Closed-loop AO-character shell feedback repair
                # Inspects the worst target state's Lowdin AO shell weights and augments the winning
                # PDWF projector set with the highest-weight missing complete symmetry shell group.
                best_2e = choose_candidate(results)
                g_2e = isnothing(best_2e) ? 999 : ghost_count(best_2e)
                rms_2e = isnothing(best_2e) ? Inf : something(get(best_2e, "target_rms_meV", Inf), Inf)
                tol_2e = Float64(params["tolerance_meV"])
                rms_2e_gate = tol_2e <= 1.5 ? tol_2e : 2.0 * tol_2e
                if !passed && is_dense_cell && !is_soc_trs && !isnothing(best_2e) &&
                   (g_2e > 0 || rms_2e > rms_2e_gate) && haskey(best_2e, "worst_target_states")
                    try
                        wao_2e = _worst_band_ao_character(pre, d, best_2e["worst_target_states"]; isspinful=isspinful)
                        b2e_idx = something(findfirst(r -> r === best_2e, results), 1)
                        cfg_2e_base = cand_cfgs[b2e_idx]
                        data_2e = cand_datas[b2e_idx]
                        # When exact_pao is active and the current cut is too tight to fit an extra shell,
                        # promote to the full outer window data_pre_virt so higher-shell repair can run.
                        if get(cfg, "overlap_mode", "midpoint") == "exact_pao" && !isnothing(data_pre_virt) &&
                           length(data_pre_virt.E[1]) > length(data_2e.E[1]) && tol_2e <= 1.5
                            data_2e = data_pre_virt
                        end
                        nb_2e = length(data_2e.E[1])
                        if !isnothing(wao_2e) && haskey(cfg_2e_base, "pdwf_projector_ids")
                            cur_ids = Set{Int}(Int.(cfg_2e_base["pdwf_projector_ids"]))
                            all_shells = parse_orbital_shells(pre, d.counts; spinful=isspinful)
                            # Group equivalent shells across all atoms by (species, shell_in_atom, l)
                            groups = Dict{Tuple{String,Int,Int},Vector{Int}}()
                            for sh in all_shells
                                append!(get!(groups, (sh.species, sh.shell_in_atom, sh.l), Int[]), collect(sh.orbs))
                            end
                            chosen_add = Int[]
                            for ts in get(wao_2e, "top_shells", Any[])
                                sp_t = String(ts["species"]); l_t = Int(ts["l"])
                                # Find first missing symmetry group matching (species, l)
                                cands_g = [orbs for ((sp, _, ll), orbs) in groups if sp == sp_t && ll == l_t && any(o -> !(o in cur_ids), orbs)]
                                sort!(cands_g; by=length)
                                for orbs in cands_g
                                    merged = sort!(unique(vcat(collect(cur_ids), orbs)))
                                    if length(merged) < nb_2e && length(merged) > length(cur_ids)
                                        chosen_add = merged
                                        break
                                    end
                                end
                                !isempty(chosen_add) && break
                            end
                            if !isempty(chosen_add)
                                nw_fb = length(chosen_add)
                                n_below_fb = isnothing(win) ? nf : maximum(e -> count(<=(win[2]), e), data_2e.E)
                                has_below_fb = !isnothing(win) && (minimum(first.(data_2e.E)) < win[1] - 0.5)
                                tgt_fb = !isnothing(win) ? [findall(x -> win[1] <= x <= win[2], e) for e in data_2e.E] : cfg["target_local_ids"]
                                froz_fb = (!isnothing(win) && nw_fb > n_below_fb && (sparse_frozen || has_below_fb)) ?
                                    [findall(x -> x <= win[2], e) for e in data_2e.E] : tgt_fb
                                cfg_fb = deepcopy(cfg_2e_base)
                                cfg_fb["init_method"] = "pdwf"
                                cfg_fb["scdm_frozen"] = false
                                cfg_fb["pdwf_projector_ids"] = chosen_add
                                cfg_fb["pdwf_mandatory_frozen_ids"] = froz_fb
                                cfg_fb["subspace_opt_mode"] = "damped_smv"
                                cfg_fb["subspace_opt_iters"] = 350
                                cfg_fb["subspace_opt_seconds"] = 300.0
                                cfg_fb["use_MLWF"] = true
                                cfg_fb["mlwf_optimizer"] = get(opts, "mlwf_optimizer", "lbfgs")
                                cfg_fb["mlwf_iterations"] = 500
                                cfg_fb["mlwf_seconds"] = 300.0
                                push!(phases_run, "recovery_ao_feedback")
                                passed = _run_phase!("recovery_ao_feedback", cfg_fb, data_2e, Int[nw_fb], cand_meshes[b2e_idx], points, ref;
                                                     auto_erfc=false, val_source=init_val_source, contracted=cand_contract[b2e_idx])
                                if !passed
                                    cfg_fbj = deepcopy(cfg_fb)
                                    cfg_fbj["init_method"] = "pdwf_seed"
                                    cfg_fbj["scdm_frozen"] = true
                                    cfg_fbj["subspace_opt_mode"] = sparse_frozen ? "joint_manifold" : "split_joint_manifold"
                                    cfg_fbj["pre_joint_smv"] = true
                                    cfg_fbj["subspace_opt_iters"] = 400
                                    cfg_fbj["subspace_opt_seconds"] = 300.0
                                    cfg_fbj["subspace_opt_post_mlwf_iters"] = 300
                                    cfg_fbj["subspace_opt_post_mlwf_seconds"] = 300.0
                                    push!(phases_run, "recovery_ao_feedback_joint")
                                    passed = _run_phase!("recovery_ao_feedback_joint", cfg_fbj, data_2e, Int[nw_fb], cand_meshes[b2e_idx], points, ref;
                                                         auto_erfc=false, val_source=init_val_source, contracted=cand_contract[b2e_idx])
                                end
                            end
                        end
                    catch err
                        push!(get!(report, "warnings", String[]), "Phase 2e AO-feedback skipped: $(sprint(showerror, err))")
                    end
                end
            return length(results) > n_res0
        end

        kmesh_refine_count = 0
        refined_first_nw = Ref(0)        # task 46: first NW built on the refined mesh
        refine_prev = Ref{Any}(nothing)  # (mesh, NB) the refinement started from
        tested_meshes = Set{Tuple{Int,Int,Int}}([Tuple(Int.(mesh))])
        function _step_kmesh_refine!(seed_idx::Int, next_mesh::Vector{Int})
            n_res0 = length(results)
            seed_ref = results[seed_idx]
            best_nb_keep = cand_nb_keep[seed_idx]
            metal_ref = haskey(seed_ref, "edge_match") && is_3d_entangled_metal
            # task 46: carry the smallest old-mesh NW that is clean near E_F within tol, not the old winner
            nw_seed_m = metal_ref ? something(MetalSearch.refine_seed_nw(results, cand_meshes[seed_idx], Float64(params["tolerance_meV"])),
                                              Int(seed_ref["num_wann"])) : Int(seed_ref["num_wann"])
            refine_prev[] = (copy(cand_meshes[seed_idx]), cand_nb_keep[seed_idx])
            if metal_ref   # task 42: plan NB for the new mesh together with the NW (seed + one step)
                r_old = _nw_range_for(cand_datas[seed_idx], cand_cfgs[seed_idx])
                if !isnothing(r_old) && r_old.ok
                    nw_seed = nw_seed_m
                    s1_ref = NWFeasible.metal_escalation(Int[nw_seed], r_old).desired_nw
                    n_ao_cap_ref = is_dense_cell ? d.n : d.n - 2
                    old_nb_ref = cand_nb_keep[seed_idx]
                    nb_plan = NBCacheRange.plan_refined_nb_from_cache(
                        old_nb_ref, r_old, nw_seed, s1_ref, n_ao_cap_ref, directory, next_mesh, win, eff_ef;
                        trs=trs, semicore_dropped=semicore_dropped,
                        inertia_dir=get(cand_cfgs[seed_idx], "inertia_cache_dir", directory),
                        ks_next=kmesh.constructmeshkpts(next_mesh),
                        pivot_fn=WindowBracket.interior_inertia_pivot,
                    )
                    best_nb_keep = nb_plan.nb
                    @info "NWFeasible mesh refine: NB planned $(old_nb_ref) -> $(best_nb_keep) for NW $(nw_seed) (+step $(s1_ref), cached=$(nb_plan.fully_cached_nbs), miss_irr=$(nb_plan.chosen_missing_irr)/$(nb_plan.nb_need_missing_irr), $(nb_plan.elapsed_s)s)"
                end
            end
            best_contract_ref = cand_contract[seed_idx]
            if val_mode != "kpath"
                points_disjoint_from_mesh(vec(points), next_mesh) || return false
            end
            seed_phase = string(get(seed_ref, "phase", ""))
            degraded_seed = !Bool(get(cand_cfgs[seed_idx], "scdm_frozen", true)) ||
                            startswith(seed_phase, "recovery_subspace_unfreeze") ||
                            startswith(seed_phase, "recovery_k_selective_smooth_freeze")
            cfg_ref = _restore_full_budget!(deepcopy(degraded_seed ? cfg : cand_cfgs[seed_idx]), opts)
            cfg_ref["kmesh"] = copy(next_mesh)
            cfg_ref["num_band"] = min(is_dense_cell ? d.n : d.n - 2, best_nb_keep + semicore_dropped)
            if eff_prec in (:fp32_ir, :fp32_ir_gmres) && backend == "sparse_interior"
                ds_sym = resolve_direct_solver(opts)
                directory = _run_mixed_precision_into_cache!(d, cfg_ref, eff_ef, cfg_ref["num_band"], next_mesh, directory, trs, eff_prec, out, sp_info; direct_solver=ds_sym)
                cfg_ref["eigen_cache_dir"] = directory
                isnothing(ephemeral_cache_dir) && (report["cache"] = directory)
            end
            data_ref = job.prepare(cfg_ref, d.H, d.S, d.B, d.pos, pre)
            if semicore_dropped > 0 && length(data_ref.E[1]) > best_nb_keep
                data_ref = _slice_prepared_drop_low(data_ref, semicore_dropped)
            end
            if best_nb_keep < length(data_ref.E[1])
                data_ref = _slice_prepared_take_first(data_ref, best_nb_keep)
            end
            if best_contract_ref
                data_ref, _, _, _ = _contract_overlaps(data_ref; apply=true)
            end
            cfg_ref["num_band"] = length(data_ref.E[1])
            _recompute_target_ids!(cfg_ref, data_ref)
            nw_ref = clamp(nw_seed_m, nf, cfg_ref["num_band"])
            ref_props_svd = NamedTuple[]
            if metal_ref   # task 46/108/110: run unified active candidate generator on the NEW mesh's own spectrum
                r_new = _nw_range_for(data_ref, cfg_ref)
                try
                    _frz_r = NWFeasible.frozen_sets(data_ref.E, win[1], win[2])
                    _offs_r = (!isnothing(r_new) && hasproperty(r_new, :offsets) && !isnothing(r_new.offsets)) ? Int.(r_new.offsets) : NWFeasible.cached_offsets(data_ref.E, eff_ef)
                    if !isnothing(_offs_r) && length(_offs_r) == length(data_ref.E)
                        _tb_ref = haskey(opts, "time_budget_s") ? Float64(opts["time_budget_s"]) : nothing
                        _svd_r = AdaptiveNWSVD.propose_active_subspace_candidates(data_ref, _frz_r, r_new, _offs_r, win; spinful=is_soc_trs, step=4, max_cands=2, time_budget_s=_tb_ref)
                        if !isempty(_svd_r.proposals)
                            ref_props_svd = collect(NamedTuple, _svd_r.proposals)
                            nw_ref = Int(first(ref_props_svd).nw)
                        end
                    end
                catch; end
                isempty(ref_props_svd) && !isnothing(r_new) && r_new.ok && (nw_ref = clamp(nw_ref, r_new.nw_lo, r_new.nw_hi))
                refined_first_nw[] = nw_ref
                @info "MetalSearch/AdaptiveNWSVD refined-mesh seed NW $(nw_ref) (old winner $(seed_ref["num_wann"]), svd_props=$(length(ref_props_svd)))"
            end
            if get(cfg_ref, "init_method", "scdm") in ("pdwf", "pdwf_seed")
                n_below_ref = isnothing(win) ? nf : maximum(e -> count(<=(win[2]), e), data_ref.E)
                has_below_ref = !isnothing(win) && (minimum(first.(data_ref.E)) < win[1] - 0.5)
                cfg_ref["pdwf_mandatory_frozen_ids"] = !isnothing(win) ?
                    ((nw_ref > n_below_ref && (sparse_frozen || has_below_ref)) ?
                        [findall(x -> x <= win[2], e) for e in data_ref.E] :
                        [findall(x -> win[1] <= x <= win[2], e) for e in data_ref.E]) :
                    cfg_ref["target_local_ids"]
                cfg_ref["pdwf_froz_max_eV"] = minimum(first.(data_ref.E)) - 1.0
            end
            kmesh_refine_count += 1
            ptag = kmesh_refine_count == 1 ? "refined_kmesh" : "refined_kmesh_$(kmesh_refine_count)"
            push!(phases_run, ptag)
            seed_idx in refine_seeds || push!(refine_seeds, seed_idx)
            nw_cands_ref = (metal_ref && !isempty(ref_props_svd)) ? Int[Int(p.nw) for p in ref_props_svd] : Int[nw_ref]
            if auto_esc && nw_ref >= max(nf + 6, 16) && !metal_ref
                nw_d_raw = max(nf, round(Int, 0.8 * nw_ref))
                nw_down = is_soc_trs && isodd(nw_d_raw) ? (nw_d_raw + 1 <= nw_ref ? nw_d_raw + 1 : nw_d_raw - 1) : nw_d_raw
                raw_ref_cands = Int[nw_down, nw_ref]
                if nw_ref < cfg_ref["num_band"] - 6
                    nw_u_raw = min(cfg_ref["num_band"] - 2, round(Int, 1.15 * nw_ref))
                    nw_up = is_soc_trs && isodd(nw_u_raw) ? (nw_u_raw - 1 >= nw_ref ? nw_u_raw - 1 : nw_u_raw + 1) : nw_u_raw
                    push!(raw_ref_cands, nw_up)
                end
                filt_ref = unique(filter(w -> nf <= w <= cfg_ref["num_band"] && (!is_soc_trs || iseven(w)), raw_ref_cands))
                !isempty(filt_ref) && (nw_cands_ref = filt_ref[1:min(3, length(filt_ref))])
            end
            cfg_ref_run = deepcopy(cfg_ref)
            used_ref_screen = false
            if length(nw_cands_ref) > 1 && !haskey(opts, "subspace_opt_iters") && !haskey(opts, "subspace_opt_seconds") &&
               !haskey(opts, "mlwf_iterations") && !haskey(opts, "mlwf_seconds")
                used_ref_screen = true
                cfg_ref_run["subspace_opt_iters"] = min(Int(get(cfg_ref_run, "subspace_opt_iters", 250)), 250)
                cfg_ref_run["subspace_opt_seconds"] = min(Float64(get(cfg_ref_run, "subspace_opt_seconds", 90.0)), 90.0)
                cfg_ref_run["subspace_opt_post_mlwf_seconds"] = min(Float64(get(cfg_ref_run, "subspace_opt_post_mlwf_seconds", 60.0)), 60.0)
                if get(cfg_ref_run, "use_MLWF", false)
                    cfg_ref_run["mlwf_seconds"] = min(Float64(get(cfg_ref_run, "mlwf_seconds", 90.0)), 90.0)
                end
            end
            ref_erfc = degraded_seed ? sparse_frozen : cand_auto_erfc[seed_idx]
            passed = _run_phase!(ptag, cfg_ref_run, data_ref, nw_cands_ref, next_mesh, points, ref;
                                 auto_erfc=ref_erfc, val_source=init_val_source,
                                 contracted=best_contract_ref,
                                 proposals=(metal_ref && !isempty(ref_props_svd) ? ref_props_svd : NamedTuple[]))
            if !passed && used_ref_screen && length(results) > n_res0
                best_ref_p1 = choose_candidate(results[(n_res0 + 1):end])
                if !isnothing(best_ref_p1) && !_is_opt_converged(best_ref_p1)
                    bidx_r = something(findfirst(r -> r === best_ref_p1, results), 1)
                    cfg_ref_s2 = _restore_full_budget!(deepcopy(cand_cfgs[bidx_r]), opts)
                    u_ws_r = joinpath(cand_dirs[bidx_r], "U_optimized.h5")
                    isfile(u_ws_r) && (cfg_ref_s2["warm_start_U_path"] = u_ws_r)
                    s2_tag = ptag * "_polish"
                    push!(phases_run, s2_tag)
                    passed = _run_phase!(s2_tag, cfg_ref_s2, data_ref, Int[Int(best_ref_p1["num_wann"])],
                                         next_mesh, points, ref;
                                         auto_erfc=ref_erfc, val_source=init_val_source,
                                         contracted=best_contract_ref)
                end
            end
            length(results) > n_res0 || return false
            for r_i in (n_res0 + 1):length(results)
                results[r_i]["same_validation_set_comparison"] = true
            end
            cur_data = data_ref
            cur_cfg = deepcopy(cfg_ref)
            cur_mesh = copy(next_mesh)
            cur_contract = best_contract_ref
            cur_nb_keep = length(data_ref.E[1])
            push!(tested_meshes, Tuple(Int.(next_mesh)))
            return true
        end

        did_smv_joint = false
        did_smooth_freeze = false
        did_multicut = false
        did_descend = false
        did_tail_ao = false
        did_polish = false
        did_shifted_correction = false
        shifted_winner_res = nothing
        shifted_winner_idx = 0
        nb_expand_count = 0
        action_stall_counts = Dict{String,Int}()
        exhausted_actions = Set{String}()
        !can_auto_recover && push!(exhausted_actions, "disentangle")
        if !auto_esc || (haskey(opts, "kmesh") && !Bool(get(opts, "kmesh_refine_allowed", false))) ||
           !(is_dense_cell || (count(p_axes_ref) == 3 ? lu_mem_gb <= 0.35 * ram_budget_gb : lu_mem_gb <= 0.65 * ram_budget_gb))
            push!(exhausted_actions, "refine_kmesh")
        end
        haskey(opts, "num_band") && push!(exhausted_actions, "expand_num_band")
        !auto_esc && push!(exhausted_actions, "escalate_nw")

        prev_best_rms = Inf
        prev_best_ms = typemax(Int)
        prev_best_gh = typemax(Int)
        global_no_gain_streak = 0
        tol_loop = Float64(params["tolerance_meV"])
        max_ref_steps = (is_dense_cell || (count(p_axes_ref) <= 2 && lu_mem_gb <= min(1.0, 0.05 * ram_budget_gb))) ? 3 : 2
        # Task 45: 3D metals refine the mesh at most once by default (6x6x6 and beyond only on request)
        is_3d_entangled_metal && (max_ref_steps = min(max_ref_steps, Int(get(opts, "metal_max_mesh_refines", 1))))

        preferred_final_winner = nothing
        exhausted_keys = Set{String}()
        verified_probe_sigs = Set{Tuple{String,String}}()
        first_pass_wall_s = nothing
        dir_err_by_key = Dict{Tuple{String,Tuple{Int,Int,Int}},Vector{Float64}}()
        dir_err_by_mesh = Dict{Tuple{Int,Int,Int},Vector{Float64}}()
        dir_err_info_by_mesh = Dict{Tuple{Int,Int,Int},Any}()
        p_dirty_by_id = Dict{String,Bool}()
        measured_trials_loop = Dict{String,Any}()
        hook_err_counts = Dict{String,Int}()
        function _periodic_k_dist(a, b)
            return sqrt(sum(c -> (dv = abs(mod(Float64(a[c]) - Float64(b[c]) + 0.5, 1.0) - 0.5); dv * dv), 1:3))
        end
        function _run_risk_probe_and_rescore!(cand_idx::Int, cand_bid::String, probe_pts::Vector{Vector{Float64}},
                                              eval_fn::Function, reasons::Vector{String})
            new_pts = Vector{Vector{Float64}}()
            for kp in probe_pts
                any(ex -> _periodic_k_dist(kp, ex) < 1e-4, points) && continue
                any(ex -> _periodic_k_dist(kp, ex) < 1e-4, new_pts) && continue
                push!(new_pts, Float64.(kp))
            end
            isempty(new_pts) && return (; added=0, sp=0, ms=0, feasible=true)
            rt_new, ref2_new, rfull_new = reference_spectra(d, new_pts, eff_ef, hw, cfg, nothing;
                trs=trs, dense=dense_backend, win=win, true_ef=ef, deeph=pre,
                cache_root=cache_root, channel=channel, use_fp32=use_fp32_prec)
            append!(points, new_pts); append!(ref, rt_new)
            !isnothing(ref_ef2) && append!(ref_ef2, ref2_new)
            !isnothing(ref_full) && append!(ref_full, rfull_new)
            new_sig = AdaptiveLoopBridge.canonical_ref_sig(points, win)
            ev_all = eval_fn(points)
            em_dict = Dict("window"=>Float64[win[1], win[2]], "true_ef"=>ef, "ef"=>ef, "ref_full"=>ref_full)
            em_new = FewbandLib.EdgeMatch.score_reference(em_dict, ev_all)
            results[cand_idx]["edge_match"] = em_new
            results[cand_idx]["_ref_sig"] = new_sig
            results[cand_idx]["target_rms_meV"] = Float64(em_new["rms_meV"])
            results[cand_idx]["missing_count"] = Int(em_new["true_missing"])
            results[cand_idx]["spurious_count"] = Int(em_new["true_spurious"])
            _rescored = 0
            for _ci in reverse(eachindex(results))
                (_ci == cand_idx || _rescored >= 2) && continue
                try
                    _mo = ShiftedDeliveryIO.load_delivered_operator(cand_dirs[_ci])
                    _evc = ShiftedDeliveryIO.eval_delivered_kpoints(_mo, points)
                    _emc = FewbandLib.EdgeMatch.score_reference(em_dict, _evc)
                    results[_ci]["edge_match"] = _emc; results[_ci]["_ref_sig"] = new_sig
                    _rescored += 1
                catch; end
            end
            sp_n = Int(em_new["true_spurious"]); ms_n = Int(em_new["true_missing"])
            feas = AdaptiveSelector.is_feasible_model(em_new; tol_meV=tol_loop, purpose=lowercase(String(get(opts, "purpose", get(opts, "compress_purpose", "path")))))
            report["risk_probe_verify"] = Dict{String,Any}("n_probes"=>length(new_pts), "sp"=>sp_n, "ms"=>ms_n,
                "near_ef_sp"=>Int(em_new["near_ef_spurious"]), "near_ef_ms"=>Int(em_new["near_ef_missing"]),
                "rms_meV"=>Float64(em_new["rms_meV"]), "feasible"=>feas, "reasons"=>reasons)
            push!(verified_probe_sigs, (cand_bid, new_sig))
            return (; added=length(new_pts), sp=sp_n, ms=ms_n, feasible=feas)
        end
        _need_init_probe = passed && (lowercase(String(get(opts, "purpose", get(opts, "compress_purpose", "path")))) in ("full_window", "strict")) &&
                           !isnothing(win) && Bool(get(opts, "enable_risk_probe_verify", true))
        if (!passed || _need_init_probe) && (can_auto_recover || auto_esc)
            for router_iter in 1:12
                (passed && !_need_init_probe) && break
                _need_init_probe = false
                t_iter_start = time()
                cur_best_all = choose_candidate(results)
                mesh_cands = [r for r in results if get(r, "kmesh", mesh) == cur_mesh]
                diag_res = !isempty(mesh_cands) ? choose_candidate(mesh_cands) : cur_best_all
                diag_idx = isnothing(diag_res) ? 1 : something(findfirst(r -> r === diag_res, results), 1)
                diag_mesh = isnothing(diag_res) ? cur_mesh : Int.(get(diag_res, "kmesh", cur_mesh))
                _diag_bid0 = isnothing(diag_res) ? "idx_$(diag_idx)" : String(get(diag_res, "candidate_id", "idx_$(diag_idx)"))
                ed_raw = get(dir_err_by_key, (_diag_bid0, Tuple(Int.(diag_mesh))),
                         isnothing(diag_res) ? zeros(Float64, 3) : _cand_hr_edges(diag_idx, diag_mesh))
                ed_has_known = any(x -> isfinite(x) && x > 0.0, ed_raw)
                ed_cur = Float64[isfinite(x) ? x : 0.0 for x in ed_raw]
                nb_cur_loop = length(cur_data.E[1])
                n_span_cur = isnothing(win) ? nf : max(nf, maximum(e -> count(<=(win[2]), e), cur_data.E) - minimum(e -> count(<(win[1]), e), cur_data.E))
                ao_ok_cur = _ao_brackets_data(cur_data, cur_mesh)
                tested_mesh_nws = Int[Int(r["num_wann"]) for r in results if haskey(r, "num_wann") && get(r, "kmesh", mesh) == cur_mesh]
                rng_cur = _nw_range_for(cur_data, cur_cfg)
                skip_s1_cur = !isnothing(diag_res) && haskey(diag_res, "edge_match") &&
                              Int(get(diag_res["edge_match"], "true_spurious", 0)) == 0 &&
                              Int(get(diag_res["edge_match"], "true_missing", 0)) >= 10
                esc_probe = (!isnothing(rng_cur) && rng_cur.ok) ?
                    NWFeasible.metal_escalation(tested_mesh_nws, rng_cur; nb=nb_cur_loop, spinful=is_soc_trs,
                                                skip_small_step=skip_s1_cur) :
                    DiagnosticRouter.propose_nw_escalation(
                    tested_mesh_nws, nf, n_span_cur, nb_cur_loop;
                    is_metal=is_3d_entangled_metal, spinful=is_soc_trs, max_steps=2,
                )
                nw_sat_cur = isempty(esc_probe.candidates)
                max_nb_exp = is_3d_entangled_metal ? 3 : 2
                can_exp_nb_cur = !haskey(opts, "num_band") && nb_expand_count < max_nb_exp && nb_cur_loop < d.n - 2 &&
                                 (is_dense_cell || lu_mem_gb <= 0.45 * ram_budget_gb)
                nm_cur = if kmesh_refine_count < max_ref_steps && !("refine_kmesh" in exhausted_actions)
                    cand_nm = DiagnosticRouter.propose_anisotropic_kmesh(
                        diag_mesh, p_axes_ref, d.B, ed_cur, tol_loop;
                        is_dense=is_dense_cell, lu_mem_gb=lu_mem_gb, ram_budget_gb=ram_budget_gb,
                        force_all_active=(!ed_has_known || any(!isfinite, ed_raw)),
                        nk_fits=(m -> hasproperty(esc_probe, :range) &&
                            NWFeasible.mesh_point_cap(m, d.n, nb_cur_loop, lu_mem_gb, ram_budget_gb; trs=nw_trs).fits),
                    )
                    if !isnothing(cand_nm) && (Tuple(Int.(cand_nm)) in tested_meshes ||
                       (val_mode != "kpath" && !points_disjoint_from_mesh(vec(points), cand_nm)))
                        nothing
                    else
                        cand_nm
                    end
                else
                    nothing
                end
                if isnothing(nm_cur) && kmesh_refine_count >= max_ref_steps
                    push!(exhausted_actions, "refine_kmesh")
                end

                diag = DiagnosticRouter.diagnose_failure(
                    diag_res;
                    tol_meV=tol_loop, nf=nf, n_span=n_span_cur, nb=nb_cur_loop,
                    nw_saturated=nw_sat_cur, axis_edge_meV=ed_cur, next_mesh=nm_cur,
                    can_expand_nb=can_exp_nb_cur, converged_opt=_is_opt_converged(diag_res),
                    ao_bracket_ok=ao_ok_cur,
                    prev_rms=prev_best_rms, prev_missing=prev_best_ms, prev_ghosts=prev_best_gh,
                    action_stall_counts=action_stall_counts, exhausted_actions=exhausted_actions,
                    coarse_mesh=any(i -> p_axes_ref[i] && diag_mesh[i] <= 3, 1:3),
                    metal_nw_step_weak=MetalSearch.nw_step_weak(results, cur_mesh, nb_cur_loop),
                    metal_on_refined=(kmesh_refine_count > 0 && refined_first_nw[] > 0 && diag_mesh == cur_mesh),
                    metal_search=(kmesh_refine_count > 0 && refined_first_nw[] > 0) ?
                        MetalSearch.search_state(results, cur_mesh, nb_cur_loop, tol_loop; first_nw=refined_first_nw[],
                            prev_mesh=isnothing(refine_prev[]) ? nothing : refine_prev[][1],
                            prev_nb=isnothing(refine_prev[]) ? nothing : refine_prev[][2]) : nothing,
                )
                act_r = String(diag["recommended_action"]); fam_r = String(get(diag, "action_family", "stop"))
                purpose_loop = lowercase(String(get(opts, "purpose", get(opts, "compress_purpose", "path"))))
                allow_edge_stop_loop = !(purpose_loop in ("full_window", "strict"))
                # Task 111.2: Check purpose-aware edge-only early stop BEFORE AdaptivePreDSelect / TRS!
                if !isnothing(diag_res) && haskey(diag_res, "edge_match") && allow_edge_stop_loop
                    _trig_early = ShiftedSelect.decide_correction_trigger(diag_res["edge_match"]; tol_meV=tol_loop, purpose=purpose_loop)
                    if _trig_early.action in (:deliver_base, :keep_edge_residual)
                        @info "Task 111 EarlyStop (purpose=$(purpose_loop)): $(_trig_early.action) ($(_trig_early.reason)) before AdaptivePreDSelect/TRS"
                        report["purpose_early_stop"] = Dict{String,Any}("purpose"=>purpose_loop, "action"=>String(_trig_early.action),
                            "reason"=>_trig_early.reason, "candidate_id"=>get(diag_res, "candidate_id", ""), "nw"=>Int(diag_res["num_wann"]),
                            "skipped_pred_and_d"=>true)
                        preferred_final_winner = diag_res
                        passed = (_trig_early.action == :deliver_base)
                        diag["router_iter"] = router_iter; diag["purpose_early_stop"] = String(_trig_early.action)
                        push!(diagnostic_trace, diag); break
                    end
                end
                _tm_l = AdaptiveLoopBridge.estimate_real_loop_timings(; diag_res=diag_res,
                    cand_data=(isnothing(diag_res) ? nothing : cand_datas[diag_idx]),
                    n_ref_pts=length(vec(points)), reference_seconds=(@isdefined(reference_seconds) ? reference_seconds : 0.0))
                _sh_dir_l = get(opts, "shifted_d_dir", nothing)
                _d_cached_l = !isnothing(_sh_dir_l) && all(ax -> isfile(joinpath(String(_sh_dir_l), "D_axis$(ax).h5")), 1:3)
                _bid_l = isnothing(diag_res) ? "idx_$(diag_idx)" : String(get(diag_res, "candidate_id", "idx_$(diag_idx)"))
                _can_sh_l = (is_3d_entangled_metal && !("$(_bid_l)::shifted_correction" in exhausted_keys) &&
                    minimum(diag_mesh) >= (Bool(get(opts, "allow_coarse_shifted_correction", false)) ? 3 : 4) &&
                    get(opts, "shifted_correction", true) != false && !isnothing(diag_res) && haskey(diag_res, "edge_match"))
                # Task 106.2: Compute TRUE uncached irreducible k-point gap BEFORE comparing actions!
                _n_unc_l = if !isnothing(nm_cur) && nm_cur != diag_mesh && !isnothing(diag_res)
                    try
                        r_tmp_l = _nw_range_for(cand_datas[diag_idx], cand_cfgs[diag_idx])
                        if !isnothing(r_tmp_l) && r_tmp_l.ok && !isnothing(directory) && isdir(directory)
                            nw_s_l = Int(diag_res["num_wann"])
                            s1_l = NWFeasible.metal_escalation(Int[nw_s_l], r_tmp_l).desired_nw
                            np_l = NBCacheRange.plan_refined_nb_from_cache(
                                cand_nb_keep[diag_idx], r_tmp_l, nw_s_l, s1_l, is_dense_cell ? d.n : d.n - 2,
                                directory, nm_cur, win, eff_ef; trs=trs, semicore_dropped=semicore_dropped,
                                inertia_dir=get(cand_cfgs[diag_idx], "inertia_cache_dir", directory),
                                ks_next=kmesh.constructmeshkpts(nm_cur), pivot_fn=WindowBracket.interior_inertia_pivot,
                            )
                            Int(np_l.chosen_missing_irr)
                        else
                            length(NBCacheRange.irreducible_k_groups(kmesh.constructmeshkpts(nm_cur); trs=trs))
                        end
                    catch
                        length(NBCacheRange.irreducible_k_groups(kmesh.constructmeshkpts(nm_cur); trs=trs))
                    end
                else
                    0
                end
                _ref_sig_l = AdaptiveLoopBridge.canonical_ref_sig(points, win)
                _q_loop = haskey(opts, "expected_query_k") ? Float64(opts["expected_query_k"]) : nothing
                _cur_nw_l = isnothing(diag_res) ? 0 : Int(diag_res["num_wann"])
                _cur_mode_l = isnothing(diag_res) ? "split_joint_manifold" : String(get(diag_res, "subspace_opt_mode_effective", get(cand_cfgs[diag_idx], "subspace_opt_mode", "split_joint_manifold")))
                _alt_mode_l = _cur_mode_l == "joint_manifold" ? "split_joint_manifold" : "joint_manifold"
                _sp_cur_l = isnothing(diag_res) ? nothing : get(diag_res, "split_plan", get(cand_cfgs[diag_idx], "subspace_opt_split_plan", nothing))
                _cur_bmin_l = isnothing(_sp_cur_l) ? 0 : Int(get(_sp_cur_l, "B_min", 0))
                # Task 124+: Unified trial_params_tag & record_best_trial! (no key mismatch, no descend-as-escalate, no winner overwrite!)
                for _ri in eachindex(results)
                    (_ri == diag_idx || !haskey(results[_ri], "edge_match")) && continue
                    (String(get(results[_ri], "_ref_sig", _ref_sig_l)) != _ref_sig_l) && continue
                    _rm = String(get(results[_ri], "subspace_opt_mode_effective", get(cand_cfgs[_ri], "subspace_opt_mode", "")))
                    _rnw = Int(get(results[_ri], "num_wann", 0))
                    if cand_meshes[_ri] != diag_mesh
                        _tsig = AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "refine_anisotropic_kmesh", AdaptiveLoopBridge.trial_params_tag("refine_anisotropic_kmesh"; mesh=cand_meshes[_ri]), purpose_loop, _ref_sig_l)
                        AdaptiveLoopBridge.record_best_trial!(measured_trials_loop, _tsig, results[_ri]["edge_match"], AdaptiveSelector; tol_meV=tol_loop, purpose=purpose_loop)
                    elseif cand_nb_keep[_ri] > nb_cur_loop
                        _tsig = AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "expand_num_band", AdaptiveLoopBridge.trial_params_tag("expand_num_band"; nb=cand_nb_keep[_ri]), purpose_loop, _ref_sig_l)
                        AdaptiveLoopBridge.record_best_trial!(measured_trials_loop, _tsig, results[_ri]["edge_match"], AdaptiveSelector; tol_meV=tol_loop, purpose=purpose_loop)
                    elseif _rnw == _cur_nw_l && _rm == _alt_mode_l
                        _tsig = AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "switch_mode", AdaptiveLoopBridge.trial_params_tag("switch_mode"; nw=_cur_nw_l, mode=_alt_mode_l), purpose_loop, _ref_sig_l)
                        AdaptiveLoopBridge.record_best_trial!(measured_trials_loop, _tsig, results[_ri]["edge_match"], AdaptiveSelector; tol_meV=tol_loop, purpose=purpose_loop)
                    elseif _rnw == _cur_nw_l && _rm == "split_joint_manifold"
                        _spi = get(results[_ri], "split_plan", get(cand_cfgs[_ri], "subspace_opt_split_plan", nothing))
                        _bi = isnothing(_spi) ? 0 : Int(get(_spi, "B_min", 0))
                        if _bi > 0 && _bi != _cur_bmin_l
                            _tsig = AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "shift_bound", AdaptiveLoopBridge.trial_params_tag("shift_bound"; nw=_cur_nw_l, bmin=_bi), purpose_loop, _ref_sig_l)
                            AdaptiveLoopBridge.record_best_trial!(measured_trials_loop, _tsig, results[_ri]["edge_match"], AdaptiveSelector; tol_meV=tol_loop, purpose=purpose_loop)
                        end
                    elseif _rnw > _cur_nw_l
                        _tsig = AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "escalate_nw", AdaptiveLoopBridge.trial_params_tag("escalate_nw"; nw=_rnw), purpose_loop, _ref_sig_l)
                        AdaptiveLoopBridge.record_best_trial!(measured_trials_loop, _tsig, results[_ri]["edge_match"], AdaptiveSelector; tol_meV=tol_loop, purpose=purpose_loop)
                    elseif _rnw < _cur_nw_l
                        _tsig = AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "descend_nw", AdaptiveLoopBridge.trial_params_tag("descend_nw"; nw=_rnw), purpose_loop, _ref_sig_l)
                        AdaptiveLoopBridge.record_best_trial!(measured_trials_loop, _tsig, results[_ri]["edge_match"], AdaptiveSelector; tol_meV=tol_loop, purpose=purpose_loop)
                    end
                end
                # Task 121: Demand-driven secondary NB expansion with real TRS keys & inertia bracketing; only expand when outer spectrum is actually deficient!
                _nb_next_l = nothing; _n_unc_nb_l = nothing; _t_ov_nb_l = nothing; _req_lo_nb = nothing; _req_hi_nb = nothing; _nb_gap_st = :unknown
                if can_exp_nb_cur && !isnothing(rng_cur) && rng_cur.ok && hasproperty(rng_cur, :offsets) && !isnothing(rng_cur.offsets)
                    try
                        _sh_exh_nb = ("$(_bid_l)::shifted_correction" in exhausted_keys)
                        _msv_nb = isnothing(diag_res) ? 1.0 : Float64(something(get(diag_res, "m_min_sv", 1.0), 1.0))
                        _outer_tight = (!isnothing(diag_res) && (get(p_dirty_by_id, _bid_l, false) || Int(get(get(diag_res, "edge_match", Dict()), "true_missing", 0)) + Int(get(get(diag_res, "edge_match", Dict()), "true_spurious", 0)) > 0)) &&
                                       ((_cur_bmin_l > 0 && (_cur_bmin_l <= Int(rng_cur.A) + 2 || (_cur_bmin_l + _cur_nw_l - 1) >= Int(rng_cur.D) - 2)) ||
                                        (hasproperty(esc_probe, :needs_nb_expand) && esc_probe.needs_nb_expand) ||
                                        (Int(rng_cur.D) - Int(rng_cur.A) + 1 <= _cur_nw_l + 8) ||
                                        _sh_exh_nb || (get(p_dirty_by_id, _bid_l, nothing) === true) || (_msv_nb < 1e-3))
                        _pad_nb = (_sh_exh_nb || _msv_nb < 1e-3) ? max(24, round(Int, 0.12 * nb_cur_loop)) : 8
                        _rlo_n = _outer_tight ? max(1, Int(rng_cur.A) - _pad_nb) : Int(rng_cur.A)
                        _rhi_n = _outer_tight ? min(d.n, Int(rng_cur.D) + _pad_nb) : Int(rng_cur.D)
                        _trs_k_nb = trs ? NBCacheRange.trs_group_ids(cur_data.ks; trs=true) : nothing
                        _idir_nb = get(cur_cfg, "inertia_cache_dir", directory)
                        _in_fn_nb = (ik, sh) -> job.cached_inertia(() -> occupied_below(job.bloch_sparse(d.H, Float64.(view(cur_data.ks, :, ik))), job.bloch_sparse(d.S, Float64.(view(cur_data.ks, :, ik))), sh), _idir_nb, Float64.(view(cur_data.ks, :, ik)), sh; trs=trs)
                        _nbp = IncrementalNBExpand.plan_nb_expansion_from_demand(
                            AdaptiveNBCoverage, cur_data.E, Int.(rng_cur.offsets), _rlo_n, _rhi_n, eff_ef;
                            trs_keys=_trs_k_nb, inertia_fn_by_k=nothing,
                            nb_cap=(is_dense_cell ? d.n : d.n - 2),
                            t_ao_per_k_s=_tm_l.t_ao, t_ov_full_s=_tm_l.t_ov, t_opt_s=_tm_l.t_opt, k_workers=max(1, k_worker_cap),
                        )
                        _n_unc_nb_l = _nbp.n_irr_need; _t_ov_nb_l = _nbp.ov_cost_s; _nb_gap_st = _nbp.gap_status
                        _req_lo_nb = _rlo_n; _req_hi_nb = _rhi_n
                        !_nbp.already_covered && _nbp.nb_new > nb_cur_loop && (_nb_next_l = min(d.n - 2, _nbp.nb_new))
                    catch _nb_err
                        push!(get!(report, "warnings", String[]), "NB expand plan fallback: $(sprint(showerror, _nb_err))")
                    end
                end
                if !isnothing(_nb_next_l) && hasproperty(esc_probe, :range) && esc_probe.nb_needed > nb_cur_loop
                    _nb_next_l = max(_nb_next_l, min(esc_probe.nb_needed, d.n - 2))
                end
                # Task 122: Cluster-endpoint-aware same-NW Split boundary shift
                _alt_bmin_l = _cur_mode_l == "split_joint_manifold" ?
                    AdaptiveLoopBridge.select_cluster_shift_bound(AdaptiveNWSVD, cur_data.E,
                        (!isnothing(rng_cur) && hasproperty(rng_cur, :offsets) ? rng_cur.offsets : nothing),
                        _cur_nw_l, _cur_bmin_l, rng_cur, _bid_l, exhausted_keys; spinful=is_soc_trs) : nothing
                _esc_tnw = (!isempty(esc_probe.candidates) ? Int(first(esc_probe.candidates)) : nothing)
                _desc_tnw = (isnothing(diag_res) || isnothing(rng_cur) || !rng_cur.ok) ? nothing :
                    MetalSearch.descend_nw(Int(diag_res["num_wann"]), Int(rng_cur.nw_lo); frac=0.05)
                _dir_exp_r = (get(p_dirty_by_id, _bid_l, nothing) === true && _cur_nw_l > 0 && _cur_nw_l + 2 <= nb_cur_loop) ? 2 : nothing
                _prune_tnw = (!isnothing(rng_cur) && rng_cur.ok && !isnothing(diag_res) && haskey(diag_res, "edge_match") && AdaptiveSelector.is_feasible_model(diag_res["edge_match"]; tol_meV=tol_loop, purpose=purpose_loop) && _cur_nw_l - 8 >= Int(rng_cur.nw_lo)) ? (_cur_nw_l - 8) : nothing
                _req_risk_probe = (purpose_loop in ("full_window", "strict")) && !((_bid_l, _ref_sig_l) in verified_probe_sigs) && !isnothing(win) && Bool(get(opts, "enable_risk_probe_verify", true))
                _as_dec, _as_diag = AdaptiveLoopBridge.build_loop_proposals_and_decide(
                    AdaptiveSelector, diag_res, act_r, fam_r; tol_meV=tol_loop, purpose=purpose_loop,
                    ref_sig=_ref_sig_l, Q_query=_q_loop, nb_gap_status=_nb_gap_st, esc_target_nw=_esc_tnw,
                    desc_target_nw=_desc_tnw, dir_expand_r=_dir_exp_r, prune_target_nw=_prune_tnw,
                    require_risk_probe=_req_risk_probe,
                    diag_idx=diag_idx, diag_mesh=diag_mesh, spec_nb=nb_cur_loop,
                    cur_nw=_cur_nw_l, cur_mode=_cur_mode_l, cur_bmin=_cur_bmin_l, base_id=_bid_l,
                    can_shifted=_can_sh_l, d_cached=_d_cached_l, nk_cur=(isnothing(diag_res) ? 64 : length(cand_datas[diag_idx].E)),
                    nw_trs=nw_trs, d_concurrency=min(12, max(1, Threads.nthreads())), nm_cur=nm_cur, n_unc_ref=_n_unc_l,
                    can_expand_nb=can_exp_nb_cur, nb_next=_nb_next_l,
                    n_unc_nb=_n_unc_nb_l, t_ov_nb=_t_ov_nb_l, req_lo_nb=_req_lo_nb, req_hi_nb=_req_hi_nb,
                    can_switch_mode=(!isnothing(diag_res) && !haskey(opts, "subspace_opt_mode")),
                    alt_mode=_alt_mode_l, alt_bmin=_alt_bmin_l, p_dirty=get(p_dirty_by_id, _bid_l, nothing),
                    k_workers=max(1, k_worker_cap), t_ao=_tm_l.t_ao, t_ov=_tm_l.t_ov, t_opt=_tm_l.t_opt,
                    exhausted_actions=exhausted_actions, exhausted_keys=exhausted_keys,
                    measured_trials=measured_trials_loop)
                act = _as_dec.action; fam = _as_dec.family
                diag["adaptive_selector_decision"] = _as_diag

                rms_g0 = isnothing(cur_best_all) ? Inf : Float64(something(get(cur_best_all, "target_rms_meV", Inf), Inf))
                ms_g0 = _metric_missing(cur_best_all)
                gh_g0 = _metric_ghosts(cur_best_all)
                rms_d0 = isnothing(diag_res) ? Inf : Float64(something(get(diag_res, "target_rms_meV", Inf), Inf))
                ms_d0 = _metric_missing(diag_res)
                gh_d0 = _metric_ghosts(diag_res)

                if act == "stop_feasible"
                    isnothing(first_pass_wall_s) && (first_pass_wall_s = round(time() - start; digits=1); report["first_pass_wall_s"] = first_pass_wall_s)
                    diag["router_iter"] = router_iter; push!(diagnostic_trace, diag); break
                end
                if act == "risk_probe_verify"
                    isnothing(first_pass_wall_s) && (first_pass_wall_s = round(time() - start; digits=1); report["first_pass_wall_s"] = first_pass_wall_s)
                    try
                        _rp_pool = [[mod(0.6180339887 * i + 0.13, 1.0), mod(0.7548776662 * i + 0.29, 1.0), mod(0.5698402910 * i + 0.47, 1.0)] for i in 1:64]
                        _rp_ev_list = Vector{Vector{Vector{Float64}}}()
                        _m_cur_rp = ShiftedDeliveryIO.load_delivered_operator(cand_dirs[diag_idx])
                        push!(_rp_ev_list, ShiftedDeliveryIO.eval_delivered_kpoints(_m_cur_rp, _rp_pool))
                        for _ci in reverse(eachindex(results))
                            _ci == diag_idx && continue
                            length(_rp_ev_list) >= 3 && break
                            try
                                _mo = ShiftedDeliveryIO.load_delivered_operator(cand_dirs[_ci])
                                push!(_rp_ev_list, ShiftedDeliveryIO.eval_delivered_kpoints(_mo, _rp_pool))
                            catch; end
                        end
                        _rp_sel = FixedBasisCompress.select_high_info_probes(_rp_pool, _rp_ev_list, win; n_pick=6, n_cover=3, existing_ks=points)
                        _rp_pts = [_rp_pool[i] for i in _rp_sel.idxs]
                        _rr = _run_risk_probe_and_rescore!(diag_idx, _bid_l, _rp_pts,
                                ks_in -> ShiftedDeliveryIO.eval_delivered_kpoints(_m_cur_rp, ks_in), _rp_sel.reasons)
                        if !_rr.feasible
                            passed = false
                            diag["router_iter"] = router_iter; push!(diagnostic_trace, diag)
                            continue
                        end
                    catch _rp_err
                        push!(get!(report, "warnings", String[]), "risk_probe_verify skipped: $(sprint(showerror, _rp_err))")
                    end
                    push!(verified_probe_sigs, (_bid_l, AdaptiveLoopBridge.canonical_ref_sig(points, win)))
                    passed = true
                    diag["router_iter"] = router_iter; push!(diagnostic_trace, diag); break
                end
                if act == "shifted_correction" && _can_sh_l
                    did_shifted_correction = true
                    pred_P_em = nothing
                    hook_exec_error = false
                    actual_bid_sh = _bid_l
                    sh_res_last = nothing
                    try
                        lat_sh = Matrix{Float64}(2π * inv(d.B)')
                        Rws_sh = redirect_stdout(devnull) do
                            Wannier.get_Rvectors_ws(Wannier.Mat3(lat_sh), Int.(diag_mesh))
                        end
                        Rs_sh = NTuple{3,Int}[(Int(Rws_sh.R[1, r]), Int(Rws_sh.R[2, r]), Int(Rws_sh.R[3, r])) for r in 1:size(Rws_sh.R, 2)]
                        degs_sh = Float64.(Rws_sh.N)
                        ref_sh = JSON.parsefile(joinpath(cand_dirs[diag_idx], "reference.json"))
                        pred_probe_ks = Vector{Float64}[]
                        pred_probe_ao = Vector{Float64}[]
                        pred_P_mats = Matrix{ComplexF64}[]
                        pred_P_clean = Bool[]
                        pred_P_em = nothing; pred_trs_chk = nothing; pred_trs_meta = nothing; pred_U_aligned = nothing
                        if !isnothing(win) && get(opts, "adaptive_pre_d_select", true) != false
                            try
                                _nb_p = min(d.n - 2, max(160, 2 * n_span_cur + 60))
                                _solve_ao_v = (kv, Hk, Sk) -> job.near_fermi(Hk, Sk, eff_ef, _nb_p; dense=dense_backend)
                                _rng_pd = _nw_range_for(cand_datas[diag_idx], cand_cfgs[diag_idx])
                                _trim_fn = (nw_tr::Int, exp_bmin::Int, base_i::Int=diag_idx) -> begin
                                    cfg_tr = deepcopy(cand_cfgs[base_i])
                                    cfg_tr["subspace_opt_mode"] = "split_joint_manifold"
                                    cfg_tr["subspace_opt_split_explicit_bmin"] = exp_bmin
                                    delete!(cfg_tr, "subspace_opt_split_plan")
                                    delete!(cfg_tr, "subspace_opt_split_nrv")
                                    delete!(cfg_tr, "subspace_opt_split_nrc")
                                    n_b = length(results)
                                    _run_phase!("adaptive_refine_b$(exp_bmin)", cfg_tr, cand_datas[base_i], Int[nw_tr],
                                                diag_mesh, points, ref; auto_erfc=cand_auto_erfc[base_i],
                                                val_source=init_val_source, contracted=cand_contract[base_i])
                                    return length(results) > n_b ? length(results) : nothing
                                end
                                _q_opt = haskey(opts, "expected_query_k") ? Float64(opts["expected_query_k"]) : nothing
                                _pre_d = AdaptivePreDSelect.select_base_before_d!(;
                                    results=results, cand_dirs=cand_dirs, cand_datas=cand_datas,
                                    cand_meshes=cand_meshes, cand_cfgs=cand_cfgs,
                                    diag_idx=diag_idx, diag_mesh=diag_mesh, d_solver=d, bloch_sparse_fn=job.bloch_sparse,
                                    solve_ao_vecs_fn=_solve_ao_v, load_u_fn=(fp -> h5read(fp, "U_optimized")),
                                    ref=ref_sh, Rs=Rs_sh, degs=degs_sh, win=win, ef=ef, tol_meV=tol_loop,
                                    nw_range=_rng_pd, nw_range_fn=(i -> _nw_range_for(cand_datas[i], cand_cfgs[i])),
                                    construct_trim_fn=_trim_fn, spinful=isspinful, Q_query=_q_opt,
                                )
                                report["adaptive_pre_d_select"] = _pre_d.summary
                                pred_probe_ks = _pre_d.probe_ks
                                pred_probe_ao = _pre_d.probe_ao_eigs
                                pred_P_mats = _pre_d.winner_P_mats
                                pred_P_clean = _pre_d.winner_P_clean_flags
                                pred_P_em = _pre_d.winner_P_em; pred_trs_chk = _pre_d.winner_trs_chk
                                pred_trs_meta = _pre_d.winner_trs_meta; pred_U_aligned = _pre_d.winner_U_aligned
                                if _pre_d.switched
                                    diag_idx = _pre_d.winner_idx
                                    diag_res = results[diag_idx]
                                    diag_mesh = copy(cand_meshes[diag_idx])
                                    actual_bid_sh = String(get(diag_res, "candidate_id", "idx_$(diag_idx)"))
                                    ref_sh = JSON.parsefile(joinpath(cand_dirs[diag_idx], "reference.json"))
                                end
                                # Task 116.3: Write measured directional cluster interpolation error back to dir_err_by_mesh!
                                if hasproperty(_pre_d, :winner_dir_err) && !isnothing(_pre_d.winner_dir_err)
                                    dir_err_by_key[(actual_bid_sh, Tuple(Int.(diag_mesh)))] = copy(_pre_d.winner_dir_err.axis_max_meV)
                                    dir_err_by_mesh[Tuple(Int.(diag_mesh))] = copy(_pre_d.winner_dir_err.axis_max_meV)
                                    dir_err_info_by_mesh[Tuple(Int.(diag_mesh))] = _pre_d.winner_dir_err
                                end
                            catch _pd_err
                                push!(get!(report, "warnings", String[]), "AdaptivePreDSelect skipped: $(sprint(showerror, _pd_err))")
                            end
                        end
                        U_sh = isnothing(pred_U_aligned) ? h5read(joinpath(cand_dirs[diag_idx], "U_optimized.h5"), "U_optimized") : pred_U_aligned
                        ao_div_fn = div_pts -> begin
                            _, _, div_full = reference_spectra(d, div_pts, eff_ef, hw, cfg, nothing;
                                                               trs=trs, dense=dense_backend, win=win, true_ef=ef,
                                                               deeph=pre, cache_root=cache_root, channel=channel,
                                                               use_fp32=use_fp32_prec)
                            return div_full
                        end
                        purpose_sh = lowercase(String(get(opts, "compress_purpose", get(opts, "purpose", "path"))))
                        allow_edge_stop = !(purpose_sh in ("full_window", "strict"))
                        has_next_m = !isnothing(nm_cur) && (nm_cur != diag_mesh)
                        n_unc_555 = if has_next_m
                            try
                                r_tmp = _nw_range_for(cand_datas[diag_idx], cand_cfgs[diag_idx])
                                if !isnothing(r_tmp) && r_tmp.ok && !isnothing(directory) && isdir(directory)
                                    nw_s_c = Int(diag_res["num_wann"])
                                    s1_c = NWFeasible.metal_escalation(Int[nw_s_c], r_tmp).desired_nw
                                    np_c = NBCacheRange.plan_refined_nb_from_cache(
                                        cand_nb_keep[diag_idx], r_tmp, nw_s_c, s1_c, is_dense_cell ? d.n : d.n - 2,
                                        directory, nm_cur, win, eff_ef; trs=trs, semicore_dropped=semicore_dropped,
                                        inertia_dir=get(cand_cfgs[diag_idx], "inertia_cache_dir", directory),
                                        ks_next=kmesh.constructmeshkpts(nm_cur), pivot_fn=WindowBracket.interior_inertia_pivot,
                                    )
                                    Int(np_c.chosen_missing_irr)
                                else
                                    length(NBCacheRange.irreducible_k_groups(kmesh.constructmeshkpts(nm_cur); trs=trs))
                                end
                            catch
                                length(NBCacheRange.irreducible_k_groups(kmesh.constructmeshkpts(nm_cur); trs=trs))
                            end
                        else
                            0
                        end
                        # Task 86: Use real uncached AO solve time (never cache-hit time) & just-finished candidate time
                        n_ref_pts_sh = max(1, length(get(ref_sh, "points", Any[1])))
                        ref_per_pt = (@isdefined(reference_seconds) && reference_seconds > 0.0) ? (reference_seconds / n_ref_pts_sh) : 0.0
                        cand_solve_per_pt = hasproperty(cand_datas[diag_idx], :solve_seconds) ?
                            (Float64(cand_datas[diag_idx].solve_seconds) / max(1, div(length(cand_datas[diag_idx].E), 2))) : 0.0
                        # Only treat as uncached AO solve if per-point wall time >= 8.0 s (cache reads are ~0.5-2 s/pt)
                        t_ao_miss_est = if ref_per_pt >= 8.0
                            ref_per_pt
                        elseif cand_solve_per_pt >= 8.0
                            cand_solve_per_pt
                        else
                            max(20.0, d.n / 200.0)
                        end
                        t_adj_est = max(60.0, Float64(something(get(diag_res, "candidate_seconds", get(diag_res, "elapsed_seconds", nothing)), 360.0)))
                        sh_res = ShiftedAutoHook.maybe_run_shifted_correction!(;
                            base_res=diag_res, U=U_sh, cand_data=cand_datas[diag_idx], cand_mesh=diag_mesh,
                            d_solver=d, bloch_sparse_fn=job.bloch_sparse, Rs=Rs_sh, degs=degs_sh,
                            ref=ref_sh, work_dir=joinpath(out, "shifted_correction"), cand_dir=cand_dirs[diag_idx],
                            tol_meV=tol_loop, expected_query_k=(haskey(opts, "expected_query_k") ? Float64(opts["expected_query_k"]) : nothing),
                            purpose=purpose_sh, n_uncached_555_pts=n_unc_555, has_next_mesh=has_next_m,
                            t_ao_miss_s_per_k=t_ao_miss_est, t_same_mesh_cand_s=t_adj_est,
                            export_corrected_hr=Bool(get(opts, "export_corrected_hr", false)),
                            shifted_d_dir=get(opts, "shifted_d_dir", nothing),
                            ao_ref_fn=ao_div_fn,
                            probe_ks=pred_probe_ks, probe_ao_eigs=pred_probe_ao,
                            probe_P_mats=pred_P_mats, probe_P_clean_flags=pred_P_clean,
                            probe_P_em=pred_P_em, precomputed_trs_chk=pred_trs_chk, precomputed_trs_meta=pred_trs_meta,
                            B_recip=d.B, periodic_axes=p_axes_ref,
                        )
                        sh_res_last = sh_res
                        report["shifted_correction"] = sh_res.summary
                        if sh_res.applied && (sh_res.passed || (sh_res.deliver_residual && allow_edge_stop))
                            push!(phases_run, "shifted_correction")
                            results[diag_idx]["edge_match"] = deepcopy(sh_res.winner_em)
                            haskey(sh_res.winner_em, "rms_meV") && (results[diag_idx]["target_rms_meV"] = sh_res.winner_em["rms_meV"])
                            haskey(sh_res.winner_em, "max_meV") && (results[diag_idx]["target_max_meV"] = sh_res.winner_em["max_meV"])
                            results[diag_idx]["shifted_correction"] = sh_res.summary
                            results[diag_idx]["rem_build_s"] = 0.0
                            hasproperty(sh_res, :winner_query_s_per_k) && isfinite(sh_res.winner_query_s_per_k) && (results[diag_idx]["query_s_per_k_eff"] = sh_res.winner_query_s_per_k)
                            shifted_winner_res = sh_res
                            shifted_winner_idx = diag_idx
                            preferred_final_winner = results[diag_idx]
                            passed = sh_res.passed
                            diag["router_iter"] = router_iter
                            diag["intercepted_by_shifted_correction"] = true
                            diag["shifted_winner"] = sh_res.summary["winner_id"]
                            push!(adaptive_trajectory, Dict{String,Any}(
                                "t_elapsed_s" => round(time() - start; digits=1),
                                "stage" => "shifted_correction", "candidate_id" => sh_res.summary["winner_id"],
                                "nw" => Int(results[diag_idx]["num_wann"]), "nb" => cand_nb_keep[diag_idx], "mesh" => copy(diag_mesh),
                                "mode" => "shifted_correction",
                                "rms_meV" => sh_res.winner_em["rms_meV"],
                                "sp" => Int(sh_res.winner_em["true_spurious"]), "ms" => Int(sh_res.winner_em["true_missing"]),
                                "near_sp" => Int(sh_res.winner_em["near_ef_spurious"]), "near_ms" => Int(sh_res.winner_em["near_ef_missing"]),
                            ))
                            isnothing(first_pass_wall_s) && (first_pass_wall_s = round(time() - start; digits=1); report["first_pass_wall_s"] = first_pass_wall_s)
                            if _req_risk_probe && sh_res.passed && !((actual_bid_sh, _ref_sig_l) in verified_probe_sigs)
                                try
                                    _rp_pool = [[mod(0.6180339887 * i + 0.13, 1.0), mod(0.7548776662 * i + 0.29, 1.0), mod(0.5698402910 * i + 0.47, 1.0)] for i in 1:64]
                                    _rp_ev_list = Vector{Vector{Vector{Float64}}}()
                                    if hasproperty(sh_res, :winner_op) && !isnothing(sh_res.winner_op)
                                        _b_alt = sh_res.winner_beta < 0.4 ? 0.85 : 0.0
                                        push!(_rp_ev_list, ShiftedCorrection.eval_corrected_kpoints(sh_res.winner_op, _rp_pool; alphas=sh_res.winner_alphas, beta=sh_res.winner_beta))
                                        push!(_rp_ev_list, ShiftedCorrection.eval_corrected_kpoints(sh_res.winner_op, _rp_pool; alphas=sh_res.winner_alphas, beta=_b_alt))
                                    end
                                    if !isempty(_rp_ev_list)
                                        _rp_sel = FixedBasisCompress.select_high_info_probes(_rp_pool, _rp_ev_list, win; n_pick=8, n_cover=4, existing_ks=points)
                                        _rp_pts = [_rp_pool[i] for i in _rp_sel.idxs]
                                        _rr = _run_risk_probe_and_rescore!(diag_idx, actual_bid_sh, _rp_pts,
                                                ks_in -> ShiftedCorrection.eval_corrected_kpoints(sh_res.winner_op, ks_in; alphas=sh_res.winner_alphas, beta=sh_res.winner_beta),
                                                _rp_sel.reasons)
                                        if !_rr.feasible
                                            passed = false; shifted_winner_res = nothing; preferred_final_winner = nothing
                                            push!(exhausted_keys, "$(actual_bid_sh)::shifted_correction")
                                            push!(exhausted_keys, "$(_bid_l)::shifted_correction")
                                            push!(diagnostic_trace, diag)
                                            continue
                                        end
                                    end
                                catch _rp_e
                                    push!(get!(report, "warnings", String[]), "shifted risk_probe_verify skipped: $(sprint(showerror, _rp_e))")
                                end
                            end
                            push!(diagnostic_trace, diag)
                            break
                        elseif !sh_res.applied && sh_res.deliver_residual && allow_edge_stop
                            report["shifted_correction"]["delivery_decision"] = "stop_base_edge_residual_for_$(purpose_sh)"
                            diag["router_iter"] = router_iter
                            push!(diagnostic_trace, diag)
                            break
                        elseif hasproperty(sh_res, :winner_em) && !isnothing(sh_res.winner_em) && String(get(sh_res.summary, "winner_id", "raw")) != "raw"
                            # Task 118: Retain best non-passing corrected candidate separately in `results` alongside original H0!
                            _corr_m = deepcopy(results[diag_idx])
                            _cid_c = "$(actual_bid_sh)_shifted_$(sh_res.summary["winner_id"])"
                            _corr_m["candidate_id"] = _cid_c
                            _corr_m["edge_match"] = deepcopy(sh_res.winner_em)
                            haskey(sh_res.winner_em, "rms_meV") && (_corr_m["target_rms_meV"] = sh_res.winner_em["rms_meV"])
                            haskey(sh_res.winner_em, "max_meV") && (_corr_m["target_max_meV"] = sh_res.winner_em["max_meV"])
                            _corr_m["shifted_correction"] = sh_res.summary
                            _corr_m["is_shifted_candidate"] = true
                            _corr_m["rem_build_s"] = 0.0
                            hasproperty(sh_res, :winner_query_s_per_k) && isfinite(sh_res.winner_query_s_per_k) && (_corr_m["query_s_per_k_eff"] = sh_res.winner_query_s_per_k)
                            push!(results, _corr_m); push!(cand_ids, _cid_c); push!(cand_dirs, cand_dirs[diag_idx])
                            push!(cand_cfgs, deepcopy(cand_cfgs[diag_idx])); push!(cand_datas, cand_datas[diag_idx])
                            push!(cand_meshes, copy(cand_meshes[diag_idx])); push!(cand_nb_keep, cand_nb_keep[diag_idx])
                            push!(cand_auto_erfc, cand_auto_erfc[diag_idx]); push!(cand_contract, cand_contract[diag_idx])
                            push!(exhausted_keys, "$(_cid_c)::shifted_correction")
                        end
                    catch err
                        hook_exec_error = true
                        push!(get!(report, "warnings", String[]), "ShiftedAutoHook skipped due to error: $(sprint(showerror, err))")
                    end
                    # Task 113.2: Execution exceptions are NOT physical failures; attribute real failures to actual_bid_sh!
                    if hook_exec_error
                        _ek_err = "$(actual_bid_sh)::shifted_correction"
                        hook_err_counts[_ek_err] = get(hook_err_counts, _ek_err, 0) + 1
                        hook_err_counts[_ek_err] >= 2 && push!(exhausted_keys, _ek_err)
                    else
                        push!(exhausted_keys, "$(actual_bid_sh)::shifted_correction")
                        actual_bid_sh != _bid_l && (push!(exhausted_keys, "$(_bid_l)::shifted_correction"); push!(exhausted_keys, "$(_bid_l)::switch_pred::$(actual_bid_sh)"))
                        if !isnothing(sh_res_last) && hasproperty(sh_res_last, :p_dirty) && !isnothing(sh_res_last.p_dirty)
                            p_dirty_by_id[actual_bid_sh] = Bool(sh_res_last.p_dirty)
                            p_dirty_by_id[_bid_l] = Bool(sh_res_last.p_dirty)
                        elseif !isnothing(pred_P_em)
                            p_dirty_by_id[actual_bid_sh] = (Int(get(pred_P_em, "true_spurious", 0)) + Int(get(pred_P_em, "true_missing", 0)) > 0)
                        end
                        if !isnothing(sh_res_last) && hasproperty(sh_res_last, :winner_em) && !isnothing(sh_res_last.winner_em)
                            measured_trials_loop[AdaptiveLoopBridge.proposal_trial_signature(actual_bid_sh, "shifted_correction", "mesh$(join(diag_mesh,"x"))_nw$(Int(results[diag_idx]["num_wann"]))", purpose_loop, _ref_sig_l)] = sh_res_last.winner_em
                        end
                    end
                    continue
                end
                if act == "stop_report_boundary"
                    diag["router_iter"] = router_iter
                    push!(diagnostic_trace, diag)
                    break
                end

                n_res_before = length(results)
                ran_action = false
                try
                    if act == "shift_bound"
                        _sb_bmin = Int(get(_as_dec.params, "bmin", 0))
                        _sb_nw = Int(get(_as_dec.params, "nw", _cur_nw_l))
                        cfg_sb = deepcopy(cand_cfgs[diag_idx])
                        cfg_sb["subspace_opt_mode"] = "split_joint_manifold"
                        _sb_bmin > 0 && (cfg_sb["subspace_opt_split_explicit_bmin"] = _sb_bmin)
                        for _k in ("subspace_opt_split_plan", "subspace_opt_split_nrv", "subspace_opt_split_nrc"); delete!(cfg_sb, _k); end
                        ptag_sb = "router_shift_b$(_sb_bmin)_$(router_iter)"
                        push!(phases_run, ptag_sb)
                        passed = _run_phase!(ptag_sb, cfg_sb, cand_datas[diag_idx], Int[_sb_nw], diag_mesh, points, ref;
                                             auto_erfc=cand_auto_erfc[diag_idx], val_source=init_val_source, contracted=cand_contract[diag_idx])
                        push!(exhausted_keys, String(get(_as_dec.params, "exhaust_key", "$(_bid_l)::shift_bound::b$(_sb_bmin)")))
                        ran_action = length(results) > n_res_before
                        if ran_action && haskey(results[end], "edge_match")
                            measured_trials_loop[AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "shift_bound", "nw$(_sb_nw)_b$(_sb_bmin)", purpose_loop, _ref_sig_l)] = results[end]["edge_match"]
                        end
                    elseif act == "switch_mode"
                        _sw_mode = String(get(_as_dec.params, "mode", "joint_manifold"))
                        _sw_nw = Int(get(_as_dec.params, "nw", isnothing(diag_res) ? first(candidates) : Int(diag_res["num_wann"])))
                        _reused_sw = findfirst(i -> i != diag_idx && cand_meshes[i] == diag_mesh && cand_nb_keep[i] == nb_cur_loop &&
                            Int(get(results[i], "num_wann", 0)) == _sw_nw &&
                            String(get(results[i], "subspace_opt_mode_effective", get(cand_cfgs[i], "subspace_opt_mode", ""))) == _sw_mode, eachindex(results))
                        if !isnothing(_reused_sw)
                            push!(exhausted_keys, String(get(_as_dec.params, "exhaust_key", "$(_bid_l)::switch_mode::$(_sw_mode)")))
                            haskey(results[_reused_sw], "edge_match") && (measured_trials_loop[AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "switch_mode", "nw$(_sw_nw)_$(_sw_mode)", purpose_loop, _ref_sig_l)] = results[_reused_sw]["edge_match"])
                            ran_action = true
                            continue
                        end
                        cfg_sw = deepcopy(cand_cfgs[diag_idx])
                        cfg_sw["subspace_opt_mode"] = _sw_mode
                        if _sw_mode == "joint_manifold"
                            for _k in ("subspace_opt_split_explicit_bmin", "subspace_opt_split_plan", "subspace_opt_split_nrv", "subspace_opt_split_nrc"); delete!(cfg_sw, _k); end
                        end
                        ptag_sw = "router_switch_$(_sw_mode == "joint_manifold" ? "joint" : "split")_$(router_iter)"
                        push!(phases_run, ptag_sw)
                        passed = _run_phase!(ptag_sw, cfg_sw, cand_datas[diag_idx], Int[_sw_nw], diag_mesh, points, ref;
                                             auto_erfc=cand_auto_erfc[diag_idx], val_source=init_val_source, contracted=cand_contract[diag_idx])
                        push!(exhausted_keys, String(get(_as_dec.params, "exhaust_key", "$(_bid_l)::switch_mode::$(_sw_mode)")))
                        ran_action = length(results) > n_res_before
                        if ran_action && haskey(results[end], "edge_match")
                            measured_trials_loop[AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "switch_mode", "nw$(_sw_nw)_$(_sw_mode)", purpose_loop, _ref_sig_l)] = results[end]["edge_match"]
                        end
                    elseif act in ("expand_num_band", "expand_outer_buffer_and_reinit")
                        # Task 113.3: Use nb_new, req_lo, req_hi decided in the proposal directly (do not silently recompute!)
                        nb_new = haskey(_as_dec.params, "nb_new") ? Int(_as_dec.params["nb_new"]) : _nb_next_l
                        if isnothing(nb_new) || nb_new <= nb_cur_loop || nb_expand_count >= max_nb_exp
                            push!(exhausted_actions, "expand_num_band")
                            continue
                        end
                        nb_expand_count += 1
                        @info "DiagnosticRouter expanding num_band $(nb_cur_loop) -> $(nb_new) (iter=$(router_iter))"
                        _expand_ao_outer_nb!(nb_new, cur_mesh; req_lo=get(_as_dec.params, "req_lo", nothing), req_hi=get(_as_dec.params, "req_hi", nothing))
                        n_span_nb = isnothing(win) ? nf : max(nf, maximum(e -> count(<=(win[2]), e), cur_data.E) - minimum(e -> count(<(win[1]), e), cur_data.E))
                        rng_nb = hasproperty(esc_probe, :range) ? _nw_range_for(cur_data, cur_cfg) : nothing
                        esc_nb = (!isnothing(rng_nb) && rng_nb.ok) ?
                            NWFeasible.metal_escalation(tested_mesh_nws, rng_nb; nb=cur_nb_keep, spinful=is_soc_trs) :
                            DiagnosticRouter.propose_nw_escalation(
                            tested_mesh_nws, nf, n_span_nb, cur_nb_keep;
                            is_metal=is_3d_entangled_metal, spinful=is_soc_trs, max_steps=2,
                        )
                        nws_nb = !isempty(esc_nb.candidates) ? esc_nb.candidates : Int[clamp(isnothing(diag_res) ? first(candidates) : Int(diag_res["num_wann"]), nf, cur_nb_keep)]
                        cfg_nb = _restore_full_budget!(deepcopy(cfg), opts)
                        cfg_nb["kmesh"] = copy(cur_mesh)
                        cfg_nb["num_band"] = cur_nb_keep
                        cfg_nb["scdm_allow_rank_deficient_init"] = true
                        cfg_nb["scdm_entanglement"] = "erfc"
                        cfg_nb["subspace_opt_mode"] = get(cfg, "subspace_opt_mode", "split_joint_manifold")
                        cfg_nb["subspace_opt_optimizer"] = get(cfg, "subspace_opt_optimizer", "cg")
                        if !isnothing(win) && is_3d_entangled_metal && !haskey(opts, "subspace_opt_mode")
                            cfg_nb["subspace_opt_mode"] = get(cand_cfgs[diag_idx], "subspace_opt_mode", get(cfg, "subspace_opt_mode", "split_joint_manifold"))
                            cfg_nb["subspace_opt_optimizer"] = get(cand_cfgs[diag_idx], "subspace_opt_optimizer", get(cfg, "subspace_opt_optimizer", "cg"))
                            cfg_nb["subspace_opt_mode"] == "joint_manifold" && delete!(cfg_nb, "subspace_opt_split_explicit_bmin")
                            cfg_nb["subspace_opt_seconds"] = min(Float64(get(cfg_nb, "subspace_opt_seconds", 60.0)), 60.0)
                            cfg_nb["subspace_opt_post_mlwf_seconds"] = min(Float64(get(cfg_nb, "subspace_opt_post_mlwf_seconds", 45.0)), 45.0)
                        end
                        ptag_nb = "router_nb_expand_$(nb_expand_count)"
                        push!(phases_run, ptag_nb)
                        passed = _run_phase!(ptag_nb, cfg_nb, cur_data, nws_nb, cur_mesh, points, ref;
                                             auto_erfc=true, val_source=init_val_source, contracted=cur_contract)
                        if auto_esc
                            delete!(exhausted_actions, "escalate_nw")
                            action_stall_counts["escalate_nw"] = 0
                        end
                        ran_action = length(results) > n_res_before
                    elseif act == "descend_nw"   # task 46/136: use exact unified target_nw from proposal
                        nw_dn = !isnothing(_desc_tnw) ? _desc_tnw : ((isnothing(diag_res) || isnothing(rng_cur) || !rng_cur.ok) ? nothing :
                            MetalSearch.descend_nw(Int(diag_res["num_wann"]), Int(rng_cur.nw_lo); frac=0.05))
                        did_descend = true
                        push!(exhausted_actions, "descend_nw")
                        isnothing(nw_dn) && continue
                        cfg_dn = _restore_full_budget!(deepcopy(cand_cfgs[diag_idx]), opts)
                        push!(phases_run, "refined_descend")
                        @info "MetalSearch NW step down $(diag_res["num_wann"]) -> $(nw_dn) on $(cur_mesh)"
                        passed = _run_phase!("refined_descend", cfg_dn, cur_data, Int[nw_dn], cur_mesh, points, ref;
                                             auto_erfc=cand_auto_erfc[diag_idx], val_source=init_val_source,
                                             contracted=cur_contract)
                        # Task 60: if both refined endpoints (e.g. 280 and 256) remain incomplete and gap >= 16, try ONE interior midpoint
                        nw_prev_hi = Int(diag_res["num_wann"])
                        if !passed && (nw_prev_hi - nw_dn >= 16)
                            nw_mid_ref = 8 * round(Int, (nw_dn + (nw_prev_hi - nw_dn) / 3.0) / 8.0)
                            if !(nw_dn < nw_mid_ref < nw_prev_hi)
                                nw_mid_ref = 8 * round(Int, 0.5 * (nw_dn + nw_prev_hi) / 8.0)
                            end
                            if nw_dn < nw_mid_ref < nw_prev_hi
                                push!(phases_run, "refined_midpoint")
                                @info "Task 60: refined endpoints $(nw_prev_hi) and $(nw_dn) both incomplete; probing interior NW=$(nw_mid_ref)"
                                passed = _run_phase!("refined_midpoint", cfg_dn, cur_data, Int[nw_mid_ref], cur_mesh, points, ref;
                                                     auto_erfc=cand_auto_erfc[diag_idx], val_source=init_val_source,
                                                     contracted=cur_contract)
                            end
                        end
                        ran_action = length(results) > n_res_before
                        if ran_action && haskey(results[end], "edge_match")
                            AdaptiveLoopBridge.record_best_trial!(measured_trials_loop, AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "descend_nw", AdaptiveLoopBridge.trial_params_tag("descend_nw"; nw=Int(results[end]["num_wann"])), purpose_loop, _ref_sig_l), results[end]["edge_match"], AdaptiveSelector; tol_meV=tol_loop, purpose=purpose_loop)
                        end
                    elseif act in ("escalate_nw", "expand_nw_and_outer_nb")
                        ran_action = _step_nw_escalate!(esc_probe, can_exp_nb_cur)
                        if !ran_action
                            push!(exhausted_actions, String(act))
                            continue
                        end
                        if length(results) > n_res_before && haskey(results[end], "edge_match")
                            _act_rec = String(act)
                            _nb_rec = _act_rec == "expand_nw_and_outer_nb" ? Int(get(results[end], "outer_nb", nb_cur_loop)) : nothing
                            AdaptiveLoopBridge.record_best_trial!(measured_trials_loop, AdaptiveLoopBridge.proposal_trial_signature(_bid_l, _act_rec, AdaptiveLoopBridge.trial_params_tag(_act_rec; nw=Int(results[end]["num_wann"]), nb=_nb_rec), purpose_loop, _ref_sig_l), results[end]["edge_match"], AdaptiveSelector; tol_meV=tol_loop, purpose=purpose_loop)
                        end
                    elseif act == "switch_disentanglement_or_smooth_freeze"
                        if is_dense_cell && !is_soc_trs && !pdwf_done && cur_mesh == mesh
                            _phase2a_pdwf!()
                            pdwf_done = true
                            ran_action = length(results) > n_res_before
                        end
                        if !passed && !ran_action && !did_smv_joint
                            did_smv_joint = true
                            ran_action = _step_smv_joint!(cur_data, cur_cfg, cur_mesh, cur_contract)
                        end
                        if !passed && !ran_action && !did_smooth_freeze
                            did_smooth_freeze = true
                            ran_action = _step_smooth_freeze!(cur_data, cur_cfg, cur_mesh, cur_contract)
                        end
                        if !passed && !ran_action && can_multicut && !did_multicut && !isempty(alt_cuts)
                            did_multicut = true
                            ran_action = _step_multicut!()
                        end
                        if !passed && !ran_action && is_dense_cell && !did_tail_ao
                            did_tail_ao = true
                            ran_action = _step_tail_ao!()
                        end
                        if !ran_action
                            push!(exhausted_actions, "disentangle")
                            continue
                        end
                    elseif act == "dir_expand_nw"
                        _de_r = Int(get(_as_dec.params, "expand_r", 2))
                        _de_nw = Int(get(_as_dec.params, "target_nw", _cur_nw_l + _de_r))
                        push!(exhausted_keys, String(get(_as_dec.params, "exhaust_key", "$(_bid_l)::dir_expand_nw::nw$(_de_nw)")))
                        _u_p = joinpath(cand_dirs[diag_idx], "U_optimized.h5")
                        if isfile(_u_p) && _de_nw <= nb_cur_loop
                            try
                                _U0 = h5read(_u_p, "U_optimized")
                                _nk_d = size(_U0, 3); _nb_d = size(_U0, 1)
                                _U_list = [Matrix{ComplexF64}(_U0[:, :, ik]) for ik in 1:_nk_d]
                                _edges = [[(Int(nb.k_index), Matrix{ComplexF64}(nb.overlap)) for nb in kp.neighbors] for kp in cand_datas[diag_idx].K]
                                _seed_list = Vector{Matrix{ComplexF64}}(undef, _nk_d)
                                for ik in 1:_nk_d
                                    _ek = cand_datas[diag_idx].E[ik]
                                    _Uk = _U_list[ik]
                                    _idx_near = findall(e -> (win[1] - 0.5) <= e <= (win[2] + 0.5), _ek)
                                    if !isempty(_idx_near)
                                        _Esub = zeros(ComplexF64, _nb_d, length(_idx_near))
                                        for (j, ib) in enumerate(_idx_near); _Esub[ib, j] = 1.0; end
                                        _R = _Esub .- _Uk * (_Uk' * _Esub)
                                        _rn = [norm(@view(_R[:, j])) for j in 1:size(_R, 2)]
                                        _keep = findall(>(0.05), _rn)
                                        _seed_list[ik] = isempty(_keep) ? zeros(ComplexF64, _nb_d, 0) : _R[:, _keep[sortperm(_rn[_keep]; rev=true)[1:min(4, length(_keep))]]]
                                    else
                                        _seed_list[ik] = zeros(ComplexF64, _nb_d, 0)
                                    end
                                end
                                _tr = ResidualWiring.transport_seeds_to_mesh(_U_list, cand_datas[diag_idx].E, _seed_list, _edges, win; expand_r=_de_r)
                                !_tr.has_seeds && continue
                                _U_exp = _tr.U_out
                                _U3 = zeros(ComplexF64, _nb_d, _tr.nw_out, _nk_d)
                                for ik in 1:_nk_d; _U3[:, :, ik] .= _U_exp[ik]; end
                                _ws_de = joinpath(out, "warm_dir_expand_nw$(_de_nw)_$(router_iter).h5")
                                h5open(_ws_de, "w") do f; write(f, "U_optimized", _U3); end
                                _cfg_de = _restore_full_budget!(deepcopy(cand_cfgs[diag_idx]), opts)
                                _cfg_de["warm_start_U_path"] = _ws_de
                                push!(phases_run, "dir_expand_nw_$(_de_nw)")
                                passed = _run_phase!("dir_expand_nw_$(_de_nw)", _cfg_de, cand_datas[diag_idx], Int[_de_nw], diag_mesh, points, ref;
                                                     auto_erfc=cand_auto_erfc[diag_idx], val_source=init_val_source, contracted=cand_contract[diag_idx])
                                ran_action = length(results) > n_res_before
                                if ran_action && haskey(results[end], "edge_match")
                                    AdaptiveLoopBridge.record_best_trial!(measured_trials_loop, AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "dir_expand_nw", AdaptiveLoopBridge.trial_params_tag("dir_expand_nw"; nw=_de_nw), purpose_loop, _ref_sig_l), results[end]["edge_match"], AdaptiveSelector; tol_meV=tol_loop, purpose=purpose_loop)
                                end
                            catch _de_err
                                push!(get!(report, "warnings", String[]), "dir_expand_nw skipped: $(sprint(showerror, _de_err))")
                            end
                        end
                    elseif act == "neighbor_prune_nw"
                        _pr_nw = Int(get(_as_dec.params, "target_nw", _cur_nw_l - 8))
                        push!(exhausted_keys, String(get(_as_dec.params, "exhaust_key", "$(_bid_l)::neighbor_prune_nw::nw$(_pr_nw)")))
                        _u_p = joinpath(cand_dirs[diag_idx], "U_optimized.h5")
                        if isfile(_u_p) && _pr_nw > 0 && _pr_nw < _cur_nw_l && !isnothing(win)
                            try
                                _U0 = h5read(_u_p, "U_optimized")
                                _nk_d = size(_U0, 3)
                                _U_list = [Matrix{ComplexF64}(_U0[:, :, ik]) for ik in 1:_nk_d]
                                _edges = [[(Int(nb.k_index), Matrix{ComplexF64}(nb.overlap), Float64(nb.weight)) for nb in kp.neighbors] for kp in cand_datas[diag_idx].K]
                                _frz_l = [findall(e -> win[1] <= e <= win[2], cand_datas[diag_idx].E[ik]) for ik in 1:_nk_d]
                                _Havg_pr = zeros(ComplexF64, _cur_nw_l, _cur_nw_l)
                                for ik in 1:_nk_d
                                    _Uk = _U_list[ik]
                                    _w_pr = [((win[1] - 0.1) <= e <= (win[2] + 0.1)) ? 1.0 : 0.0 for e in cand_datas[diag_idx].E[ik]]
                                    _Havg_pr .+= _Uk' * (Diagonal(_w_pr) * _Uk)
                                end
                                _Havg_pr .= 0.5 .* (_Havg_pr .+ _Havg_pr')
                                _Fpr = eigen(Hermitian(_Havg_pr))
                                _Tref_pr = Matrix{ComplexF64}(_Fpr.vectors[:, sortperm(_Fpr.values; rev=true)[1:_pr_nw]])
                                _pr_res = FixedBasisCompress.smooth_neighbor_subspace_prune(_U_list, _edges, _frz_l, _pr_nw; T_ref=_Tref_pr)
                                if _pr_res.ok
                                    _U3 = zeros(ComplexF64, size(_U0, 1), _pr_nw, _nk_d)
                                    for ik in 1:_nk_d; _U3[:, :, ik] .= _pr_res.U_out[ik]; end
                                    _ws_pr = joinpath(out, "warm_nbr_prune_nw$(_pr_nw)_$(router_iter).h5")
                                    h5open(_ws_pr, "w") do f; write(f, "U_optimized", _U3); end
                                    _cfg_pr = _restore_full_budget!(deepcopy(cand_cfgs[diag_idx]), opts)
                                    _cfg_pr["warm_start_U_path"] = _ws_pr
                                    push!(phases_run, "neighbor_prune_nw_$(_pr_nw)")
                                    passed = _run_phase!("neighbor_prune_nw_$(_pr_nw)", _cfg_pr, cand_datas[diag_idx], Int[_pr_nw], diag_mesh, points, ref;
                                                         auto_erfc=cand_auto_erfc[diag_idx], val_source=init_val_source, contracted=cand_contract[diag_idx])
                                    ran_action = length(results) > n_res_before
                                    if ran_action && haskey(results[end], "edge_match")
                                        AdaptiveLoopBridge.record_best_trial!(measured_trials_loop, AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "neighbor_prune_nw", AdaptiveLoopBridge.trial_params_tag("neighbor_prune_nw"; nw=_pr_nw), purpose_loop, _ref_sig_l), results[end]["edge_match"], AdaptiveSelector; tol_meV=tol_loop, purpose=purpose_loop)
                                    end
                                end
                            catch _pr_err
                                push!(get!(report, "warnings", String[]), "neighbor_prune_nw skipped: $(sprint(showerror, _pr_err))")
                            end
                        end
                    elseif act == "polish_optimizer_budget"
                        if did_polish || isnothing(diag_res)
                            push!(exhausted_actions, "polish_opt")
                            continue
                        end
                        did_polish = true
                        push!(exhausted_actions, "polish_opt")
                        cfg_pol = _restore_full_budget!(deepcopy(cand_cfgs[diag_idx]), opts)
                        u_ws_pol = joinpath(cand_dirs[diag_idx], "U_optimized.h5")
                        isfile(u_ws_pol) && (cfg_pol["warm_start_U_path"] = u_ws_pol)
                        push!(phases_run, "polished_winner")
                        passed = _run_phase!("polished_winner", cfg_pol, cand_datas[diag_idx], Int[Int(diag_res["num_wann"])],
                                             cand_meshes[diag_idx], points, ref;
                                             auto_erfc=cand_auto_erfc[diag_idx], val_source=init_val_source,
                                             contracted=cand_contract[diag_idx])
                        ran_action = length(results) > n_res_before
                    elseif act == "refine_anisotropic_kmesh"
                        if isnothing(nm_cur)
                            push!(exhausted_actions, "refine_kmesh")
                            continue
                        end
                        ran_action = _step_kmesh_refine!(diag_idx, nm_cur)
                        ran_action && (did_shifted_correction = false; delete!(exhausted_actions, "shifted_correction"))
                        if ran_action && length(results) > n_res_before && haskey(results[end], "edge_match")
                            measured_trials_loop[AdaptiveLoopBridge.proposal_trial_signature(_bid_l, "refine_anisotropic_kmesh", "mesh$(join(nm_cur, "x"))", purpose_loop, _ref_sig_l)] = results[end]["edge_match"]
                        end
                        if !ran_action
                            push!(exhausted_actions, "refine_kmesh")
                            continue
                        end
                        # New k-mesh opens fresh N_W / smooth-freeze headroom
                        if auto_esc
                            action_stall_counts["escalate_nw"] = 0
                            delete!(exhausted_actions, "escalate_nw")
                            action_stall_counts["expand_num_band"] = 0
                            delete!(exhausted_actions, "expand_num_band")
                        end
                        if can_auto_recover
                            action_stall_counts["disentangle"] = 0
                            delete!(exhausted_actions, "disentangle")
                            did_smooth_freeze = false
                        end
                    else
                        push!(diagnostic_trace, diag)
                        break
                    end
                catch err
                    push!(get!(report, "warnings", String[]), "DiagnosticRouter action $(act) skipped due to error: $(sprint(showerror, err))")
                    push!(exhausted_actions, fam)
                    continue
                end

                cur_best_after = choose_candidate(results)
                rms_g1 = isnothing(cur_best_after) ? Inf : Float64(something(get(cur_best_after, "target_rms_meV", Inf), Inf))
                ms_g1 = _metric_missing(cur_best_after)
                gh_g1 = _metric_ghosts(cur_best_after)
                step_best = length(results) > n_res_before ? choose_candidate(results[(n_res_before + 1):end]) : nothing
                rms_s1 = isnothing(step_best) ? Inf : Float64(something(get(step_best, "target_rms_meV", Inf), Inf))
                ms_s1 = _metric_missing(step_best)
                gh_s1 = _metric_ghosts(step_best)
                improved = if haskey(something(diag_res, Dict()), "edge_match")   # task 47: same quantities as the choice
                    MetalSearch.step_better(cur_best_all, cur_best_after, tol_loop) ||
                        (ran_action && MetalSearch.step_better(diag_res, step_best, tol_loop))
                else
                    DiagnosticRouter.action_made_progress(rms_g0, ms_g0, gh_g0, rms_g1, ms_g1, gh_g1, tol_loop) ||
                        (ran_action && DiagnosticRouter.action_made_progress(rms_d0, ms_d0, gh_d0, rms_s1, ms_s1, gh_s1, tol_loop))
                end
                if improved
                    action_stall_counts[fam] = 0
                else
                    action_stall_counts[fam] = get(action_stall_counts, fam, 0) + 1
                    action_stall_counts[fam] >= 2 && push!(exhausted_actions, fam)
                end
                prev_best_rms = rms_d0
                prev_best_ms = ms_d0
                prev_best_gh = gh_d0

                dt_iter = max(time() - t_iter_start, 1e-3)
                g_res = DiagnosticRouter.evaluate_global_gain(
                    rms_g0, ms_g0, gh_g0, rms_g1, ms_g1, gh_g1, dt_iter, tol_loop;
                    no_gain_streak=global_no_gain_streak,
                    has_untried_kmesh=(!isnothing(nm_cur) && !("refine_kmesh" in exhausted_actions) &&
                                       kmesh_refine_count == 0 &&
                                       (any(ax -> p_axes_ref[ax] && diag_mesh[ax] == 1, 1:3) || maximum(ed_cur) > max(0.5 * tol_loop, 0.5))),
                    kmesh_refined_once=(kmesh_refine_count > 0 || isnothing(nm_cur)),
                )
                reset_space = ran_action && (act in ("refine_anisotropic_kmesh", "expand_num_band", "expand_outer_buffer_and_reinit"))
                global_no_gain_streak = reset_space ? 0 : g_res.new_streak

                diag["step_seconds"] = round(dt_iter; digits=2)
                diag["gain_meV_per_s"] = isfinite(g_res.gain_meV_per_s) ? round(g_res.gain_meV_per_s; digits=5) : nothing
                diag["router_iter"] = router_iter
                diag["rms_after_meV"] = isfinite(rms_g1) ? rms_g1 : nothing
                diag["missing_after"] = ms_g1 == typemax(Int) ? nothing : ms_g1
                diag["ghosts_after"] = gh_g1 == typemax(Int) ? nothing : gh_g1
                diag["improved"] = improved
                diag["action_stall_count"] = get(action_stall_counts, fam, 0)
                if !reset_space && g_res.force_kmesh_first && !passed
                    diag["forced_kmesh_escape"] = true
                    push!(exhausted_actions, "disentangle")
                    push!(exhausted_actions, "escalate_nw")
                    push!(exhausted_actions, "expand_num_band")
                    push!(exhausted_actions, "polish_opt")
                elseif !reset_space && g_res.should_stop && !passed
                    diag["global_early_stop"] = true
                    push!(diagnostic_trace, diag)
                    break
                end
                push!(diagnostic_trace, diag)
                passed && break
            end
        end
        report["refine_seeds"] = [Dict("phase" => results[i]["phase"], "num_wann" => results[i]["num_wann"],
                                       "outer_nb" => cand_nb_keep[i]) for i in refine_seeds]
        report["diagnostic_trace"] = diagnostic_trace
        report["adaptive_trajectory"] = adaptive_trajectory
        if passed && !isnothing(win) && Bool(get(opts, "enable_post_pass_compress", true)) &&
           (lowercase(String(get(opts, "purpose", get(opts, "compress_purpose", "path")))) in ("minimal_dimension", "full_window", "strict"))
            try
                _w_post = !isnothing(preferred_final_winner) ? preferred_final_winner : choose_candidate(results; tol_meV=tol_loop)
                if !isnothing(_w_post)
                    _wi_post = something(findfirst(r -> r === _w_post, results), 1)
                    _mdir_post = cand_dirs[_wi_post]
                    _deliv_m = (!isnothing(shifted_winner_res) && hasproperty(shifted_winner_res, :winner_op) && !isnothing(shifted_winner_res.winner_op)) ?
                        (; mode=:factored, nw=size(shifted_winner_res.winner_op.H0_b, 1), op=shifted_winner_res.winner_op,
                           alphas=collect(Float64, shifted_winner_res.winner_alphas), beta=Float64(shifted_winner_res.winner_beta)) :
                        ShiftedDeliveryIO.load_delivered_operator(_mdir_post)
                    if _deliv_m.mode == :factored && !isempty(points) && !isnothing(ref_full) && length(ref_full) == length(points)
                        _jc = JointCompress.joint_compress_search(_deliv_m, points, ref_full, win, ShiftedCorrection, FewbandLib.EdgeMatch;
                                ef=ef, tol_meV=tol_loop, n_each=10, beam_width=3, max_joint_evals=12)
                        _best_T = nothing; _best_nw = _deliv_m.nw; _best_path = "mother"
                        if !isempty(_jc.joint_results) && _jc.joint_results[1].pass
                            _best_T = _jc.joint_results[1].T; _best_nw = size(_best_T, 2); _best_path = "joint2"
                        elseif !isempty(_jc.beam_results) && _jc.beam_results[1].pass
                            _best_T = _jc.beam_results[1].T; _best_nw = size(_best_T, 2); _best_path = "beam"
                        elseif !isempty(_jc.pass_1)
                            _best_T = _jc.pass_1[1].T; _best_nw = size(_best_T, 2); _best_path = "single"
                        end
                        if !isnothing(_best_T) && _best_nw < _deliv_m.nw
                            _deliv_sub = FixedBasisCompress.compress_delivered_operator(_deliv_m, _best_T)
                            _cdir = joinpath(out, "compressed_delivery")
                            JointCompress.save_compressed_delivery(_cdir, _deliv_sub, _best_T; parent_dir=_mdir_post,
                                meta=Dict{String,Any}("path"=>_best_path, "win"=>Float64[win[1], win[2]], "ef"=>ef))
                            _reloaded = ShiftedDeliveryIO.load_delivered_operator(_cdir)
                            _ev_rel = ShiftedDeliveryIO.eval_delivered_kpoints(_reloaded, points)
                            _em_rel = FewbandLib.EdgeMatch.score_reference(Dict("window"=>Float64[win[1], win[2]], "true_ef"=>ef, "ef"=>ef, "ref_full"=>ref_full), _ev_rel)
                            _ok_rel = AdaptiveSelector.is_feasible_model(_em_rel; tol_meV=tol_loop, purpose="full_window")
                            report["post_pass_compression"] = Dict{String,Any}(
                                "parent_nw"=>_deliv_m.nw, "compressed_nw"=>_reloaded.nw, "path"=>_best_path,
                                "dir"=>_cdir, "reloaded_feasible"=>_ok_rel,
                                "sp"=>Int(_em_rel["true_spurious"]), "ms"=>Int(_em_rel["true_missing"]),
                                "rms_meV"=>Float64(_em_rel["rms_meV"]), "elapsed_s"=>_jc.elapsed_s)
                        end
                    end
                end
            catch _pc_err
                push!(get!(report, "warnings", String[]), "post_pass_compression skipped: $(sprint(showerror, _pc_err))")
            end
        end

        # V5/V6 precision-constrained downward N_W compression (reuses winner's AO & overlap data; zero AO re-solve)
        function _step_nw_compress!()
            pre_compress_winner = choose_candidate(results; tol_meV=tol_loop)
            isnothing(pre_compress_winner) && return
            nw_floor = (is_soc_trs && isodd(nf)) ? nf + 1 : nf
            nw_hi = Int(pre_compress_winner["num_wann"])
            init_nw = nw_hi
            em_hi = get(pre_compress_winner, "edge_match", nothing)
            is_metal_comp = !isnothing(em_hi)
            rms_hi = is_metal_comp ?
                     Float64(something(get(em_hi, "rms_meV", nothing), get(pre_compress_winner, "target_rms_meV", Inf), Inf)) :
                     Float64(something(get(pre_compress_winner, "target_rms_meV", Inf), Inf))
            comp_purpose = lowercase(String(get(opts, "compress_purpose", is_metal_comp ? "path" : "always")))
            exp_qk = haskey(opts, "expected_query_k") ? Float64(opts["expected_query_k"]) : 0.0
            if is_metal_comp && (comp_purpose in ("path", "never", "off") || (comp_purpose != "always" && exp_qk <= 0.0))
                _skip_r = comp_purpose in ("path", "never", "off") ? "purpose_$(comp_purpose)" : "no_query_workload_Q"
                @info "Task 117: skipping metal NW compression ($(_skip_r)); delivering passing NW=$(nw_hi)"
                report["nw_compression"] = Dict{String,Any}(
                    "skipped" => true, "reason" => _skip_r,
                    "pre_compress_nw" => init_nw, "final_nw" => nw_hi,
                )
                return
            end
            if is_metal_comp && comp_purpose != "always" && exp_qk > 0.0
                est_saved_per_k = Float64(get(opts, "query_saved_per_k_s", 0.0))
                q_star = compression_breakeven(Float64(get(opts, "compress_est_seconds", 300.0)), est_saved_per_k)
                if exp_qk < q_star
                    @info "Task 57: skipping metal NW compression (expected_query_k=$(exp_qk) < Q*=$(q_star)); keeping NW=$(nw_hi)"
                    report["nw_compression"] = Dict{String,Any}(
                        "skipped" => true, "reason" => "below_breakeven",
                        "expected_query_k" => exp_qk, "q_star" => isfinite(q_star) ? round(q_star; digits=1) : nothing,
                        "pre_compress_nw" => init_nw, "final_nw" => nw_hi,
                    )
                    return
                end
            end
            comp_ok_rms = is_metal_comp ? (rms_hi <= tol_loop) : (rms_hi <= 0.75 * tol_loop)
            (nw_hi >= max(nw_floor + 6, 16) && isfinite(rms_hi) && comp_ok_rms) || return

            win_idx = something(findfirst(r -> r === pre_compress_winner, results), 1)
            comp_mesh = cand_meshes[win_idx]
            comp_data = cand_datas[win_idx]
            comp_erfc = cand_auto_erfc[win_idx]
            comp_contract = cand_contract[win_idx]
            cfg_c = deepcopy(cand_cfgs[win_idx])
            if get(cfg_c, "init_method", "scdm") in ("pdwf", "pdwf_seed")
                cfg_c["init_method"] = "scdm"
                for k_pd in ("pdwf_projector_ids", "pdwf_mandatory_frozen_ids", "pdwf_froz_max_eV", "pdwf_pmax", "pdwf_pmin", "warm_start_U_path")
                    delete!(cfg_c, k_pd)
                end
                cfg_c["scdm_frozen"] = true
                cfg_c["subspace_opt_mode"] = get(cfg, "subspace_opt_mode", "split_joint_manifold")
                cfg_c["subspace_opt_optimizer"] = get(cfg, "subspace_opt_optimizer", "cg")
                comp_erfc = true
            end
            cfg_c["subspace_opt_iters"] = min(Int(get(cfg_c, "subspace_opt_iters", 500)), 500)
            cfg_c["subspace_opt_seconds"] = min(Float64(get(cfg_c, "subspace_opt_seconds", 90.0)), 90.0)
            cfg_c["subspace_opt_post_mlwf_seconds"] = min(Float64(get(cfg_c, "subspace_opt_post_mlwf_seconds", 45.0)), 45.0)
            if get(cfg_c, "use_MLWF", false)
                cfg_c["mlwf_seconds"] = min(Float64(get(cfg_c, "mlwf_seconds", 60.0)), 60.0)
            end

            _adj_nw(w, hi) = begin
                x = clamp(round(Int, w), nw_floor, hi - 1)
                (is_soc_trs && isodd(x)) ? (x + 1 < hi ? x + 1 : max(nw_floor, x - 1)) : x
            end

            tried_nws = Set{Int}(Int[Int(r["num_wann"]) for r in results if haskey(r, "num_wann") && get(r, "kmesh", mesh) == comp_mesh])
            trials_log = Dict{String,Any}[]
            t_comp0 = time()
            while length(trials_log) < 4 && (time() - t_comp0 < 180.0) && nw_hi > nw_floor
                nw_try = is_metal_comp ?
                         metal_first_compress_nw(nw_hi, nw_floor; frac=isempty(trials_log) ? 0.93 : 0.94, q=8, spinful=is_soc_trs) :
                         _adj_nw(floor(Int, 0.75 * nw_hi), nw_hi)
                (nw_try >= nw_hi || (nw_try in tried_nws)) && break
                push!(tried_nws, nw_try)
                n_prev = length(results)
                _run_phase!("compress_nw_$(nw_try)", cfg_c, comp_data, Int[nw_try], comp_mesh, points, ref;
                            auto_erfc=comp_erfc, val_source=init_val_source, contracted=comp_contract)
                length(results) > n_prev || break
                tr = results[end]
                ok_t = FewbandLib.is_compression_feasible(tr, tol_loop; safety_margin=0.80, max_ratio=2.5)
                tr["compression_trial"] = true
                tr["compression_accepted"] = ok_t
                push!(trials_log, Dict{String,Any}(
                    "num_wann" => nw_try, "feasible" => ok_t,
                    "rms_meV" => get(tr, "target_rms_meV", nothing),
                    "max_meV" => get(tr, "target_max_meV", nothing),
                ))
                if ok_t
                    nw_hi = nw_try
                else
                    tr_miss = is_metal_comp ? Int(get(get(tr, "edge_match", Dict()), "true_missing", 0)) : 0
                    if is_metal_comp && tr_miss >= 5
                        @info "Task 57: metal compression NW=$(nw_try) introduced $(tr_miss) true misses; stopping and keeping NW=$(nw_hi)"
                        break
                    end
                    nw_lo = nw_try
                    nw_mid_raw = div(nw_lo + nw_hi, 2)
                    nw_mid = (is_soc_trs && isodd(nw_mid_raw)) ? (nw_mid_raw + 1 < nw_hi ? nw_mid_raw + 1 : nw_mid_raw - 1) : nw_mid_raw
                    if nw_lo < nw_mid < nw_hi && !(nw_mid in tried_nws) && length(trials_log) < 4 && (time() - t_comp0 < 180.0)
                        push!(tried_nws, nw_mid)
                        n_prev_m = length(results)
                        _run_phase!("compress_nw_$(nw_mid)", cfg_c, comp_data, Int[nw_mid], comp_mesh, points, ref;
                                    auto_erfc=comp_erfc, val_source=init_val_source, contracted=comp_contract)
                        if length(results) > n_prev_m
                            tr_m = results[end]
                            ok_m = FewbandLib.is_compression_feasible(tr_m, tol_loop; safety_margin=0.80, max_ratio=2.5)
                            tr_m["compression_trial"] = true
                            tr_m["compression_accepted"] = ok_m
                            push!(trials_log, Dict{String,Any}(
                                "num_wann" => nw_mid, "feasible" => ok_m, "midpoint" => true,
                                "rms_meV" => get(tr_m, "target_rms_meV", nothing),
                                "max_meV" => get(tr_m, "target_max_meV", nothing),
                            ))
                            ok_m && (nw_hi = nw_mid)
                        end
                    end
                    break
                end
            end
            post_winner = choose_candidate(results; tol_meV=tol_loop)
            rolled_back = (isnothing(post_winner) || Int(post_winner["num_wann"]) == init_nw)
            if !isnothing(post_winner) && get(post_winner, "compression_trial", false) == true && get(post_winner, "compression_accepted", false) != true
                error("Internal invariant violated: rejected compression trial was selected")
            end
            !isempty(trials_log) && (report["nw_compression"] = Dict{String,Any}(
                "pre_compress_nw" => init_nw, "initial_nw" => init_nw,
                "final_nw" => nw_hi, "rolled_back" => rolled_back,
                "elapsed_s" => round(time() - t_comp0; digits=2), "trials" => trials_log,
            ))
        end

        if is_3d_entangled_metal && passed && !did_shifted_correction && !haskey(report, "shifted_correction")
            report["shifted_correction"] = Dict{String,Any}("triggered" => false, "applied" => false,
                "d_computed" => false, "reason" => "internal_clean_within_tol", "elapsed_s" => 0.0)
        end
        if passed && auto_esc && !haskey(opts, "num_wann") && !haskey(opts, "num_wann_candidates") &&
           !(shifted_winner_idx > 0 && !isnothing(shifted_winner_res) && shifted_winner_res.applied)
            _step_nw_compress!()
        end

        # Optional --reference-dft <dir>: separate input H vs DFT error (constant-shift aligned + band gap diff)
        if hasproperty(cli, :reference_dft) && !isnothing(cli.reference_dft)
            try
                d_dft_raw = (realpath(cli.reference_dft) == realpath(pre)) ? d_raw : solver_inputs(cli.reference_dft)
                spin_dft, _ = detect_spin_mode(d_dft_raw)
                d_dft = spin_dft == "collinear" ? channel_inputs(d_dft_raw, opts["spin_channel"]) : d_dft_raw
                ef_dft = Float64(something(d_dft.fermi_energy_eV, ef))
                dense_dft = PhysicalPredicates.use_dense_eigensolver(d_dft.H, d_dft.n; min_dense_n=512)
                _, _, dft_full = reference_spectra(d_dft, vec(points), ef_dft, hw, cfg, nothing;
                                                   trs=job.is_real_hs(d_dft.H, d_dft.S), dense=dense_dft,
                                                   win=(ef_dft - 2.0, ef_dft + 2.0), true_ef=ef_dft)
                cmp_dft = constant_shift_band_error(ref, dft_full; ef_in=ef, ef_ref=ef_dft,
                                                    E_in_full=ref_full, E_ref_full=dft_full)
                cmp_dft["reference_dft"] = cli.reference_dft
                cmp_dft["validation_set_source"] = init_val_source
                cmp_dft["validation_points"] = length(vec(points))
                report["input_vs_dft"] = cmp_dft
            catch err
                push!(get!(report, "warnings", String[]), "Reference DFT comparison failed: $(sprint(showerror, err))")
            end
        end

        _purpose_fin = lowercase(String(get(opts, "purpose", get(opts, "compress_purpose", "path"))))
        _q_fin = haskey(opts, "expected_query_k") ? Float64(opts["expected_query_k"]) : nothing
        for (_rfi, _rf) in enumerate(results)
            haskey(_rf, "rem_build_s") || (_rf["rem_build_s"] = 0.0)
            if !isnothing(_q_fin) && _q_fin > 0.0 && !isfinite(Float64(get(_rf, "query_s_per_k_eff", get(_rf, "query_s_per_k", NaN)))) && _rfi <= length(cand_dirs)
                try
                    _ks_qm = [Float64.(k) for k in vec(points)]
                    if !isempty(_ks_qm) && isfile(joinpath(cand_dirs[_rfi], "hr.dat"))
                        _mq = ShiftedCorrection.load_base_model(cand_dirs[_rfi])
                        _oq = ShiftedCorrection.prepare_factored_operator(_mq, Any[]; keep_frac=1.0, win=(isnothing(win) ? (-1e9, 1e9) : win), compact=true)
                        ShiftedCorrection.eval_corrected_kpoints(_oq, _ks_qm[1:1]; alphas=(0.0, 0.0, 0.0))
                        _rf["query_s_per_k_eff"] = (@elapsed ShiftedCorrection.eval_corrected_kpoints(_oq, _ks_qm; alphas=(0.0, 0.0, 0.0))) / length(_ks_qm)
                    end
                catch; end
            end
        end
        _pref_fin = (@isdefined(preferred_final_winner) && !isnothing(preferred_final_winner)) ? preferred_final_winner :
                    (shifted_winner_idx > 0 && shifted_winner_idx <= length(results) ? results[shifted_winner_idx] : nothing)
        chosen = choose_candidate(results; tol_meV=tol_loop, purpose=_purpose_fin, Q_query=_q_fin, preferred_winner=_pref_fin)
        isnothing(chosen) && (chosen = first(results))
        chosen_idx = something(findfirst(r -> r === chosen, results), 1)
        src = cand_dirs[chosen_idx]
        if src != out
            moved_files = String[]
            for f in readdir(src)
                # Use same-filesystem atomic mv instead of cp to avoid libuv sendfile >2 GiB overflow on large W_AO.h5 (TBG11164)
                mv(joinpath(src, f), joinpath(out, f); force=true)
                push!(moved_files, f)
            end
            if policy_cfg.keep_candidate_metadata && isdir(src)
                open(io -> JSON.print(io, Dict{String,Any}(
                    "candidate_id" => cand_ids[chosen_idx],
                    "selected" => true,
                    "note" => "Winner deliverables were moved to the run output root directory.",
                    "moved_files" => sort!(moved_files),
                ), 2), joinpath(src, "winner_moved_to_root.json"), "w")
            end
        end
        nw = chosen["num_wann"]
        chosen_data = cand_datas[chosen_idx]
        chosen_mesh = cand_meshes[chosen_idx]
        chosen_cfg = cand_cfgs[chosen_idx]
        if chosen_mesh != mesh
            params["kmesh"] = copy(chosen_mesh)
            cfg["kmesh"] = copy(chosen_mesh)
            chosen_cfg["kmesh"] = copy(chosen_mesh)
            mesh = chosen_mesh
        end
        merge!(report, chosen)
        tail_timing = Dict{String,Any}()
        scdm_entanglement.clear_cache!()
        use_shifted_winner = (chosen_idx == shifted_winner_idx && !isnothing(shifted_winner_res) && shifted_winner_res.applied)
        exp_corr_hr = Bool(get(opts, "export_corrected_hr", false)) || Bool(get(opts, "export_wannier90", false))
        # Task 76.2: Persist self-contained factored H_k_wann.h5 + manifest FIRST before heavy TB/text I/O
        if use_shifted_winner
            ShiftedCorrection.save_hk_wann_with_meta(
                joinpath(out, "H_k_wann.h5"), shifted_winner_res.m.Hb, shifted_winner_res.m.kb,
                shifted_winner_res.m.Rs, shifted_winner_res.m.degs, shifted_winner_res.m.mesh_L;
                nb=shifted_winner_res.m.nb, n_ao=shifted_winner_res.m.n_ao,
            )
            ShiftedDeliveryIO.write_delivery_manifest(out, shifted_winner_res.summary, win, eff_ef)
        end
        tail_timing["materialize_seconds"] = @elapsed _materialize_winner_deliverables!(
            out, d, chosen_data, chosen_mesh, report;
            policy_cfg=policy_cfg, pre=pre, cache_dir=directory, channel=channel,
            trs=trs, chosen_cfg=chosen_cfg, semicore_dropped=semicore_dropped,
            virtual_dropped=virtual_dropped, win=win, ef=eff_ef, spin_mode=spin,
            skip_heavy_hr_text=(use_shifted_winner && !exp_corr_hr),
        )
        tail_t0 = time()
        # Standard condensed-matter evaluation (validation_mode = "kpath", default):
        # evaluate directly along the high-symmetry k-path with original AO vs Wannier overlay,
        # without ML-style selection/holdout double-grid splitting.
        report["validation_set_source"] = init_val_source
        do_holdout = haskey(opts, "holdout_validation") ? (opts["holdout_validation"] == true) : (val_mode == "legacy_split")
        if do_holdout
            report["selection_validation_set_source"] = init_val_source
            hpts = holdout_points(holdout_mesh)
            points_disjoint_from_mesh(hpts, chosen_mesh) ||
                push!(get!(report, "warnings", String[]), "Hold-out points coincide with the chosen k-mesh $(chosen_mesh)")
            ho_seconds = @elapsed (ho_ref, ho_ef2, ho_full) = reference_spectra(d, hpts, eff_ef, hw, cfg,
                                                                                (is_dense_cell ? nothing : directory);
                                                                                trs, dense=dense_backend, win, true_ef=ef,
                                                                                deeph=pre, cache_root=cache_root, channel=channel,
                                                                                use_fp32=use_fp32_prec)
            for (f, g) in (("reference.json", "reference_selection.json"), ("metrics.json", "metrics_selection.json"))
                isfile(joinpath(out, f)) && mv(joinpath(out, f), joinpath(out, g); force=true)
            end
            win_json = isnothing(win) ? nothing : [win[1], win[2]]
            open(io -> JSON.print(io, (; points=hpts, ref=ho_ref, ef=eff_ef, true_ef=ef, hw, window=win_json,
                                       ref_ef2=ho_ef2, ref_full=ho_full, evaluation_set="holdout",
                                       evaluation=get(opts, "evaluation", Dict()))), joinpath(out, "reference.json"), "w")
            if chosen_idx == shifted_winner_idx && !isnothing(shifted_winner_res) && shifted_winner_res.applied
                ho_ref_j = JSON.parsefile(joinpath(out, "reference.json"))
                ho_ev = ShiftedCorrection.eval_corrected_kpoints(
                    shifted_winner_res.winner_op, hpts;
                    alphas=shifted_winner_res.winner_alphas, beta=shifted_winner_res.winner_beta,
                )
                ho_em = FewbandLib.EdgeMatch.score_reference(ho_ref_j, ho_ev)
                ho_metrics = Dict{String,Any}(
                    "edge_match" => ho_em,
                    "target_rms_meV" => ho_em["rms_meV"],
                    "target_max_meV" => ho_em["max_meV"],
                    "evaluation_operator" => "shifted_factored_in_memory",
                )
                open(io -> JSON.print(io, ho_metrics, 2), joinpath(out, "metrics.json"), "w")
            else
                ho_metrics = FewbandScore.score_directory(out, "wannier90_hr.dat"; write_metrics=true)
            end
            report["selection_metrics"] = Dict{String,Any}(k => chosen[k] for k in keys(ho_metrics) if haskey(chosen, k))
            merge!(report, ho_metrics)
            report["validation_set_source"] = "holdout_irrational_offset"
            report["holdout_validation"] = Dict{String,Any}(
                "enabled" => true, "points" => length(hpts), "shift" => HOLDOUT_SHIFT, "mesh" => holdout_mesh,
                "reference_seconds" => ho_seconds, "used_for_selection" => false,
                "selection_target_rms_meV" => get(chosen, "target_rms_meV", nothing),
                "holdout_target_rms_meV" => get(ho_metrics, "target_rms_meV", nothing))
        else
            if !isnothing(kpath_meta)
                # Enrich reference.json with high-symmetry k-path metadata and export bands_overlay.csv
                # containing BOTH original AO bands and Wannier interpolated bands on the exact same k-path.
                ref_j = JSON.parsefile(joinpath(out, "reference.json"))
                ref_j["evaluation_set"] = "high_symmetry_kpath"
                ref_j["path_name"] = kpath_meta.path_name
                ref_j["tick_labels"] = kpath_meta.tick_labels
                ref_j["tick_positions"] = kpath_meta.tick_positions
                ref_j["s_dist"] = kpath_meta.s_dist
                open(io -> JSON.print(io, ref_j), joinpath(out, "reference.json"), "w")
                if !(chosen_idx == shifted_winner_idx && !isnothing(shifted_winner_res) && shifted_winner_res.applied)
                    try
                        _write_kpath_band_overlay!(out, kpath_meta, ref_full, ef, win)
                        report["bands_overlay_csv"] = "bands_overlay.csv"
                    catch err
                        push!(get!(report, "warnings", String[]), "Failed to write bands_overlay.csv: $(sprint(showerror, err))")
                    end
                end
            end
            report["holdout_validation"] = Dict{String,Any}("enabled" => false,
                "mode" => val_mode,
                "note" => val_mode == "kpath" ?
                    "Evaluated directly along standard high-symmetry k-path with original AO vs Wannier band overlay." :
                    "holdout_validation = false")
        end
        ho_em_final = (do_holdout && @isdefined(ho_em)) ? ho_em : nothing
        if use_shifted_winner
            tail_timing["shifted_deliver_seconds"] = @elapsed ShiftedAutoHook.apply_shifted_final_deliverables!(
                out, shifted_winner_res, kpath_meta, ref_full, ef, win, report;
                export_hr=exp_corr_hr, final_em=ho_em_final,
            )
        end
        final_metrics = JSON.parsefile(joinpath(out, "metrics.json"))
        for key in ("spread_mean", "spread_max", "spread_per_orbital")
            haskey(report, key) && (final_metrics[key] = report[key])
        end
        open(io -> JSON.print(io, final_metrics), joinpath(out, "metrics.json"), "w")
        if judge_quality(report, params)[1] != "passed" && haskey(report, "worst_target_states")
            wao = _worst_band_ao_character(pre, d, report["worst_target_states"]; isspinful=isspinful)
            isnothing(wao) || (report["worst_band_ao_character"] = wao)
        end
        # Strictly fail-closed GatedMDR interpolation audit (writes wannier90_mdr_hr.dat only when all 4 gates pass)
        if get(opts, "gated_mdr", true) != false &&
           !(use_shifted_winner && !Bool(get(opts, "export_corrected_hr", false))) &&
           isfile(joinpath(out, "wannier90_hr.dat")) &&
           isfile(joinpath(out, "wannier90_centres.xyz")) &&
           isfile(joinpath(out, "reference.json"))
            report["gated_mdr"] = try
                hr_final = FewbandScore.read_hr_dat(joinpath(out, "wannier90_hr.dat"))
                ref_final = JSON.parsefile(joinpath(out, "reference.json"))
                c_final = GatedMDR.read_centres_xyz(joinpath(out, "wannier90_centres.xyz"))
                smax_v = get(report, "spread_max", nothing)
                spreads_v = if haskey(report, "spread_per_orbital") && report["spread_per_orbital"] isa AbstractVector
                    Float64.(report["spread_per_orbital"])
                elseif !isnothing(smax_v)
                    fill(Float64(smax_v), hr_final.nw)
                else
                    fill(Float64(get(report, "Omega", 0.0)) / max(1, hr_final.nw), hr_final.nw)
                end
                mdr_res = GatedMDR.evaluate_gated_mdr(
                    hr_final.cells, hr_final.weights, hr_final.H_R,
                    lat_phys, Int.(mesh), c_final, spreads_v, ref_final;
                    centres_method=get(report, "wannier_centres_method", "marzari_vanderbilt_berry_phase"),
                    periodic_axes=p_axes_phys,
                    alpha=Float64(get(opts, "mdr_alpha", 0.25)),
                )
                mdr_dict = GatedMDR.gated_mdr_result_to_dict(mdr_res)
                if mdr_res.accepted
                    GatedMDR.write_hr_dat(joinpath(out, "wannier90_mdr_hr.dat"),
                                          mdr_res.cells, mdr_res.weights, mdr_res.H_R)
                    mdr_dict["mdr_hr_file"] = "wannier90_mdr_hr.dat"
                end
                mdr_dict
            catch err
                Dict{String,Any}("accepted" => false, "selected_mode" => "standard_ws", "error" => sprint(showerror, err))
            end
        end
        if haskey(report, "input_vs_dft")
            report["input_vs_dft"]["wannier_fit_rms_meV"] = get(report, "target_rms_meV", nothing)
        end
        haskey(cfg, "selection") && merge!(report, cfg["selection"])
        tail_timing["holdout_and_diagnostics_seconds"] = time() - tail_t0
        # External Wannier90/Wannier.jl export and benchmark baseline:
        # Heavy external benchmarks (wannier90.x SMV / Wannier.jl max_localize / .mmn) are strictly opt-in
        # via `--benchmark-external` (or `export_wannier90 = true` for export+pass-through only).
        # Fast WannierIO TB readback & Wannier.jl WS/MDRS compatibility audit still runs unconditionally (<0.1 s).
        cli_bench = hasproperty(cli, :benchmark_external) ? cli.benchmark_external : nothing
        bench_ext = !isnothing(cli_bench) ? Bool(cli_bench) : Bool(get(opts, "benchmark_external", false))
        explicit_export = haskey(opts, "export_wannier90") && (opts["export_wannier90"] == true)
        do_export = bench_ext || explicit_export
        report["benchmark_external"] = bench_ext
        report["external_export"] = do_export ? (bench_ext ? "run (benchmark_external=true)" : "run (export_only)") :
            "skipped (opt-in via --benchmark-external or export_wannier90 = true)"
        tail_t1 = time()
        if do_export
            report["external"] = try
                u_h5_path = joinpath(out, "U_optimized.h5")
                U_opt, A_init, A_src = h5open(u_h5_path, "r") do f
                    u = read(f, "U_optimized")
                    a = haskey(f, "A_initial") ? read(f, "A_initial") : nothing
                    s = haskey(f, "A_initial_source") ? String(read(f, "A_initial_source")) : "U_optimized"
                    (u, a, s)
                end
                ext_res = export_and_crosscheck(out, d, chosen_data, U_opt, mesh, chosen_cfg, opts;
                                      win=win, A_init=A_init, A_init_source=A_src,
                                      benchmark_external=bench_ext,
                                      cli_benchmark_external=cli_bench)
                write_w90_bloch_spn(out, chosen_data, d, spin; spin_channel=channel)
                ext_res
            catch err
                Dict("status" => "error", "reason" => sprint(showerror, err))
            end
        else
            report["external_readback"] = try
                lat_rb = Wannier.Mat3(2π * inv(d.B)')
                ref_p = joinpath(out, "reference.json")
                val_pts = isfile(ref_p) ? [Float64.(pt) for pt in JSON.parsefile(ref_p)["points"]] : [chosen_data.ks[:, 1]]
                c_cart = zeros(3, nw)
                if isfile(joinpath(out, "wannier90_centres.xyz"))
                    cln = readlines(joinpath(out, "wannier90_centres.xyz"))
                    ci = 0
                    for ln in cln[3:end]
                        ps = split(ln)
                        length(ps) >= 4 && ps[1] == "X" || continue
                        ci += 1; ci <= nw || break
                        c_cart[1, ci] = parse(Float64, ps[2])
                        c_cart[2, ci] = parse(Float64, ps[3])
                        c_cart[3, ci] = parse(Float64, ps[4])
                    end
                end
                isfile(joinpath(out, "wannier90_tb.dat")) ? verify_tb_and_ws_readback(out, lat_rb, mesh, c_cart, val_pts) : Dict("status" => "skipped_factored_delivery")
            catch err
                Dict("status" => "error", "reason" => sprint(showerror, err))
            end
        end
        tail_timing["external_seconds"] = time() - tail_t1
        report["tail_timing"] = tail_timing
        has_exact_pos = hasproperty(d, :R_pos) && !isnothing(d.R_pos)
        pos_op = has_exact_pos ? "exact_ao_position_matrix" : "finite-difference overlap connection"
        pos_qual = has_exact_pos ? "exact" : "finite_difference_approx_only"
        pos_note = has_exact_pos ? "Computed from position_matrix.h5" :
            "No position_matrix.h5 provided; suitable for bands/DOS/Fermi surface only, not validated for Berry curvature or optical properties"
        cand_summary = build_candidates_summary(results, failed_candidates, chosen_idx, params, policy_cfg;
                                                cand_cfgs=cand_cfgs, cand_ids=cand_ids)
        open(f -> JSON.print(f, cand_summary, 2), joinpath(out, "candidates_summary.json"), "w")
        ctrl_results = policy_cfg.policy == "minimal" ? cand_summary["candidates"] : results
        merge!(report, Dict("fermi_energy_eV" => ef, "input_dimension" => d.n, "model_dimension" => nw, "target_policy" => cfg["target_policy"], "max_target_count" => nf,
            "dimension_ratio" => d.n / nw, "elapsed_seconds" => time() - start, "peak_julia_rss_bytes" => Sys.maxrss(),
            "solve_seconds" => data.solve_seconds, "overlap_seconds" => data.overlap_seconds, "inertia_seconds" => inertia_seconds, "reference_seconds" => reference_seconds,
            "cache_stats" => copy(job.CACHE_STATS),
            "controller" => Dict("num_wann_candidates" => candidates, "results" => ctrl_results,
                                 "failed_candidates" => cand_summary["failed_candidates"],
                                 "chosen_candidate_id" => cand_summary["chosen_candidate_id"],
                                 "chosen_num_wann" => nw,
                                 "chosen_phase" => get(chosen, "phase", "default"),
                                 "selection_rationale" => cand_summary["selection_rationale"],
                                 "candidates_summary_file" => "candidates_summary.json",
                                 "phases_run" => phases_run,
                                 "auto_escalate" => auto_esc, "recovery_triggered" => length(phases_run) > 1),
            "position_operator" => pos_op, "position_operator_quality" => pos_qual, "position_operator_note" => pos_note))
        if (hasproperty(cli, :adaptive_k_audit) && cli.adaptive_k_audit === true) || Bool(get(opts, "adaptive_k_audit", false))
            _run_adaptive_k_audit!(out, d, ef, chosen_mesh, report)
        end
        return report
    finally
        scdm_entanglement.clear_cache!()
        isnothing(dock_tmp) || _safe_rm(dock_tmp)
        if !isnothing(ephemeral_cache_dir) && !keep_ephemeral_cache
            _safe_rm(ephemeral_cache_dir)
        end
    end
end

function _run_collinear_dual_spin(cli)
    out = cli.out
    t0 = time()
    mkpath(dirname(out))
    stage = mktempdir(dirname(out))
    dock_tmp = nothing
    try
        pre_eff = cli.pre
        if !isnothing(cli.from_dft)
            dock_tmp = mktempdir(stage; prefix="dock_convert_")
            pre_eff = convert_dft_via_dock(cli.pre, cli.from_dft, dock_tmp)
        end
        d_full = solver_inputs(pre_eff)
        spin_mode_full, coupling_full = detect_spin_mode(d_full)
        if spin_mode_full != "collinear"
            println(stderr, "[ERR_USAGE] --spin both requires a collinear magnetic input (detected spin_mode='$spin_mode_full', max spin coupling=$coupling_full eV)")
            return FewbandLib.EXIT_USAGE
        end

        # Resolve shared Fermi energy once on the full collinear spinful Hamiltonian if missing
        opts_chk, _, _ = load_options(pre_eff; config_path=cli.config_path)
        shared_overrides = copy(cli.overrides)
        if isnothing(get(shared_overrides, "fermi_energy_eV", get(opts_chk, "fermi_energy_eV", d_full.fermi_energy_eV)))
            meta_ef = FermiLevel.read_metadata_physics_inputs(pre_eff)
            lat_c = Matrix{Float64}(2π * inv(d_full.B)')
            p_ax = PhysicalPredicates.detect_periodic_axes(lat_c, collect(keys(d_full.H)); H_R=d_full.H, S_R=d_full.S, n=d_full.n)
            ef_mesh = haskey(shared_overrides, "kmesh") ? Int.(shared_overrides["kmesh"]) :
                      (haskey(opts_chk, "kmesh") ? Int.(opts_chk["kmesh"]) : recommend_kmesh(p_ax, d_full.B, d_full.n; xi_angstrom=PhysicalPredicates.estimate_localization_radius(d_full.H, lat_c; orb_pos=d_full.pos), lattice=lat_c))
            ks_ef = kmesh.constructmeshkpts(ef_mesh)
            kw_ef = fill(1.0 / size(ks_ef, 2), size(ks_ef, 2))
            ef_res = FermiLevel.determine_fermi_level(
                d_full, ks_ef;
                electron_count=get(shared_overrides, "electron_count", get(opts_chk, "electron_count", meta_ef["electron_count"])),
                species=get(shared_overrides, "species", get(opts_chk, "species", meta_ef["species"])),
                valence_electrons_per_species=get(shared_overrides, "valence_electrons_per_species", get(opts_chk, "valence_electrons_per_species", meta_ef["valence_electrons_per_species"])),
                charge=get(shared_overrides, "charge", get(opts_chk, "charge", meta_ef["charge"])),
                spin_mode="collinear",
                kweights=kw_ef,
                smearing_K=Float64(get(shared_overrides, "smearing_K", get(opts_chk, "smearing_K", 300.0))),
            )
            if ef_res.status !== :ok
                err_rep = Dict{String,Any}(
                    "input" => cli.pre,
                    "spin_mode" => "collinear",
                    "spin_channel" => "both",
                    "status" => "failed",
                    "error_code" => ef_res.status === :missing_physics_inputs ? "ERR_MISSING_PHYSICS_INPUTS" : "ERR_INCONSISTENT_PHYSICS_INPUTS",
                    "missing_fields" => ef_res.missing_fields,
                    "auto_fermi" => FermiLevel.fermi_result_to_dict(ef_res),
                    "process" => Dict("reason" => ef_res.message),
                )
                mkpath(out)
                open(io -> JSON.print(io, err_rep, 2), joinpath(out, "report.json"), "w")
                open(io -> JSON.print(io, err_rep, 2), joinpath(out, "collinear_summary.json"), "w")
                println(stderr, ef_res.message)
                return FewbandLib.EXIT_FAILED
            end
            shared_overrides["fermi_energy_eV"] = ef_res.ef_eV
        end

        channels_info = Dict{String,Any}()
        rcs = Dict{String,Int}()
        for (ch, sub) in (("up", "spin_up"), ("dn", "spin_dn"))
            ch_dir = joinpath(stage, sub)
            mkpath(ch_dir)
            ch_ov = copy(shared_overrides)
            ch_ov["spin_channel"] = ch
            ch_cli = merge(cli, (; pre=pre_eff, out=ch_dir, from_dft=nothing, overrides=ch_ov))
            ch_report = Dict{String,Any}("input" => cli.pre, "software_version" => detect_software_version(ROOT))
            ch_state = Dict{Symbol,Any}(
                :params => nothing,
                :policy_cfg => resolve_output_policy(Dict{String,Any}();
                    cli_policy=cli.output_policy, cli_keep_cache=cli.keep_cache, cli_keep_temp=cli.keep_temp,
                    cli_save_w_ao=hasproperty(cli, :save_w_ao) ? cli.save_w_ao : nothing),
                :external_cache_dir => nothing,
                :explicit_export_w90 => false,
            )
            ch_failure = try
                build(ch_cli.pre, ch_dir, ch_cli, ch_report, ch_state)
                nothing
            catch err
                showerror(stderr, err, catch_backtrace())
                println(stderr)
                sprint(showerror, err)
            end
            rc_ch = FewbandLib.finalize!(ch_report, ch_dir, ch_state[:params];
                error=ch_failure,
                policy_cfg=ch_state[:policy_cfg],
                external_cache_dir=ch_state[:external_cache_dir],
                explicit_export_w90=ch_state[:explicit_export_w90])
            rcs[ch] = rc_ch
            channels_info[ch] = Dict{String,Any}(
                "dir" => sub,
                "exit_code" => rc_ch,
                "status" => get(ch_report, "status", rc_ch == 0 ? "passed" : "failed"),
                "error_code" => get(ch_report, "error_code", nothing),
                "fermi_energy_eV" => get(ch_report, "fermi_energy_eV", nothing),
                "model_dimension" => get(ch_report, "model_dimension", nothing),
                "input_dimension" => get(ch_report, "input_dimension", nothing),
                "target_rms_meV" => get(ch_report, "target_rms_meV", nothing),
                "target_max_meV" => get(ch_report, "target_max_meV", nothing),
                "spurious_count" => get(ch_report, "spurious_count", nothing),
                "spread_mean" => get(ch_report, "spread_mean", nothing),
                "spread_max" => get(ch_report, "spread_max", nothing),
                "elapsed_seconds" => get(ch_report, "elapsed_seconds", nothing),
                "gated_mdr" => get(ch_report, "gated_mdr", nothing),
            )
        end

        all_passed = (rcs["up"] == 0 && rcs["dn"] == 0)
        rc_total = all_passed ? 0 : max(rcs["up"], rcs["dn"])
        rms_vals = [Float64(channels_info[c]["target_rms_meV"]) for c in ("up", "dn") if !isnothing(channels_info[c]["target_rms_meV"])]
        max_vals = [Float64(channels_info[c]["target_max_meV"]) for c in ("up", "dn") if !isnothing(channels_info[c]["target_max_meV"])]
        spur_vals = [Int(channels_info[c]["spurious_count"]) for c in ("up", "dn") if !isnothing(channels_info[c]["spurious_count"])]
        summary = Dict{String,Any}(
            "input" => cli.pre,
            "software_version" => detect_software_version(ROOT),
            "spin_mode" => "collinear",
            "spin_channel" => "both",
            "status" => all_passed ? "passed" : (any(c -> channels_info[c]["status"] == "failed", ("up", "dn")) ? "failed" : "quality_failed"),
            "exit_code" => rc_total,
            "channels" => channels_info,
            "max_target_rms_meV" => isempty(rms_vals) ? nothing : maximum(rms_vals),
            "max_target_max_meV" => isempty(max_vals) ? nothing : maximum(max_vals),
            "total_spurious_count" => isempty(spur_vals) ? nothing : sum(spur_vals),
            "elapsed_seconds" => time() - t0,
        )
        open(io -> JSON.print(io, summary, 2), joinpath(stage, "collinear_summary.json"), "w")
        open(io -> JSON.print(io, summary, 2), joinpath(stage, "report.json"), "w")
        mkpath(out)
        for name in readdir(stage)
            startswith(name, "dock_convert_") && continue
            mv(joinpath(stage, name), joinpath(out, name); force=true)
        end
        return rc_total
    finally
        scdm_entanglement.clear_cache!()
        _safe_rm(stage)
    end
end

function main(args)
    cli = try
        parse_cli(args)
    catch err
        println(stderr, sprint(showerror, err))
        return FewbandLib.EXIT_USAGE
    end
    out = cli.out
    if ispath(out) && !isempty(readdir(out))
        println(stderr, "Output directory must be empty: $out")
        return FewbandLib.EXIT_USAGE
    end
    # Native Collinear Dual-Spin (`--spin both` or `spin_channel = "both"` in config)
    spin_req = get(cli.overrides, "spin_channel", nothing)
    if isnothing(spin_req) && ispath(cli.pre)
        try
            opts_peek, _, _ = load_options(cli.pre; config_path=cli.config_path)
            spin_req = get(opts_peek, "spin_channel", nothing)
        catch
        end
    end
    if !isnothing(spin_req) && lowercase(strip(string(spin_req))) == "both"
        return _run_collinear_dual_spin(cli)
    end
    mkpath(dirname(out))
    stage = mktempdir(dirname(out))
    report = Dict{String,Any}("input" => cli.pre, "software_version" => detect_software_version(ROOT))
    state = Dict{Symbol,Any}(
        :params => nothing,
        :policy_cfg => resolve_output_policy(Dict{String,Any}();
            cli_policy=cli.output_policy, cli_keep_cache=cli.keep_cache, cli_keep_temp=cli.keep_temp,
            cli_save_w_ao=hasproperty(cli, :save_w_ao) ? cli.save_w_ao : nothing),
        :external_cache_dir => nothing,
        :explicit_export_w90 => false,
    )
    try
        failure = try
            build(cli.pre, stage, cli, report, state)
            nothing
        catch err
            showerror(stderr, err, catch_backtrace())
            println(stderr)
            sprint(showerror, err)
        end
        rc = FewbandLib.finalize!(report, stage, state[:params];
            error=failure,
            policy_cfg=state[:policy_cfg],
            external_cache_dir=state[:external_cache_dir],
            explicit_export_w90=state[:explicit_export_w90])
        mkpath(out)
        for name in readdir(stage)
            mv(joinpath(stage, name), joinpath(out, name); force=true)
        end
        return rc
    finally
        _safe_rm(stage)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && exit(main(ARGS))
