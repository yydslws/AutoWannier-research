"""Isolated Mid-Gap Defect State Extraction & Host-BZ Unfolding (Lever 5b).

Designed strictly for symmetry-broken defect supercells (vacancies, substitutional
impurities, onsite/bond perturbations) where `PrimitiveUnfold` rightly refuses
primitive-cell collapse (`:translational_symmetry_broken`):

  1. `detect_defect_and_host_sublattice`:
     - Explicitly audits translational symmetry breaking (vacancy, substitutional,
       interstitial, or local Hamiltonian perturbation).
     - Recovers the host primitive Bravais lattice `(A_pc, M)` by majority consensus
       (when >= `min_match_frac` of atoms obey a closed host Bravais subgroup), locates
       exact vacancy/substitutional/perturbed site coordinates, and quantifies BOTH
       present-bond (`max ||Delta H_present||`) and missing-bond (`max ||Delta H_missing||`)
       symmetry-breaking norms against the host median blocks.
  2. `compute_ao_localization`:
     - Computes exact non-orthogonal Mulliken/S-metric atomic weights, atomic & AO
       Inverse Participation Ratio (IPR), effective participation atom count `N_eff = 1/IPR`,
       localization enhancement ratio `N_at * IPR`, core weight within 4 A and 6 A of the
       defect center, RMS radius `r_rms`, exponential wavefunction decay length `xi`,
       and species/(s,p,d) orbital character.
  3. `extract_defect_manifold`:
     - Uses AutoWannier's sparse `near_fermi` interior eigensolver around `E_F` to
       automatically separate localized mid-gap defect states (`1..6` states) from
       delocalized host valence/conduction band edges.
  4. `build_defect_tb_model` & `verify_defect_tb_overlay`:
     - Constructs a minimal gauge-smooth `N_d x N_d` localized defect tight-binding /
       Wannier model `H_def(R_sc)` (with optional coupled host edge bands) on a supercell
       k-mesh using non-orthogonal SCDM-Gamma / defect-core projection + Wigner-Seitz
       Fourier transform, exports `wannier90_hr.dat`, and verifies exact original sparse AO
       band overlay along a supercell k-path (`rms_meV`, `max_meV`, real-space coupling decay).
  5. `compute_defect_unfolded_spectrum`:
     - Projects supercell defect + host eigenstates onto the host primitive BZ via exact
       non-orthogonal S-metric spectral weights `W_n(k_p)` and broadened spectral function
       `A(k_p, E)`, making flat mid-gap defect levels vs dispersive host band edges
       physically transparent.
"""
module DefectExtract

using LinearAlgebra
using SparseArrays
using Statistics
using Printf
import Wannier

using ..PrimitiveUnfold

export DefectSite, DefectSymmetryAudit, StateLocalization, DefectManifold,
       DefectTBModel, DefectOverlayReport, UnfoldedSpectrum,
       min_image_distance,
       detect_defect_and_host_sublattice,
       compute_ao_localization,
       extract_defect_manifold,
       build_defect_tb_model,
       eval_defect_tb_bands,
       write_defect_hr,
       verify_defect_tb_overlay,
       compute_defect_unfolded_spectrum,
       make_kpath

"""Identified defect site (vacancy, substitutional, interstitial, or local H perturbation)."""
struct DefectSite
    kind::Symbol                         # :vacancy | :substitutional | :interstitial | :hamiltonian_perturbation
    species::String                      # missing species (vacancy) or defect species
    host_species::String                 # expected host species on this sublattice
    atom_index::Int                      # supercell atom index (0 for vacancy)
    position_cart::Vector{Float64}       # Cartesian Angstrom
    position_frac::Vector{Float64}       # fractional in supercell
    sublattice::Int                      # host primitive sublattice p (0 if interstitial)
    cell_L::Vector{Int}                  # primitive cell index L
    local_delta_H_eV::Float64            # local Hamiltonian anomaly norm (eV)
end

"""Symmetry-breaking and host-sublattice audit for a defect supercell."""
struct DefectSymmetryAudit
    is_pristine::Bool
    has_host_lattice::Bool
    defect_type::Symbol                  # :pristine | :vacancy | :substitutional | :mixed_defect | :hamiltonian_perturbation | :non_periodic_or_moire
    reason::String
    n_cells::Int
    host_match_fraction::Float64
    M::Matrix{Int}
    A_pc::Matrix{Float64}
    B_pc::Matrix{Float64}
    host_elements::Vector{String}
    host_counts::Vector{Int}
    p_of_atom::Vector{Int}               # 0 for unmapped interstitial
    L_of_atom::Matrix{Int}               # 3 x n_atoms
    defect_sites::Vector{DefectSite}
    defect_center_cart::Vector{Float64}
    max_delta_H_present_eV::Float64
    max_delta_H_missing_eV::Float64
    max_delta_H_eV::Float64
    max_delta_S_present::Float64
    max_delta_S_missing::Float64
    max_delta_S::Float64
    atom_delta_H_eV::Vector{Float64}
    sym_report::SymmetryReport
end

"""Real-space AO localization & character metrics for a single eigenstate."""
struct StateLocalization
    band_index::Int
    energy_eV::Float64
    ipr_atom::Float64
    n_eff_atoms::Float64
    loc_ratio::Float64                   # n_atoms * ipr_atom
    ipr_ao::Float64
    core_weight_4A::Float64
    core_weight_6A::Float64
    r_rms_A::Float64
    decay_length_xi_A::Float64
    neg_mulliken_spill::Float64
    species_weights::Dict{String,Float64}
    orbital_l_weights::Dict{String,Float64} # e.g. "Mo_d" => 0.72
    top_atoms::Vector{Tuple{Int,String,Float64,Float64}} # (atom_idx, element, dist_A, weight)
    atom_weights::Vector{Float64}
end

"""Extracted isolated mid-gap defect manifold at Gamma (and optional probe k-points)."""
struct DefectManifold
    ef_eV::Float64
    probe_energies_gamma_eV::Vector{Float64}
    probe_localizations::Vector{StateLocalization}
    defect_probe_positions::Vector{Int}  # indices into probe_energies_gamma_eV
    defect_energies_gamma_eV::Vector{Float64}
    host_vbm_eV::Float64
    host_cbm_eV::Float64
    host_gap_eV::Float64
    defect_gap_eV::Union{Nothing,Float64}
    host_median_loc_ratio::Float64
    C_defect_gamma::Matrix{ComplexF64}
    max_eig_residual::Float64
    s_ortho_err::Float64
end

"""Minimal localized defect tight-binding / Wannier model H_def(R_sc)."""
struct DefectTBModel
    num_wann::Int
    kmesh::Vector{Int}
    lattice::Matrix{Float64}
    H_R::Dict{NTuple{3,Int},Matrix{ComplexF64}}
    degeneracies::Dict{NTuple{3,Int},Int}
    R_vectors::Vector{NTuple{3,Int}}
    anchor_ao_indices::Vector{Int}
    sigma_min_gauge::Float64
    energies_mesh::Matrix{Float64}       # num_wann x nk
    bandwidths_meV::Vector{Float64}
    radial_decay::Vector{NamedTuple{(:R_A, :max_abs_H_eV, :ratio_to_H0),Tuple{Float64,Float64,Float64}}}
    wannier_centers_cart::Matrix{Float64} # 3 x num_wann (minimum-image around defect center)
    wall_seconds::Float64
end

"""Exact original sparse AO vs minimal defect TB band overlay verification."""
struct DefectOverlayReport
    kpath_frac::Matrix{Float64}
    kpath_dist::Vector{Float64}
    E_tb_eV::Matrix{Float64}             # num_wann x nk_path
    E_ao_eV::Matrix{Float64}             # num_wann x nk_path
    rms_meV::Float64
    max_meV::Float64
    per_band_rms_meV::Vector{Float64}
    per_band_max_meV::Vector{Float64}
    ao_bandwidths_meV::Vector{Float64}
    tb_bandwidths_meV::Vector{Float64}
    max_eig_residual::Float64
    wall_seconds::Float64
end

"""Unfolded spectral weights and broadened spectral function on the host primitive BZ."""
struct UnfoldedSpectrum
    kpath_p_frac::Matrix{Float64}
    kpath_p_dist::Vector{Float64}
    E_grid::Vector{Float64}
    eta_eV::Float64
    energies::Vector{Vector{Float64}}    # per k_p
    weights::Vector{Vector{Float64}}     # per k_p, exact non-orthogonal S-metric W_n(k_p)
    A_kE::Matrix{Float64}                # length(E_grid) x nk_p
    unique_k_sc_solved::Int
    mean_defect_weight::Float64
    max_host_weight::Float64
    wall_seconds::Float64
end

# ---------------------------------------------------------------------------
# Periodic minimum-image geometry (exact for oblique 2D/3D cells!)
# ---------------------------------------------------------------------------

"""Exact 27-image minimum-image Cartesian displacement `r1 - r2` in lattice `A`."""
function min_image_vec(A::Matrix{Float64}, r1::AbstractVector{<:Real}, r2::AbstractVector{<:Real})
    df0 = A \ (Float64.(r1) .- Float64.(r2))
    df0 .-= round.(df0)
    best_v = A * df0
    best_n2 = dot(best_v, best_v)
    @inbounds for n1 in -1:1, n2 in -1:1, n3 in -1:1
        (n1 == 0 && n2 == 0 && n3 == 0) && continue
        v1 = A[1,1]*(df0[1]+n1) + A[1,2]*(df0[2]+n2) + A[1,3]*(df0[3]+n3)
        v2 = A[2,1]*(df0[1]+n1) + A[2,2]*(df0[2]+n2) + A[2,3]*(df0[3]+n3)
        v3 = A[3,1]*(df0[1]+n1) + A[3,2]*(df0[2]+n2) + A[3,3]*(df0[3]+n3)
        n2_val = v1*v1 + v2*v2 + v3*v3
        if n2_val < best_n2
            best_n2 = n2_val
            best_v[1] = v1; best_v[2] = v2; best_v[3] = v3
        end
    end
    return best_v
end

"""Exact minimum-image Euclidean distance (Angstrom) between two Cartesian points in lattice `A`."""
min_image_distance(A::Matrix{Float64}, r1::AbstractVector{<:Real}, r2::AbstractVector{<:Real}) =
    norm(min_image_vec(A, r1, r2))

"""Return `(disp_cart, n_shift::NTuple{3,Int})` where `r1 + A * n_shift` is the exact
minimum-image position of `r1` closest to `r2`, and `disp_cart = (r1 + A * n_shift) - r2`."""
function min_image_shift_and_vec(A::Matrix{Float64}, r1::AbstractVector{<:Real}, r2::AbstractVector{<:Real})
    df_raw = A \ (Float64.(r1) .- Float64.(r2))
    n0 = round.(Int, df_raw)
    df0 = df_raw .- n0
    best_v = A * df0
    best_n2 = dot(best_v, best_v)
    best_n = (-n0[1], -n0[2], -n0[3])
    @inbounds for n1 in -1:1, n2 in -1:1, n3 in -1:1
        (n1 == 0 && n2 == 0 && n3 == 0) && continue
        v1 = A[1,1]*(df0[1]+n1) + A[1,2]*(df0[2]+n2) + A[1,3]*(df0[3]+n3)
        v2 = A[2,1]*(df0[1]+n1) + A[2,2]*(df0[2]+n2) + A[2,3]*(df0[3]+n3)
        v3 = A[3,1]*(df0[1]+n1) + A[3,2]*(df0[2]+n2) + A[3,3]*(df0[3]+n3)
        n2_val = v1*v1 + v2*v2 + v3*v3
        if n2_val < best_n2
            best_n2 = n2_val
            best_v[1] = v1; best_v[2] = v2; best_v[3] = v3
            best_n = (-n0[1] + n1, -n0[2] + n2, -n0[3] + n3)
        end
    end
    return best_v, best_n
end

"""Apply exact periodic-image Bloch phase `exp(-i 2pi k . n_I)` to Gamma-centered AO seed vectors
so defects near supercell boundaries maintain analytic smoothness across the BZ."""
function _phase_shift_seed(W_gamma::Matrix{ComplexF64}, atom_shifts::Vector{NTuple{3,Int}},
                           counts::Vector{Int}, k_frac::AbstractVector{<:Real})
    W_k = Matrix{ComplexF64}(undef, size(W_gamma))
    starts = cumsum(vcat(0, counts))
    nw = size(W_gamma, 2)
    @inbounds for i in eachindex(counts)
        nI = atom_shifts[i]
        ph = cis(-2π * (k_frac[1]*nI[1] + k_frac[2]*nI[2] + k_frac[3]*nI[3]))
        s0 = starts[i]
        for j in 1:nw, a in 1:counts[i]
            W_k[s0 + a, j] = ph * W_gamma[s0 + a, j]
        end
    end
    return W_k
end

"""Circular mean on the periodic fractional torus, mapped back to Cartesian."""
function _torus_mean_cart(A::Matrix{Float64}, fracs::AbstractMatrix{Float64}, weights::AbstractVector{Float64})
    wsum = sum(weights)
    wsum > 0 || return zeros(3)
    f_mean = zeros(3)
    for d in 1:3
        z = sum(weights[i] * cis(2π * fracs[d, i]) for i in eachindex(weights))
        ang = angle(z)
        f_mean[d] = mod(ang / (2π), 1.0)
    end
    return A * f_mean
end

# ---------------------------------------------------------------------------
# Interior eigensolver bridge (reuses jobs/near_fermi.jl when loaded!)
# ---------------------------------------------------------------------------

function _default_interior_solve(
    H_k::AbstractMatrix,
    S_k::AbstractMatrix,
    ef::Float64,
    nb::Int;
    dense::Union{Nothing,Bool}=nothing,
    sym_pool=nothing,
    mkl_threads::Union{Nothing,Int}=nothing,
    solver_precision::Symbol=:fp64,
)
    n = size(H_k, 1)
    use_dense = isnothing(dense) ? (n <= 512 || nb >= n - 2) : dense
    if !use_dense && solver_precision in (:fp32_ir, :fp32_ir_gmres) &&
       isdefined(Main, :job_scdm_entanglement) &&
       isdefined(Main.job_scdm_entanglement, :near_fermi_mixed_precision)
        e, c, _ = Main.job_scdm_entanglement.near_fermi_mixed_precision(
            H_k, S_k, ef, nb;
            mode=solver_precision, eig_tol=1e-8, allow_fallback=true,
        )
        return Vector{Float64}(e), Matrix{ComplexF64}(c)
    end
    if isdefined(Main, :job_scdm_entanglement) && isdefined(Main.job_scdm_entanglement, :near_fermi)
        return Main.job_scdm_entanglement.near_fermi(
            H_k, S_k, ef, nb;
            dense=use_dense, sym_pool=sym_pool, mkl_threads=mkl_threads,
        )
    end
    # Standalone fallback for small/medium matrices in unit tests
    if !use_dense
        @warn "job_scdm_entanglement.near_fermi not loaded; falling back to dense LAPACK eigensolve (n=$n)"
    end
    H_d = Hermitian(0.5 .* (Matrix{ComplexF64}(H_k) .+ Matrix{ComplexF64}(H_k)'))
    S_d = Hermitian(0.5 .* (Matrix{ComplexF64}(S_k) .+ Matrix{ComplexF64}(S_k)'))
    F = eigen(H_d, S_d)
    if nb >= n
        return Vector{Float64}(F.values), Matrix{ComplexF64}(F.vectors)
    end
    ids = sort(partialsortperm(abs.(F.values .- ef), 1:nb))
    return Vector{Float64}(F.values[ids]), Matrix{ComplexF64}(F.vectors[:, ids])
end

function _eig_residual_and_ortho(H_k, S_k, E::Vector{Float64}, C::Matrix{ComplexF64})
    HC = H_k * C
    SC = S_k * C
    max_res = 0.0
    for j in eachindex(E)
        r = norm(@view(HC[:, j]) .- E[j] .* @view(SC[:, j])) / (1.0 + abs(E[j]))
        r > max_res && (max_res = r)
    end
    M = C' * SC
    ortho_err = maximum(abs, M - I)
    return max_res, ortho_err
end

# ---------------------------------------------------------------------------
# 1. Host Sublattice Recovery & Symmetry-Breaking / Defect Site Identification
# ---------------------------------------------------------------------------

function _detect_consensus_host_translations(
    meta::StructureMeta;
    tol_tight::Float64=0.02,
    tol_loose::Float64=0.25,
    min_match_frac::Float64=0.80,
)
    nat = length(meta.elements)
    nat < 4 && return [zeros(3)], 1.0, false
    A = meta.lattice
    frac = mod.(meta.frac_coords, 1.0)

    species_groups = Dict{Tuple{String,Int},Vector{Int}}()
    for i in 1:nat
        push!(get!(Vector{Int}, species_groups, (meta.elements[i], meta.counts[i])), i)
    end
    group_list = [(k, v) for (k, v) in species_groups]
    max_misses = floor(Int, (1.0 - min_match_frac) * nat)

    # Stratified sample of up to 128 atoms across species for O(1) Hoeffding rejection of non-translations
    # (P[sample_match < min_match_frac - 0.30 | true_match >= min_match_frac] < 1e-10)
    sample_atoms = Tuple{Int,Int}[]
    n_samp_target = min(nat, 128)
    step_s = max(1, fld(nat, n_samp_target))
    seen_g = 0
    for (gi, (_, gidxs)) in enumerate(group_list)
        for ia in gidxs
            seen_g += 1
            if (seen_g - 1) % step_s == 0
                push!(sample_atoms, (gi, ia))
            end
        end
    end
    n_samp = length(sample_atoms)
    samp_max_misses = floor(Int, min(0.65, (1.0 - min_match_frac) + 0.30) * n_samp)

    for tol in (tol_tight, tol_loose)
        best_group = Vector{Float64}[zeros(3)]
        best_match = 0.0
        grids = [PrimitiveUnfold._build_periodic_grid(A, frac, gidxs; h_bin=max(1.5, 4.0 * tol)) for (_, gidxs) in group_list]

        keys_sorted = sort(collect(keys(species_groups)); by=k -> length(species_groups[k]))
        for key in keys_sorted
            idxs = species_groups[key]
            m = length(idxs)
            m < 2 && continue
            anchor_positions = unique([1, cld(m, 2), m])
            for ap in anchor_positions
                i0 = idxs[ap]
                cands = Vector{Float64}[]
                min_frac_seen = 1.0
                # Dedup hash on cands via integer quantized supercell coords
                cand_bins = Dict{NTuple{3,Int},Vector{Int}}()
                L1 = norm(@view(A[:, 1])); L2 = norm(@view(A[:, 2])); L3 = norm(@view(A[:, 3]))
                cb1 = clamp(floor(Int, L1 / max(1.0, 2.0 * tol)), 1, 64)
                cb2 = clamp(floor(Int, L2 / max(1.0, 2.0 * tol)), 1, 64)
                cb3 = clamp(floor(Int, L3 / max(1.0, 2.0 * tol)), 1, 64)

                cand_j0s = if m > 64
                    dists = [PrimitiveUnfold._min_image_dist_scalar(A, frac[1, j], frac[2, j], frac[3, j], frac[1, i0], frac[2, i0], frac[3, i0]) for j in idxs]
                    idxs[partialsortperm(dists, 1:64)]
                else
                    idxs
                end
                for j0 in cand_j0s
                    tx = mod(frac[1, j0] - frac[1, i0], 1.0)
                    ty = mod(frac[2, j0] - frac[2, i0], 1.0)
                    tz = mod(frac[3, j0] - frac[3, i0], 1.0)
                    (abs(tx) < 1e-12 || abs(tx - 1.0) < 1e-12) && (tx = 0.0)
                    (abs(ty) < 1e-12 || abs(ty - 1.0) < 1e-12) && (ty = 0.0)
                    (abs(tz) < 1e-12 || abs(tz - 1.0) < 1e-12) && (tz = 0.0)

                    # O(1) dedup check against accepted cands
                    q1 = clamp(floor(Int, tx * cb1) + 1, 1, cb1)
                    q2 = clamp(floor(Int, ty * cb2) + 1, 1, cb2)
                    q3 = clamp(floor(Int, tz * cb3) + 1, 1, cb3)
                    is_dup = false
                    for d3 in -1:1, d2 in -1:1, d1 in -1:1
                        bkey = (mod1(q1 + d1, cb1), mod1(q2 + d2, cb2), mod1(q3 + d3, cb3))
                        haskey(cand_bins, bkey) || continue
                        for ci in cand_bins[bkey]
                            tc = cands[ci]
                            if PrimitiveUnfold._min_image_dist_scalar(A, tx, ty, tz, tc[1], tc[2], tc[3]) <= tol
                                is_dup = true; break
                            end
                        end
                        is_dup && break
                    end
                    is_dup && continue

                    # Fast O(128) Hoeffding pre-filter for large supercells
                    if nat > 256
                        s_misses = 0
                        @inbounds for (gi, ia) in sample_atoms
                            _, bd = PrimitiveUnfold._find_nearest_in_grid(
                                A, frac, group_list[gi][2], grids[gi],
                                frac[1, ia] + tx, frac[2, ia] + ty, frac[3, ia] + tz, tol
                            )
                            if bd > tol
                                s_misses += 1
                                s_misses > samp_max_misses && break
                            end
                        end
                        s_misses > samp_max_misses && continue
                    end

                    # Exact full-atom verification with immediate early-abort on misses > max_misses
                    misses = 0
                    aborted = false
                    @inbounds for (gi, (_, gidxs)) in enumerate(group_list)
                        g = grids[gi]
                        for ia in gidxs
                            _, bd = PrimitiveUnfold._find_nearest_in_grid(
                                A, frac, gidxs, g,
                                frac[1, ia] + tx, frac[2, ia] + ty, frac[3, ia] + tz, tol
                            )
                            if bd > tol
                                misses += 1
                                if misses > max_misses
                                    aborted = true
                                    break
                                end
                            end
                        end
                        aborted && break
                    end
                    aborted && continue

                    mfrac = (nat - misses) / nat
                    if mfrac >= min_match_frac
                        push!(cands, [tx, ty, tz])
                        push!(get!(Vector{Int}, cand_bins, (q1, q2, q3)), length(cands))
                        min_frac_seen = min(min_frac_seen, mfrac)
                    end
                end
                length(cands) <= 1 && continue
                if m > 64
                    cands = PrimitiveUnfold._generate_closed_subgroup(A, cands, max(2 * tol, 0.05), nat)
                    # Verify long-range subgroup elements (e.g. half-supercell shifts) against the real crystal:
                    # distinguishes true host Bravais supercells (99.9% match at L/2) from small-angle moire lattices
                    # whose local NN shifts accumulate twist mismatch >> tol at L/2!
                    if length(cands) > 1
                        c_dists = [PrimitiveUnfold._min_image_dist_scalar(A, tc[1], tc[2], tc[3], 0.0, 0.0, 0.0) for tc in cands]
                        ord_far = sortperm(c_dists; rev=true)
                        n_chk = min(6, length(ord_far))
                        long_ok = true
                        for ci in ord_far[1:n_chk]
                            tf = cands[ci]
                            misses_f = 0
                            @inbounds for (gi, (_, gidxs)) in enumerate(group_list)
                                g = grids[gi]
                                for ia in gidxs
                                    _, bd = PrimitiveUnfold._find_nearest_in_grid(
                                        A, frac, gidxs, g,
                                        frac[1, ia] + tf[1], frac[2, ia] + tf[2], frac[3, ia] + tf[3], tol
                                    )
                                    if bd > tol
                                        misses_f += 1
                                        misses_f > max_misses && break
                                    end
                                end
                                misses_f > max_misses && break
                            end
                            if misses_f > max_misses
                                long_ok = false
                                break
                            end
                            min_frac_seen = min(min_frac_seen, (nat - misses_f) / nat)
                        end
                        long_ok || continue
                    end
                end
                closed = PrimitiveUnfold._verify_translation_closure(A, cands, max(2 * tol, 0.05))
                if closed && length(cands) > length(best_group)
                    best_group = cands
                    best_match = min_frac_seen
                end
            end
            length(best_group) > 1 && break
        end

        if length(best_group) > 1
            return best_group, best_match, true
        end
    end
    return [zeros(3)], 1.0, false
end

"""Element-wise median of a collection of ComplexF64 blocks (robust host reference)."""
function _median_block(blks::Vector{Matrix{ComplexF64}})
    nr, nc = size(first(blks))
    out = Matrix{ComplexF64}(undef, nr, nc)
    k = length(blks)
    re_buf = Vector{Float64}(undef, k)
    im_buf = Vector{Float64}(undef, k)
    @inbounds for v in 1:nc, u in 1:nr
        for a in 1:k
            z = blks[a][u, v]
            re_buf[a] = real(z)
            im_buf[a] = imag(z)
        end
        out[u, v] = ComplexF64(median(re_buf), median(im_buf))
    end
    return out
end

"""Measure symmetry-breaking norms against host median blocks for present & missing atom pairs."""
function _measure_defect_matrix_anomaly(
    O_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    meta::StructureMeta,
    p_of_atom::Vector{Int},
    L_of_atom::Matrix{Int},
    M::Matrix{Int},
    n_cells::Int,
)
    nat = length(meta.elements)
    blocks = PrimitiveUnfold._extract_atom_blocks(O_R, meta.counts)

    # Group by (p, q, R_pc) keeping source atom I
    grouped = Dict{Tuple{Int,Int,NTuple{3,Int}},Vector{Tuple{Int,Int,Matrix{ComplexF64}}}}()
    for ((r_sc, i, j), blk) in blocks
        p, q = p_of_atom[i], p_of_atom[j]
        (p <= 0 || q <= 0) && continue
        rx = M[1,1]*r_sc[1] + M[1,2]*r_sc[2] + M[1,3]*r_sc[3] + L_of_atom[1,j] - L_of_atom[1,i]
        ry = M[2,1]*r_sc[1] + M[2,2]*r_sc[2] + M[2,3]*r_sc[3] + L_of_atom[2,j] - L_of_atom[2,i]
        rz = M[3,1]*r_sc[1] + M[3,2]*r_sc[2] + M[3,3]*r_sc[3] + L_of_atom[3,j] - L_of_atom[3,i]
        push!(get!(Vector{Tuple{Int,Int,Matrix{ComplexF64}}}, grouped, (p, q, (rx, ry, rz))), (i, j, blk))
    end

    max_present = 0.0
    max_missing = 0.0
    atom_anomaly = zeros(Float64, nat)

    for ((p, q, r_pc), items) in grouped
        # Only group blocks with identical shapes (in case of substitutional atom with different orbital count)
        shape_counts = Dict{Tuple{Int,Int},Int}()
        for (_, _, b) in items
            s = size(b)
            shape_counts[s] = get(shape_counts, s, 0) + 1
        end
        maj_shape = argmax(shape_counts)
        maj_blks = [b for (_, _, b) in items if size(b) == maj_shape]
        ref_blk = _median_block(maj_blks)

        if length(maj_blks) < n_cells
            # Missing copies (vacancy or substitutional) break this bond/onsite block
            miss_norm = maximum(abs, ref_blk; init=0.0)
            miss_norm > max_missing && (max_missing = miss_norm)
        end

        for (i, j, b) in items
            if size(b) == maj_shape
                d = maximum(abs.(b .- ref_blk); init=0.0)
            else
                d = max(maximum(abs, b; init=0.0), maximum(abs, ref_blk; init=0.0))
            end
            if d > max_present
                max_present = d
            end
            if d > atom_anomaly[i]
                atom_anomaly[i] = d
            end
            if d > atom_anomaly[j]
                atom_anomaly[j] = d
            end
        end
    end

    return max_present, max_missing, max(max_present, max_missing), atom_anomaly
end

"""
    detect_defect_and_host_sublattice(meta, H_R, S_R; tol_pos=1e-4, tol_host_pos=0.25,
                                      tol_H=1e-5, tol_S=1e-6, min_match_frac=0.80) -> DefectSymmetryAudit

Audit translational symmetry breaking, recover the host primitive Bravais lattice when present,
locate exact vacancy / substitutional / interstitial / H-perturbation defect sites, and compute
exact present-bond and missing-bond symmetry-breaking norms in `H(R)` and `S(R)`.
"""
function detect_defect_and_host_sublattice(
    meta::StructureMeta,
    H_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    S_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix};
    tol_pos::Float64=1e-4,
    tol_host_pos::Float64=0.25,
    tol_H::Float64=1e-5,
    tol_S::Float64=1e-6,
    min_match_frac::Float64=0.80,
)
    nat = length(meta.elements)
    sym_rep = analyze_translational_symmetry(meta, H_R, S_R; tol_pos=tol_pos, tol_H=tol_H, tol_S=tol_S)

    # Case 1: Strictly pristine periodic supercell
    if sym_rep.is_pristine
        host_els = [meta.elements[r] for r in sym_rep.rep_atoms]
        host_cnts = [meta.counts[r] for r in sym_rep.rep_atoms]
        return DefectSymmetryAudit(
            true, true, :pristine,
            "Pristine periodic supercell (N_cells=$(sym_rep.n_cells)); no defect detected.",
            sym_rep.n_cells, 1.0, sym_rep.M, sym_rep.A_pc, sym_rep.B_pc,
            host_els, host_cnts, sym_rep.p_of_atom, sym_rep.L_of_atom,
            DefectSite[], zeros(3),
            sym_rep.max_H_err_eV, 0.0, sym_rep.max_H_err_eV,
            sym_rep.max_S_err, 0.0, sym_rep.max_S_err,
            zeros(nat), sym_rep,
        )
    end

    # Case 2: Geometric periodic supercell intact, H(R)/S(R) symmetry broken (e.g. local onsite/bond defect)
    if sym_rep.n_cells >= 2 && length(sym_rep.rep_atoms) * sym_rep.n_cells == nat
        h_pres, h_miss, h_tot, atom_dh = _measure_defect_matrix_anomaly(
            H_R, meta, sym_rep.p_of_atom, sym_rep.L_of_atom, sym_rep.M, sym_rep.n_cells,
        )
        s_pres, s_miss, s_tot, _ = _measure_defect_matrix_anomaly(
            S_R, meta, sym_rep.p_of_atom, sym_rep.L_of_atom, sym_rep.M, sym_rep.n_cells,
        )
        med_dh = median(atom_dh)
        thresh = max(tol_H, 5.0 * med_dh, 0.25 * maximum(atom_dh))
        sites = DefectSite[]
        for i in 1:nat
            if atom_dh[i] >= thresh && atom_dh[i] > tol_H
                push!(sites, DefectSite(
                    :hamiltonian_perturbation, meta.elements[i], meta.elements[i], i,
                    meta.positions[:, i], mod.(meta.frac_coords[:, i], 1.0),
                    sym_rep.p_of_atom[i], sym_rep.L_of_atom[:, i], atom_dh[i],
                ))
            end
        end
        sort!(sites; by=s -> s.local_delta_H_eV, rev=true)
        if isempty(sites)
            i_max = argmax(atom_dh)
            push!(sites, DefectSite(
                :hamiltonian_perturbation, meta.elements[i_max], meta.elements[i_max], i_max,
                meta.positions[:, i_max], mod.(meta.frac_coords[:, i_max], 1.0),
                sym_rep.p_of_atom[i_max], sym_rep.L_of_atom[:, i_max], atom_dh[i_max],
            ))
        end
        # Center on highest-anomaly site (or weighted centroid of top sites)
        top_w = [s.local_delta_H_eV for s in sites]
        top_f = hcat([s.position_frac for s in sites]...)
        center = length(sites) == 1 ? copy(sites[1].position_cart) : _torus_mean_cart(meta.lattice, top_f, top_w)
        host_els = [meta.elements[r] for r in sym_rep.rep_atoms]
        host_cnts = [meta.counts[r] for r in sym_rep.rep_atoms]
        return DefectSymmetryAudit(
            false, true, :hamiltonian_perturbation,
            "Geometry periodic (N_cells=$(sym_rep.n_cells)) but H/S breaks translational symmetry: max|Delta H|=$(h_tot) eV, max|Delta S|=$(s_tot); detected $(length(sites)) perturbed site(s).",
            sym_rep.n_cells, 1.0, sym_rep.M, sym_rep.A_pc, sym_rep.B_pc,
            host_els, host_cnts, sym_rep.p_of_atom, sym_rep.L_of_atom,
            sites, center, h_pres, h_miss, h_tot, s_pres, s_miss, s_tot,
            atom_dh, sym_rep,
        )
    end

    # Case 3: Geometric symmetry broken -> attempt consensus host Bravais sublattice recovery
    host_trans, match_frac, found_host = _detect_consensus_host_translations(
        meta; tol_tight=0.02, tol_loose=tol_host_pos, min_match_frac=min_match_frac,
    )
    if !found_host || length(host_trans) <= 1
        return DefectSymmetryAudit(
            false, false, :non_periodic_or_moire,
            "No consensus host Bravais supercell found (match_frac=$(round(match_frac; digits=3)) < $min_match_frac); structure is moire, amorphous, or already primitive.",
            1, match_frac, Matrix{Int}(I, 3, 3), copy(meta.lattice), copy(meta.B),
            meta.elements, meta.counts, collect(1:nat), zeros(Int, 3, nat),
            DefectSite[], vec(mean(meta.positions; dims=2)),
            NaN, NaN, NaN, NaN, NaN, NaN, zeros(nat), sym_rep,
        )
    end

    A_pc, M = extract_primitive_lattice_hnf(meta.lattice, host_trans)
    B_pc = Matrix{Float64}(2π * inv(A_pc)')
    n_cells = length(host_trans)
    f_pc_all = Float64.(M) * meta.frac_coords

    # Cluster atoms modulo Z^3 in primitive fractional coordinates (ignoring element so substitutionals land in their host sublattice!)
    clusters = Vector{Vector{Int}}()
    cluster_fref = Vector{Vector{Float64}}()
    for i in 1:nat
        fi = mod.(f_pc_all[:, i], 1.0)
        assigned = 0
        for (cidx, fref) in enumerate(cluster_fref)
            df = fi .- fref
            df .-= round.(df)
            if norm(A_pc * df) <= tol_host_pos
                assigned = cidx
                break
            end
        end
        if assigned == 0
            push!(clusters, [i])
            push!(cluster_fref, fi)
        else
            push!(clusters[assigned], i)
        end
    end

    # Separate genuine host sublattices (size >= ceil(0.5 * n_cells)) from interstitials
    host_clusters = Vector{Vector{Int}}()
    interstitial_atoms = Int[]
    for cl in clusters
        if length(cl) >= max(2, fld(n_cells, 2))
            push!(host_clusters, cl)
        else
            append!(interstitial_atoms, cl)
        end
    end

    n_pc = length(host_clusters)
    host_elements = Vector{String}(undef, n_pc)
    host_counts = Vector{Int}(undef, n_pc)
    rep_f_pc = Matrix{Float64}(undef, 3, n_pc)
    p_of_atom = zeros(Int, nat)
    L_of_atom = zeros(Int, 3, nat)

    for p in 1:n_pc
        cl = host_clusters[p]
        # Majority element and orbital count on sublattice p
        ecnt = Dict{Tuple{String,Int},Int}()
        for i in cl
            k = (meta.elements[i], meta.counts[i])
            ecnt[k] = get(ecnt, k, 0) + 1
        end
        (maj_el, maj_cnt) = argmax(ecnt)
        host_elements[p] = maj_el
        host_counts[p] = maj_cnt

        # Pick reference atom of majority species in cluster
        r0 = first(i for i in cl if meta.elements[i] == maj_el && meta.counts[i] == maj_cnt)
        # Circular mean fractional position in primitive cell for accurate vacancy localization
        f_cl_mod = mod.(f_pc_all[:, cl], 1.0)
        f_mean_pc = [mod(angle(sum(cis(2π * f_cl_mod[d, k]) for k in axes(f_cl_mod, 2))) / (2π), 1.0) for d in 1:3]
        # Align reference coordinate with r0's integer cell
        rep_f_pc[:, p] .= f_mean_pc .+ round.(f_pc_all[:, r0] .- f_mean_pc)

        for i in cl
            p_of_atom[i] = p
            df = f_pc_all[:, i] .- rep_f_pc[:, p]
            L_of_atom[:, i] .= round.(Int, df)
        end
    end

    # Enumerate all N_cells canonical supercell cosets using M * t for t in host_trans
    F_pc = inv(Float64.(M))
    canonical_cells = [round.(Int, Float64.(M) * t) for t in host_trans]
    coset_key(L) = let f = mod.(F_pc * Float64.(L), 1.0)
        (mod(round(Int, f[1] * 10000), 10000), mod(round(Int, f[2] * 10000), 10000), mod(round(Int, f[3] * 10000), 10000))
    end

    h_pres, h_miss, h_tot, atom_dh = _measure_defect_matrix_anomaly(H_R, meta, p_of_atom, L_of_atom, M, n_cells)
    s_pres, s_miss, s_tot, _ = _measure_defect_matrix_anomaly(S_R, meta, p_of_atom, L_of_atom, M, n_cells)

    defect_sites = DefectSite[]
    has_vac = false
    has_sub = false
    has_int = false

    for p in 1:n_pc
        cl = host_clusters[p]
        present_Ls = [L_of_atom[:, i] for i in cl]
        # Substitutional check
        for i in cl
            if meta.elements[i] != host_elements[p] || meta.counts[i] != host_counts[p]
                has_sub = true
                push!(defect_sites, DefectSite(
                    :substitutional, meta.elements[i], host_elements[p], i,
                    meta.positions[:, i], mod.(meta.frac_coords[:, i], 1.0),
                    p, L_of_atom[:, i], atom_dh[i],
                ))
            end
        end
        # Vacancy check: O(N_cells) hash-set lookup for missing canonical cosets
        present_keys = Set{NTuple{3,Int}}(coset_key(Lp) for Lp in present_Ls)
        for Lc in canonical_cells
            if !(coset_key(Lc) in present_keys)
                has_vac = true
                f_sc_vac = mod.(F_pc * (rep_f_pc[:, p] .+ Float64.(Lc)), 1.0)
                r_cart_vac = meta.lattice * f_sc_vac
                push!(defect_sites, DefectSite(
                    :vacancy, host_elements[p], host_elements[p], 0,
                    r_cart_vac, f_sc_vac, p, Lc, h_miss,
                ))
            end
        end
    end

    for i in interstitial_atoms
        has_int = true
        push!(defect_sites, DefectSite(
            :interstitial, meta.elements[i], "", i,
            meta.positions[:, i], mod.(meta.frac_coords[:, i], 1.0),
            0, zeros(Int, 3), atom_dh[i],
        ))
    end

    defect_type = if has_vac && !has_sub && !has_int
        :vacancy
    elseif has_sub && !has_vac && !has_int
        :substitutional
    elseif !isempty(defect_sites)
        :mixed_defect
    else
        :hamiltonian_perturbation
    end

    center = if !isempty(defect_sites)
        if length(defect_sites) == 1
            copy(defect_sites[1].position_cart)
        else
            fs = hcat([s.position_frac for s in defect_sites]...)
            _torus_mean_cart(meta.lattice, fs, ones(length(defect_sites)))
        end
    else
        meta.positions[:, argmax(atom_dh)]
    end

    site_desc = join(["$(s.kind)($(s.species))" for s in defect_sites], ", ")
    reason = "Detected $defect_type on N_cells=$n_cells host supercell (match_frac=$(round(match_frac; digits=4))): [$site_desc]; max|Delta H_present|=$(round(h_pres; sigdigits=4)) eV, max|Delta H_missing|=$(round(h_miss; sigdigits=4)) eV, max|Delta S|=$(round(s_tot; sigdigits=4))."

    return DefectSymmetryAudit(
        false, true, defect_type, reason,
        n_cells, match_frac, M, A_pc, B_pc,
        host_elements, host_counts, p_of_atom, L_of_atom,
        defect_sites, center,
        h_pres, h_miss, h_tot,
        s_pres, s_miss, s_tot,
        atom_dh, sym_rep,
    )
end

# ---------------------------------------------------------------------------
# 2. Real-Space AO Localization Metrics (IPR, Decay Length, Orbital Character)
# ---------------------------------------------------------------------------

const _L_NAMES = ("s", "p", "d", "f", "g")
@inline _l_label(l::Int) = (0 <= l < length(_L_NAMES)) ? _L_NAMES[l + 1] : "l$l"

"""
    compute_ao_localization(meta, C, S_k, energies, defect_center_cart) -> Vector{StateLocalization}

Compute exact non-orthogonal AO localization metrics for every column of `C` (`C' S_k C = I`).
"""
function compute_ao_localization(
    meta::StructureMeta,
    C::AbstractMatrix{ComplexF64},
    S_k::AbstractMatrix,
    energies::AbstractVector{Float64},
    defect_center_cart::AbstractVector{Float64},
)
    nat = length(meta.elements)
    starts = cumsum(vcat(0, meta.counts))
    nb = size(C, 2)
    SC = S_k * C

    # Precompute exact minimum-image distances from defect center
    dists = [min_image_distance(meta.lattice, @view(meta.positions[:, i]), defect_center_cart) for i in 1:nat]
    # Maximum meaningful fit radius is half the shortest periodic lattice direction
    L_min = minimum(norm(meta.lattice[:, d]) for d in 1:3)
    r_fit_max = 0.45 * L_min

    out = Vector{StateLocalization}(undef, nb)
    for b in 1:nb
        # Mulliken AO weights q_alpha = Re(C^*_{alpha,b} (SC)_{alpha,b})
        n_ao = size(C, 1)
        q_ao = Vector{Float64}(undef, n_ao)
        @inbounds for a in 1:n_ao
            q_ao[a] = real(conj(C[a, b]) * SC[a, b])
        end

        w_raw = Vector{Float64}(undef, nat)
        neg_spill = 0.0
        pos_sum = 0.0
        @inbounds for i in 1:nat
            s = 0.0
            for a in (starts[i] + 1):starts[i + 1]
                s += q_ao[a]
            end
            w_raw[i] = s
            if s >= 0
                pos_sum += s
            else
                neg_spill += -s
            end
        end
        w_atom = [w > 0 ? w / max(pos_sum, 1e-30) : 0.0 for w in w_raw]

        # Positive-normalized AO weights for AO IPR & character
        ao_pos_sum = sum(q > 0 ? q : 0.0 for q in q_ao)
        ipr_ao = sum(q > 0 ? (q / max(ao_pos_sum, 1e-30))^2 : 0.0 for q in q_ao)

        ipr_atom = sum(abs2, w_atom)
        n_eff = 1.0 / max(ipr_atom, 1e-30)
        loc_ratio = nat * ipr_atom

        core4 = sum(w_atom[i] for i in 1:nat if dists[i] <= 4.0; init=0.0)
        core6 = sum(w_atom[i] for i in 1:nat if dists[i] <= 6.0; init=0.0)
        r_rms = sqrt(sum(w_atom[i] * dists[i]^2 for i in 1:nat))

        # Exponential wavefunction decay length xi from radial shell-peak envelope:
        # |psi(r)|^2 ~ exp(-2 r / xi) => ln(w_peak(r)) ~ a - (2 / xi) * r
        bin_w = 1.2
        shell_max = Dict{Int,Tuple{Float64,Float64}}() # bin => (r_of_peak, w_peak)
        for i in 1:nat
            d = dists[i]
            (d < 0.5 || d > r_fit_max) && continue
            w = w_atom[i]
            w > 1e-7 || continue
            bin = floor(Int, d / bin_w)
            prev = get(shell_max, bin, (d, -1.0))
            if w > prev[2]
                shell_max[bin] = (d, w)
            end
        end
        pts = sort(collect(values(shell_max)); by=first)
        xi = Inf
        if length(pts) >= 3
            rs = [p[1] for p in pts]
            ys = [log(p[2]) for p in pts]
            rm = mean(rs); ym = mean(ys)
            denom = sum((r - rm)^2 for r in rs)
            if denom > 1e-9
                slope = sum((rs[k] - rm) * (ys[k] - ym) for k in eachindex(rs)) / denom
                if slope < -1e-4
                    xi = -2.0 / slope
                end
            end
        end

        # Species & (species, l) orbital character
        sp_w = Dict{String,Float64}()
        orbl_w = Dict{String,Float64}()
        for i in 1:nat
            el = meta.elements[i]
            sp_w[el] = get(sp_w, el, 0.0) + w_atom[i]
            ls = meta.orbital_l[i]
            s0 = starts[i]
            for m in 1:meta.counts[i]
                qm = q_ao[s0 + m]
                qm > 0 || continue
                key = string(el, "_", _l_label(ls[m]))
                orbl_w[key] = get(orbl_w, key, 0.0) + qm / max(ao_pos_sum, 1e-30)
            end
        end

        ord = sortperm(w_atom; rev=true)
        ntop = min(6, nat)
        top_atoms = [(ord[k], meta.elements[ord[k]], dists[ord[k]], w_atom[ord[k]]) for k in 1:ntop]

        out[b] = StateLocalization(
            b, energies[b], ipr_atom, n_eff, loc_ratio, ipr_ao,
            core4, core6, r_rms, xi, neg_spill, sp_w, orbl_w, top_atoms, w_atom,
        )
    end
    return out
end

# ---------------------------------------------------------------------------
# 3. Automatic Isolated Mid-Gap Defect Manifold Extraction
# ---------------------------------------------------------------------------

"""
    extract_defect_manifold(meta, H_R, S_R, audit; ef=nothing, n_probe=20,
                            loc_ratio_min=4.0, loc_enhancement_min=2.5,
                            core_weight_min=0.35, max_defect_states=6,
                            dense=nothing, sym_pool=nothing, mkl_threads=nothing) -> DefectManifold

Probe `n_probe` eigenstates around `E_F` at Gamma using the sparse `near_fermi` solver,
compute real-space AO localization metrics for each state, and separate isolated mid-gap
defect states (`1..max_defect_states`) from delocalized host valence/conduction band edges.
"""
function extract_defect_manifold(
    meta::StructureMeta,
    H_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    S_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    audit::DefectSymmetryAudit;
    ef::Union{Nothing,Float64}=nothing,
    n_probe::Int=20,
    loc_ratio_min::Float64=4.0,
    loc_enhancement_min::Float64=2.5,
    core_weight_min::Float64=0.35,
    max_defect_states::Int=6,
    defect_positions_override::Union{Nothing,Vector{Int}}=nothing,
    dense::Union{Nothing,Bool}=nothing,
    sym_pool=nothing,
    mkl_threads::Union{Nothing,Int}=nothing,
    solver_precision::Symbol=:fp64,
)
    ef_use = !isnothing(ef) ? ef : (!isnothing(meta.fermi_energy_eV) ? meta.fermi_energy_eV : 0.0)
    n_ao = sum(meta.counts)
    nb = min(n_probe, n_ao)
    k0 = [0.0, 0.0, 0.0]
    H0 = assemble_bloch(H_R, k0; hermitize=true, dense=false)
    S0 = assemble_bloch(S_R, k0; hermitize=true, dense=false)
    E0, C0 = _default_interior_solve(H0, S0, ef_use, nb; dense=dense, sym_pool=sym_pool, mkl_threads=mkl_threads, solver_precision=solver_precision)
    max_res, ortho_err = _eig_residual_and_ortho(H0, S0, E0, C0)

    locs = compute_ao_localization(meta, C0, S0, E0, audit.defect_center_cart)
    ratios = [l.loc_ratio for l in locs]
    host_med = median(ratios)

    is_loc = [
        (l.loc_ratio >= loc_ratio_min) &&
        (l.loc_ratio >= loc_enhancement_min * host_med) &&
        (l.core_weight_6A >= core_weight_min)
        for l in locs
    ]

    defect_pos = if !isnothing(defect_positions_override)
        sort(defect_positions_override)
    else
        cand = findall(is_loc)
        # Keep localized states inside the host gap around E_F
        # First identify host states below and above E_F among non-localized states
        host_below = [i for i in 1:nb if !is_loc[i] && E0[i] <= ef_use]
        host_above = [i for i in 1:nb if !is_loc[i] && E0[i] > ef_use]
        vbm_est = isempty(host_below) ? -Inf : E0[last(host_below)]
        cbm_est = isempty(host_above) ? Inf : E0[first(host_above)]
        in_gap = [i for i in cand if E0[i] > vbm_est - 0.15 && E0[i] < cbm_est + 0.15]
        sel = isempty(in_gap) ? cand : in_gap
        if length(sel) > max_defect_states
            # Prioritize highest localization / closest to E_F
            ord = sortperm(sel; by=i -> (abs(E0[i] - ef_use) - 0.02 * locs[i].loc_ratio))
            sel = sort(sel[ord[1:max_defect_states]])
        end
        sel
    end

    non_def = setdiff(1:nb, defect_pos)
    host_below_all = [i for i in non_def if E0[i] <= ef_use]
    host_above_all = [i for i in non_def if E0[i] > ef_use]
    # Also ensure host_vbm is strictly below lowest defect state (if defect sits below ef) and host_cbm above highest
    if !isempty(defect_pos)
        e_def_lo = E0[first(defect_pos)]
        e_def_hi = E0[last(defect_pos)]
        hb = [i for i in non_def if E0[i] <= e_def_lo + 1e-6]
        ha = [i for i in non_def if E0[i] >= e_def_hi - 1e-6]
        !isempty(hb) && (host_below_all = hb)
        !isempty(ha) && (host_above_all = ha)
    end
    host_vbm = isempty(host_below_all) ? NaN : maximum(E0[host_below_all])
    host_cbm = isempty(host_above_all) ? NaN : minimum(E0[host_above_all])
    host_gap = (isfinite(host_vbm) && isfinite(host_cbm)) ? (host_cbm - host_vbm) : NaN

    E_def = E0[defect_pos]
    C_def = C0[:, defect_pos]
    occ_def = [e for e in E_def if e <= ef_use]
    unocc_def = [e for e in E_def if e > ef_use]
    defect_gap = (!isempty(occ_def) && !isempty(unocc_def)) ? (minimum(unocc_def) - maximum(occ_def)) : nothing

    return DefectManifold(
        ef_use, E0, locs, defect_pos, E_def,
        host_vbm, host_cbm, host_gap, defect_gap,
        host_med, C_def, max_res, ortho_err,
    )
end

# ---------------------------------------------------------------------------
# 4. Minimal Localized Defect TB / Wannier Model & Exact Sparse AO Overlay
# ---------------------------------------------------------------------------

function _regular_kmesh(mesh::Vector{Int})
    nk = prod(mesh)
    ks = Matrix{Float64}(undef, 3, nk)
    idx = 1
    for i in 0:(mesh[1]-1), j in 0:(mesh[2]-1), k in 0:(mesh[3]-1)
        ks[1, idx] = i / mesh[1]
        ks[2, idx] = j / mesh[2]
        ks[3, idx] = k / mesh[3]
        idx += 1
    end
    return ks
end

"""Select the `nd` bands at k-point `k` matching the phase-wrapped defect subspace via
exact S-metric subspace projection `ov_n = ||C_ref(k)' S(k) c_n||_2^2` (preventing band swaps
with nearby host VBM/CBM edges even when a defect multiplet disperses by >0.5 eV)."""
function _match_defect_bands(
    Ek::Vector{Float64},
    Ck::Matrix{ComplexF64},
    Sk::AbstractMatrix,
    C_ref::Matrix{ComplexF64},
    e_lo::Float64,
    e_hi::Float64,
)
    nd = size(C_ref, 2)
    nb = size(Ck, 2)
    nb == nd && return collect(1:nd)
    # Exact S-metric subspace projection onto phase-wrapped localized defect reference
    O = C_ref' * (Sk * Ck)
    ov = vec(sum(abs2, O; dims=1))
    # Generous energy guard (+-2.5 eV) prevents distant core/high-conduction matches without
    # clipping dispersive defect multiplets (e.g. 3D tetrahedral t2 bands ~0.5 eV wide).
    pad = max(2.5, 2.0 * (e_hi - e_lo))
    cands = findall(e -> (e >= e_lo - pad && e <= e_hi + pad), Ek)
    if length(cands) < nd
        cands = collect(1:nb)
    end
    ord = sortperm(ov[cands]; rev=true)
    return sort(cands[ord[1:nd]])
end

"""Polar orthogonalization `U = polar(A) = U_svd * V_svd'` returning `(U, sigma_min)`."""
function _polar_unitary(A::Matrix{ComplexF64})
    F = svd(A)
    return F.U * F.Vt, minimum(F.S)
end

"""
    build_defect_tb_model(meta, H_R, S_R, audit, manifold; kmesh=[3,3,1],
                          n_solve=nothing, include_host_below=0, include_host_above=0,
                          dense=nothing, sym_pool=nothing, mkl_threads=nothing) -> DefectTBModel

Construct a minimal gauge-smooth `N_d x N_d` localized defect tight-binding / Wannier model
`H_def(R_sc)` (or defect + host-edge coupled model if `include_host_below/above > 0`) on a
supercell k-mesh using non-orthogonal SCDM-Gamma / defect-core projection + Wigner-Seitz
real-space Fourier transform.
"""
function build_defect_tb_model(
    meta::StructureMeta,
    H_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    S_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    audit::DefectSymmetryAudit,
    manifold::DefectManifold;
    kmesh::Vector{Int}=[3, 3, 1],
    n_solve::Union{Nothing,Int}=nothing,
    include_host_below::Int=0,
    include_host_above::Int=0,
    dense::Union{Nothing,Bool}=nothing,
    sym_pool=nothing,
    mkl_threads::Union{Nothing,Int}=nothing,
    solver_precision::Symbol=:fp64,
)
    t0 = time()
    !isempty(manifold.defect_probe_positions) || error("No localized defect states found in DefectManifold")

    # Determine target manifold at Gamma (defect states + optional host edge bands)
    pos_gamma = copy(manifold.defect_probe_positions)
    if include_host_below > 0
        lo = first(pos_gamma)
        extra_lo = max(1, lo - include_host_below):(lo - 1)
        pos_gamma = vcat(collect(extra_lo), pos_gamma)
    end
    if include_host_above > 0
        hi = last(pos_gamma)
        n_pr = length(manifold.probe_energies_gamma_eV)
        extra_hi = (hi + 1):min(n_pr, hi + include_host_above)
        pos_gamma = vcat(pos_gamma, collect(extra_hi))
    end
    nw = length(pos_gamma)

    # Re-extract Gamma reference vectors for the chosen manifold
    e_mid_gamma = 0.5 * (manifold.probe_energies_gamma_eV[first(pos_gamma)] + manifold.probe_energies_gamma_eV[last(pos_gamma)])
    ef_center = abs(manifold.ef_eV - e_mid_gamma) <= 1.5 ? 0.5 * (e_mid_gamma + manifold.ef_eV) : e_mid_gamma
    n_ao = sum(meta.counts)
    nb_solve = isnothing(n_solve) ? min(n_ao, max(nw + 8, length(manifold.probe_energies_gamma_eV))) : min(n_ao, n_solve)

    H0 = assemble_bloch(H_R, [0.0, 0.0, 0.0]; hermitize=true, dense=false)
    S0 = assemble_bloch(S_R, [0.0, 0.0, 0.0]; hermitize=true, dense=false)
    E0_all, C0_all = _default_interior_solve(H0, S0, manifold.ef_eV, length(manifold.probe_energies_gamma_eV);
                                             dense=dense, sym_pool=sym_pool, mkl_threads=mkl_threads, solver_precision=solver_precision)
    C_gamma = C0_all[:, pos_gamma]
    E_gamma = E0_all[pos_gamma]

    # Non-orthogonal SCDM-Gamma anchor selection via column-pivoted QR of (S0 * C_gamma)'
    # Picks the nw best-conditioned defect-localized AO orbitals!
    SC_gamma = Matrix{ComplexF64}(S0 * C_gamma)
    F_qr = qr(Matrix{ComplexF64}(SC_gamma'), ColumnNorm())
    anchors = sort(F_qr.p[1:nw])
    # Orient Gamma seed gauge onto the chosen defect anchor orbitals
    U_gamma, _ = _polar_unitary(Matrix{ComplexF64}(SC_gamma[anchors, :]'))
    W_seed = C_gamma * U_gamma   # S0-orthonormal localized defect seed states at Gamma

    ks = _regular_kmesh(kmesh)
    nk = size(ks, 2)
    Hk_w = Array{ComplexF64,3}(undef, nw, nw, nk)
    E_mesh = Matrix{Float64}(undef, nw, nk)
    sigma_min_all = Inf
    e_lo_ref, e_hi_ref = minimum(E_gamma), maximum(E_gamma)

    # Accumulate Wannier-like AO center estimates across k-mesh
    center_acc = zeros(Float64, 3, nw)
    starts = cumsum(vcat(0, meta.counts))
    nat = length(meta.elements)
    atom_disp = Matrix{Float64}(undef, 3, nat)
    atom_shifts = Vector{NTuple{3,Int}}(undef, nat)
    for i in 1:nat
        disp, nsh = min_image_shift_and_vec(meta.lattice, @view(meta.positions[:, i]), audit.defect_center_cart)
        atom_disp[:, i] .= disp
        atom_shifts[i] = nsh
    end

    for ik in 1:nk
        kv = ks[:, ik]
        W_seed_k = norm(kv) < 1e-12 ? W_seed : _phase_shift_seed(W_seed, atom_shifts, meta.counts, kv)
        if norm(kv) < 1e-12
            Ek = E_gamma
            Ck = C_gamma
            Sk = S0
        else
            Hk = assemble_bloch(H_R, kv; hermitize=true, dense=false)
            Sk = assemble_bloch(S_R, kv; hermitize=true, dense=false)
            Ek_all, Ck_all = _default_interior_solve(Hk, Sk, ef_center, nb_solve;
                                                     dense=dense, sym_pool=sym_pool, mkl_threads=mkl_threads, solver_precision=solver_precision)
            C_ref_k = _phase_shift_seed(C_gamma, atom_shifts, meta.counts, kv)
            sel = _match_defect_bands(Ek_all, Ck_all, Sk, C_ref_k, e_lo_ref, e_hi_ref)
            Ek = Ek_all[sel]
            Ck = Ck_all[:, sel]
        end
        E_mesh[:, ik] .= Ek
        # Smooth gauge via polar projection onto phase-wrapped localized Gamma defect seed W_seed(k)
        A_k = Matrix{ComplexF64}(Ck' * (Sk * W_seed_k))
        Uk, smin = _polar_unitary(A_k)
        smin < sigma_min_all && (sigma_min_all = smin)
        H_rot = Uk' * Diagonal(Ek) * Uk
        Hk_w[:, :, ik] .= 0.5 .* (H_rot .+ H_rot')

        # Wannier state AO center in minimum-image frame around defect_center_cart
        Wk = Ck * Uk
        SWk = Sk * Wk
        for w in 1:nw
            w_tot = 0.0
            c_vec = zeros(3)
            for i in 1:nat
                wi = 0.0
                for a in (starts[i] + 1):starts[i + 1]
                    wi += real(conj(Wk[a, w]) * SWk[a, w])
                end
                wi > 0 || continue
                w_tot += wi
                c_vec .+= wi .* @view(atom_disp[:, i])
            end
            if w_tot > 0
                center_acc[:, w] .+= (audit.defect_center_cart .+ c_vec ./ w_tot) ./ nk
            end
        end
    end

    # Wigner-Seitz R-vectors & degeneracies (exact match to Wannier90 / jobs/wannier_hr.jl)
    if any(m -> m > 1, kmesh)
        Rws = redirect_stdout(devnull) do
            Wannier.get_Rvectors_ws(Wannier.Mat3(Float64.(meta.lattice)), Int.(kmesh))
        end
        nR = size(Rws.R, 2)
        R_vecs = [(Int(Rws.R[1, r]), Int(Rws.R[2, r]), Int(Rws.R[3, r])) for r in 1:nR]
        degs_vec = Int.(Rws.N)
    else
        R_vecs = [(0, 0, 0)]
        degs_vec = [1]
    end

    H_R_def = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
    degs = Dict{NTuple{3,Int},Int}()
    for (r, deg) in zip(R_vecs, degs_vec)
        hr = zeros(ComplexF64, nw, nw)
        for ik in 1:nk
            ph = cis(-2π * (r[1] * ks[1, ik] + r[2] * ks[2, ik] + r[3] * ks[3, ik]))
            hr .+= ph .* @view(Hk_w[:, :, ik])
        end
        hr ./= nk
        H_R_def[r] = hr
        degs[r] = deg
    end

    # Compute radial hopping decay table (quantifies finite-size supercell-to-supercell defect coupling)
    H0_norm = haskey(H_R_def, (0, 0, 0)) ? maximum(abs, H_R_def[(0, 0, 0)]) : 1.0
    shell_max = Dict{Float64,Float64}()
    for r in R_vecs
        rc = norm(meta.lattice * Float64[r[1], r[2], r[3]])
        r_round = round(rc; digits=2)
        val = maximum(abs, H_R_def[r])
        shell_max[r_round] = max(get(shell_max, r_round, 0.0), val)
    end
    radial_decay = [
        (R_A=r_A, max_abs_H_eV=v, ratio_to_H0=v / max(H0_norm, 1e-30))
        for (r_A, v) in sort(collect(shell_max); by=first)
    ]

    bws_meV = [1000.0 * (maximum(E_mesh[w, :]) - minimum(E_mesh[w, :])) for w in 1:nw]

    return DefectTBModel(
        nw, copy(kmesh), copy(meta.lattice), H_R_def, degs, R_vecs,
        anchors, sigma_min_all, E_mesh, bws_meV, radial_decay, center_acc,
        time() - t0,
    )
end

"""Evaluate eigenvalues of `DefectTBModel` at fractional supercell k-point `k_frac`."""
function eval_defect_tb_bands(model::DefectTBModel, k_frac::AbstractVector{<:Real})
    nw = model.num_wann
    Hk = zeros(ComplexF64, nw, nw)
    for r in model.R_vectors
        ph = cis(2π * (r[1] * k_frac[1] + r[2] * k_frac[2] + r[3] * k_frac[3])) / model.degeneracies[r]
        Hk .+= ph .* model.H_R[r]
    end
    return eigvals(Hermitian(0.5 .* (Hk .+ Hk')))
end

"""Export minimal defect model to standard Wannier90 `wannier90_hr.dat` format."""
function write_defect_hr(path::AbstractString, model::DefectTBModel)
    mkpath(dirname(abspath(path)))
    open(path, "w") do io
        println(io, "AutoWannier DefectExtract minimal localized defect Wannier90_hr (eV)")
        println(io, model.num_wann)
        println(io, length(model.R_vectors))
        degs = [model.degeneracies[r] for r in model.R_vectors]
        for grp in Iterators.partition(degs, 15)
            println(io, join(grp, " "))
        end
        for r in model.R_vectors
            hr = model.H_R[r]
            for j in 1:model.num_wann, i in 1:model.num_wann
                @printf(io, "%5d %5d %5d %5d %5d %22.15e %22.15e\n",
                        r[1], r[2], r[3], i, j, real(hr[i, j]), imag(hr[i, j]))
            end
        end
    end
    return path
end

"""Generate piecewise-linear fractional k-path `(k_frac_3xN, cum_dist_Ainv)` from high-symmetry nodes."""
function make_kpath(nodes::Vector{Vector{Float64}}, B::Matrix{Float64}; n_per_seg::Int=8)
    length(nodes) >= 2 || throw(ArgumentError("Need at least 2 k-path nodes"))
    pts = Vector{Vector{Float64}}()
    dists = Float64[]
    cum = 0.0
    for seg in 1:(length(nodes) - 1)
        k1, k2 = nodes[seg], nodes[seg + 1]
        istart = (seg == 1) ? 0 : 1
        for s in istart:n_per_seg
            t = s / n_per_seg
            kp = (1.0 - t) .* k1 .+ t .* k2
            if !isempty(pts)
                cum += norm(B * (kp .- pts[end]))
            end
            push!(pts, kp)
            push!(dists, cum)
        end
    end
    return hcat(pts...), dists
end

"""
    verify_defect_tb_overlay(meta, H_R, S_R, manifold, model, kpath_frac, kpath_dist;
                             n_solve=nothing, dense=nothing, sym_pool=nothing, mkl_threads=nothing) -> DefectOverlayReport

Compare the minimal `N_d x N_d` defect TB model directly against exact original sparse AO
eigenvalues along `kpath_frac`, returning exact `rms_meV`, `max_meV`, bandwidths, and residuals.
"""
function verify_defect_tb_overlay(
    meta::StructureMeta,
    H_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    S_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    manifold::DefectManifold,
    model::DefectTBModel,
    kpath_frac::Matrix{Float64},
    kpath_dist::Vector{Float64};
    audit::Union{Nothing,DefectSymmetryAudit}=nothing,
    n_solve::Union{Nothing,Int}=nothing,
    dense::Union{Nothing,Bool}=nothing,
    sym_pool=nothing,
    mkl_threads::Union{Nothing,Int}=nothing,
    solver_precision::Symbol=:fp64,
)
    t0 = time()
    nw = model.num_wann
    nk = size(kpath_frac, 2)
    n_ao = sum(meta.counts)
    nb_solve = isnothing(n_solve) ? min(n_ao, max(nw + 8, length(manifold.probe_energies_gamma_eV))) : min(n_ao, n_solve)

    e_lo = minimum(model.energies_mesh)
    e_hi = maximum(model.energies_mesh)
    ef_center = 0.5 * (e_lo + e_hi)

    E_tb = Matrix{Float64}(undef, nw, nk)
    E_ao = Matrix{Float64}(undef, nw, nk)
    max_res = 0.0

    # Prepare reference subspace at Gamma (matching model.num_wann)
    C_ref = if size(manifold.C_defect_gamma, 2) == nw
        manifold.C_defect_gamma
    else
        H0 = assemble_bloch(H_R, [0.0, 0.0, 0.0]; hermitize=true, dense=false)
        S0 = assemble_bloch(S_R, [0.0, 0.0, 0.0]; hermitize=true, dense=false)
        E0, C0 = _default_interior_solve(H0, S0, ef_center, nb_solve; dense=dense, sym_pool=sym_pool, mkl_threads=mkl_threads, solver_precision=solver_precision)
        ord = sortperm(abs.(E0 .- ef_center))
        C0[:, sort(ord[1:nw])]
    end

    nat = length(meta.elements)
    ref_center = if !isnothing(audit)
        audit.defect_center_cart
    else
        vec(mean(model.wannier_centers_cart; dims=2))
    end
    atom_shifts = [min_image_shift_and_vec(meta.lattice, @view(meta.positions[:, i]), ref_center)[2] for i in 1:nat]

    for ik in 1:nk
        kv = kpath_frac[:, ik]
        E_tb[:, ik] .= eval_defect_tb_bands(model, kv)

        Hk = assemble_bloch(H_R, kv; hermitize=true, dense=false)
        Sk = assemble_bloch(S_R, kv; hermitize=true, dense=false)
        Ek_all, Ck_all = _default_interior_solve(Hk, Sk, ef_center, nb_solve; dense=dense, sym_pool=sym_pool, mkl_threads=mkl_threads, solver_precision=solver_precision)
        C_ref_k = norm(kv) < 1e-12 ? C_ref : _phase_shift_seed(C_ref, atom_shifts, meta.counts, kv)
        sel = _match_defect_bands(Ek_all, Ck_all, Sk, C_ref_k, e_lo, e_hi)
        E_ao[:, ik] .= Ek_all[sel]
        res, _ = _eig_residual_and_ortho(Hk, Sk, Ek_all[sel], Ck_all[:, sel])
        res > max_res && (max_res = res)
    end

    diff_meV = 1000.0 .* abs.(E_tb .- E_ao)
    rms_meV = sqrt(mean(abs2, diff_meV))
    max_meV = maximum(diff_meV)
    per_band_rms = [sqrt(mean(abs2, @view(diff_meV[w, :]))) for w in 1:nw]
    per_band_max = [maximum(@view(diff_meV[w, :])) for w in 1:nw]
    ao_bw = [1000.0 * (maximum(@view(E_ao[w, :])) - minimum(@view(E_ao[w, :]))) for w in 1:nw]
    tb_bw = [1000.0 * (maximum(@view(E_tb[w, :])) - minimum(@view(E_tb[w, :]))) for w in 1:nw]

    return DefectOverlayReport(
        kpath_frac, kpath_dist, E_tb, E_ao,
        rms_meV, max_meV, per_band_rms, per_band_max,
        ao_bw, tb_bw, max_res, time() - t0,
    )
end

# ---------------------------------------------------------------------------
# 5. Host Primitive-BZ Unfolded Spectral Function A(k_p, E)
# ---------------------------------------------------------------------------

"""
    compute_defect_unfolded_spectrum(meta, H_R, S_R, audit, kpath_p_frac, kpath_p_dist;
                                     ef=nothing, n_bands=28, E_grid=nothing, eta_eV=0.05,
                                     method=:projector, dense=nothing, sym_pool=nothing,
                                     mkl_threads=nothing) -> UnfoldedSpectrum

Compute exact non-orthogonal S-metric unfolded spectral weights `W_n(k_p)` and broadened
spectral function `A(k_p, E)` along a host primitive-BZ k-path `kpath_p_frac`.
Deduplicates folded supercell k-points `k_sc = mod(M' * k_p, 1)` to avoid redundant sparse
factorizations.
"""
function compute_defect_unfolded_spectrum(
    meta::StructureMeta,
    H_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    S_R::AbstractDict{<:AbstractVector{<:Integer},<:AbstractMatrix},
    audit::DefectSymmetryAudit,
    kpath_p_frac::Matrix{Float64},
    kpath_p_dist::Vector{Float64};
    ef::Union{Nothing,Float64}=nothing,
    n_bands::Int=28,
    E_grid::Union{Nothing,Vector{Float64}}=nothing,
    eta_eV::Float64=0.05,
    method::Symbol=:projector,
    defect_energy_bounds::Union{Nothing,Tuple{Float64,Float64}}=nothing,
    dense::Union{Nothing,Bool}=nothing,
    sym_pool=nothing,
    mkl_threads::Union{Nothing,Int}=nothing,
    solver_precision::Symbol=:fp64,
)
    audit.has_host_lattice || throw(ArgumentError("Cannot unfold onto host primitive BZ: no host lattice detected ($(audit.defect_type))"))
    t0 = time()
    ef_use = !isnothing(ef) ? ef : (!isnothing(meta.fermi_energy_eV) ? meta.fermi_energy_eV : 0.0)
    nk_p = size(kpath_p_frac, 2)
    n_ao = sum(meta.counts)
    nb = min(n_bands, n_ao)

    # Cache sparse eigenpairs by wrapped supercell k-point (rounded to 1e-8)
    k_cache = Dict{NTuple{3,Int64},Tuple{Vector{Float64},Matrix{ComplexF64},SparseMatrixCSC{ComplexF64,Int}}}()

    energies_all = Vector{Vector{Float64}}(undef, nk_p)
    weights_all = Vector{Vector{Float64}}(undef, nk_p)

    for ik in 1:nk_p
        kp = kpath_p_frac[:, ik]
        k_sc = fold_kpoint(audit.M, kp)
        key = (round(Int64, k_sc[1] * 1e8), round(Int64, k_sc[2] * 1e8), round(Int64, k_sc[3] * 1e8))
        Ek, Ck, Sk = get!(k_cache, key) do
            Hk = assemble_bloch(H_R, k_sc; hermitize=true, dense=false)
            Sk_loc = assemble_bloch(S_R, k_sc; hermitize=true, dense=false)
            E_loc, C_loc = _default_interior_solve(Hk, Sk_loc, ef_use, nb;
                                                   dense=dense, sym_pool=sym_pool, mkl_threads=mkl_threads, solver_precision=solver_precision)
            (E_loc, C_loc, Sk_loc)
        end
        W_k = unfold_spectral_weights(
            Ck, Sk, audit.p_of_atom, audit.L_of_atom,
            meta.counts, audit.host_counts, audit.n_cells, kp;
            method=method,
        )
        energies_all[ik] = Ek
        weights_all[ik] = W_k
    end

    grid = if !isnothing(E_grid)
        E_grid
    else
        elo = minimum(minimum, energies_all) - 0.3
        ehi = maximum(maximum, energies_all) + 0.3
        collect(range(elo, ehi; length=301))
    end

    A_kE = Matrix{Float64}(undef, length(grid), nk_p)
    for ik in 1:nk_p
        A_kE[:, ik] .= spectral_function(energies_all[ik], weights_all[ik], grid; eta=eta_eV)
    end

    def_ws = Float64[]
    host_ws = Float64[]
    for ik in 1:nk_p
        for (e, w) in zip(energies_all[ik], weights_all[ik])
            if !isnothing(defect_energy_bounds) && defect_energy_bounds[1] <= e <= defect_energy_bounds[2]
                push!(def_ws, w)
            else
                push!(host_ws, w)
            end
        end
    end
    mean_def_w = isempty(def_ws) ? NaN : mean(def_ws)
    max_host_w = isempty(host_ws) ? NaN : maximum(host_ws)

    return UnfoldedSpectrum(
        kpath_p_frac, kpath_p_dist, grid, eta_eV,
        energies_all, weights_all, A_kE,
        length(k_cache), mean_def_w, max_host_w, time() - t0,
    )
end

end # module DefectExtract
