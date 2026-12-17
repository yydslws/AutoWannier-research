# Unsupervised internal physical gate and in-memory auto-optimization helpers for AutoWannier.
#
# Evaluates any candidate Wannier subspace strictly from in-memory quantities (zero off-grid AO
# solves, zero disk I/O during search) using three physical criteria:
#   1. Spread sanity: gauge-invariant Omega_I/N_W, diagonal Omega_D/N_W (normalized by L_eff^2),
#      and subspace overlap continuity sigma_min(M(k,b)) >= 0.10.
#   2. Real-space decay: max |H_W(R_edge)| < 1 meV at ||R|| >= 0.75 * R_max.
#   3. Coarse-grid strict in-window audit: 0 spurious bands, 0 missing bands, and low on-grid error.

module UnsupervisedGate

using LinearAlgebra, Statistics
import Wannier

export compute_spread_decomposition,
       compute_hr_decay_inmemory,
       audit_ongrid_window,
       evaluate_gate,
       recommend_buffered_nb,
       default_p_grid,
       is_better_gate

"""Default (pmax, pmin) projectability grid for the in-memory auto-retry loop."""
function default_p_grid()
    return Tuple{Float64,Float64}[
        (0.95, 0.01),
        (0.99, 0.01),
        (0.90, 0.01),
        (0.85, 0.01),
        (0.95, 0.05),
        (0.85, 0.05),
    ]
end

"""
    recommend_buffered_nb(nw_init, n_ao, n_atoms; is_metal=false, buffer_ratio=1.65, max_supercell_nb=256)

Lift outer-window band count by 50%-80% before the single sparse AO solve so the in-memory
self-check loop can traverse (pmax, pmin) and shell N_W escalations with zero extra Pardiso solves.
"""
function recommend_buffered_nb(nw_init::Int, n_ao::Int, n_atoms::Int;
                               is_metal::Bool=false, buffer_ratio::Float64=1.65,
                               min_extra::Int=12, max_supercell_nb::Int=320)
    nw0 = max(1, nw_init)
    ratio = is_metal ? max(buffer_ratio, 1.75) : clamp(buffer_ratio, 1.50, 1.80)
    req = max(ceil(Int, ratio * nw0), nw0 + min_extra)
    if is_metal && n_atoms > 0 && n_ao <= 12_000
        # For small/medium 3D metals (e.g. Cu_4x4x4_Ni, Al_5x5x5_VAl), ensure room for >= 0.75 * N_atom escalation
        metal_nw = ceil(Int, 0.75 * n_atoms)
        req = max(req, min(n_ao - 2, ceil(Int, 1.25 * metal_nw)))
    end
    hard_cap = n_ao <= 512 ? n_ao : (n_ao <= 25_000 ? min(n_ao - 2, max(max_supercell_nb, req)) : min(n_ao - 2, 160))
    return clamp(req, min(nw0, n_ao), max(1, hard_cap))
end

"""Normalize U input (Vector{Matrix} or 3D Array) to a vector of (nb x nw) slices."""
function _as_U_vec(U)
    if U isa AbstractVector
        return U
    elseif U isa AbstractArray{ComplexF64,3}
        return [Matrix{ComplexF64}(@view U[:, :, k]) for k in 1:size(U, 3)]
    end
    throw(ArgumentError("Unsupported U container type: $(typeof(U))"))
end

"""
    compute_spread_decomposition(K, U, lattice; periodic_axes=nothing)

Exact Marzari-Vanderbilt spread decomposition (Omega_I, Omega_D, Omega_OD, Omega) plus
cross-k overlap minimum singular value sigma_min(M(k,b)) and lattice-scale normalized spreads.
"""
function compute_spread_decomposition(K, U_in, lattice::AbstractMatrix{<:Real};
                                      periodic_axes=nothing, mesh=nothing)
    U_vec = _as_U_vec(U_in)
    nk = length(K)
    nb, nw = size(U_vec[1])
    dim = length(K[1].neighbors[1].b_vector)

    omega_I = 0.0
    omega_OD = 0.0
    phase_sq = 0.0
    r_mean = [zeros(Float64, dim) for _ in 1:nw]
    m_min_sv = Inf
    m_max_sv = 0.0

    MU = Matrix{ComplexF64}(undef, nb, nw)
    M = Matrix{ComplexF64}(undef, nw, nw)

    for ik in 1:nk
        Ui = U_vec[ik]
        for j in 1:K[ik].n_neighbors
            nei = K[ik].neighbors[j]
            wt = Float64(nei.weight)
            bv = nei.b_vector
            mul!(MU, nei.overlap, U_vec[nei.k_index])
            mul!(M, Ui', MU)

            sv = svdvals(M)
            !isempty(sv) && (m_min_sv = min(m_min_sv, sv[end]); m_max_sv = max(m_max_sv, sv[1]))

            frob2 = 0.0
            diag2 = 0.0
            @inbounds for n in 1:nw
                Mnn = M[n, n]
                d2 = abs2(Mnn)
                diag2 += d2
                ph = angle(Mnn)
                phase_sq += wt * ph^2 / nk
                for a in 1:dim
                    r_mean[n][a] += -wt * ph * bv[a] / nk
                end
                for m in 1:nw
                    frob2 += abs2(M[m, n])
                end
            end
            omega_I += wt * (nw - frob2) / nk
            omega_OD += wt * max(0.0, frob2 - diag2) / nk
        end
    end

    r_mean_sq = sum(v -> sum(abs2, v), r_mean)
    omega_D = max(0.0, phase_sq - r_mean_sq)
    omega_tot = omega_I + omega_D + omega_OD

    # Effective periodic lattice length scale (Angstrom), floored at 4.0 A for primitive cells
    # Strictly exclude non-periodic vacuum axes (2D vacuum L_z where mesh[ax] == 1 or periodic_axes[ax] == false)
    p_axes = Int[]
    for ax in 1:3
        is_p = isnothing(periodic_axes) || length(periodic_axes) != 3 ? true : Bool(periodic_axes[ax])
        is_m = isnothing(mesh) || length(mesh) != 3 ? true : (Int(mesh[ax]) > 1)
        (is_p && is_m) && push!(p_axes, ax)
    end
    if isempty(p_axes) && !isnothing(periodic_axes) && length(periodic_axes) == 3
        p_axes = [i for i in 1:3 if Bool(periodic_axes[i])]
    end
    isempty(p_axes) && (p_axes = [1, 2, 3])
    lat_f = Float64.(lattice)
    L_eff = max(4.0, mean(norm(@view(lat_f[:, ax])) for ax in p_axes))
    L2 = L_eff^2

    omega_i_per_w = omega_I / max(1, nw)
    omega_d_per_w = omega_D / max(1, nw)
    omega_od_per_w = omega_OD / max(1, nw)
    omega_per_w = omega_tot / max(1, nw)

    return Dict{String,Any}(
        "Omega_I" => omega_I,
        "Omega_D" => omega_D,
        "Omega_OD" => omega_OD,
        "Omega_total" => omega_tot,
        "omega_i_per_w" => omega_i_per_w,
        "omega_d_per_w" => omega_d_per_w,
        "omega_od_per_w" => omega_od_per_w,
        "omega_per_w" => omega_per_w,
        "L_eff_angstrom" => L_eff,
        "omega_i_norm" => omega_i_per_w / L2,
        "omega_d_norm" => omega_d_per_w / L2,
        "m_min_sv" => isfinite(m_min_sv) ? m_min_sv : 0.0,
        "m_max_sv" => m_max_sv,
    )
end

"""
    compute_hr_decay_inmemory(U, E, ks, mesh, lattice; edge_frac=0.75)

Compute real-space H_W(R) in memory using exact Wigner-Seitz R-vectors (matching jobs/wannier_hr.jl)
and audit the farthest boundary hopping max_{||R|| >= edge_frac * R_max} |H_W(R)|.
"""
function compute_hr_decay_inmemory(U_in, E::AbstractVector{<:AbstractVector{<:Real}},
                                   ks::AbstractMatrix{<:Real}, mesh::AbstractVector{<:Integer},
                                   lattice::AbstractMatrix{<:Real}; edge_frac::Float64=0.75)
    U_vec = _as_U_vec(U_in)
    nk = length(U_vec)
    nw = size(U_vec[1], 2)
    lat_f = Float64.(lattice)

    # Build H_W(k) = U_k' * diag(E_k) * U_k
    Hk = Vector{Matrix{ComplexF64}}(undef, nk)
    for k in 1:nk
        Uk = U_vec[k]
        ek = Float64.(E[k])
        EU = similar(Uk)
        @inbounds for j in 1:nw, i in 1:length(ek)
            EU[i, j] = ek[i] * Uk[i, j]
        end
        H = Uk' * EU
        Hk[k] = 0.5 .* (H .+ H')
    end

    cells = if any(m -> m > 1, mesh)
        Rws = redirect_stdout(devnull) do
            Wannier.get_Rvectors_ws(Wannier.Mat3(lat_f), Int.(mesh))
        end
        [(Int(Rws.R[1, r]), Int(Rws.R[2, r]), Int(Rws.R[3, r])) for r in 1:size(Rws.R, 2)]
    else
        [(x, y, z) for x in -fld(mesh[1], 2):fld(mesh[1], 2)
                   for y in -fld(mesh[2], 2):fld(mesh[2], 2)
                   for z in -fld(mesh[3], 2):fld(mesh[3], 2)]
    end

    nr = length(cells)
    r_norms = Vector{Float64}(undef, nr)
    h_max = zeros(Float64, nr)
    h0 = 0.0
    hr_buf = Matrix{ComplexF64}(undef, nw, nw)

    for (r_idx, r) in enumerate(cells)
        fill!(hr_buf, zero(ComplexF64))
        for k in 1:nk
            ph = cis(-2π * (r[1] * ks[1, k] + r[2] * ks[2, k] + r[3] * ks[3, k])) / nk
            @. hr_buf += ph * Hk[k]
        end
        mval = 0.0
        @inbounds for v in hr_buf
            av = abs(v)
            av > mval && (mval = av)
        end
        rc = lat_f * Float64[r[1], r[2], r[3]]
        r_norms[r_idx] = norm(rc)
        h_max[r_idx] = mval
        (r[1] == 0 && r[2] == 0 && r[3] == 0) && (h0 = mval)
    end

    max_r = isempty(r_norms) ? 0.0 : maximum(r_norms)
    edge_ids = findall(x -> x >= edge_frac * max_r && x > 1e-6, r_norms)
    h_edge = isempty(edge_ids) ? 0.0 : maximum(h_max[edge_ids])
    ratio = h0 > 1e-12 ? (h_edge / h0) : 0.0
    return Dict{String,Any}(
        "num_R" => nr,
        "max_R_angstrom" => round(max_r; digits=3),
        "max_H0_eV" => round(h0; digits=5),
        "max_H_edge_eV" => h_edge,
        "max_H_edge_meV" => h_edge * 1000.0,
        "edge_to_origin_ratio" => ratio,
    )
end

"""Exact optimal 1-to-1 order-preserving matching for two sorted 1D energy arrays under |t_i - w_j|."""
function _match_1d_exact(t_sorted::Vector{Float64}, w_sorted::Vector{Float64};
                         limit::Union{Nothing,Float64}=nothing)
    nt = length(t_sorted); nw = length(w_sorted)
    (nt == 0 || nw == 0) && return Float64[]
    # Maximize cardinality first, then minimize total |t_i - w_j| cost (exact DP on sorted 1D arrays)
    # dp_cnt[i+1, j+1], dp_cost[i+1, j+1]
    dp_cnt = zeros(Int, nt + 1, nw + 1)
    dp_cost = zeros(Float64, nt + 1, nw + 1)
    choice = zeros(UInt8, nt + 1, nw + 1) # 1=skip i, 2=skip j, 3=match (i,j)
    for i in 1:nt, j in 1:nw
        # Option 1: skip t[i]
        best_c = dp_cnt[i, j + 1]; best_v = dp_cost[i, j + 1]; ch = UInt8(1)
        # Option 2: skip w[j]
        c2 = dp_cnt[i + 1, j]; v2 = dp_cost[i + 1, j]
        if c2 > best_c || (c2 == best_c && v2 < best_v)
            best_c = c2; best_v = v2; ch = UInt8(2)
        end
        # Option 3: match (i, j)
        d = abs(t_sorted[i] - w_sorted[j])
        if isnothing(limit) || d <= limit
            c3 = dp_cnt[i, j] + 1; v3 = dp_cost[i, j] + d
            if c3 > best_c || (c3 == best_c && v3 < best_v)
                best_c = c3; best_v = v3; ch = UInt8(3)
            end
        end
        dp_cnt[i + 1, j + 1] = best_c
        dp_cost[i + 1, j + 1] = best_v
        choice[i + 1, j + 1] = ch
    end
    errs = Float64[]
    i, j = nt, nw
    while i > 0 && j > 0
        ch = choice[i + 1, j + 1]
        if ch == 3
            push!(errs, abs(t_sorted[i] - w_sorted[j]))
            i -= 1; j -= 1
        elseif ch == 1
            i -= 1
        else
            j -= 1
        end
    end
    return errs
end

"""
    audit_ongrid_window(U, E, win, ef; target_local_ids=nothing, limit_eV=0.05)

Strict coarse-grid in-window audit: evaluates H_W(k) eigenvalues on the already-solved training
k-mesh and checks for spurious (ghost) bands, missing target bands, on-grid RMS/Max error, and
cross-gap occupation drift (zero extra AO solves).
"""
function audit_ongrid_window(U_in, E::AbstractVector{<:AbstractVector{<:Real}},
                             win::Union{Nothing,Tuple{<:Real,<:Real},AbstractVector{<:Real}},
                             ef::Real;
                             target_local_ids::Union{Nothing,AbstractVector{<:AbstractVector{<:Integer}}}=nothing,
                             limit_eV::Float64=0.05)
    U_vec = _as_U_vec(U_in)
    nk = length(U_vec)
    nw = size(U_vec[1], 2)
    ef_f = Float64(ef)

    has_win = !isnothing(win) && length(win) == 2
    wlo = has_win ? Float64(win[1]) : -Inf
    whi = has_win ? Float64(win[2]) : Inf

    spurious = 0
    missing_b = 0
    all_errs_eV = Float64[]
    occ_w = Int[]
    occ_ao_in = Int[]
    gapped_ef = has_win && wlo < ef_f < whi && all(e -> minimum(abs.(Float64.(e) .- ef_f)) > 0.05, E)

    for k in 1:nk
        Uk = U_vec[k]
        ek = Float64.(E[k])
        EU = similar(Uk)
        @inbounds for j in 1:nw, i in 1:length(ek)
            EU[i, j] = ek[i] * Uk[i, j]
        end
        Hk = Uk' * EU
        ew = sort!(Float64.(eigvals(Hermitian(0.5 .* (Hk .+ Hk')))))
        if gapped_ef; push!(occ_w, count(<(ef_f), ew)); push!(occ_ao_in, count(x -> wlo <= x < ef_f, ek)); end

        t_k = if has_win
            sort!(Float64[x for x in ek if wlo <= x <= whi])
        elseif !isnothing(target_local_ids) && !isempty(target_local_ids[k])
            sort!(Float64[ek[i] for i in target_local_ids[k]])
        else
            Float64[]
        end
        isempty(t_k) && continue

        # Strict in-window restriction for Wannier candidates when window is specified
        w_k = if has_win
            Float64[x for x in ew if wlo <= x <= whi]
        else
            t_lo, t_hi = first(t_k) - 0.02, last(t_k) + 0.02
            Float64[x for x in ew if t_lo <= x <= t_hi]
        end

        matched_errs = _match_1d_exact(t_k, w_k; limit=limit_eV)
        n_m = length(matched_errs)
        missing_b += (length(t_k) - n_m)
        spurious += (length(w_k) - n_m)
        append!(all_errs_eV, matched_errs)
    end

    rms_meV = isempty(all_errs_eV) ? 0.0 : 1000.0 * sqrt(mean(abs2, all_errs_eV))
    max_meV = isempty(all_errs_eV) ? 0.0 : 1000.0 * maximum(all_errs_eV)
    ao_occ_span = (gapped_ef && !isempty(occ_ao_in)) ? (maximum(occ_ao_in) - minimum(occ_ao_in)) : 0
    occ_defect = (gapped_ef && !isempty(occ_w) && ao_occ_span == 0) ? (maximum(occ_w) - minimum(occ_w)) : 0

    return Dict{String,Any}(
        "ongrid_spurious" => spurious,
        "ongrid_missing" => missing_b,
        "ongrid_rms_meV" => rms_meV,
        "ongrid_max_meV" => max_meV,
        "cross_gap_occ_defect" => occ_defect,
        "n_matched_states" => length(all_errs_eV),
    )
end

"""
    evaluate_gate(U, data, mesh, lattice, win, ef; ...)

Evaluate the complete 3-criterion unsupervised physical gate in memory:
  (1) Spread sanity: Omega_I >= -1e-6, omega_i_norm <= omega_i_norm_max,
      omega_d_norm <= omega_d_norm_max, m_min_sv >= m_min_sv_min.
  (2) Real-space decay: max_H_edge_eV < h_edge_tol_eV (default 1 meV).
  (3) Coarse-grid window fidelity: 0 spurious, 0 missing, cross_gap_occ_defect == 0,
      ongrid_max_meV <= ongrid_max_tol_meV.
"""
function evaluate_gate(U_in, data, mesh::AbstractVector{<:Integer},
                       lattice::AbstractMatrix{<:Real}, win, ef::Real;
                       periodic_axes=nothing,
                       target_local_ids=nothing,
                       is_moire::Bool=false,
                       h_edge_tol_eV::Float64=1e-3,
                       h_edge_ratio_tol::Float64=0.05,
                       omega_i_norm_max::Float64=0.35,
                       omega_d_norm_max::Float64=0.25,
                       abs_omega_per_w_max::Float64=50.0,
                       m_min_sv_min::Float64=0.10,
                       ongrid_max_tol_meV::Float64=5.0,
                       match_limit_eV::Float64=0.05)
    sp = compute_spread_decomposition(data.K, U_in, lattice; periodic_axes=periodic_axes, mesh=mesh)
    hr = compute_hr_decay_inmemory(U_in, data.E, data.ks, mesh, lattice)
    og = audit_ongrid_window(U_in, data.E, win, ef; target_local_ids=target_local_ids, limit_eV=match_limit_eV)

    p_axes_m = [ax for ax in 1:min(3, length(mesh)) if Int(mesh[ax]) > 1 &&
                (isnothing(periodic_axes) || length(periodic_axes) != 3 || Bool(periodic_axes[ax]))]
    coarse_mesh = !isempty(p_axes_m) && any(ax -> Int(mesh[ax]) <= 3, p_axes_m)
    hr["gate_mode"] = coarse_mesh ? "relative_ratio_coarse_mesh" : "absolute_1meV"
    sp["is_moire"] = is_moire
    sp["abs_omega_per_w_max"] = is_moire ? nothing : abs_omega_per_w_max

    reasons = String[]
    sp["Omega_I"] < -1e-6 && push!(reasons, "negative_omega_I=$(round(sp["Omega_I"]; digits=4))")
    sp["omega_i_norm"] > omega_i_norm_max && push!(reasons, "omega_i_norm=$(round(sp["omega_i_norm"]; digits=3))>$(omega_i_norm_max)")
    sp["omega_d_norm"] > omega_d_norm_max && push!(reasons, "omega_d_norm=$(round(sp["omega_d_norm"]; digits=3))>$(omega_d_norm_max)")
    if !is_moire && sp["omega_per_w"] > abs_omega_per_w_max
        push!(reasons, "omega_per_w=$(round(sp["omega_per_w"]; digits=2))A2>$(abs_omega_per_w_max)A2")
    end
    sp["m_min_sv"] < m_min_sv_min && push!(reasons, "subspace_discontinuous_sv=$(round(sp["m_min_sv"]; digits=4))<$(m_min_sv_min)")

    hr_failed = coarse_mesh ? (Float64(hr["edge_to_origin_ratio"]) >= h_edge_ratio_tol) : (Float64(hr["max_H_edge_eV"]) >= h_edge_tol_eV)
    if hr_failed
        if coarse_mesh
            push!(reasons, "H_edge_ratio=$(round(hr["edge_to_origin_ratio"]; sigdigits=3))>=$(h_edge_ratio_tol)")
        else
            push!(reasons, "H_edge=$(round(hr["max_H_edge_meV"]; digits=3))meV>=$(round(h_edge_tol_eV*1000; digits=2))meV")
        end
    end

    og["ongrid_spurious"] > 0 && push!(reasons, "ongrid_spurious=$(og["ongrid_spurious"])")
    og["ongrid_missing"] > 0 && push!(reasons, "ongrid_missing=$(og["ongrid_missing"])")
    og["cross_gap_occ_defect"] > 0 && push!(reasons, "cross_gap_occ_defect=$(og["cross_gap_occ_defect"])")
    og["ongrid_max_meV"] > ongrid_max_tol_meV && push!(reasons, "ongrid_max=$(round(og["ongrid_max_meV"]; digits=2))meV>$(ongrid_max_tol_meV)meV")

    passed = isempty(reasons)
    hr_rank_val = coarse_mesh ? round(Float64(hr["edge_to_origin_ratio"]); digits=5) : round(Float64(hr["max_H_edge_eV"]); digits=5)
    rank_key = (
        Int(og["ongrid_missing"]) + Int(og["ongrid_spurious"]),
        Int(og["cross_gap_occ_defect"]),
        sp["m_min_sv"] < m_min_sv_min ? 1 : 0,
        hr_failed ? 1 : 0,
        sp["Omega_I"] < -1e-6 ? 1 : 0,
        hr_rank_val,
        round(Float64(sp["omega_i_norm"]) + Float64(sp["omega_d_norm"]); digits=4),
        round(Float64(og["ongrid_rms_meV"]); digits=3),
    )

    return Dict{String,Any}(
        "passed" => passed,
        "reasons" => reasons,
        "spread" => sp,
        "hr_decay" => hr,
        "ongrid" => og,
        "rank_key" => collect(Any, rank_key),
        "_rank_tuple" => rank_key,
    )
end

"""Return true if gate result `a` strictly outranks `b` under unsupervised physical criteria."""
function is_better_gate(a::AbstractDict, b::AbstractDict)::Bool
    return a["_rank_tuple"] < b["_rank_tuple"]
end

end # module UnsupervisedGate
