# Unsupervised internal physical gate and in-memory auto-optimization helpers for AutoWannier.
# Evaluates any candidate Wannier subspace strictly from in-memory quantities (zero off-grid AO
# solves, zero disk I/O during search) using scale-invariant, shift-invariant physical criteria:
#   1. Phase-space localization & continuity:
#        - Born-von Karman non-aliasing: eta_BvK = sqrt(Omega/N_W) / min_a(N_{k,a} L_a) <= 0.25
#        - IPR-corrected packing ratio:  eta_pack = sqrt(Omega/N_W) / (phi_IPR * V_active / N_W)^(1/d) <= 3.5
#        - Subspace overlap continuity:  sigma_min(M(k,b)) >= 0.10, Omega_I >= -1e-6
#   2. Shift-invariant real-space decay:
#        - Traceless scale h_scale = max(||H_W(0) - mu_W I||_max, max_{R!=0} ||H_W(R)||_max)
#        - Fine mesh (N_k >= 4): max|H_W(R_edge)| < max(1 meV, min(0.5*eps_tol, 1e-3*h_scale))
#        - Coarse mesh (N_k <= 3): edge_to_origin_ratio = max|H_W(R_edge)| / h_scale < 0.05
#   3. Coarse-grid strict in-window audit: 0 spurious, 0 missing, low on-grid error.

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
    recommend_buffered_nb(nw_init, n_ao, n_atoms; is_metal=false, is_dense=false,
                          ram_budget_gb=64.0, lu_gb=0.0, nk=8, buffer_ratio=1.65, min_extra=12)

Lift outer-window band count by 50%-80% before the single sparse AO solve, bounded strictly by
the physical eigenpool RAM budget (32 B * n_ao * nk per cached band for C + SC) rather than
hardcoded n_ao cutoffs.
"""
function recommend_buffered_nb(nw_init::Int, n_ao::Int, n_atoms::Int;
                               is_metal::Bool=false, is_dense::Bool=false,
                               ram_budget_gb::Float64=64.0, lu_gb::Float64=0.0,
                               nk::Int=8, buffer_ratio::Float64=1.65,
                               min_extra::Int=12)
    is_dense && return n_ao
    nw0 = max(1, nw_init)
    ratio = is_metal ? max(buffer_ratio, 1.75) : clamp(buffer_ratio, 1.50, 1.80)
    req = max(ceil(Int, ratio * nw0), nw0 + min_extra)
    avail_gb = max(0.5, 0.15 * max(1.0, ram_budget_gb - lu_gb))
    bytes_per_band = max(1.0, 32.0 * Float64(n_ao) * Float64(max(1, nk)))
    ram_cap = max(nw0 + min_extra, floor(Int, (avail_gb * (1024.0^3)) / bytes_per_band))
    krylov_cap = max(nw0 + min_extra, min(256, max(nw0, floor(Int, 0.25 * n_ao))))
    hard_cap = min(max(1, n_ao - 2), ram_cap, krylov_cap)
    return clamp(req, min(nw0, n_ao), max(1, hard_cap))
end

function _as_U_vec(U)
    if U isa AbstractVector
        return U
    elseif U isa AbstractArray{ComplexF64,3}
        return [Matrix{ComplexF64}(@view U[:, :, k]) for k in 1:size(U, 3)]
    end
    throw(ArgumentError("Unsupported U container type: $(typeof(U))"))
end

function _periodic_axes_list(periodic_axes, mesh)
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
    return p_axes
end

function _active_cell_volume(lat_f::Matrix{Float64}, p_axes::Vector{Int})::Float64
    d = length(p_axes)
    if d == 1
        return max(1e-6, norm(@view(lat_f[:, p_axes[1]])))
    elseif d == 2
        a1 = @view(lat_f[:, p_axes[1]])
        a2 = @view(lat_f[:, p_axes[2]])
        return max(1e-6, norm(cross(a1, a2)))
    else
        return max(1e-6, abs(det(lat_f)))
    end
end

"""
    compute_spread_decomposition(K, U, lattice; periodic_axes=nothing, mesh=nothing, ipr_fraction=1.0)

Exact Marzari-Vanderbilt spread decomposition (Omega_I, Omega_D, Omega_OD, Omega) plus
Born-von Karman non-aliasing ratio eta_BvK and IPR-corrected phase-space packing ratio eta_pack.
Strictly excludes non-periodic vacuum axes (e.g. 2D vacuum L_z).
"""
function compute_spread_decomposition(K, U_in, lattice::AbstractMatrix{<:Real};
                                      periodic_axes=nothing, mesh=nothing,
                                      ipr_fraction::Float64=1.0)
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

            frob2 = 0.0; diag2 = 0.0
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

    p_axes = _periodic_axes_list(periodic_axes, mesh)
    d_per = length(p_axes)
    lat_f = Matrix{Float64}(lattice)
    L_norms = [norm(@view(lat_f[:, ax])) for ax in p_axes]
    L_eff = max(4.0, mean(L_norms))
    L2 = L_eff^2

    omega_i_per_w = omega_I / max(1, nw)
    omega_d_per_w = omega_D / max(1, nw)
    omega_od_per_w = omega_OD / max(1, nw)
    omega_per_w = omega_tot / max(1, nw)
    r_wann = sqrt(max(omega_per_w, 0.0))

    # Born-von Karman supercell diameter along periodic axes: min_a (N_{k,a} * L_a)
    bvk_lens = [Float64(isnothing(mesh) ? 1 : max(1, Int(mesh[ax]))) * norm(@view(lat_f[:, ax])) for ax in p_axes]
    L_bvk_min = max(1e-6, minimum(bvk_lens))
    eta_bvk = r_wann / L_bvk_min

    # IPR-corrected phase-space packing ratio: sqrt(Omega/N_W) / (phi_IPR * V_active / N_W)^(1/d)
    V_active = _active_cell_volume(lat_f, p_axes)
    phi_ipr = clamp(Float64(ipr_fraction), 1e-6, 1.0)
    r_pack_scale = (phi_ipr * V_active / max(1, nw))^(1.0 / d_per)
    eta_pack = r_wann / max(1e-6, r_pack_scale)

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
        "V_active" => V_active,
        "periodic_dim" => d_per,
        "ipr_fraction" => phi_ipr,
        "eta_bvk" => eta_bvk,
        "eta_pack" => eta_pack,
        "omega_i_norm" => omega_i_per_w / L2,
        "omega_d_norm" => omega_d_per_w / L2,
        "m_min_sv" => isfinite(m_min_sv) ? m_min_sv : 0.0,
        "m_max_sv" => m_max_sv,
    )
end

"""
    compute_hr_decay_inmemory(U, E, ks, mesh, lattice; edge_frac=0.75)

Compute real-space H_W(R) in memory using exact Wigner-Seitz R-vectors and audit edge decay
with strict energy-shift invariance (E -> E + C leaves h_scale, max_H_edge, and ratio exact).
"""
function compute_hr_decay_inmemory(U_in, E::AbstractVector{<:AbstractVector{<:Real}},
                                   ks::AbstractMatrix{<:Real}, mesh::AbstractVector{<:Integer},
                                   lattice::AbstractMatrix{<:Real}; edge_frac::Float64=0.75)
    U_vec = _as_U_vec(U_in)
    nk = length(U_vec)
    nw = size(U_vec[1], 2)
    lat_f = Matrix{Float64}(lattice)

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
    h0_raw = 0.0
    h0_traceless = 0.0
    h_non0_max = 0.0
    mu_W = 0.0
    hr_buf = Matrix{ComplexF64}(undef, nw, nw)

    for (r_idx, r) in enumerate(cells)
        fill!(hr_buf, zero(ComplexF64))
        for k in 1:nk
            ph = cis(-2π * (r[1] * ks[1, k] + r[2] * ks[2, k] + r[3] * ks[3, k])) / nk
            @. hr_buf += ph * Hk[k]
        end
        is_origin = (r[1] == 0 && r[2] == 0 && r[3] == 0)
        mval = 0.0
        @inbounds for v in hr_buf
            av = abs(v)
            av > mval && (mval = av)
        end
        rc = lat_f * Float64[r[1], r[2], r[3]]
        r_norms[r_idx] = norm(rc)
        h_max[r_idx] = mval
        if is_origin
            h0_raw = mval
            mu_W = real(tr(hr_buf)) / max(1, nw)
            mt = 0.0
            @inbounds for j in 1:nw, i in 1:nw
                v = i == j ? (hr_buf[i, j] - mu_W) : hr_buf[i, j]
                av = abs(v)
                av > mt && (mt = av)
            end
            h0_traceless = mt
        else
            mval > h_non0_max && (h_non0_max = mval)
        end
    end

    h_scale = max(h0_traceless, h_non0_max)
    max_r = isempty(r_norms) ? 0.0 : maximum(r_norms)
    edge_ids = findall(x -> x >= edge_frac * max_r && x > 1e-6, r_norms)
    h_edge = isempty(edge_ids) ? 0.0 : maximum(h_max[edge_ids])
    ratio = h_scale > 1e-12 ? (h_edge / h_scale) : 0.0
    return Dict{String,Any}(
        "num_R" => nr,
        "max_R_angstrom" => round(max_r; digits=3),
        "max_H0_eV" => round(h0_raw; digits=5),
        "mu_W_eV" => round(mu_W; digits=6),
        "h_scale_eV" => h_scale,
        "max_H_edge_eV" => h_edge,
        "max_H_edge_meV" => h_edge * 1000.0,
        "edge_to_origin_ratio" => ratio,
    )
end

function _match_1d_exact(t_sorted::Vector{Float64}, w_sorted::Vector{Float64};
                         limit::Union{Nothing,Float64}=nothing)
    nt = length(t_sorted); nw = length(w_sorted)
    (nt == 0 || nw == 0) && return Float64[]
    dp_cnt = zeros(Int, nt + 1, nw + 1)
    dp_cost = zeros(Float64, nt + 1, nw + 1)
    choice = zeros(UInt8, nt + 1, nw + 1)
    for i in 1:nt, j in 1:nw
        best_c = dp_cnt[i, j + 1]; best_v = dp_cost[i, j + 1]; ch = UInt8(1)
        c2 = dp_cnt[i + 1, j]; v2 = dp_cost[i + 1, j]
        if c2 > best_c || (c2 == best_c && v2 < best_v)
            best_c = c2; best_v = v2; ch = UInt8(2)
        end
        d = abs(t_sorted[i] - w_sorted[j])
        if isnothing(limit) || d <= limit
            c3 = dp_cnt[i, j] + 1; v3 = dp_cost[i, j] + d
            if c3 > best_c || (c3 == best_c && v3 < best_v)
                best_c = c3; best_v = v3; ch = UInt8(3)
            end
        end
        dp_cnt[i + 1, j + 1] = best_c; dp_cost[i + 1, j + 1] = best_v; choice[i + 1, j + 1] = ch
    end
    errs = Float64[]
    i, j = nt, nw
    while i > 0 && j > 0
        ch = choice[i + 1, j + 1]
        if ch == 3
            push!(errs, abs(t_sorted[i] - w_sorted[j])); i -= 1; j -= 1
        elseif ch == 1; i -= 1; else; j -= 1; end
    end
    return errs
end

function audit_ongrid_window(U_in, E::AbstractVector{<:AbstractVector{<:Real}},
                             win::Union{Nothing,Tuple{<:Real,<:Real},AbstractVector{<:Real}},
                             ef::Real;
                             target_local_ids::Union{Nothing,AbstractVector{<:AbstractVector{<:Integer}}}=nothing,
                             limit_eV::Float64=0.05)
    U_vec = _as_U_vec(U_in); nk = length(U_vec); nw = size(U_vec[1], 2); ef_f = Float64(ef)
    has_win = !isnothing(win) && length(win) == 2
    wlo = has_win ? Float64(win[1]) : -Inf; whi = has_win ? Float64(win[2]) : Inf
    spurious = 0; missing_b = 0; all_errs_eV = Float64[]
    occ_w = Int[]; occ_ao_in = Int[]
    gapped_ef = has_win && wlo < ef_f < whi && all(e -> minimum(abs.(Float64.(e) .- ef_f)) > 0.05, E)
    for k in 1:nk
        Uk = U_vec[k]; ek = Float64.(E[k]); EU = similar(Uk)
        @inbounds for j in 1:nw, i in 1:length(ek); EU[i, j] = ek[i] * Uk[i, j]; end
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
        w_k = has_win ? Float64[x for x in ew if wlo <= x <= whi] :
                        Float64[x for x in ew if (first(t_k) - 0.02) <= x <= (last(t_k) + 0.02)]
        matched_errs = _match_1d_exact(t_k, w_k; limit=limit_eV)
        n_m = length(matched_errs)
        missing_b += (length(t_k) - n_m); spurious += (length(w_k) - n_m)
        append!(all_errs_eV, matched_errs)
    end
    rms_meV = isempty(all_errs_eV) ? 0.0 : 1000.0 * sqrt(mean(abs2, all_errs_eV))
    max_meV = isempty(all_errs_eV) ? 0.0 : 1000.0 * maximum(all_errs_eV)
    ao_occ_span = (gapped_ef && !isempty(occ_ao_in)) ? (maximum(occ_ao_in) - minimum(occ_ao_in)) : 0
    occ_defect = (gapped_ef && !isempty(occ_w) && ao_occ_span == 0) ? (maximum(occ_w) - minimum(occ_w)) : 0
    return Dict{String,Any}(
        "ongrid_spurious" => spurious, "ongrid_missing" => missing_b,
        "ongrid_rms_meV" => rms_meV, "ongrid_max_meV" => max_meV,
        "cross_gap_occ_defect" => occ_defect, "n_matched_states" => length(all_errs_eV),
    )
end

"""
    evaluate_gate(U, data, mesh, lattice, win, ef; ipr_fraction=1.0, tol_eV=0.005, ...)

Evaluate the dimensionless, shift-invariant 3-criterion unsupervised physical gate:
  (1) Phase-space localization & continuity: eta_BvK <= 0.25, eta_pack <= 3.5, m_min_sv >= 0.10, Omega_I >= -1e-6.
  (2) Shift-invariant real-space decay: fine mesh max(1 meV, min(0.5*tol_eV, 1e-3*h_scale)); coarse mesh ratio < 0.05.
  (3) Coarse-grid window fidelity: 0 spurious, 0 missing, cross_gap_occ_defect == 0, ongrid_max <= 5 meV.
"""
function evaluate_gate(U_in, data, mesh::AbstractVector{<:Integer},
                       lattice::AbstractMatrix{<:Real}, win, ef::Real;
                       periodic_axes=nothing,
                       target_local_ids=nothing,
                       ipr_fraction::Float64=1.0,
                       tol_eV::Float64=0.005,
                       eta_bvk_max::Float64=0.25,
                       eta_pack_max::Float64=3.5,
                       h_edge_tol_eV::Float64=1e-3,
                       h_edge_ratio_tol::Float64=0.05,
                       m_min_sv_min::Float64=0.10,
                       ongrid_max_tol_meV::Float64=5.0,
                       match_limit_eV::Float64=0.05)
    sp = compute_spread_decomposition(data.K, U_in, lattice; periodic_axes=periodic_axes, mesh=mesh, ipr_fraction=ipr_fraction)
    hr = compute_hr_decay_inmemory(U_in, data.E, data.ks, mesh, lattice)
    og = audit_ongrid_window(U_in, data.E, win, ef; target_local_ids=target_local_ids, limit_eV=match_limit_eV)

    p_axes_m = [ax for ax in 1:min(3, length(mesh)) if Int(mesh[ax]) > 1 &&
                (isnothing(periodic_axes) || length(periodic_axes) != 3 || Bool(periodic_axes[ax]))]
    coarse_mesh = !isempty(p_axes_m) && any(ax -> Int(mesh[ax]) <= 3, p_axes_m)
    fine_tol_eV = max(h_edge_tol_eV, min(0.5 * Float64(tol_eV), 1e-3 * Float64(hr["h_scale_eV"])))
    hr["gate_mode"] = coarse_mesh ? "relative_ratio_coarse_mesh" : "shift_invariant_bandwidth_scaled"
    hr["effective_tol_eV"] = fine_tol_eV

    reasons = String[]
    sp["Omega_I"] < -1e-6 && push!(reasons, "negative_omega_I=$(round(sp["Omega_I"]; digits=4))")
    sp["eta_bvk"] > eta_bvk_max && push!(reasons, "eta_bvk=$(round(sp["eta_bvk"]; digits=3))>$(eta_bvk_max)")
    sp["eta_pack"] > eta_pack_max && push!(reasons, "eta_pack=$(round(sp["eta_pack"]; digits=3))>$(eta_pack_max)")
    sp["m_min_sv"] < m_min_sv_min && push!(reasons, "subspace_discontinuous_sv=$(round(sp["m_min_sv"]; digits=4))<$(m_min_sv_min)")

    hr_failed = coarse_mesh ? (Float64(hr["edge_to_origin_ratio"]) >= h_edge_ratio_tol) : (Float64(hr["max_H_edge_eV"]) >= fine_tol_eV)
    if hr_failed
        if coarse_mesh
            push!(reasons, "H_edge_ratio=$(round(hr["edge_to_origin_ratio"]; sigdigits=3))>=$(h_edge_ratio_tol)")
        else
            push!(reasons, "H_edge=$(round(hr["max_H_edge_meV"]; digits=3))meV>=$(round(fine_tol_eV*1000; digits=2))meV")
        end
    end

    og["ongrid_spurious"] > 0 && push!(reasons, "ongrid_spurious=$(og["ongrid_spurious"])")
    og["ongrid_missing"] > 0 && push!(reasons, "ongrid_missing=$(og["ongrid_missing"])")
    og["cross_gap_occ_defect"] > 0 && push!(reasons, "cross_gap_occ_defect=$(og["cross_gap_occ_defect"])")
    og["ongrid_max_meV"] > ongrid_max_tol_meV && push!(reasons, "ongrid_max=$(round(og["ongrid_max_meV"]; digits=2))meV>$(ongrid_max_tol_meV)meV")

    passed = isempty(reasons)
    hr_rank_val = coarse_mesh ? round(Float64(hr["edge_to_origin_ratio"]); digits=5) : round(Float64(hr["max_H_edge_eV"]); digits=5)
    rank_key = (
        sp["m_min_sv"] < 1e-3 ? 1 : 0,
        Int(og["ongrid_missing"]) + Int(og["ongrid_spurious"]),
        Int(og["cross_gap_occ_defect"]),
        sp["m_min_sv"] < m_min_sv_min ? 1 : 0,
        hr_failed ? 1 : 0,
        sp["Omega_I"] < -1e-6 ? 1 : 0,
        hr_rank_val,
        round(Float64(sp["eta_bvk"]) + 0.1 * Float64(sp["eta_pack"]); digits=4),
        round(Float64(og["ongrid_rms_meV"]); digits=3),
    )

    return Dict{String,Any}(
        "passed" => passed, "reasons" => reasons,
        "spread" => sp, "hr_decay" => hr, "ongrid" => og,
        "rank_key" => collect(Any, rank_key), "_rank_tuple" => rank_key,
    )
end

function is_better_gate(a::AbstractDict, b::AbstractDict)::Bool
    return a["_rank_tuple"] < b["_rank_tuple"]
end

end # module UnsupervisedGate
