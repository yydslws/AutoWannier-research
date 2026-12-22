"""
    DiscriminativeProbe

Task 116: Low-cost unlabeled off-grid discriminative point selection, cluster Ritz residual hints,
and directional cluster interpolation error writeback for `dir_err_by_mesh`.

Key scientific invariants:
- Candidate pools NEVER ingest historical bad coordinates; they are generated deterministically off-grid.
- Cluster Ritz residual `||H(k) X - S(k) X Λ||_F / sqrt(m)` is used ONLY as a point-selection hint,
  never as a substitute for 1-to-1 AO matching, and a spurious state in `P(k)` is NEVER attributed
  directly to the delivered model `H0(k)` without checking `H0(k)`.
- Directional mesh error `||(P - H0) Z||_F / sqrt(m)` separates single-axis error from mixed-direction
  excess on P-clean points so `dir_err_by_mesh` replaces real-space HR edge norms in the main loop.
"""
module DiscriminativeProbe

using LinearAlgebra
using Random

export generate_unlabeled_offgrid_pool, select_discriminative_offgrid_points,
       cluster_ritz_residual, evaluate_offgrid_p_and_residual,
       rank_probes_with_projection_and_residual, compute_directional_error_from_probes

_d1(x::Real, y::Real) = (d = abs(mod(Float64(x) - Float64(y), 1.0)); min(d, 1.0 - d))
_eqk(k1, k2, tol::Float64) =
    all(a -> _d1(k1[a], k2[a]) < tol, 1:3) || all(a -> _d1(k1[a], -k2[a]) < tol, 1:3)

"""Generate an unlabeled deterministic off-grid pool strictly avoiding `mesh` and `exclude_ks`."""
function generate_unlabeled_offgrid_pool(
    mesh::AbstractVector{<:Integer}, n_pool::Int=64;
    exclude_ks::AbstractVector=Vector{Float64}[],
    seed::Int=20261223, min_frac::Float64=0.12, min_sep::Float64=0.04,
)
    rng = MersenneTwister(seed)
    act = [Int(mesh[a]) > 1 for a in 1:3]
    pts = Vector{Vector{Float64}}()
    # First seed structured single-axis + mixed-axis probes at matched physical fractional offsets
    # so directional mesh errors have clean single-axis AND multi-axis samples.
    fracs = (0.25, 0.5)
    for a in 1:3
        act[a] || continue
        for f in fracs
            k = [0.0, 0.0, 0.0]; k[a] = f / Float64(Int(mesh[a]))
            if !any(p -> _eqk(k, p, min_sep), exclude_ks) && !any(p -> _eqk(k, p, min_sep), pts)
                push!(pts, k)
            end
        end
    end
    act_axes = findall(act)
    if length(act_axes) >= 2
        for f in (0.35, 0.5)
            k = [0.0, 0.0, 0.0]
            for a in act_axes; k[a] = f / Float64(Int(mesh[a])); end
            if !any(p -> _eqk(k, p, min_sep), exclude_ks) && !any(p -> _eqk(k, p, min_sep), pts)
                push!(pts, k)
            end
        end
    end
    tries = 0
    while length(pts) < n_pool && tries < 200_000
        tries += 1
        k = [act[a] ? rand(rng) : 0.0 for a in 1:3]
        all(a -> !act[a] || abs(k[a] * Int(mesh[a]) - round(k[a] * Int(mesh[a]))) < min_frac, 1:3) && continue
        (any(p -> _eqk(k, p, min_sep), exclude_ks) || any(p -> _eqk(k, p, min_sep), pts)) && continue
        push!(pts, k)
    end
    return pts
end

function _inwin_sorted(ev::AbstractVector{<:Real}, wlo::Float64, whi::Float64)
    return sort!(Float64[Float64(x) for x in ev if wlo <= Float64(x) <= whi])
end

function _cluster_max_split(ev::AbstractVector{<:Real}; gap_eV::Float64=0.008)
    length(ev) <= 1 && return 0.0
    s = sort(Float64.(ev))
    mx = 0.0
    for i in 1:(length(s) - 1)
        d = s[i + 1] - s[i]
        (1e-4 < d <= gap_eV) && (mx = max(mx, d))
    end
    return mx
end

"""Score unlabeled off-grid pool using cheap spectra from `evals_by_model` (each `Vector{Vector{Float64}}`).
Selects k-space-dispersed divergent points (multiplicity disagreement, near-E_F crossing/mismatch,
cluster splitting, window-edge proximity) PLUS `n_ord` ordinary anchors so common errors are not blind."""
function select_discriminative_offgrid_points(
    pool_ks::AbstractVector{<:AbstractVector{<:Real}},
    evals_by_model::AbstractVector,
    win::Tuple{Real,Real}, ef::Real;
    n_div::Int=4, n_ord::Int=2, min_sep::Float64=0.08,
    near_half::Float64=0.05, edge_band::Float64=0.025,
)
    nk = length(pool_ks)
    nm = length(evals_by_model)
    (nk == 0 || nm == 0) && return (; selected_idxs=Int[], div_idxs=Int[], ord_idxs=Int[], scores=NamedTuple[])
    wlo, whi = Float64(win[1]), Float64(win[2]); ef_f = Float64(ef)
    rows = NamedTuple[]
    for ik in 1:nk
        inws = [_inwin_sorted(evals_by_model[m][ik], wlo, whi) for m in 1:nm]
        cnts = Int[length(v) for v in inws]
        mult_diff = maximum(cnts) - minimum(cnts)
        near_cnts = Int[count(x -> abs(x - ef_f) <= near_half, v) for v in inws]
        near_mult_diff = maximum(near_cnts) - minimum(near_cnts)
        near_ediff = 0.0; win_ediff = 0.0
        for m1 in 1:nm, m2 in (m1 + 1):nm
            v1, v2 = inws[m1], inws[m2]
            nn = min(length(v1), length(v2))
            if nn > 0
                for j in 1:nn
                    de = abs(v1[j] - v2[j])
                    win_ediff = max(win_ediff, de)
                    (abs(v1[j] - ef_f) <= near_half || abs(v2[j] - ef_f) <= near_half) && (near_ediff = max(near_ediff, de))
                end
            end
        end
        cl_split = maximum(m -> _cluster_max_split(inws[m]), 1:nm)
        edge_dist = Inf
        for v in inws, x in v
            edge_dist = min(edge_dist, abs(x - wlo), abs(whi - x))
        end
        near_edge = isfinite(edge_dist) && edge_dist <= edge_band ? (edge_band - edge_dist) : 0.0
        score = (near_mult_diff, mult_diff, round(1000.0 * near_ediff; digits=2),
                 round(1000.0 * win_ediff; digits=2), round(1000.0 * cl_split; digits=2),
                 round(1000.0 * near_edge; digits=2))
        push!(rows, (; idx=ik, score, near_mult_diff, mult_diff,
                       near_ediff_meV=1000.0 * near_ediff, win_ediff_meV=1000.0 * win_ediff,
                       cl_split_meV=1000.0 * cl_split, edge_dist_meV=isfinite(edge_dist) ? 1000.0 * edge_dist : Inf))
    end
    ord_rows = sort(rows; by=r -> r.score, rev=true)
    div_idxs = Int[]
    for r in ord_rows
        length(div_idxs) >= n_div && break
        kv = pool_ks[r.idx]
        any(j -> _eqk(kv, pool_ks[j], min_sep), div_idxs) && continue
        push!(div_idxs, r.idx)
    end
    ord_idxs = Int[]
    rem_idxs = filter(i -> !(i in div_idxs), collect(1:nk))
    while length(ord_idxs) < n_ord && !isempty(rem_idxs)
        picked = vcat(div_idxs, ord_idxs)
        best_i = if isempty(picked)
            first(rem_idxs)
        else
            rem_idxs[argmax([minimum(j -> sum(a -> _d1(pool_ks[i][a], pool_ks[j][a])^2, 1:3), picked) for i in rem_idxs])]
        end
        push!(ord_idxs, best_i)
        filter!(i -> i != best_i, rem_idxs)
    end
    return (; selected_idxs=vcat(div_idxs, ord_idxs), div_idxs, ord_idxs, scores=rows)
end

"""Normalized cluster Ritz residual `||H X - S X Λ||_F / sqrt(m)` (in eV) for Ritz states in `win`.
Near-degenerate states within `deg_tol` eV are grouped into clusters; returns per-cluster residuals
and `max_cluster_res_eV` (used strictly as a point-selection hint, NOT to replace AO matching)."""
function cluster_ritz_residual(
    Hk, Sk, X::AbstractMatrix{<:Number}, win::Tuple{Real,Real};
    deg_tol::Float64=2e-3, pad::Float64=0.02,
)
    HX = Hk * X
    SX = Sk * X
    H_p = Hermitian(X' * HX)
    S_p = Hermitian(X' * SX)
    ev, vecs = eigen(H_p, S_p)
    wlo, whi = Float64(win[1]) - pad, Float64(win[2]) + pad
    inw = findall(x -> wlo <= Float64(x) <= whi, ev)
    isempty(inw) && return (; evals=Float64.(ev), inw_evals=Float64[], clusters=NamedTuple[], max_cluster_res_eV=0.0, H_p, S_p)
    clusters = NamedTuple[]
    c_start = 1
    while c_start <= length(inw)
        c_end = c_start
        while c_end < length(inw) && abs(ev[inw[c_end + 1]] - ev[inw[c_end]]) <= deg_tol
            c_end += 1
        end
        ids = inw[c_start:c_end]
        m = length(ids)
        V_c = vecs[:, ids]
        Λ_c = Diagonal(Float64.(ev[ids]))
        R_c = HX * V_c - (SX * V_c) * Λ_c
        res_norm = Float64(norm(R_c)) / sqrt(Float64(m))
        push!(clusters, (; ids, energies=Float64.(ev[ids]), m, res_eV=res_norm))
        c_start = c_end + 1
    end
    mx = maximum(c -> c.res_eV, clusters)
    return (; evals=Float64.(ev), inw_evals=Float64.(ev[inw]), clusters, max_cluster_res_eV=mx, H_p, S_p)
end

function _interp_h0_at_k(SC, m, kv::Vector{Float64})
    f = SC.interp_weights(kv, m)
    H0 = zeros(ComplexF64, m.nw, m.nw)
    for b in 1:m.nk
        abs(f[b]) < 1e-12 && continue
        @views H0 .+= f[b] .* m.Hb[:, :, b]
    end
    return Matrix{ComplexF64}(Hermitian(0.5 .* (H0 .+ H0')))
end

function _interp_w_at_k(SC, m, W::AbstractArray{ComplexF64,3}, kv::Vector{Float64})
    f = SC.interp_weights(kv, m)
    X = zeros(ComplexF64, m.n_ao, m.nw)
    for b in 1:m.nk
        abs(f[b]) < 1e-12 && continue
        @views X .+= f[b] .* W[:, :, b]
    end
    return X
end

"""Compute local H0(k), P(k), and cluster Ritz residual reusing a single `H(k)X, S(k)X` per model."""
function evaluate_offgrid_p_and_residual(SC, m, W::AbstractArray{ComplexF64,3}, d_solver, bloch_sparse_fn, kv::AbstractVector{<:Real}, win::Tuple{Real,Real}; deg_tol::Float64=2e-3)
    kv_f = Float64.(kv)
    Hk = bloch_sparse_fn(d_solver.H, kv_f)
    Sk = bloch_sparse_fn(d_solver.S, kv_f)
    X = _interp_w_at_k(SC, m, W, kv_f)
    rz = cluster_ritz_residual(Hk, Sk, X, win; deg_tol=deg_tol)
    H0 = _interp_h0_at_k(SC, m, kv_f)
    e_H0 = eigvals(Hermitian(H0))
    return (; k=kv_f, e_H0=Float64.(e_H0), e_P=rz.evals, clusters=rz.clusters,
              max_cluster_res_eV=rz.max_cluster_res_eV, H0=H0)
end

"""Stage-2 probe ranking: evaluate cheap H0 & P + cluster Ritz residual on pre-selected pool points
and choose up to `n_ao_budget` points (mixing highest ranking-disagreement / cluster-residual points
with `n_ord_keep` ordinary anchors) for shared AO evaluation."""
function rank_probes_with_projection_and_residual(
    SC, models_mW::AbstractVector, d_solver, bloch_sparse_fn,
    cand_ks::AbstractVector{<:AbstractVector{<:Real}}, win::Tuple{Real,Real}, ef::Real;
    n_ao_budget::Int=4, n_ord_keep::Int=1, deg_tol::Float64=2e-3,
)
    nk = length(cand_ks); nm = length(models_mW)
    (nk == 0 || nm == 0) && return (; ao_idxs=Int[], details=NamedTuple[])
    wlo, whi = Float64(win[1]), Float64(win[2])
    details = NamedTuple[]
    for ik in 1:nk
        kv = cand_ks[ik]
        p_cnts = Int[]; h0_cnts = Int[]; max_res = 0.0; p_vs_h0_diff = 0
        for (m_i, W_i) in models_mW
            r = evaluate_offgrid_p_and_residual(SC, m_i, W_i, d_solver, bloch_sparse_fn, kv, win; deg_tol=deg_tol)
            np = count(x -> wlo <= x <= whi, r.e_P)
            nh = count(x -> wlo <= x <= whi, r.e_H0)
            push!(p_cnts, np); push!(h0_cnts, nh)
            p_vs_h0_diff = max(p_vs_h0_diff, abs(np - nh))
            max_res = max(max_res, r.max_cluster_res_eV)
        end
        p_dis = maximum(p_cnts) - minimum(p_cnts)
        h0_dis = maximum(h0_cnts) - minimum(h0_cnts)
        push!(details, (; idx=ik, p_dis, h0_dis, p_vs_h0_diff, max_res_eV=max_res,
                          key=(p_dis + h0_dis, p_vs_h0_diff, round(max_res; digits=4))))
    end
    n_div = max(0, min(nk, n_ao_budget - n_ord_keep))
    sorted = sort(details; by=d -> d.key, rev=true)
    ao_idxs = Int[d.idx for d in sorted[1:min(n_div, length(sorted))]]
    for d in reverse(sorted)
        length(ao_idxs) >= min(nk, n_ao_budget) && break
        !(d.idx in ao_idxs) && push!(ao_idxs, d.idx)
    end
    return (; ao_idxs, details)
end

"""Task 116.3: Compute directional cluster interpolation error `||(P - H0) Z||_F / sqrt(m)` from
gauge-consistent `P_mats` and `m` (H0), returning `AdaptiveAlphaFit.evaluate_directional_mesh_error`
output for direct writeback to `dir_err_by_mesh`."""
function compute_directional_error_from_probes(
    SC, AAF, m, P_mats::AbstractVector{<:AbstractMatrix},
    probe_ks::AbstractVector{<:AbstractVector{<:Real}},
    clean_flags::AbstractVector{Bool}, win::Tuple{Real,Real};
    pad::Float64=0.05,
)
    nk = min(length(P_mats), length(probe_ks), length(clean_flags))
    nk == 0 && return nothing
    wlo, whi = Float64(win[1]) - pad, Float64(win[2]) + pad
    H0_mats = Vector{Matrix{ComplexF64}}(undef, nk)
    Z_list = Vector{Matrix{ComplexF64}}(undef, nk)
    P_sub = Vector{Matrix{ComplexF64}}(undef, nk)
    ks_sub = Vector{Vector{Float64}}(undef, nk)
    cf_sub = Vector{Bool}(undef, nk)
    for i in 1:nk
        kv = Float64.(probe_ks[i])
        P_k = Matrix{ComplexF64}(P_mats[i])
        H0_k = _interp_h0_at_k(SC, m, kv)
        ep, vp = eigen(Hermitian(P_k))
        inw = findall(x -> wlo <= Float64(x) <= whi, ep)
        Z_k = isempty(inw) ? zeros(ComplexF64, size(P_k, 1), 0) : Matrix{ComplexF64}(vp[:, inw])
        P_sub[i] = P_k; H0_mats[i] = H0_k; Z_list[i] = Z_k; ks_sub[i] = kv; cf_sub[i] = clean_flags[i]
    end
    mesh_v = Int[Int(x) for x in m.mesh_L]
    return AAF.evaluate_directional_mesh_error(P_sub, H0_mats, Z_list, ks_sub, mesh_v, cf_sub)
end

end # module DiscriminativeProbe
