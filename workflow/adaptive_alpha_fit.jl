"""
    AdaptiveAlphaFit

Tasks 91, 97 & 104:
1. Geometry + spectrum + cache startup mesh proposal (`propose_initial_mesh_from_geometry`,
   `choose_startup_mesh_adaptive`): reciprocal lengths set aspect ratio, true symmetry binds
   equivalent axes, non-periodic axes fixed to 1; compares affordable coarser vs denser meshes
   using cache & spectrum variation rather than hardcoded `n_ao` thresholds.
2. Post-base directional cluster error on P-complete points (`directional_cluster_interp_error`,
   `evaluate_directional_mesh_error`): evaluates `||(P - H0) Z||_F / sqrt(m)` on single-axis and
   multi-axis displaced points, flagging `subspace_adjust_first` when P already misses states.
3. Closed-form least-squares shifted-correction strength `alpha_*` from clean `R = P - H0`.
"""
module AdaptiveAlphaFit

using LinearAlgebra

export reciprocal_axis_symmetry_groups, propose_initial_mesh_from_geometry,
       choose_startup_mesh_adaptive, fit_alpha_from_projection,
       decide_correction_vs_mesh_refine, directional_cluster_interp_error,
       evaluate_directional_mesh_error

"""Group periodic axes whose reciprocal-vector lengths agree within `rel_tol` (and optionally
verify symmetry-equivalent metric angles between axes)."""
function reciprocal_axis_symmetry_groups(B_recip::AbstractMatrix{<:Real}, periodic_axes; rel_tol::Float64=1e-3)
    norms = [Bool(periodic_axes[a]) ? Float64(norm(view(B_recip, :, a))) : 0.0 for a in 1:3]
    groups = Vector{Vector{Int}}()
    used = falses(3)
    for a in 1:3
        (used[a] || !Bool(periodic_axes[a])) && continue
        grp = Int[a]; used[a] = true
        for b in (a + 1):3
            (!used[b] && Bool(periodic_axes[b]) && abs(norms[b] - norms[a]) <= rel_tol * max(norms[a], 1e-12)) || continue
            push!(grp, b); used[b] = true
        end
        push!(groups, grp)
    end
    return groups
end

"""Propose commensurate physical-spacing mesh family from reciprocal lattice lengths `|b_i|`.
Non-periodic axes are fixed to 1; symmetry-equivalent axes share the same `L`."""
function propose_initial_mesh_from_geometry(
    B_recip::AbstractMatrix{<:Real}, periodic_axes;
    target_dk_invA::Float64=0.08, min_L::Int=2, max_L::Int=6,
)
    groups = reciprocal_axis_symmetry_groups(B_recip, periodic_axes)
    L_prop = ones(Int, 3)
    for grp in groups
        b_avg = sum(a -> Float64(norm(view(B_recip, :, a))), grp) / length(grp)
        L_g = clamp(round(Int, b_avg / max(1e-6, target_dk_invA)), min_L, max_L)
        for a in grp; L_prop[a] = L_g; end
    end
    L_coarse = [Bool(periodic_axes[a]) ? max(min_L, L_prop[a] - 1) : 1 for a in 1:3]
    L_fine = [Bool(periodic_axes[a]) ? min(max_L, L_prop[a] + 1) : 1 for a in 1:3]
    return (; mesh=L_prop, coarse=L_coarse, fine=L_fine, sym_groups=groups)
end

"""Task 104.1: Choose startup mesh before first `job.prepare` by combining reciprocal geometry,
target-window entanglement/dispersion evidence (`nf_min, nf_max, n_span`), memory budget, and
cached k-point coverage (never hardcoded to `direct_444` or `n_ao >= 2048`)."""
function choose_startup_mesh_adaptive(
    B_recip::AbstractMatrix{<:Real}, periodic_axes, base_mesh::AbstractVector{<:Integer};
    user_specified_kmesh::Bool=false, is_dense_cell::Bool=false,
    target_entangled::Bool=false,
    nf_min::Int=0, nf_max::Int=0, n_span::Int=0,
    lu_mem_gb::Float64=0.0, ram_budget_gb::Float64=64.0,
    cached_hits_by_mesh::AbstractDict=Dict(),
    n_irr_by_mesh::AbstractDict=Dict(),
    target_dk_invA::Float64=0.08,
)
    b_m = Int[Int(x) for x in base_mesh]
    gm = propose_initial_mesh_from_geometry(B_recip, periodic_axes; target_dk_invA=target_dk_invA)
    if user_specified_kmesh
        return (; mesh=b_m, promoted=false, geometry=gm, reason="user_specified_kmesh",
                  candidates=Vector{Int}[b_m], geom_length_groups=gm.sym_groups,
                  miss_prop=0, miss_coarse=0)
    end
    if is_dense_cell || !target_entangled
        return (; mesh=b_m, promoted=false, geometry=gm, reason="not_entangled_or_dense_cell",
                  candidates=Vector{Int}[b_m], geom_length_groups=gm.sym_groups,
                  miss_prop=0, miss_coarse=0)
    end
    cands = unique(Vector{Int}[gm.coarse, gm.mesh])
    mem_ok = (ram_budget_gb <= 0.0) || (lu_mem_gb <= 0.15 * ram_budget_gb)
    strong_dispersion = (n_span > nf_max) || (nf_max > nf_min) || (nf_max >= 32)
    _est_irr(m) = Int(get(n_irr_by_mesh, Tuple(m), cld(prod(m), 2) + 1))
    irr_prop = _est_irr(gm.mesh); irr_coarse = _est_irr(gm.coarse)
    hits_prop = Int(get(cached_hits_by_mesh, Tuple(gm.mesh), 0))
    hits_coarse = Int(get(cached_hits_by_mesh, Tuple(gm.coarse), 0))
    miss_prop = max(0, irr_prop - hits_prop)
    miss_coarse = max(0, irr_coarse - hits_coarse)
    has_any_cache = (hits_prop > 0 || hits_coarse > 0)
    chosen, reason = if !mem_ok
        (gm.coarse, "geometry_coarse_mem_guard")
    elseif has_any_cache && miss_coarse < miss_prop
        (gm.coarse, "geometry_coarse_fewer_missing_irr")
    elseif has_any_cache && miss_prop < miss_coarse
        (gm.mesh, "geometry_mesh_fewer_missing_irr")
    elseif has_any_cache && miss_prop == 0 && miss_coarse == 0
        (gm.mesh, "geometry_mesh_fully_cached")
    elseif prod(gm.mesh) > 64
        (gm.coarse, "geometry_coarse_affordable_cold_start")
    elseif strong_dispersion
        (gm.mesh, "geometry_mesh_strong_entanglement")
    else
        (gm.coarse, "geometry_coarse_affordable_start")
    end
    for a in 1:3
        !Bool(periodic_axes[a]) && (chosen[a] = 1)
    end
    promoted = (chosen != b_m)
    return (; mesh=chosen, promoted, geometry=gm, reason, candidates=cands,
              geom_length_groups=gm.sym_groups, strong_dispersion,
              hits_prop, hits_coarse, miss_prop, miss_coarse)
end

"""Closed-form shared scalar `alpha_*` and symmetry-constrained vector `a` least-squares on
target-cluster basis `Z_k` from clean internal direct-projection items `(; R, Z, A)`."""
function fit_alpha_from_projection(
    items::AbstractVector;
    sym_groups::AbstractVector{<:AbstractVector{<:Integer}}=[[1, 2, 3]],
    a0::Float64=0.85, lambda::Float64=0.0, den_tol::Float64=1e-12,
)
    isempty(items) && return (; ok=false, alpha_scalar=a0, alpha_scalar_box=clamp(a0, 0.0, 1.0),
                                alpha_vec=fill(a0, 3), alpha_vec_box=fill(clamp(a0, 0.0, 1.0), 3),
                                rel_res_scalar=1.0, rel_res_vec=1.0, cond_G=Inf)
    num = 0.0; den = 0.0; normR2 = 0.0
    for it in items
        w = Float64(get(it, :weight, 1.0))
        RZ = it.R * it.Z
        AZ = (it.A[1] .+ it.A[2] .+ it.A[3]) * it.Z
        num += w * real(dot(AZ, RZ))
        den += w * real(dot(AZ, AZ))
        normR2 += w * real(dot(RZ, RZ))
    end
    if den <= den_tol
        return (; ok=false, alpha_scalar=a0, alpha_scalar_box=clamp(a0, 0.0, 1.0),
                  alpha_vec=fill(a0, 3), alpha_vec_box=fill(clamp(a0, 0.0, 1.0), 3),
                  rel_res_scalar=1.0, rel_res_vec=1.0, cond_G=Inf)
    end
    a_sc = num / den
    a_sc_box = clamp(a_sc, 0.0, 1.0)

    ng = length(sym_groups)
    G = zeros(Float64, ng, ng); rhs = zeros(Float64, ng)
    for it in items
        w = Float64(get(it, :weight, 1.0))
        RZ = it.R * it.Z
        grp_mats = [sum(a -> it.A[a], grp) * it.Z for grp in sym_groups]
        for g1 in 1:ng
            rhs[g1] += w * real(dot(grp_mats[g1], RZ))
            for g2 in g1:ng
                v = w * real(dot(grp_mats[g1], grp_mats[g2]))
                G[g1, g2] += v
                g1 != g2 && (G[g2, g1] += v)
            end
        end
    end
    if lambda > 0.0
        for g in 1:ng; G[g, g] += lambda; rhs[g] += lambda * a0; end
    end
    sv = svdvals(G)
    cond_G = isempty(sv) || minimum(sv) <= den_tol ? Inf : maximum(sv) / minimum(sv)
    g_sol = isfinite(cond_G) && cond_G < 1e10 ? (G \ rhs) : fill(a_sc, ng)
    a_vec = fill(a_sc, 3)
    for (gi, grp) in enumerate(sym_groups)
        for a in grp; a_vec[a] = g_sol[gi]; end
    end
    a_vec_box = clamp.(a_vec, 0.0, 1.0)

    res_sc2 = 0.0; res_vec2 = 0.0
    for it in items
        w = Float64(get(it, :weight, 1.0))
        RZ = it.R * it.Z
        diff_sc = RZ .- a_sc_box .* ((it.A[1] .+ it.A[2] .+ it.A[3]) * it.Z)
        diff_v = RZ .- ((a_vec_box[1] .* it.A[1] .+ a_vec_box[2] .* it.A[2] .+ a_vec_box[3] .* it.A[3]) * it.Z)
        res_sc2 += w * real(dot(diff_sc, diff_sc))
        res_vec2 += w * real(dot(diff_v, diff_v))
    end
    rel_sc = normR2 > 1e-18 ? sqrt(max(0.0, res_sc2) / normR2) : 0.0
    rel_vec = normR2 > 1e-18 ? sqrt(max(0.0, res_vec2) / normR2) : 0.0
    return (; ok=true, alpha_scalar=a_sc, alpha_scalar_box=a_sc_box,
              alpha_vec=a_vec, alpha_vec_box=a_vec_box,
              rel_res_scalar=rel_sc, rel_res_vec=rel_vec, cond_G=cond_G)
end

function decide_correction_vs_mesh_refine(;
    proj_viable::Bool, corr_cost_s::Float64, refine_cost_s::Float64,
    corr_query_s::Float64=0.0, refine_query_s::Float64=0.0, Q::Union{Nothing,Float64}=nothing,
)
    !proj_viable && return (; choice=:mesh_refine, reason="projection_not_viable")
    if isnothing(Q)
        return corr_cost_s <= refine_cost_s ?
            (; choice=:shifted_correction, reason="lower_build_cost") :
            (; choice=:mesh_refine, reason="lower_build_cost")
    end
    t_c = corr_cost_s + Q * corr_query_s
    t_r = refine_cost_s + Q * refine_query_s
    return t_c <= t_r ?
        (; choice=:shifted_correction, reason="lower_total_cost_at_Q") :
        (; choice=:mesh_refine, reason="lower_total_cost_at_Q")
end

"""Normalized Frobenius interpolation error on target-cluster basis `Z` (`||(P - H0) Z||_F / sqrt(m)`)."""
function directional_cluster_interp_error(
    P::AbstractMatrix, H0::AbstractMatrix, Z::AbstractMatrix,
)
    m = size(Z, 2)
    m == 0 && return 0.0
    R = (P .- H0) * Z
    return Float64(norm(R)) / sqrt(Float64(m))
end

"""Task 104.2: Evaluate directional cluster interpolation error `||(P - H0) Z||_F / sqrt(m)` on
P-complete points, separating single-axis vs multi-axis displaced points. If ANY point fails P
completeness (`!clean_flags[i]`), flags `subspace_adjust_first=true` so projection defects are
not misattributed to k-mesh density."""
function evaluate_directional_mesh_error(
    P_mats::AbstractVector, H0_mats::AbstractVector, Z_list::AbstractVector,
    kpoints::AbstractVector{<:AbstractVector{<:Real}},
    mesh_L::AbstractVector{<:Integer}, clean_flags::AbstractVector{Bool};
    axis_off_thr::Float64=0.10,
)
    n_tot = length(kpoints)
    n_clean = count(clean_flags)
    subspace_adjust_first = (n_clean < n_tot)
    single_errs = Float64[]
    mixed_errs = Float64[]
    single_axis_errs = [Float64[] for _ in 1:3]
    mixed_pts = NamedTuple[]
    per_pt = NamedTuple[]
    for i in 1:n_tot
        clean_flags[i] || continue
        kv = kpoints[i]
        disp = [abs(Float64(kv[a]) * Int(mesh_L[a]) - round(Float64(kv[a]) * Int(mesh_L[a]))) for a in 1:3]
        active_axes = findall(>=(axis_off_thr), disp)
        err_eV = directional_cluster_interp_error(P_mats[i], H0_mats[i], Z_list[i])
        err_meV = 1000.0 * err_eV
        if length(active_axes) == 1
            push!(single_errs, err_meV)
            push!(single_axis_errs[active_axes[1]], err_meV)
        elseif length(active_axes) >= 2
            push!(mixed_errs, err_meV)
            push!(mixed_pts, (; active_axes, err_meV))
        end
        push!(per_pt, (; idx=i, k=kv, disp, n_active_axes=length(active_axes), active_axes, err_meV))
    end
    axis_measured = Bool[!isempty(v) for v in single_axis_errs]
    axis_single_max = Float64[axis_measured[a] ? maximum(single_axis_errs[a]) : NaN for a in 1:3]
    mixed_excess_max = 0.0; mixed_unattributed = false
    for mp in mixed_pts
        if all(a -> axis_measured[a], mp.active_axes)
            base_pred = sqrt(sum(axis_single_max[a]^2 for a in mp.active_axes))
            ex = max(0.0, mp.err_meV - base_pred)
            ex > mixed_excess_max && (mixed_excess_max = ex)
        else
            mixed_unattributed = true
        end
    end
    single_max = isempty(single_errs) ? NaN : maximum(single_errs)
    mixed_max = isempty(mixed_errs) ? NaN : maximum(mixed_errs)
    axis_eff = copy(axis_single_max)
    meas_axes = findall(axis_measured)
    worst_ax = isempty(meas_axes) ? 0 : meas_axes[argmax([axis_eff[a] for a in meas_axes])]
    mx_meas = isempty(meas_axes) ? NaN : maximum(axis_eff[a] for a in meas_axes)
    mx_thr = isfinite(mx_meas) ? mx_meas * 0.70 : NaN
    rec_axes = (isfinite(mx_thr) && mx_thr > 0.0) ? Int[a for a in meas_axes if axis_eff[a] >= mx_thr] : Int[]
    all_meas = all(axis_measured)
    needs_dir_probe = (n_clean > 0 && !all_meas && (!isempty(mixed_pts) || any(axis_measured)))
    mixed_dom = isfinite(single_max) && isfinite(mixed_max) &&
                (mixed_excess_max > 0.25 * max(single_max, 1e-6) && mixed_max > 1.25 * max(single_max, 1e-6))
    return (; n_tot, n_clean, subspace_adjust_first,
              axis_measured, all_axes_measured=all_meas, has_unknown_axes=!all_meas,
              mixed_unattributed, needs_directional_probe=needs_dir_probe,
              axis_max_meV=axis_eff, axis_single_max_meV=axis_single_max,
              single_axis_max_meV=single_max, mixed_axis_max_meV=mixed_max,
              mixed_excess_max_meV=mixed_excess_max, worst_axis=worst_ax,
              recommended_refine_axes=rec_axes, mixed_dominates=mixed_dom, per_pt)
end

end # module AdaptiveAlphaFit
