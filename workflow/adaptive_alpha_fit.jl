"""
    AdaptiveAlphaFit

Task 91:
1. Propose commensurate physical-spacing initial k-meshes from reciprocal lattice geometry
   (fixing non-periodic axes to 1 and binding symmetry-equivalent axes; never inferring accuracy
   from AO count or fixed RAM fractions).
2. Estimate shifted-correction strength from internal direct-projection residuals `R = P - H0`:
   shared scalar `alpha_*` and symmetry-constrained vector `a` via closed-form least squares,
   preserving both `[0, 1]`-clamped and unconstrained diagnostic solutions.
"""
module AdaptiveAlphaFit

using LinearAlgebra

export reciprocal_axis_symmetry_groups, propose_initial_mesh_from_geometry,
       fit_alpha_from_projection, decide_correction_vs_mesh_refine,
       directional_cluster_interp_error

"""Group periodic axes whose reciprocal-vector lengths agree within `rel_tol` (cubic/tetragonal binding)."""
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

"""Task 91.1: Propose isotropic/commensurate physical-spacing mesh family from reciprocal lattice
lengths `|b_i|`. Non-periodic axes are fixed to 1; symmetry-equivalent axes share the same L."""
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
    # Also return coarse/fine neighbors in the same symmetry family
    L_coarse = [Bool(periodic_axes[a]) ? max(min_L, L_prop[a] - 1) : 1 for a in 1:3]
    L_fine = [Bool(periodic_axes[a]) ? min(max_L, L_prop[a] + 1) : 1 for a in 1:3]
    return (; mesh=L_prop, coarse=L_coarse, fine=L_fine, sym_groups=groups)
end

"""Task 91.3: Closed-form shared scalar `alpha_*` and symmetry-constrained vector `a` least-squares
on target-cluster basis `Z_k` from clean internal direct-projection items `(; R, Z, A)` where
`A[i]` ALREADY includes the `2 * sin^2(pi * L_i * k_i)` phase factor."""
function fit_alpha_from_projection(
    items::AbstractVector;
    sym_groups::AbstractVector{<:AbstractVector{<:Integer}}=[[1, 2, 3]],
    a0::Float64=0.85, lambda::Float64=0.0, den_tol::Float64=1e-12,
)
    isempty(items) && return (; ok=false, alpha_scalar=a0, alpha_scalar_box=clamp(a0, 0.0, 1.0),
                                alpha_vec=fill(a0, 3), alpha_vec_box=fill(clamp(a0, 0.0, 1.0), 3),
                                rel_res_scalar=1.0, rel_res_vec=1.0, cond_G=Inf)
    # 1. Shared scalar alpha_*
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

    # 2. Symmetry-constrained vector fit (bind axes inside each symmetry group!)
    ng = length(sym_groups)
    G = zeros(Float64, ng, ng); rhs = zeros(Float64, ng)
    for it in items
        w = Float64(get(it, :weight, 1.0))
        RZ = it.R * it.Z
        GZs = [sum(ax -> it.A[ax], grp) * it.Z for grp in sym_groups]
        for i in 1:ng
            rhs[i] += w * real(dot(GZs[i], RZ))
            for j in 1:ng
                G[i, j] += w * real(dot(GZs[i], GZs[j]))
            end
        end
    end
    Greg = G + lambda * I
    rreg = rhs + lambda * fill(a0, ng)
    cg = ng == 1 ? 1.0 : cond(G)
    a_grp = (rank(Greg) == ng && cg < 1e6) ? (Greg \ rreg) : fill(a_sc, ng)
    a_vec = fill(a_sc, 3)
    for (gi, grp) in enumerate(sym_groups)
        for ax in grp; a_vec[ax] = a_grp[gi]; end
    end
    a_vec_box = clamp.(a_vec, 0.0, 1.0)

    function _rel_res(av)
        s2 = 0.0
        for it in items
            w = Float64(get(it, :weight, 1.0))
            D = (it.R .- (av[1] .* it.A[1] .+ av[2] .* it.A[2] .+ av[3] .* it.A[3])) * it.Z
            s2 += w * real(dot(D, D))
        end
        return sqrt(max(0.0, s2) / max(1e-18, normR2))
    end
    return (; ok=true, alpha_scalar=a_sc, alpha_scalar_box=a_sc_box,
              alpha_vec=a_vec, alpha_vec_box=a_vec_box,
              rel_res_scalar=_rel_res(fill(a_sc_box, 3)),
              rel_res_vec=_rel_res(a_vec_box), cond_G=cg)
end

"""Task 91.4: Compare shifted correction vs candidate mesh refinement by real measured cost."""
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


"""Task 97.2: Cluster interpolation error `e_i = ||(P - H0) Z||_F / sqrt(m)` on clean `P`."""
function directional_cluster_interp_error(P_k::AbstractMatrix, H0_k::AbstractMatrix, Z_k::AbstractMatrix)
    m = size(Z_k, 2)
    m == 0 && return 0.0
    D = (P_k .- H0_k) * Z_k
    return Float64(norm(D)) / sqrt(Float64(m))
end

end # module AdaptiveAlphaFit
