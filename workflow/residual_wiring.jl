module ResidualWiring

using LinearAlgebra

export orthonormalize_S_basis, extract_defect_residual_seeds,
       transport_seeds_to_mesh, counterfactual_defect_diagnosis

"""Task 142/147: Construct an exact S-orthonormal basis `Q_orth` (n × r_eff) from raw basis
`Q_raw` (n × nw) in its numerically independent column space (`σ_i > sv_tol * σ_max`).
Returns `(; Q_orth, raw_orth_err, rank_eff, rank_raw)`."""
function orthonormalize_S_basis(
    Q_raw::AbstractMatrix{ComplexF64},
    S::AbstractMatrix{ComplexF64};
    sv_tol::Float64=1e-10,
)
    G = Matrix{ComplexF64}(Q_raw' * (S * Q_raw))
    G .= 0.5 .* (G .+ G')
    nw = size(Q_raw, 2)
    raw_orth_err = norm(G - Matrix{ComplexF64}(I, nw, nw)) / max(1.0, sqrt(Float64(nw)))
    F = eigen(Hermitian(G))
    lmax = maximum(F.values)
    keep = findall(v -> v > max(1e-14, sv_tol^2 * max(lmax, 1.0)), F.values)
    isempty(keep) && return (; Q_orth=zeros(ComplexF64, size(Q_raw, 1), 0),
                               raw_orth_err, rank_eff=0, rank_raw=nw)
    W = F.vectors[:, keep] * Diagonal(1.0 ./ sqrt.(F.values[keep]))
    Q_orth = Matrix{ComplexF64}(Q_raw * W)
    return (; Q_orth, raw_orth_err, rank_eff=length(keep), rank_raw=nw)
end

"""Task 147: Extract real missing-state coverage residuals `R = C - Q(Q'SC)` and spurious-state
coupling directions `V_perp'(H - θS)x` at a single defective k-point using the SAME S-orthonormal
basis `Q_orth`. Missing residuals are ranked by local energy/multiplicity recovery (eV) rather than
concatenated with raw dimensionless norms."""
function extract_defect_residual_seeds(
    C_ao::AbstractMatrix{ComplexF64},
    E_ao::AbstractVector{<:Real},
    H_ao::AbstractMatrix{ComplexF64},
    S_ao::AbstractMatrix{ComplexF64},
    Q_raw::AbstractMatrix{ComplexF64},
    win::Tuple{Float64,Float64},
    EM;
    ef::Float64=0.5 * (win[1] + win[2]),
    tol_meV::Float64=10.0,
)
    ort = orthonormalize_S_basis(Q_raw, S_ao)
    Q = ort.Q_orth
    n_ao, nw = size(Q)
    HQ = Q' * (H_ao * Q); HQ .= 0.5 .* (HQ .+ HQ')
    FP = eigen(Hermitian(HQ))
    E_P = Float64.(FP.values); U_P = FP.vectors
    wlo, whi = win
    ref_w = filter(e -> wlo <= e <= whi, Float64.(E_ao))
    em_P = EM.score_reference(Dict("window"=>Float64[win[1], win[2]], "true_ef"=>ef, "ef"=>ef, "ref_full"=>[Float64.(E_ao)]), [E_P])
    sp_P = Int(em_P["true_spurious"]); ms_P = Int(em_P["true_missing"])
    rms_P = Float64(em_P["rms_meV"])
    p_clean = (sp_P == 0 && ms_P == 0 && rms_P <= tol_meV)

    SQ = S_ao * Q
    missing_dirs = Vector{Vector{ComplexF64}}()
    missing_scores_eV = Float64[]
    spurious_dirs = Vector{Vector{ComplexF64}}()
    spurious_scores_eV = Float64[]

    # 1. Missing-state residuals in window: rank by energy recovery when appended to Q
    idx_win_ao = findall(e -> wlo <= e <= whi, E_ao)
    for ib in idx_win_ao
        c = Vector{ComplexF64}(C_ao[:, ib])
        # Check if state is poorly matched or uncovered
        proj = Q * (SQ' * c)
        r = c .- proj
        rn2 = real(dot(r, S_ao * r))
        rn2 < 1e-4 && continue
        rn = r ./ sqrt(rn2)
        # Measure local energy recovery (eV) via Rayleigh coupling |(Q'(H-E S)r)|
        # Lower bound on energy error repaired by adding direction rn:
        e_b = Float64(E_ao[ib])
        delta_eV = abs(real(dot(rn, (H_ao * rn))) - e_b) * rn2 + norm(Q' * ((H_ao - e_b * S_ao) * rn)) * sqrt(rn2)
        if delta_eV > 0.005 || rn2 > 0.05
            push!(missing_dirs, rn)
            push!(missing_scores_eV, delta_eV)
        end
    end

    # 2. Spurious-state coupling residuals: V_perp'(H - θ S) x for unmatched P states in window
    idx_win_P = findall(e -> wlo <= e <= whi, E_P)
    for ip in idx_win_P
        th = E_P[ip]
        # Check nearest AO eigenvalue distance
        dmin = isempty(E_ao) ? Inf : minimum(abs.(Float64.(E_ao) .- th))
        dmin < 0.015 && continue
        x = Q * U_P[:, ip]
        res = H_ao * x .- th .* (S_ao * x)
        # Project out Q in S-metric: r_perp = S^{-1} res - Q(Q' res) approximated cleanly via C_ao complement
        c_proj = C_ao' * res
        # Keep only components orthogonal to Q: project in C_ao basis
        C_perp = C_ao .- Q * (SQ' * C_ao)
        v_coup = C_perp * c_proj
        vn2 = real(dot(v_coup, S_ao * v_coup))
        vn2 < 1e-10 && continue
        vn = v_coup ./ sqrt(vn2)
        score_eV = norm(c_proj)
        if score_eV > 0.005
            push!(spurious_dirs, vn)
            push!(spurious_scores_eV, score_eV)
        end
    end

    # Sort descending by energy-unit score
    if !isempty(missing_scores_eV)
        p = sortperm(missing_scores_eV; rev=true)
        missing_dirs = missing_dirs[p]; missing_scores_eV = missing_scores_eV[p]
    end
    if !isempty(spurious_scores_eV)
        p = sortperm(spurious_scores_eV; rev=true)
        spurious_dirs = spurious_dirs[p]; spurious_scores_eV = spurious_scores_eV[p]
    end
    return (; p_clean, sp_P, ms_P, rms_P, raw_orth_err=ort.raw_orth_err,
              missing_dirs, missing_scores_eV, spurious_dirs, spurious_scores_eV)
end

"""Task 147: Transport real AO-space residual seeds from defective k-points onto mesh k-points
(projected into each mesh k-point's outer Bloch basis `C_mesh[ik]`), split into below/above Split
auxiliary blocks, and build either:
- `expand_r == 0`: same-NW Split-preserving auxiliary swap (replaces weakest free directions in each
  side block while strictly preserving the frozen window block!)
- `expand_r > 0`: uniform-NW directional expansion (`nw -> nw + expand_r`) preserving Split blocks."""
function transport_seeds_to_mesh(
    U_mesh::Vector{Matrix{ComplexF64}},
    E_mesh::Vector{Vector{Float64}},
    seed_bloch_by_k::Vector{Matrix{ComplexF64}},
    edges::Vector{Vector{Tuple{Int,Matrix{ComplexF64}}}},
    win::Tuple{Float64,Float64};
    expand_r::Int=0,
    n_swap::Int=2,
)
    nk = length(U_mesh)
    nb, nw = size(U_mesh[1])
    wlo, whi = win
    # Check if ANY real seed exists
    total_seeds = sum(size(B, 2) for B in seed_bloch_by_k)
    total_seeds == 0 && return (; ok=false, has_seeds=false, U_out=U_mesh, nw_out=nw, reason="no_valid_seeds")

    # Project each k-point's raw seed columns onto complement of U_mesh[ik]
    B_perp = Vector{Matrix{ComplexF64}}(undef, nk)
    for ik in 1:nk
        U = U_mesh[ik]
        B = seed_bloch_by_k[ik]
        if size(B, 2) == 0
            B_perp[ik] = zeros(ComplexF64, nb, 0)
        else
            Bp = B .- U * (U' * B)
            # Keep numerically non-zero columns
            keep = [j for j in 1:size(Bp, 2) if norm(@view(Bp[:, j])) > 1e-4]
            B_perp[ik] = isempty(keep) ? zeros(ComplexF64, nb, 0) : Matrix{ComplexF64}(qr(Bp[:, keep]).Q)[:, 1:length(keep)]
        end
    end

    # Transport seeds across mesh edges so every k-point receives smooth parallel-transported directions
    # Perform 2 sweeps of neighbor overlap propagation
    B_prop = [copy(B_perp[ik]) for ik in 1:nk]
    for _ in 1:2
        B_next = Vector{Matrix{ComplexF64}}(undef, nk)
        for ik in 1:nk
            U = U_mesh[ik]
            acc = zeros(ComplexF64, nb, nb)
            if size(B_prop[ik], 2) > 0
                acc .+= 2.0 .* (B_prop[ik] * B_prop[ik]')
            end
            for (jn, Mkb) in edges[ik]
                Bj = B_prop[jn]
                size(Bj, 2) == 0 && continue
                T = Mkb * Bj
                T .-= U * (U' * T)
                acc .+= T * T'
            end
            P_c = Matrix{ComplexF64}(I, nb, nb) .- U * U'
            acc .= P_c * acc * P_c
            acc .= 0.5 .* (acc .+ acc')
            F = eigen(Hermitian(acc))
            r_take = max(expand_r, n_swap, 1)
            ord = sortperm(F.values; rev=true)
            keep = [j for j in ord[1:min(r_take, nb)] if F.values[j] > 1e-8]
            B_next[ik] = isempty(keep) ? zeros(ComplexF64, nb, 0) : Matrix{ComplexF64}(F.vectors[:, keep])
        end
        B_prop = B_next
    end

    U_out = Vector{Matrix{ComplexF64}}(undef, nk)
    nw_out = nw + expand_r
    for ik in 1:nk
        U = U_mesh[ik]; ev = E_mesh[ik]; B = B_prop[ik]
        frz = findall(e -> wlo <= e <= whi, ev)
        # Orthonormalize frozen block inside U
        if expand_r > 0
            r_add = min(expand_r, size(B, 2))
            if r_add < expand_r
                # Fill remaining strictly from highest-overlap complement directions
                P_c = Matrix{ComplexF64}(I, nb, nb) .- U * U'
                if r_add > 0
                    B0 = B[:, 1:r_add]
                    P_c .-= B0 * B0'
                end
                F = svd(P_c)
                need = expand_r - r_add
                extra = F.U[:, 1:need]
                B_use = r_add > 0 ? hcat(B[:, 1:r_add], extra) : extra
            else
                B_use = B[:, 1:expand_r]
            end
            Q_new = Matrix{ComplexF64}(qr(hcat(U, B_use)).Q)[:, 1:nw_out]
            U_out[ik] = Q_new
        else
            # Same-NW Split-preserving swap: protect frozen window rows, swap weakest free dirs!
            k_sw = min(n_swap, size(B, 2), max(0, nw - length(frz)))
            if k_sw == 0
                U_out[ik] = copy(U); continue
            end
            # Score each direction inside U by frozen projection weight (keep highest frozen weight!)
            Pf = zeros(ComplexF64, nb, nb)
            for f in frz; Pf[f, f] = 1.0; end
            Af = U' * Pf * U; Af .= 0.5 .* (Af .+ Af')
            Ff = eigen(Hermitian(Af))
            # Drop the `k_sw` smallest-frozen-weight directions inside U, keep the rest
            V_keep = U * Ff.vectors[:, (k_sw + 1):nw]
            # Project B orthogonal to V_keep
            B_in = B[:, 1:k_sw]
            B_in .-= V_keep * (V_keep' * B_in)
            Q_new = Matrix{ComplexF64}(qr(hcat(V_keep, B_in)).Q)[:, 1:nw]
            U_out[ik] = Q_new
        end
    end
    return (; ok=true, has_seeds=true, U_out, nw_out, reason=(expand_r == 0 ? "split_preserve_swap" : "dir_expand"))
end

"""Task 146.1: Three cheap counterfactual diagnostics on defective k-points:
(1) fixed-U H0/D error, (2) fixed-outer-V direct P error, (3) wider-V residual recoverability."""
function counterfactual_defect_diagnosis(
    em_H0::AbstractDict,
    em_D::Union{Nothing,AbstractDict},
    em_P::Union{Nothing,AbstractDict};
    wider_nb_recover_frac::Float64=0.0,
    tol_meV::Float64=10.0,
)
    d_def = isnothing(em_D) ? (Int(get(em_H0, "true_spurious", 0)) + Int(get(em_H0, "true_missing", 0))) :
                              (Int(get(em_D, "true_spurious", 0)) + Int(get(em_D, "true_missing", 0)))
    p_def = isnothing(em_P) ? -1 : (Int(get(em_P, "true_spurious", 0)) + Int(get(em_P, "true_missing", 0)))
    p_rms = isnothing(em_P) ? NaN : Float64(get(em_P, "rms_meV", NaN))
    p_clean = (p_def == 0 && isfinite(p_rms) && p_rms <= tol_meV)
    wider_nb_helpful = (!p_clean && wider_nb_recover_frac >= 0.15)
    rec = if d_def == 0
        "pass"
    elseif p_clean && !isnothing(em_D)
        "refine_kmesh_or_smooth_gauge"
    elseif p_clean && isnothing(em_D)
        "shifted_correction"
    elseif wider_nb_helpful
        "expand_num_band"
    else
        "subspace_swap_or_escalate_nw"
    end
    return (; p_clean, p_def, d_def, wider_nb_helpful, wider_nb_recover_frac, recommended=rec)
end

end # module ResidualWiring
