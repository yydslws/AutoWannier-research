"""
    SubspaceRecovery

Tasks 124–130 mathematical primitives for non-orthogonal AO Wannier subspaces:
- Task 125: S-metric cluster coverage Gram matrix `G_B = I - (B' S C)' (B' S C)`,
  local `V_perp` recoverability SVD, same-NW targeted replacement, and cross-k overlap
  direction transfer onto the mesh.
- Task 126/128: Rigorous dimension lower bound `L_K = max_k N_AO(k, I)` and
  mother-space backward pruning of lowest target-contributing auxiliary directions.
- Task 127/130: Non-orthogonal Hellmann-Feynman AO velocity (with degenerate cluster
  diagonalization), 1D Fermi-crossing extraction, and cluster projected operator invariants.
"""
module SubspaceRecovery

using LinearAlgebra

export s_orthonormalize, cluster_coverage_gram, local_recoverable_directions,
       same_nw_replace_directions, transfer_missing_directions_to_mesh,
       lower_bound_nw, prune_least_contributing_directions,
       ao_band_velocity, fermi_crossings_1d, cluster_operator_invariants,
       inertia_screening_breakeven_p,
       energy_residual_decomposition, spurious_coupling_directions,
       propose_global_ranks, expand_subspace_uniform_nw,
       select_free_directions_by_neighbor, signed_crossing_lower_bound,
       fermi_crossings_1d_tracked, propose_energy_residual_ranks, fermi_crossings_1d_global_assign

"""S-orthonormalize columns of `X` under Hermitian positive-definite overlap `S`, dropping
directions whose S-norm^2 falls below `tol`."""
function s_orthonormalize(S, X::AbstractMatrix{<:Number}; tol::Float64=1e-10)
    size(X, 2) == 0 && return Matrix{ComplexF64}(undef, size(X, 1), 0)
    Xc = Matrix{ComplexF64}(X)
    SX = S * Xc
    G = Hermitian(0.5 .* (Xc' * SX .+ (Xc' * SX)'))
    F = eigen(G)
    keep = findall(v -> v > tol * max(1.0, maximum(F.values)), F.values)
    isempty(keep) && return Matrix{ComplexF64}(undef, size(X, 1), 0)
    inv_sq = 1.0 ./ sqrt.(F.values[keep])
    return Xc * (F.vectors[:, keep] .* inv_sq')
end

"""Task 125: Exact S-metric target-cluster coverage Gram matrix without forming N_AO x N_AO projectors.
Given S-orthonormal target cluster `C` (n_ao x m) and basis `B` (n_ao x d):
  M_B = B' S C,  G_B = I_m - M_B' M_B.
Eigenvalues of `G_B` are uncovered weights in [0, 1]; largest eigenvalues correspond to weakest directions."""
function cluster_coverage_gram(S, C::AbstractMatrix{<:Number}, B::AbstractMatrix{<:Number};
                               weak_thr::Float64=1e-2, rank_tol::Float64=1e-6)
    Cc = Matrix{ComplexF64}(C); Bc = Matrix{ComplexF64}(B)
    m = size(Cc, 2)
    m == 0 && return (; M=Matrix{ComplexF64}(undef, size(Bc, 2), 0), G=zeros(ComplexF64, 0, 0),
                        uncovered_evals=Float64[], sigma_vals=Float64[], min_sigma=1.0,
                        weak_vecs=Matrix{ComplexF64}(undef, 0, 0), weak_idxs=Int[],
                        missing_rank=0, max_uncovered=0.0)
    SC = S * Cc
    M = Bc' * SC
    Gm = Hermitian(Matrix{ComplexF64}(I, m, m) - M' * M)
    F = eigen(Gm)
    # Sort descending so largest uncovered weight comes first
    perm = sortperm(F.values; rev=true)
    ev = clamp.(real.(F.values[perm]), 0.0, 1.0)
    vecs = Matrix{ComplexF64}(F.vectors[:, perm])
    sig = sqrt.(max.(0.0, 1.0 .- ev))
    weak_idxs = findall(x -> x >= weak_thr, ev)
    # Strict numerical missing rank (e.g. near-1 uncovered weight or above rank_tol when clearly missing)
    zero_sv_count = count(x -> x <= rank_tol, sig)
    miss_rk = count(x -> x >= max(weak_thr, rank_tol), ev)
    U_weak = isempty(weak_idxs) ? Matrix{ComplexF64}(undef, m, 0) : vecs[:, weak_idxs]
    return (; M, G=Matrix{ComplexF64}(Gm), uncovered_evals=ev, sigma_vals=sig,
              min_sigma=minimum(sig), weak_vecs=U_weak, weak_idxs,
              zero_sv_count, missing_rank=miss_rk, max_uncovered=first(ev))
end

"""Task 125 Step 1-2: Local single-point recoverability analysis for target cluster `C` (n_ao x m),
current S-orthonormal Wannier basis `Q` (n_ao x nw), and available outer basis `V` (n_ao x nb).
Returns residual `R = C U_b - Q (M_Q U_b)`, S-orthogonal complement `V_perp`, recoverable directions
from SVD(`V_perp' S R`), and exact local recovery singular values."""
function local_recoverable_directions(S, C::AbstractMatrix{<:Number},
                                      Q::AbstractMatrix{<:Number}, V::AbstractMatrix{<:Number};
                                      weak_thr::Float64=1e-2, tol_orth::Float64=1e-10)
    gQ = cluster_coverage_gram(S, C, Q; weak_thr=weak_thr)
    gV = cluster_coverage_gram(S, C, V; weak_thr=weak_thr)
    n_ao = size(C, 1)
    if isempty(gQ.weak_idxs)
        return (; gQ, gV, R=Matrix{ComplexF64}(undef, n_ao, 0),
                  V_perp=Matrix{ComplexF64}(undef, n_ao, 0),
                  rec_dirs=Matrix{ComplexF64}(undef, n_ao, 0),
                  rec_sv=Float64[], can_recover_in_V=true,
                  g_after_add=gQ)
    end
    Ub = gQ.weak_vecs
    Cc = Matrix{ComplexF64}(C); Qc = Matrix{ComplexF64}(Q); Vc = Matrix{ComplexF64}(V)
    R = Cc * Ub - Qc * (gQ.M * Ub)
    # S-orthogonalize V against Q to get V_perp
    SV = S * Vc
    V_proj = Vc - Qc * (Qc' * SV)
    V_perp = s_orthonormalize(S, V_proj; tol=tol_orth)
    if size(V_perp, 2) == 0
        return (; gQ, gV, R, V_perp, rec_dirs=Matrix{ComplexF64}(undef, n_ao, 0),
                  rec_sv=Float64[], can_recover_in_V=false, g_after_add=gQ)
    end
    F = svd(V_perp' * (S * R))
    keep = findall(x -> x > 1e-8 * max(1.0, first(F.S)), F.S)
    rec_dirs = isempty(keep) ? Matrix{ComplexF64}(undef, n_ao, 0) : V_perp * F.U[:, keep]
    Q_aug = isempty(keep) ? Qc : hcat(Qc, rec_dirs)
    g_add = cluster_coverage_gram(S, Cc, Q_aug; weak_thr=weak_thr)
    return (; gQ, gV, R, V_perp, rec_dirs, rec_sv=Float64.(F.S[keep]),
              can_recover_in_V=(g_add.max_uncovered < gQ.max_uncovered - 1e-3 && g_add.max_uncovered <= gV.max_uncovered + 1e-4),
              g_after_add=g_add)
end

"""Task 125 Step 4: Same-NW targeted replacement. Locks `C_lock` (e.g. target/frozen states) inside `Q`,
drops the `r` auxiliary directions in `Q` with minimal target projection (or highest intruder weight
in `drop_scores`), inserts `r` recovered directions `R_dirs` (already S-orthogonal to `Q`), and returns
an S-orthonormal `Q_new` of the EXACT same dimension `size(Q, 2)`."""
function same_nw_replace_directions(S, Q::AbstractMatrix{<:Number}, R_dirs::AbstractMatrix{<:Number},
                                    C_lock::AbstractMatrix{<:Number};
                                    drop_scores::Union{Nothing,AbstractVector{<:Real}}=nothing)
    nw = size(Q, 2); r = size(R_dirs, 2)
    r == 0 && return (; Q_new=Matrix{ComplexF64}(Q), replaced_r=0, skipped=true)
    Qc = Matrix{ComplexF64}(Q); Rc = s_orthonormalize(S, R_dirs)
    r = size(Rc, 2)
    # Build orthonormal basis inside Q where locked directions come first and free complement comes last
    M_lock = Qc' * (S * Matrix{ComplexF64}(C_lock))
    F_l = svd(M_lock; full=true)
    n_lock = count(x -> x > 1e-6 * max(1.0, isempty(F_l.S) ? 1.0 : first(F_l.S)), F_l.S)
    n_free = nw - n_lock
    n_free < r && return (; Q_new=Qc, replaced_r=0, skipped=true)
    U_rot = F_l.U  # nw x nw unitary: columns 1:n_lock align with C_lock, (n_lock+1):nw are free auxiliary
    free_cols = collect((n_lock + 1):nw)
    if !isnothing(drop_scores) && length(drop_scores) == nw
        # Project intruder weights onto free auxiliary directions and drop highest-intruder ones first
        w_free = Float64[real(dot(@view(U_rot[:, j]), Diagonal(Float64.(drop_scores)) * @view(U_rot[:, j]))) for j in free_cols]
        ord_drop = sortperm(w_free; rev=true)
        keep_free = free_cols[ord_drop[(r + 1):end]]
    else
        # Drop the `r` directions with smallest singular values onto C_lock (tail of F_l.U)
        keep_free = free_cols[1:(n_free - r)]
    end
    keep_cols = vcat(collect(1:n_lock), keep_free)
    Q_kept = Qc * U_rot[:, keep_cols]
    Q_new = s_orthonormalize(S, hcat(Q_kept, Rc))
    return (; Q_new, replaced_r=r, skipped=(size(Q_new, 2) != nw))
end

"""Task 125 Step 3 & 5: Transfer missing probe directions `R_probes` onto mesh outer bases `V_mesh`
using exact cross-k overlap matrices `S_cross[ik][ip]` (`B_i = V_i' S_{i*} R_p`), projecting out
current retained subspace `U_mesh[ik]`, merging across probes via thin SVD, and returning either
same-NW replaced or `+r_add` expanded unitary column sets `U_new[ik]`."""
function transfer_missing_directions_to_mesh(
    V_mesh::AbstractVector{<:AbstractMatrix{<:Number}},
    U_mesh::AbstractVector{<:AbstractMatrix{<:Number}},
    S_cross::AbstractVector,
    R_probes::AbstractVector{<:AbstractMatrix{<:Number}};
    r_add::Int=1, mode::Symbol=:expand,
    frz_sets::Union{Nothing,AbstractVector}=nothing,
)
    nk = length(V_mesh)
    U_new = Vector{Matrix{ComplexF64}}(undef, nk)
    sv_by_k = Vector{Vector{Float64}}(undef, nk)
    for ik in 1:nk
        Vk = Matrix{ComplexF64}(V_mesh[ik])
        Uk = Matrix{ComplexF64}(U_mesh[ik])
        nb, nw = size(Uk)
        cols = Matrix{ComplexF64}[]
        for (ip, Rp) in enumerate(R_probes)
            size(Rp, 2) == 0 && continue
            Bi = Vk' * (S_cross[ik][ip] * Matrix{ComplexF64}(Rp))
            # Project out currently kept subspace U_k in outer coefficient space
            Bi_perp = Bi - Uk * (Uk' * Bi)
            push!(cols, Bi_perp)
        end
        B_all = isempty(cols) ? zeros(ComplexF64, nb, 0) : hcat(cols...)
        F = size(B_all, 2) > 0 ? svd(B_all) : nothing
        r_take = isnothing(F) ? 0 : min(r_add, count(x -> x > 1e-8 * max(1.0, first(F.S)), F.S), nb - nw)
        sv_by_k[ik] = isnothing(F) ? Float64[] : Float64.(F.S[1:min(4, length(F.S))])
        if r_take == 0
            U_new[ik] = Uk
            continue
        end
        D_add = Matrix{ComplexF64}(F.U[:, 1:r_take])
        # Re-orthogonalize D_add against Uk
        D_add .-= Uk * (Uk' * D_add)
        D_add = Matrix(qr(D_add).Q)[:, 1:r_take]
        if mode == :replace
            frz_k = (!isnothing(frz_sets) && ik <= length(frz_sets)) ? Int.(frz_sets[ik]) : Int[]
            # Drop lowest target-weight auxiliary columns in Uk while locking frz_k
            C_lock_c = zeros(ComplexF64, nb, length(frz_k))
            for (j, fi) in enumerate(frz_k); (1 <= fi <= nb) && (C_lock_c[fi, j] = 1.0); end
            rep = same_nw_replace_directions(I, Uk, D_add, C_lock_c)
            U_new[ik] = rep.Q_new
        else
            U_new[ik] = hcat(Uk, D_add)
        end
    end
    return (; U_new, sv_by_k)
end

"""Task 126: Rigorous minimum effective dimension lower bound `L_K = max_{k in K} N_AO(k, I)`,
lifted to Kramers-even when `spinful=true` (without imposing Split-only span bounds onto Joint)."""
function lower_bound_nw(ao_inwin_counts::AbstractVector{<:Integer}; spinful::Bool=false)
    isempty(ao_inwin_counts) && return 0
    L = maximum(Int.(ao_inwin_counts))
    return (spinful && isodd(L)) ? (L + 1) : L
end

"""Task 126/128: Backward pruning inside a trusted mother subspace `U_k` (nb x nw): locks `frz_k`
band indices and drops the `r_drop` free auxiliary directions with smallest projection onto `frz_k`."""
function prune_least_contributing_directions(U_k::AbstractMatrix{<:Number},
                                             frz_k::AbstractVector{<:Integer}, r_drop::Int)
    nb, nw = size(U_k)
    r_drop <= 0 && return Matrix{ComplexF64}(U_k)
    Uc = Matrix{ComplexF64}(U_k)
    frz = filter(i -> 1 <= i <= nb, Int.(frz_k))
    C_frz = zeros(ComplexF64, nb, length(frz))
    for (j, fi) in enumerate(frz); C_frz[fi, j] = 1.0; end
    F = svd(Uc' * C_frz; full=true)
    n_keep = max(length(frz), nw - r_drop)
    return Uc * F.U[:, 1:min(nw, n_keep)]
end

"""Task 127: Exact non-orthogonal Hellmann-Feynman AO band velocity (in eV*Angstrom/hbar units;
divide by hbar=0.6582119569 eV*fs for Angstrom/fs). For a degenerate cluster `C_cl` (n_ao x m)
at energy `E_cl`, diagonalizes the Hermitian velocity operator `C_cl' (dH - E dS) C_cl`."""
function ao_band_velocity(dH_dk, dS_dk, C_cl::AbstractMatrix{<:Number}, E_cl::Real)
    Cc = Matrix{ComplexF64}(C_cl)
    Vmat = Cc' * (dH_dk * Cc - Float64(E_cl) .* (dS_dk * Cc))
    V_h = Hermitian(0.5 .* (Vmat .+ Vmat'))
    return Float64.(eigvals(V_h))
end

"""Task 127: Detect 1D Fermi crossings and linear-interpolated crossing coordinates & velocities
along a k-line `s_coord` (in inverse Angstrom) with sorted band spectra `evals_line`."""
function fermi_crossings_1d(s_coord::AbstractVector{<:Real},
                            evals_line::AbstractVector{<:AbstractVector{<:Real}},
                            ef::Real; win_pad::Float64=0.05)
    ef_f = Float64(ef)
    crossings = NamedTuple[]
    for i in 1:(length(s_coord) - 1)
        ds = Float64(s_coord[i + 1]) - Float64(s_coord[i])
        abs(ds) < 1e-12 && continue
        e1 = sort(Float64.(evals_line[i])); e2 = sort(Float64.(evals_line[i + 1]))
        n = min(length(e1), length(e2))
        for b in 1:n
            d1 = e1[b] - ef_f; d2 = e2[b] - ef_f
            if (d1 <= 0.0 && d2 > 0.0) || (d1 >= 0.0 && d2 < 0.0)
                t = abs(d2 - d1) > 1e-14 ? (-d1 / (d2 - d1)) : 0.5
                sf = Float64(s_coord[i]) + t * ds
                vel = (e2[b] - e1[b]) / ds  # eV * Angstrom
                push!(crossings, (; seg=i, band=b, s_fermi=sf, v_eVA=vel))
            end
        end
    end
    return crossings
end

"""Task 130: Compare cluster projected operator trace and transition strength `||O_cl||_F^2`
between AO cluster `C_ao` and Wannier subspace `Q` (with S-metric projection `P_Q C_ao`)."""
function cluster_operator_invariants(Q::AbstractMatrix{<:Number}, S,
                                     C_ao::AbstractMatrix{<:Number}, O_ao::AbstractMatrix{<:Number})
    Cc = Matrix{ComplexF64}(C_ao); Qc = Matrix{ComplexF64}(Q); Oc = Matrix{ComplexF64}(O_ao)
    O_ref = Cc' * Oc * Cc
    tr_ref = real(tr(O_ref))
    frob2_ref = real(sum(abs2, O_ref))
    # Projected cluster states inside Q: C_proj = Q (Q' S C_ao)
    M = Qc' * (S * Cc)
    C_proj = Qc * M
    O_mod = C_proj' * Oc * C_proj
    tr_mod = real(tr(O_mod))
    frob2_mod = real(sum(abs2, O_mod))
    return (; tr_ref, tr_mod, tr_err=abs(tr_mod - tr_ref),
              frob2_ref, frob2_mod,
              rel_frob2_err=abs(frob2_mod - frob2_ref) / max(1e-12, frob2_ref))
end

"""Task 129: Breakeven solve probability `p*` below which inertia-first screening saves wall time:
  t_in_pair + p * t_ao_solve < t_ao_solve  <=>  p < 1 - t_in_pair / t_ao_solve."""
function inertia_screening_breakeven_p(t_inertia_pair_s::Real, t_ao_solve_s::Real)
    t_ao = Float64(t_ao_solve_s)
    t_ao <= 0.0 && return 0.0
    return clamp(1.0 - Float64(t_inertia_pair_s) / t_ao, 0.0, 1.0)
end


include("subspace_ops.jl")

end # module SubspaceRecovery
