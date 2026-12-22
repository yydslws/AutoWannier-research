"""
    TRSGaugeAlign

Task 98: Diagnose and (when subspaces match) align time-reversal symmetry `W(-k) ≈ conj(W(k))`
for spinless real-basis Wannier subspaces on a regular k-mesh before building shifted D.
- Measures S-metric subspace principal angles `svdvals(W(-k)' * S(-k) * conj(W(k)))` across `(k,-k)`
  pairs and TRIMs.
- Only when `cos_min >= cos_tol` (subspaces coincide, gauge differs), applies S-metric polar
  decomposition pairwise alignment `R = F.U * F.Vt` on `-k` partners (preserving real TRIM gauge
  when possible) and verifies via `ShiftedCorrection.check_trs_compatibility`.
- Never fabricates TRS by copying half a broken subspace or relaxing thresholds.
"""
module TRSGaugeAlign

using LinearAlgebra

export diagnose_trs_subspaces, align_trs_gauge_if_compatible

"""Measure S-metric principal-angle cosine between `W(-k)` and `conj(W(k))` on mesh `kb`."""
function diagnose_trs_subspaces(
    W::Array{ComplexF64,3}, kb::AbstractVector{<:AbstractVector{<:Real}},
    mesh_L::AbstractVector{<:Integer}, d_solver, bloch_sparse_fn;
    max_pairs::Int=6, max_trims::Int=2,
)
    nk = size(W, 3)
    kkey(kv) = ntuple(i -> mod(round(Int, Float64(kv[i]) * Int(mesh_L[i])), Int(mesh_L[i])), 3)
    k2i = Dict{NTuple{3,Int},Int}(kkey(kb[b]) => b for b in 1:nk)
    min_sv_pair = 1.0
    min_sv_trim = 1.0
    max_gauge_err = 0.0
    max_trim_imag = 0.0
    pairs = Tuple{Int,Int}[]
    trims = Int[]
    visited = falses(nk)
    for b in 1:nk
        visited[b] && continue
        jb = get(k2i, kkey(-kb[b]), 0)
        jb == 0 && continue
        visited[b] = true; visited[jb] = true
        if jb == b
            length(trims) >= max_trims && continue
            Sk_j = bloch_sparse_fn(d_solver.S, kb[jb])
            push!(trims, b)
            M_tr = W[:, :, b]' * (Sk_j * conj.(W[:, :, b]))
            sv_tr = svdvals(M_tr)
            min_sv_trim = min(min_sv_trim, Float64(minimum(sv_tr)))
            ti = norm(W[:, :, b] .- conj.(W[:, :, b])) / max(1e-12, norm(W[:, :, b]))
            max_trim_imag = max(max_trim_imag, ti)
        else
            length(pairs) >= max_pairs && continue
            Sk_j = bloch_sparse_fn(d_solver.S, kb[jb])
            push!(pairs, (b, jb))
            M = W[:, :, jb]' * (Sk_j * conj.(W[:, :, b]))
            sv = svdvals(M)
            min_sv_pair = min(min_sv_pair, Float64(minimum(sv)))
            ge = norm(W[:, :, jb] .- conj.(W[:, :, b])) / max(1e-12, norm(W[:, :, b]))
            max_gauge_err = max(max_gauge_err, ge)
        end
    end
    cos_min = min(min_sv_pair, min_sv_trim)
    return (; cos_min, min_sv_pair, min_sv_trim,
              max_angle_deg=acosd(clamp(cos_min, -1.0, 1.0)),
              max_gauge_err, max_trim_imag, pairs, trims)
end

"""Check TRS compatibility; if incompatible due to gauge-only mismatch (`cos_min >= cos_tol`,
spinless real-basis), apply S-metric polar alignment on `(k,-k)` pairs (and symmetric Takagi/sqrt
alignment at TRIMs when needed), rebuild `m`, and verify with `check_trs_compatibility`."""
function align_trs_gauge_if_compatible(
    SC, U::Array{ComplexF64,3}, E_data, C_data, ks_mat,
    mesh_L::AbstractVector{<:Integer}, d_solver, bloch_sparse_fn,
    Rs, degs;
    model_dir::AbstractString="", spinful::Bool=false,
    cos_tol::Float64=0.995, rel_tol::Float64=0.05, n_pairs::Int=3, max_threads::Int=12,
)
    m0 = SC.build_base_model_in_memory(U, E_data, ks_mat, mesh_L, d_solver.n, Rs, degs; model_dir=model_dir)
    W0 = SC.build_W_in_memory(U, C_data)
    chk0 = SC.check_trs_compatibility(m0, W0, d_solver, bloch_sparse_fn, 1;
                                      n_pairs=n_pairs, rel_tol=rel_tol, max_threads=max_threads)
    if chk0.compatible || spinful
        return (; aligned=false, improved=false, compatible=chk0.compatible,
                  reason=(chk0.compatible ? "already_trs_compatible" : "spinful_skip_real_align"),
                  U_out=U, W_out=W0, m_out=m0, trs_chk=chk0, diag=nothing)
    end

    dg = diagnose_trs_subspaces(W0, m0.kb, mesh_L, d_solver, bloch_sparse_fn)
    if dg.cos_min < cos_tol
        return (; aligned=false, improved=false, compatible=false,
                  reason="subspace_trs_mismatch",
                  U_out=U, W_out=W0, m_out=m0, trs_chk=chk0, diag=dg)
    end

    U_al = copy(U); W_al = copy(W0)
    # 1. Align TRIMs to real gauge if symmetric unitary M_tr = W' S conj(W) is close to unitary
    for b in dg.trims
        Sk_b = bloch_sparse_fn(d_solver.S, m0.kb[b])
        M_tr = W_al[:, :, b]' * (Sk_b * conj.(W_al[:, :, b]))
        M_sym = 0.5 .* (M_tr .+ transpose(M_tr))
        # Closest unitary symmetric matrix via eigendecomposition of real/imag or polar sqrt:
        # Since M_sym = V * diag(exp(i*phi)) * V^T for real orthogonal V, W_new = W * conj(V) * diag(exp(i*phi/2))
        F_s = svd(M_sym)
        if minimum(F_s.S) >= cos_tol
            # Iterative principal square root of unitary M_sym: R_tr such that R_tr^T M_sym R_tr = I
            # Equivalently, R_tr = (M_sym)^{1/2} (using Schur/eigen for normal unitary M_sym)
            eg = eigen(M_sym)
            if all(v -> abs(abs(v) - 1.0) < 0.05, eg.values)
                R_tr = eg.vectors * Diagonal(sqrt.(eg.values)) * inv(eg.vectors)
                # Ensure unitary via polar cleanup
                Fr = svd(R_tr); R_tr = Fr.U * Fr.Vt
                @views W_al[:, :, b] .= W_al[:, :, b] * R_tr
                @views U_al[:, :, b] .= U_al[:, :, b] * R_tr
            end
        end
    end
    # 2. Align (k, -k) pairs via S-metric polar decomposition
    for (b, jb) in dg.pairs
        Sk_j = bloch_sparse_fn(d_solver.S, m0.kb[jb])
        M = W_al[:, :, jb]' * (Sk_j * conj.(W_al[:, :, b]))
        F = svd(M)
        R_pol = F.U * F.Vt
        @views W_al[:, :, jb] .= W_al[:, :, jb] * R_pol
        @views U_al[:, :, jb] .= U_al[:, :, jb] * R_pol
    end

    m_al = SC.build_base_model_in_memory(U_al, E_data, ks_mat, mesh_L, d_solver.n, Rs, degs; model_dir=model_dir)
    chk_al = SC.check_trs_compatibility(m_al, W_al, d_solver, bloch_sparse_fn, 1;
                                        n_pairs=n_pairs, rel_tol=rel_tol, max_threads=max_threads)
    if chk_al.compatible
        return (; aligned=true, improved=true, compatible=true,
                  reason="polar_trs_gauge_aligned",
                  U_out=U_al, W_out=W_al, m_out=m_al, trs_chk=chk_al, diag=dg)
    end
    return (; aligned=false, improved=false, compatible=false,
              reason="polar_align_did_not_pass_trs_check",
              U_out=U, W_out=W0, m_out=m0, trs_chk=chk0, diag=dg)
end

end # module TRSGaugeAlign
