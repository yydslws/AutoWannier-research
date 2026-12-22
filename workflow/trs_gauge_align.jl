"""
    TRSGaugeAlign

Tasks 98 & 105: Separate TRS subspace-invariance from gauge-only mismatch using S-metric
principal angles between `W(-k)` and `conj(W(k))`.
- Sampled diagnosis (`max_pairs=6, max_trims=2`) runs fast; when gauge-only (`cos_min >= cos_tol`),
  alignment is applied to ALL `(k, -k)` pairs and ALL TRIMs on the mesh (Task 105.3).
- Returns strictly separated timings (`diag_s`, `align_s`, `trs_check_s`, `n_trs_pts`,
  `concurrent_workers`) so cost models never mix diagnosis overhead with D-point rate (Task 105.2).
"""
module TRSGaugeAlign

using LinearAlgebra

export diagnose_trs_subspaces, align_trs_gauge_if_compatible, enumerate_all_trs_pairs

function _all_trs_pairs_and_trims(kb::AbstractVector{<:AbstractVector{<:Real}}, mesh_L::AbstractVector{<:Integer})
    L1, L2, L3 = Int(mesh_L[1]), Int(mesh_L[2]), Int(mesh_L[3])
    nk = length(kb)
    kkey(kv) = (mod(round(Int, Float64(kv[1]) * L1), L1),
                mod(round(Int, Float64(kv[2]) * L2), L2),
                mod(round(Int, Float64(kv[3]) * L3), L3))
    kmap = Dict{NTuple{3,Int},Int}()
    for b in 1:nk; kmap[kkey(kb[b])] = b; end
    seen = falses(nk)
    pairs = Tuple{Int,Int}[]
    trims = Int[]
    for b in 1:nk
        seen[b] && continue
        kn = (-Float64(kb[b][1]), -Float64(kb[b][2]), -Float64(kb[b][3]))
        jb = get(kmap, kkey(kn), 0)
        jb == 0 && continue
        seen[b] = true; seen[jb] = true
        if jb == b
            push!(trims, b)
        else
            push!(pairs, (b, jb))
        end
    end
    return pairs, trims
end

const enumerate_all_trs_pairs = _all_trs_pairs_and_trims

"""Compute S-metric principal-angle cosines between `W(-k)` and `conj(W(k))` across sampled
`(k, -k)` pairs and TRIMs. `cos_min >= 0.995` implies subspace TRS invariance (gauge-only mismatch);
`cos_min < 0.95` proves subspace-level TRS breaking that post-hoc gauge alignment cannot fix."""
function diagnose_trs_subspaces(
    W::Array{ComplexF64,3}, kb::AbstractVector{<:AbstractVector{<:Real}},
    mesh_L::AbstractVector{<:Integer}, d_solver, bloch_sparse_fn;
    max_pairs::Int=6, max_trims::Int=2,
)
    t0 = time()
    all_pairs, all_trims = _all_trs_pairs_and_trims(kb, mesh_L)
    sample_pairs = (max_pairs > 0 && length(all_pairs) > max_pairs) ? all_pairs[1:max_pairs] : all_pairs
    sample_trims = (max_trims > 0 && length(all_trims) > max_trims) ? all_trims[1:max_trims] : all_trims

    min_sv_pair = 1.0; min_sv_trim = 1.0
    max_gauge_err = 0.0; max_trim_imag = 0.0
    for b in sample_trims
        Sk_b = bloch_sparse_fn(d_solver.S, kb[b])
        M_tr = W[:, :, b]' * (Sk_b * conj.(W[:, :, b]))
        sv = svdvals(M_tr)
        min_sv_trim = min(min_sv_trim, Float64(minimum(sv)))
        im_err = norm(imag.(W[:, :, b])) / max(1e-12, norm(W[:, :, b]))
        max_trim_imag = max(max_trim_imag, im_err)
    end
    for (b, jb) in sample_pairs
        Sk_j = bloch_sparse_fn(d_solver.S, kb[jb])
        M = W[:, :, jb]' * (Sk_j * conj.(W[:, :, b]))
        sv = svdvals(M)
        min_sv_pair = min(min_sv_pair, Float64(minimum(sv)))
        ge = norm(W[:, :, jb] .- conj.(W[:, :, b])) / max(1e-12, norm(W[:, :, b]))
        max_gauge_err = max(max_gauge_err, ge)
    end
    cos_min = min(min_sv_pair, min_sv_trim)
    return (; cos_min, min_sv_pair, min_sv_trim,
              max_angle_deg=acosd(clamp(cos_min, -1.0, 1.0)),
              max_gauge_err, max_trim_imag,
              pairs=sample_pairs, trims=sample_trims,
              all_pairs=all_pairs, all_trims=all_trims,
              n_sampled_pairs=length(sample_pairs), n_total_pairs=length(all_pairs),
              diag_s=(time() - t0))
end

"""Check TRS compatibility; if incompatible due to gauge-only mismatch (`cos_min >= cos_tol`,
spinless real-basis), apply S-metric polar alignment to ALL `(k,-k)` pairs and ALL TRIMs on the
full mesh, rebuild `m`, and verify with `check_trs_compatibility`. Strictly separates `trs_check_s`,
`diag_s`, and `align_s`."""
function align_trs_gauge_if_compatible(
    SC, U::Array{ComplexF64,3}, E_data, C_data, ks_mat,
    mesh_L::AbstractVector{<:Integer}, d_solver, bloch_sparse_fn,
    Rs, degs;
    model_dir::AbstractString="", spinful::Bool=false,
    cos_tol::Float64=0.995, rel_tol::Float64=0.05, n_pairs::Int=3, max_threads::Int=12,
)
    m0 = SC.build_base_model_in_memory(U, E_data, ks_mat, mesh_L, d_solver.n, Rs, degs; model_dir=model_dir)
    W0 = SC.build_W_in_memory(U, C_data)
    t_chk0 = @elapsed chk0 = SC.check_trs_compatibility(
        m0, W0, d_solver, bloch_sparse_fn, 1;
        n_pairs=n_pairs, rel_tol=rel_tol, max_threads=max_threads,
    )
    conc0 = hasproperty(chk0, :concurrent_workers) ? Int(chk0.concurrent_workers) : clamp(max_threads, 1, max(1, Threads.nthreads()))
    n_pts0 = max(1, length(chk0.deltas))
    if chk0.compatible || spinful
        return (; aligned=false, improved=false, compatible=chk0.compatible,
                  reason=(chk0.compatible ? "already_trs_compatible" : "spinful_skip_real_align"),
                  U_out=U, W_out=W0, m_out=m0, trs_chk=chk0, diag=nothing,
                  trs_check_s=t_chk0, diag_s=0.0, align_s=0.0,
                  n_trs_pts=n_pts0, concurrent_workers=conc0,
                  needs_p_recompute=false)
    end

    dg = diagnose_trs_subspaces(W0, m0.kb, mesh_L, d_solver, bloch_sparse_fn)
    if dg.cos_min < cos_tol
        return (; aligned=false, improved=false, compatible=false,
                  reason="subspace_trs_mismatch",
                  U_out=U, W_out=W0, m_out=m0, trs_chk=chk0, diag=dg,
                  trs_check_s=t_chk0, diag_s=dg.diag_s, align_s=0.0,
                  n_trs_pts=n_pts0, concurrent_workers=conc0,
                  needs_p_recompute=false)
    end

    # Task 105.3: Gauge-only mismatch confirmed on sample -> align ALL TRIMs and ALL (k, -k) pairs!
    t_al = @elapsed begin
        U_al = copy(U); W_al = copy(W0)
        for b in dg.all_trims
            Sk_b = bloch_sparse_fn(d_solver.S, m0.kb[b])
            M_tr = W_al[:, :, b]' * (Sk_b * conj.(W_al[:, :, b]))
            M_sym = 0.5 .* (M_tr .+ transpose(M_tr))
            F_s = svd(M_sym)
            if minimum(F_s.S) >= cos_tol
                eg = eigen(M_sym)
                if all(v -> abs(abs(v) - 1.0) < 0.05, eg.values)
                    R_tr = eg.vectors * Diagonal(sqrt.(eg.values)) * inv(eg.vectors)
                    Fr = svd(R_tr); R_tr = Fr.U * Fr.Vt
                    @views W_al[:, :, b] .= W_al[:, :, b] * R_tr
                    @views U_al[:, :, b] .= U_al[:, :, b] * R_tr
                end
            end
        end
        for (b, jb) in dg.all_pairs
            Sk_j = bloch_sparse_fn(d_solver.S, m0.kb[jb])
            M = W_al[:, :, jb]' * (Sk_j * conj.(W_al[:, :, b]))
            F = svd(M)
            R_pol = F.U * F.Vt
            @views W_al[:, :, jb] .= W_al[:, :, jb] * R_pol
            @views U_al[:, :, jb] .= U_al[:, :, jb] * R_pol
        end
        m_al = SC.build_base_model_in_memory(U_al, E_data, ks_mat, mesh_L, d_solver.n, Rs, degs; model_dir=model_dir)
    end
    t_chk_al = @elapsed chk_al = SC.check_trs_compatibility(
        m_al, W_al, d_solver, bloch_sparse_fn, 1;
        n_pairs=n_pairs, rel_tol=rel_tol, max_threads=max_threads,
    )
    if chk_al.compatible
        return (; aligned=true, improved=true, compatible=true,
                  reason="polar_trs_gauge_aligned",
                  U_out=U_al, W_out=W_al, m_out=m_al, trs_chk=chk_al, diag=dg,
                  trs_check_s=t_chk_al, diag_s=dg.diag_s, align_s=t_al,
                  n_trs_pts=max(1, length(chk_al.deltas)), concurrent_workers=conc0,
                  n_pairs_aligned=length(dg.all_pairs), n_trims_aligned=length(dg.all_trims),
                  needs_p_recompute=true)
    end
    return (; aligned=false, improved=false, compatible=false,
              reason="polar_align_did_not_pass_trs_check",
              U_out=U, W_out=W0, m_out=m0, trs_chk=chk0, diag=dg,
              trs_check_s=t_chk0, diag_s=dg.diag_s, align_s=t_al,
              n_trs_pts=n_pts0, concurrent_workers=conc0,
              needs_p_recompute=false)
end

end # module TRSGaugeAlign
