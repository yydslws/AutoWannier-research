"""
    IncrementalOverlap

Task 102.4: Incremental midpoint neighbor-overlap updater `M(k_i, k_j)` after partial-k NB
expansion or global band-range slicing:
1. Both endpoints unchanged from `C_old`: directly slices `K_old[ik].neighbors[j].overlap` (0 SpMM).
2. Re-solved endpoint(s) sharing a protected band sub-slab: computes the exact S-metric basis
   rotation `R_k = C_old_sh' * S(k) * C_new_sh` ONCE per unique re-solved k-point (folding TRS
   partners `-k -> conj(R_k)`), verifies exact unitarity `max(|R'R - I|, |RR' - I|) <= rot_tol`
   (which proves `||C_new_sh - C_old_sh * R||_S = 0`), rotates the shared block via BLAS GEMM
   `R_i' * M_old_sh * R_j`, and computes SpMM ONLY for the genuinely new boundary columns!
3. If `R_k` fails the unitarity check (changed subspace or degenerate boundary cut), cleanly
   falls back to full edge recomputation for edges touching `k`.
4. Also exploits TRS edge folding `M(-k_i, -k_j) = conj(M(k_i, k_j))` when real `S_R` and
   `C(-k) = conj(C(k))` hold, cutting any remaining SpMM work in half.
"""
module IncrementalOverlap

using LinearAlgebra
using SparseArrays

export update_midpoint_overlaps_incremental, get_overlap_rect

"""Rectangular midpoint overlap `(P_b' * Ci)' * S(k_mid) * (P_b * Cj)` for arbitrary column subsets
`Ci (n_ao x ni)` and `Cj (n_ao x nj)` using kmesh's fast CSC adjoint SpMM."""
function get_overlap_rect(
    kmesh_mod, Ci::AbstractMatrix{ComplexF64}, Cj::AbstractMatrix{ComplexF64},
    S_R::AbstractDict, ki::AbstractVector{<:Real}, rlat::Matrix{Float64},
    orbital_positions::Matrix{Float64}, b_vector::Vector{Float64};
    symR::Bool=true, ph_b::Union{Nothing,Vector{ComplexF64}}=nothing,
)
    ni = size(Ci, 2); nj = size(Cj, 2)
    (ni == 0 || nj == 0) && return zeros(ComplexF64, ni, nj)
    dim = length(b_vector)
    delta = rlat[1:dim, 1:dim] \ b_vector
    mid1 = Float64(ki[1]) + (dim >= 1 ? 0.5 * delta[1] : 0.0)
    mid2 = Float64(ki[2]) + (dim >= 2 ? 0.5 * delta[2] : 0.0)
    mid3 = Float64(ki[3]) + (dim >= 3 ? 0.5 * delta[3] : 0.0)
    phv = isnothing(ph_b) ? kmesh_mod._phase_b_vec(b_vector, orbital_positions) : ph_b
    n_ao = size(Ci, 1)
    # Choose the side with FEWER columns to multiply through S_R!
    if ni <= nj
        X_T = Matrix{ComplexF64}(undef, ni, n_ao)
        @inbounds for row in 1:n_ao
            p = phv[row]
            for col in 1:ni
                X_T[col, row] = p * conj(Ci[row, col])
            end
        end
        Y_T = kmesh_mod.mul_adjoint_csc_sum!(X_T, S_R, mid1, mid2, mid3, symR)
        Vj = Matrix{ComplexF64}(undef, n_ao, nj)
        @inbounds for col in 1:nj, row in 1:n_ao
            Vj[row, col] = phv[row] * Cj[row, col]
        end
        return Y_T * Vj
    else
        # M = ( (conj(phv) .* Ci)' * S(mid) * (phv .* Cj) ) = ( ((phv .* Cj)' * S(mid)) * (conj(phv) .* Ci) )'
        # Since S(mid) is Hermitian when symR=true:
        X_T = Matrix{ComplexF64}(undef, nj, n_ao)
        @inbounds for row in 1:n_ao
            pc = conj(phv[row])
            for col in 1:nj
                X_T[col, row] = pc * conj(Cj[row, col])
            end
        end
        Y_T = kmesh_mod.mul_adjoint_csc_sum!(X_T, S_R, mid1, mid2, mid3, symR)
        Vi = Matrix{ComplexF64}(undef, n_ao, ni)
        @inbounds for col in 1:ni, row in 1:n_ao
            Vi[row, col] = conj(phv[row]) * Ci[row, col]
        end
        return Matrix{ComplexF64}((Y_T * Vi)')
    end
end

"""Compute `U_rot = C_old_sh' * S(k) * C_new_sh` and verify exact S-metric unitarity."""
function _compute_verified_rotation(
    bloch_sparse_fn, S_R, kv::AbstractVector{<:Real},
    C_old_sh::AbstractMatrix{ComplexF64}, C_new_sh::AbstractMatrix{ComplexF64};
    rot_tol::Float64=1e-5,
)
    nsh = size(C_old_sh, 2)
    nsh == 0 && return nothing, Inf
    Sk = bloch_sparse_fn(S_R, kv)
    R = C_old_sh' * (Sk * C_new_sh)
    G1 = R' * R
    err1 = 0.0
    @inbounds for j in 1:nsh, i in 1:nsh
        v = abs(G1[i, j] - (i == j ? 1.0 : 0.0))
        v > err1 && (err1 = v)
    end
    err1 > rot_tol && return nothing, err1
    G2 = R * R'
    err2 = 0.0
    @inbounds for j in 1:nsh, i in 1:nsh
        v = abs(G2[i, j] - (i == j ? 1.0 : 0.0))
        v > err2 && (err2 = v)
    end
    err = max(err1, err2)
    return (err <= rot_tol ? R : nothing), err
end

"""Incremental midpoint overlap update from old `(E_old, C_old, offs_old, K_old)` to new sliced
`(E_new, C_new, lo_g, hi_g)` where `C_new[ik]` already has width `W = hi_g - lo_g + 1` (global
band indices `lo_g:hi_g`). `unchanged_mask[ik] == true` declares that `C_new[ik]` is a verbatim
slice of `C_old[ik]` (zero rotation needed)."""
function update_midpoint_overlaps_incremental(
    kmesh_mod, bloch_sparse_fn,
    mesh::Vector{Int}, rlat::Matrix{Float64},
    S_R::AbstractDict, orbital_positions::Matrix{Float64},
    E_old::AbstractVector, C_old::AbstractVector, offs_old::AbstractVector{<:Integer}, K_old,
    C_new_sliced::AbstractVector{<:AbstractMatrix{ComplexF64}},
    lo_g::Int, hi_g::Int, unchanged_mask::AbstractVector{Bool};
    trs_partner_of::AbstractDict{Int,Int}=Dict{Int,Int}(),
    deg_tol_eV::Float64=1e-4, rot_tol::Float64=1e-5, use_trs_edges::Bool=true,
)
    t_tot0 = time()
    ks = kmesh_mod.constructmeshkpts(Int64.(mesh))
    nk = size(ks, 2)
    W = hi_g - lo_g + 1
    symR = kmesh_mod.is_hermitian_R_dict(S_R)
    b_vectors, weights = kmesh_mod.stencil(Int64.(mesh), rlat)
    nn = length(b_vectors)

    # Precompute neighbor indices & opposite b-vectors (same stencil as K_old)
    jk_mat = Matrix{Int}(undef, nk, nn)
    for ik in 1:nk, j in 1:nn
        jk_mat[ik, j] = Int(K_old[ik].neighbors[j].k_index)
    end
    opp = zeros(Int, nn)
    for j in 1:nn, j2 in 1:nn
        if norm(b_vectors[j] + b_vectors[j2]) < 1e-8
            opp[j] = j2; break
        end
    end

    # Identify shared global band sub-intervals per k-point (protecting degenerate ends of old slab!)
    status = fill(:recompute, nk)
    sh_old_rng = Vector{UnitRange{Int}}(undef, nk)
    sh_new_rng = Vector{UnitRange{Int}}(undef, nk)
    add_new_idx = Vector{Vector{Int}}(undef, nk)
    R_rot = Vector{Union{Nothing,Matrix{ComplexF64}}}(nothing, nk)

    for ik in 1:nk
        o_lo = Int(offs_old[ik]) + 1
        o_hi = Int(offs_old[ik]) + length(E_old[ik])
        s_lo = max(lo_g, o_lo)
        s_hi = min(hi_g, o_hi)
        if unchanged_mask[ik] && s_lo == lo_g && s_hi == hi_g
            status[ik] = :unchanged
            sh_old_rng[ik] = (lo_g - Int(offs_old[ik])):(hi_g - Int(offs_old[ik]))
            sh_new_rng[ik] = 1:W
            add_new_idx[ik] = Int[]
        else
            # Shrink shared slab inward if either end splits a degenerate cluster in E_old[ik]
            ek_o = E_old[ik]; off_o = Int(offs_old[ik]); nb_o = length(ek_o)
            while s_lo <= s_hi
                idx_l = s_lo - off_o
                if idx_l > 1 && abs(Float64(ek_o[idx_l]) - Float64(ek_o[idx_l - 1])) <= deg_tol_eV
                    s_lo += 1
                else
                    break
                end
            end
            while s_lo <= s_hi
                idx_h = s_hi - off_o
                if idx_h < nb_o && abs(Float64(ek_o[idx_h + 1]) - Float64(ek_o[idx_h])) <= deg_tol_eV
                    s_hi -= 1
                else
                    break
                end
            end
            if s_lo <= s_hi
                sh_old_rng[ik] = (s_lo - off_o):(s_hi - off_o)
                sh_new_rng[ik] = (s_lo - lo_g + 1):(s_hi - lo_g + 1)
                add_new_idx[ik] = vcat(collect(1:(s_lo - lo_g)), collect((s_hi - lo_g + 2):W))
            else
                sh_old_rng[ik] = 1:0; sh_new_rng[ik] = 1:0; add_new_idx[ik] = collect(1:W)
            end
        end
    end

    # Compute verified unitary rotation R_rot[ik] once per unique re-solved k-point (parallel!)
    rot_s = @elapsed begin
        need_rot_irr = Int[ik for ik in 1:nk if status[ik] != :unchanged && !isempty(sh_new_rng[ik]) && !haskey(trs_partner_of, ik)]
        kmesh_mod.foreach_k(length(need_rot_irr)) do pos, _
            ik = need_rot_irr[pos]
            R, _ = _compute_verified_rotation(
                bloch_sparse_fn, S_R, view(ks, :, ik),
                @view(C_old[ik][:, sh_old_rng[ik]]),
                @view(C_new_sliced[ik][:, sh_new_rng[ik]]);
                rot_tol=rot_tol,
            )
            if !isnothing(R)
                R_rot[ik] = R
                status[ik] = :rotated
            end
        end
        # Propagate verified TRS partner rotations: C(-k) = conj(C(k)) => R(-k) = conj(R(k))!
        for (ik, owner) in trs_partner_of
            status[ik] == :unchanged && continue
            if status[owner] == :rotated && !isnothing(R_rot[owner]) && sh_new_rng[ik] == sh_new_rng[owner]
                R_rot[ik] = conj.(R_rot[owner])
                status[ik] = :rotated
            end
        end
    end

    # Map k -> -k for TRS edge folding (real S_R + C(-k) == conj(C(k)))
    can_trs_edges = use_trs_edges && symR && !isempty(trs_partner_of) &&
                    all(v -> v isa SparseMatrixCSC{Float64,Int}, values(S_R))
    neg_k = zeros(Int, nk)
    if can_trs_edges
        kkey_m(kv) = (mod(round(Int, kv[1] * mesh[1]), mesh[1]),
                      mod(round(Int, kv[2] * mesh[2]), mesh[2]),
                      mod(round(Int, kv[3] * mesh[3]), mesh[3]))
        kmap = Dict(kkey_m(ks[:, i]) => i for i in 1:nk)
        for i in 1:nk
            neg_k[i] = get(kmap, kkey_m(-ks[:, i]), 0)
        end
        can_trs_edges = all(>(0), neg_k)
    end

    # Build unique undirected edge tasks (folding TRS partner edges too!)
    tasks = Tuple{Int,Int,Int,Int,Int,Int,Int,Int}[] # (ik, j, jk, oj, tik, tj, tjk, toj)
    claimed = falses(nk, nn)
    n_trs_folded = 0
    for ik in 1:nk, j in 1:nn
        claimed[ik, j] && continue
        jk = jk_mat[ik, j]; oj = opp[j]
        claimed[ik, j] = true
        oj > 0 && (claimed[jk, oj] = true)
        tik = 0; tj = 0; tjk = 0; toj = 0
        if can_trs_edges && oj > 0
            # Edge (-k_i, -b) connects neg_k[ik] -> neg_k[jk] along opp[j]!
            nik = neg_k[ik]; njk = neg_k[jk]; nj = oj; noj = j
            if !claimed[nik, nj] && jk_mat[nik, nj] == njk
                claimed[nik, nj] = true; claimed[njk, noj] = true
                tik = nik; tj = nj; tjk = njk; toj = noj
                n_trs_folded += 1
            end
        end
        push!(tasks, (ik, j, jk, oj, tik, tj, tjk, toj))
    end

    ph_b_list = [kmesh_mod._phase_b_vec(b_vectors[j], orbital_positions) for j in 1:nn]
    ov_mat = Matrix{Matrix{ComplexF64}}(undef, nk, nn)
    edge_kind = zeros(Int, length(tasks)) # 1=direct_slice, 2=rotated_block, 3=full_recompute

    edge_s = @elapsed kmesh_mod.foreach_k(length(tasks)) do t, _
        ik, j, jk, oj, tik, tj, tjk, toj = tasks[t]
        si = status[ik]; sj = status[jk]
        bv = b_vectors[j]; ph = ph_b_list[j]
        M = if si == :unchanged && sj == :unchanged
            edge_kind[t] = 1
            Matrix{ComplexF64}(@view(K_old[ik].neighbors[j].overlap[sh_old_rng[ik], sh_old_rng[jk]]))
        elseif (si == :unchanged || si == :rotated) && (sj == :unchanged || sj == :rotated)
            edge_kind[t] = 2
            M_out = Matrix{ComplexF64}(undef, W, W)
            # 1. Shared block via exact BLAS GEMM rotation of cached M_old block
            M_sh = Matrix{ComplexF64}(@view(K_old[ik].neighbors[j].overlap[sh_old_rng[ik], sh_old_rng[jk]]))
            if si == :rotated && !isnothing(R_rot[ik]); M_sh = R_rot[ik]' * M_sh; end
            if sj == :rotated && !isnothing(R_rot[jk]); M_sh = M_sh * R_rot[jk]; end
            @views M_out[sh_new_rng[ik], sh_new_rng[jk]] .= M_sh
            # 2. Only new rows at ik (against all cols of jk)
            ai = add_new_idx[ik]; aj = add_new_idx[jk]
            if !isempty(ai)
                @views M_out[ai, :] .= get_overlap_rect(
                    kmesh_mod, C_new_sliced[ik][:, ai], C_new_sliced[jk],
                    S_R, view(ks, :, ik), rlat, orbital_positions, bv; symR=symR, ph_b=ph)
            end
            # 3. Only new cols at jk (against shared rows of ik)
            if !isempty(aj) && !isempty(sh_new_rng[ik])
                @views M_out[sh_new_rng[ik], aj] .= get_overlap_rect(
                    kmesh_mod, C_new_sliced[ik][:, sh_new_rng[ik]], C_new_sliced[jk][:, aj],
                    S_R, view(ks, :, ik), rlat, orbital_positions, bv; symR=symR, ph_b=ph)
            end
            M_out
        else
            edge_kind[t] = 3
            get_overlap_rect(
                kmesh_mod, C_new_sliced[ik], C_new_sliced[jk],
                S_R, view(ks, :, ik), rlat, orbital_positions, bv; symR=symR, ph_b=ph)
        end
        ov_mat[ik, j] = M
        if oj > 0 && !(ik == jk && j == oj)
            ov_mat[jk, oj] = Matrix{ComplexF64}(M')
        end
        if tik > 0
            Mc = conj.(M)
            ov_mat[tik, tj] = Mc
            if toj > 0 && !(tik == tjk && tj == toj)
                ov_mat[tjk, toj] = Matrix{ComplexF64}(Mc')
            end
        end
    end

    K_new = kmesh_mod.KPoints(undef, nk)
    for ik in 1:nk
        nbrs = kmesh_mod.Neighbors(undef, nn)
        for j in 1:nn
            nbrs[j] = kmesh_mod.Neighbor(jk_mat[ik, j], b_vectors[j], weights[j], ov_mat[ik, j])
        end
        K_new[ik] = kmesh_mod.KPoint(ik, nn, nbrs)
    end
    stats = (;
        n_tasks=length(tasks), n_edges_trs_folded=n_trs_folded,
        n_direct_slice=count(==(1), edge_kind),
        n_rotated_block=count(==(2), edge_kind),
        n_full_recompute=count(==(3), edge_kind),
        n_k_unchanged=count(==(:unchanged), status),
        n_k_rotated=count(==(:rotated), status),
        n_k_recompute=count(==(:recompute), status),
        rot_s=round(rot_s; digits=2), edge_s=round(edge_s; digits=2),
        total_s=round(time() - t_tot0; digits=2),
    )
    return (; K=K_new, stats)
end

end # module IncrementalOverlap
