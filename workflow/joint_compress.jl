module JointCompress

using LinearAlgebra
using HDF5
using JSON

export block_inertia_screen, block_window_bounds, collect_candidate_dirs,
       joint_compress_search, save_compressed_delivery, load_compressed_delivery

"""Task 149: Exact block Schur-complement inertia counting for deleting an orthonormal r-column
block `B` (nw × r) from Hermitian `H = U * Diagonal(evals) * U'`.
Returns `(; ok, n_less, min_pole_dist, min_sv_G)` where `ok=true` guarantees
`N_{T'HT}(< x) == n_less` via `N_H(< x) - n_-(G_B(x))` with `G_B(x) = B'(H - xI)^{-1}B`.
Returns `ok=false` near poles or near-singular `G_B(x)` so the caller falls back to direct eigensolve."""
function block_inertia_screen(
    evals::AbstractVector{<:Real},
    BU::AbstractMatrix{ComplexF64},
    x::Real;
    tol_pole::Float64=1e-5,
    tol_sv::Float64=1e-6,
)
    r, nw = size(BU)
    nH = 0
    min_d = Inf
    @inbounds for i in 1:nw
        d = Float64(evals[i]) - Float64(x)
        ad = abs(d)
        ad < min_d && (min_d = ad)
        d < 0.0 && (nH += 1)
    end
    min_d < tol_pole && return (; ok=false, n_less=nH, min_pole_dist=min_d, min_sv_G=0.0)
    G = zeros(ComplexF64, r, r)
    @inbounds for i in 1:nw
        invd = 1.0 / (Float64(evals[i]) - Float64(x))
        for c in 1:r
            vc = conj(BU[c, i]) * invd
            for a in 1:r
                G[a, c] += BU[a, i] * vc
            end
        end
    end
    Gh = Hermitian(0.5 .* (G .+ G'))
    evG = eigvals(Gh)
    min_sv = minimum(abs, evG)
    min_sv < tol_sv && return (; ok=false, n_less=nH, min_pole_dist=min_d, min_sv_G=min_sv)
    n_neg = count(<(0.0), evG)
    return (; ok=true, n_less=nH - n_neg, min_pole_dist=min_d, min_sv_G=min_sv)
end

"""Check necessary EdgeMatch-consistent buffer count bounds at one k-point using block inertia.
`n_ref_in` is the AO target count in `[wlo, whi]`. With outer buffer `edge_tol` (15 meV) and
inner buffer `max_in` (50 meV), a compressed model with zero defects MUST have at least
`n_ref_core` states inside `[wlo - edge_tol, whi + edge_tol]` and at most `n_ref_in + n_ref_buf`
states inside `[wlo + edge_tol, whi - edge_tol]`. Returns `false` ONLY when violation is certain."""
function block_window_bounds(
    evals::AbstractVector{<:Real},
    BU::AbstractMatrix{ComplexF64},
    ao_full::AbstractVector{<:Real},
    win::Tuple{Float64,Float64};
    edge_tol::Float64=0.015,
    max_in::Float64=0.050,
)
    wlo, whi = win
    n_ao_in = count(e -> wlo <= e <= whi, ao_full)
    n_ao_deep = count(e -> (wlo + edge_tol) <= e <= (whi - edge_tol), ao_full)
    n_ao_ext = count(e -> (wlo - edge_tol) <= e <= (whi + edge_tol), ao_full)
    c_lo_out = block_inertia_screen(evals, BU, wlo - edge_tol)
    c_hi_out = block_inertia_screen(evals, BU, whi + edge_tol)
    if c_lo_out.ok && c_hi_out.ok
        n_comp_ext = c_hi_out.n_less - c_lo_out.n_less
        # Every deep AO state inside [wlo+edge, whi-edge] must be matched within max_in,
        # and every AO state in [wlo, whi] must match within [wlo-edge, whi+edge]
        n_comp_ext < n_ao_in && return (; pass=false, exact=true, reason="certain_missing")
    end
    c_lo_in = block_inertia_screen(evals, BU, wlo + edge_tol)
    c_hi_in = block_inertia_screen(evals, BU, whi - edge_tol)
    if c_lo_in.ok && c_hi_in.ok
        n_comp_deep = c_hi_in.n_less - c_lo_in.n_less
        # Deep compressed states cannot be explained as boundary crossings -> must match AO in extended window
        n_comp_deep > n_ao_ext && return (; pass=false, exact=true, reason="certain_spurious")
    end
    # Also check strict window count drift > allowed edge buffer
    c_lo = block_inertia_screen(evals, BU, wlo)
    c_hi = block_inertia_screen(evals, BU, whi)
    if c_lo.ok && c_hi.ok
        n_comp_in = c_hi.n_less - c_lo.n_less
        max_edge_slack = max(0, n_ao_ext - n_ao_deep)
        abs(n_comp_in - n_ao_in) > max_edge_slack + 2 && return (; pass=false, exact=true, reason="count_drift")
    end
    return (; pass=true, exact=(c_lo_out.ok && c_hi_out.ok && c_lo_in.ok && c_hi_in.ok), reason="ok")
end

"""Precompute dense Hermitian matrices and eigendecompositions of `deliv` at `ks`."""
function _precompute_H_eigs(deliv, ks::AbstractVector{<:AbstractVector{<:Real}}, SC)
    nk = length(ks); nw = deliv.nw
    Hs = Vector{Matrix{ComplexF64}}(undef, nk)
    evals = Vector{Vector{Float64}}(undef, nk)
    evecs = Vector{Matrix{ComplexF64}}(undef, nk)
    if deliv.mode == :factored
        pre = SC.precompute_kpoint_terms(deliv.op, ks)
        Hk_all = copy(pre.H0_k)
        for (ax, Fka) in pre.F_k
            deliv.alphas[ax] == 0.0 && continue
            @inbounds for ik in 1:nk
                w = SC._axis_weight(ax, ik, pre.s_axes, deliv.alphas, deliv.beta)
                w == 0.0 && continue
                LinearAlgebra.axpy!(w, @view(Fka[:, ik]), @view(Hk_all[:, ik]))
            end
        end
        for ik in 1:nk
            H = Matrix{ComplexF64}(reshape(@view(Hk_all[:, ik]), nw, nw))
            H .= 0.5 .* (H .+ H')
            F = eigen(Hermitian(H))
            Hs[ik] = H; evals[ik] = F.values; evecs[ik] = F.vectors
        end
    else
        hr = deliv.hr
        K = reduce(hcat, [Float64.(k) for k in ks])
        phases = cis.((2.0 * Float64(pi)) .* (hr.R_mat * K))
        Hk_all = hr.H0_flat * phases
        for ik in 1:nk
            H = Matrix{ComplexF64}(reshape(@view(Hk_all[:, ik]), nw, nw))
            H .= 0.5 .* (H .+ H')
            F = eigen(Hermitian(H))
            Hs[ik] = H; evals[ik] = F.values; evecs[ik] = F.vectors
        end
    end
    return Hs, evals, evecs
end

"""Collect low-contribution candidate deletion directions from `:above`, `:below`, and `:all`
projector spectra on training k-points, deduplicated by principal angle (`cos_thr`)."""
function collect_candidate_dirs(
    evals::Vector{Vector{Float64}},
    evecs::Vector{Matrix{ComplexF64}},
    win::Tuple{Float64,Float64};
    n_each::Int=12,
    pad::Float64=0.10,
    cos_thr::Float64=0.985,
)
    nw = length(evals[1]); nk = length(evals)
    wlo, whi = win
    A_win = zeros(ComplexF64, nw, nw)
    A_bel = zeros(ComplexF64, nw, nw)
    A_abv = zeros(ComplexF64, nw, nw)
    for ik in 1:nk
        ev = evals[ik]; U = evecs[ik]
        iw = findall(e -> (wlo - pad) <= e <= (whi + pad), ev)
        ib = findall(e -> e < (wlo - pad), ev)
        ia = findall(e -> e > (whi + pad), ev)
        !isempty(iw) && (Uw = U[:, iw]; A_win .+= Uw * Uw')
        !isempty(ib) && (Ub = U[:, ib]; A_bel .+= Ub * Ub')
        !isempty(ia) && (Ua = U[:, ia]; A_abv .+= Ua * Ua')
    end
    A_win ./= max(1, nk); A_bel ./= max(1, nk); A_abv ./= max(1, nk)
    cands = Vector{NamedTuple{(:vec, :mode, :idx, :win_wt, :bel_wt, :abv_wt),Tuple{Vector{ComplexF64},Symbol,Int,Float64,Float64,Float64}}}()
    function _add_vec!(v::Vector{ComplexF64}, mode::Symbol, idx::Int)
        nv = norm(v); nv < 1e-12 && return
        vn = v ./ nv
        for c in cands
            abs(dot(c.vec, vn)) >= cos_thr && return
        end
        ww = real(dot(vn, A_win * vn))
        bw = real(dot(vn, A_bel * vn))
        aw = real(dot(vn, A_abv * vn))
        push!(cands, (; vec=vn, mode, idx, win_wt=ww, bel_wt=bw, abv_wt=aw))
    end
    # 1. Exact pure above-window eigenvectors (largest A_abv weight first, matching FixedBasisCompress :above)
    Fab0 = eigen(Hermitian(0.5 .* (A_abv .+ A_abv')))
    ord_ab = sortperm(Fab0.values; rev=true)
    for i in 1:min(n_each, nw); _add_vec!(Vector{ComplexF64}(Fab0.vectors[:, ord_ab[i]]), :above, i); end
    # 2. Exact pure below-window eigenvectors (largest A_bel weight first)
    Fbl0 = eigen(Hermitian(0.5 .* (A_bel .+ A_bel')))
    ord_bl = sortperm(Fbl0.values; rev=true)
    for i in 1:min(n_each, nw); _add_vec!(Vector{ComplexF64}(Fbl0.vectors[:, ord_bl[i]]), :below, i); end
    # 3. General low-window directions (can mix below+above -> prime joint-2-col pair candidates!)
    Fal = eigen(Hermitian(0.5 .* (A_win .+ A_win')))
    for i in 1:min(n_each, nw); _add_vec!(Vector{ComplexF64}(Fal.vectors[:, i]), :all, i); end
    return cands
end

"""Orthonormal basis `T` (nw × (nw - r)) of the orthogonal complement of `B` (nw × r)."""
function _orth_complement(B::AbstractMatrix{ComplexF64})
    nw, r = size(B)
    r == 0 && return Matrix{ComplexF64}(I, nw, nw)
    F = svd(B; full=true)
    return Matrix{ComplexF64}(F.U[:, (r + 1):nw])
end

"""Evaluate compressed `T' H(k) T` on training points with EdgeMatch.score_reference."""
function _score_T_on_Hs(
    T::Matrix{ComplexF64},
    Hs::Vector{Matrix{ComplexF64}},
    ref_win::Vector{Vector{Float64}},
    ref_full::Vector{Vector{Float64}},
    win::Tuple{Float64,Float64},
    ef::Float64,
    EM;
    tol_meV::Float64=10.0,
)
    nk = length(Hs)
    m_all = Vector{Vector{Float64}}(undef, nk)
    for ik in 1:nk
        Ht = T' * Hs[ik] * T
        m_all[ik] = eigvals(Hermitian(0.5 .* (Ht .+ Ht')))
    end
    em = EM.score_reference(Dict("window"=>Float64[win[1], win[2]], "true_ef"=>ef, "ef"=>ef, "ref_full"=>ref_full), m_all)
    sp = Int(em["true_spurious"]); ms = Int(em["true_missing"])
    near_def = Int(em["near_ef_spurious"]) + Int(em["near_ef_missing"])
    rms = Float64(em["rms_meV"])
    pass = (sp == 0 && ms == 0 && rms <= tol_meV)
    return (; pass, sp, ms, near_def, rms, em)
end

"""Task 149: Compare three fixed-T compression paths on the SAME training set & EdgeMatch scorer:
- Path A (`:greedy`): single-column greedy deletion (reproducing T139)
- Path B (`:beam`): keep up to `beam_width` distinct feasible (nw-1) subspaces, test 2nd column
- Path C (`:joint2`): direct 2-column joint deletion (nw -> nw-2) using exact 2x2 block Schur-complement
  inertia pre-screening, NOT requiring either single column to pass individually!"""
function joint_compress_search(
    deliv,
    train_ks::AbstractVector{<:AbstractVector{<:Real}},
    train_ref_full::Vector{Vector{Float64}},
    win::Tuple{Float64,Float64},
    SC,
    EM;
    ef::Float64=0.5 * (win[1] + win[2]),
    tol_meV::Float64=10.0,
    n_each::Int=14,
    beam_width::Int=6,
    max_joint_evals::Int=40,
)
    t0 = time()
    Hs, evals, evecs = _precompute_H_eigs(deliv, train_ks, SC)
    nk = length(Hs); nw = deliv.nw
    wlo, whi = win
    ref_win = [filter(e -> wlo <= e <= whi, r) for r in train_ref_full]
    cands = collect_candidate_dirs(evals, evecs, win; n_each=n_each)
    nc = length(cands)
    # Precompute c_a' * U_k (nc × nw) at each k-point for O(r^2 * nw) block inertia screening!
    Cmat = reduce(hcat, [c.vec for c in cands]) # nw × nc
    CU = [Matrix{ComplexF64}(Cmat' * evecs[ik]) for ik in 1:nk] # each nc × nw

    n_full_eig = 0
    # --- Single-column scan (Path A + Path B seeds) ---
    singles = Any[]
    n_1_screened = 0
    for a in 1:nc
        screen_ok = true
        for ik in 1:nk
            BU = reshape(CU[ik][a, :], 1, nw)
            bd = block_window_bounds(evals[ik], BU, train_ref_full[ik], win)
            if !bd.pass
                screen_ok = false; break
            end
        end
        if screen_ok
            n_1_screened += 1
            T1 = _orth_complement(reshape(cands[a].vec, nw, 1))
            sc = _score_T_on_Hs(T1, Hs, ref_win, train_ref_full, win, ef, EM; tol_meV=tol_meV)
            n_full_eig += 1
            push!(singles, (; idx=a, mode=cands[a].mode, win_wt=cands[a].win_wt,
                              sp=sc.sp, ms=sc.ms, rms=sc.rms, pass=sc.pass, T=T1, B=reshape(cands[a].vec, nw, 1)))
        end
    end
    sort!(singles; by=x -> (x.pass ? 0 : 1, x.sp + x.ms, x.rms))
    pass_1 = filter(x -> x.pass, singles)
    if length(pass_1) > 1
        ks_bz = [[mod(0.6180339887 * i + 0.11, 1.0), mod(0.7548776662 * i + 0.23, 1.0), mod(0.5698402910 * i + 0.37, 1.0)] for i in 1:48]
        Hs_bz, ev_bz, _ = _precompute_H_eigs(deliv, ks_bz, SC)
        ref_bz = Dict("window"=>Float64[wlo, whi], "true_ef"=>ef, "ef"=>ef, "ref_full"=>ev_bz)
        rp1 = Any[]
        for r in pass_1
            ev_sub = [Float64.(eigvals(Hermitian(0.5 .* (r.T' * Hs_bz[i] * r.T .+ (r.T' * Hs_bz[i] * r.T)')))) for i in 1:length(Hs_bz)]
            em_m = EM.score_reference(ref_bz, ev_sub)
            push!(rp1, merge(r, (; mother_disagree=Int(em_m["true_spurious"]) + Int(em_m["true_missing"]), mother_rms=Float64(em_m["rms_meV"]))))
        end
        sort!(rp1; by=x -> (x.mother_disagree, x.mother_rms, x.rms))
        pass_1 = rp1
    end

    # --- Path B: Multi-beam 2nd step from up to `beam_width` distinct feasible (nw-1) subspaces ---
    beam_results = Any[]
    for seed in pass_1[1:min(beam_width, length(pass_1))]
        # Try pairing with remaining candidates orthogonalized against seed
        best_b = nothing
        for b in 1:nc
            b == seed.idx && continue
            B2 = hcat(cands[seed.idx].vec, cands[b].vec)
            F2 = qr(B2)
            abs(F2.R[2, 2]) < 0.15 && continue
            Q2 = Matrix{ComplexF64}(F2.Q)[:, 1:2]
            ok_scr = true
            for ik in 1:nk
                BU = Q2' * evecs[ik]
                if !block_window_bounds(evals[ik], BU, train_ref_full[ik], win).pass
                    ok_scr = false; break
                end
            end
            !ok_scr && continue
            T2 = _orth_complement(Q2)
            sc = _score_T_on_Hs(T2, Hs, ref_win, train_ref_full, win, ef, EM; tol_meV=tol_meV)
            n_full_eig += 1
            rec = (; pair=(seed.idx, b), modes=(cands[seed.idx].mode, cands[b].mode),
                     sp=sc.sp, ms=sc.ms, rms=sc.rms, pass=sc.pass, T=T2, B=Q2)
            push!(beam_results, rec)
            if isnothing(best_b) || (rec.sp + rec.ms, rec.rms) < (best_b.sp + best_b.ms, best_b.rms)
                best_b = rec
            end
            length(beam_results) >= max_joint_evals && break
        end
        length(beam_results) >= max_joint_evals && break
    end
    sort!(beam_results; by=x -> (x.pass ? 0 : 1, x.sp + x.ms, x.rms))

    # --- Path C: Direct 2-column joint deletion (259 -> 257), allowing BOTH single cols to fail! ---
    pass_1_set = Set(x.idx for x in pass_1)
    pair_pool = Any[]
    n_pairs_total = 0
    n_pairs_screened_pass = 0
    for a in 1:(nc - 1), b in (a + 1):nc
        n_pairs_total += 1
        # Prioritize pairs with low combined window weight OR opposite-side/all coupling!
        w_sum = cands[a].win_wt + cands[b].win_wt
        both_fail_single = !(a in pass_1_set) && !(b in pass_1_set)
        side_comp = (cands[a].mode == :above && cands[b].mode == :below) ||
                    (cands[a].mode == :below && cands[b].mode == :above) ||
                    (cands[a].mode == :all && cands[b].mode == :all)
        push!(pair_pool, (; a, b, score=(w_sum - (side_comp ? 0.02 : 0.0)), both_fail_single, side_comp))
    end
    p_bfs = sort!(filter(x -> x.both_fail_single, pair_pool); by=x -> x.score)
    p_oth = sort!(filter(x -> !x.both_fail_single, pair_pool); by=x -> x.score)
    pair_pool = Any[]
    for i in 1:max(length(p_bfs), length(p_oth))
        i <= length(p_oth) && push!(pair_pool, p_oth[i])
        i <= length(p_bfs) && push!(pair_pool, p_bfs[i])
    end
    joint_results = Any[]
    n_joint_evals = 0
    for pr in pair_pool
        n_joint_evals >= max_joint_evals && break
        B2 = hcat(cands[pr.a].vec, cands[pr.b].vec)
        F2 = qr(B2)
        abs(F2.R[2, 2]) < 0.15 && continue
        Q2 = Matrix{ComplexF64}(F2.Q)[:, 1:2]
        ok_scr = true
        for ik in 1:nk
            BU = Q2' * evecs[ik]
            if !block_window_bounds(evals[ik], BU, train_ref_full[ik], win).pass
                ok_scr = false; break
            end
        end
        !ok_scr && continue
        n_pairs_screened_pass += 1
        T2 = _orth_complement(Q2)
        sc = _score_T_on_Hs(T2, Hs, ref_win, train_ref_full, win, ef, EM; tol_meV=tol_meV)
        n_full_eig += 1; n_joint_evals += 1
        push!(joint_results, (; pair=(pr.a, pr.b), modes=(cands[pr.a].mode, cands[pr.b].mode),
                                both_fail_single=pr.both_fail_single, side_comp=pr.side_comp,
                                sp=sc.sp, ms=sc.ms, rms=sc.rms, pass=sc.pass, T=T2, B=Q2))
    end
    sort!(joint_results; by=x -> (x.pass ? 0 : 1, x.sp + x.ms, x.rms))
    elapsed_s = round(time() - t0; digits=2)
    return (; nw_parent=nw, n_cands=nc, n_1_screened, n_pairs_total, n_pairs_screened_pass,
              n_full_eig, elapsed_s, singles, pass_1, beam_results, joint_results)
end

"""Task 148: Save a fixed-T compressed delivered operator to an independent subdirectory
`out_dir` containing `compressed_delivery_manifest.json` and `compressed_factors.h5`.
Reloading via `load_compressed_delivery(out_dir)` directly constructs a `nw_sub × nw_sub`
factored operator with zero dependence on the parent model directory."""
function save_compressed_delivery(
    out_dir::AbstractString,
    deliv_sub,
    T::AbstractMatrix{ComplexF64};
    parent_dir::AbstractString="",
    meta::AbstractDict=Dict{String,Any}(),
)
    mkpath(out_dir)
    h5_name = "compressed_factors.h5"
    h5_path = joinpath(out_dir, h5_name)
    op = deliv_sub.op
    nw_sub = Int(deliv_sub.nw)
    axes_list = sort(collect(keys(op.F_axes)))
    h5open(h5_path, "w") do f
        write(f, "H0_flat_re", real.(op.H0_flat))
        write(f, "H0_flat_im", imag.(op.H0_flat))
        write(f, "R_mat", Matrix{Float64}(op.R_mat))
        write(f, "T_re", real.(Matrix{ComplexF64}(T)))
        write(f, "T_im", imag.(Matrix{ComplexF64}(T)))
        for ax in axes_list
            Fa = op.F_axes[ax]
            write(f, "F_ax$(ax)_re", real.(Fa))
            write(f, "F_ax$(ax)_im", imag.(Fa))
            ridx = hasproperty(op, :F_ridx) ? Int.(op.F_ridx[ax]) : collect(1:op.nR)
            write(f, "F_ridx_$(ax)", ridx)
        end
    end
    man = Dict{String,Any}(
        "format" => "compressed_factored_v1",
        "applied" => true,
        "exported_hr" => false,
        "compressed" => true,
        "nw" => nw_sub,
        "parent_nw" => size(T, 1),
        "nR" => Int(op.nR),
        "alphas" => Float64[deliv_sub.alphas[1], deliv_sub.alphas[2], deliv_sub.alphas[3]],
        "beta" => Float64(deliv_sub.beta),
        "axis_L" => Dict(string(k) => Int(v) for (k, v) in op.axis_L),
        "axes" => axes_list,
        "factors_h5" => h5_name,
        "parent_dir" => String(parent_dir),
    )
    for (k, v) in meta
        man[String(k)] = v
    end
    man_path = joinpath(out_dir, "compressed_delivery_manifest.json")
    open(io -> JSON.print(io, man, 2), man_path, "w")
    return (; out_dir=String(out_dir), manifest_path=man_path, h5_path, nw=nw_sub)
end

"""Task 148: Reload a standalone compressed delivered operator directly at `nw_sub × nw_sub`."""
function load_compressed_delivery(sub_dir::AbstractString, SDIO)
    man_path = joinpath(sub_dir, "compressed_delivery_manifest.json")
    isfile(man_path) || error("Missing compressed_delivery_manifest.json in $(sub_dir)")
    man = JSON.parsefile(man_path)
    h5_path = joinpath(sub_dir, String(get(man, "factors_h5", "compressed_factors.h5")))
    nw = Int(man["nw"]); nR = Int(man["nR"])
    axes_list = Int.(man["axes"])
    axis_L = Dict{Int,Int}(parse(Int, String(k)) => Int(v) for (k, v) in man["axis_L"])
    H0_flat, R_mat, F_axes, F_ridx = h5open(h5_path, "r") do f
        h0 = ComplexF64.(read(f, "H0_flat_re"), read(f, "H0_flat_im"))
        rm = Matrix{Float64}(read(f, "R_mat"))
        fa = Dict{Int,Matrix{ComplexF64}}()
        fr = Dict{Int,Vector{Int}}()
        for ax in axes_list
            fa[ax] = ComplexF64.(read(f, "F_ax$(ax)_re"), read(f, "F_ax$(ax)_im"))
            fr[ax] = Int.(read(f, "F_ridx_$(ax)"))
        end
        (h0, rm, fa, fr)
    end
    pairs_kept = Dict{Int,Int}(ax => length(F_ridx[ax]) for ax in axes_list)
    pairs_total = copy(pairs_kept)
    op = (; nw, nR, R_mat, H0_flat, F_axes, F_ridx, axis_L, pairs_kept, pairs_total)
    av = Float64.(man["alphas"])
    alphas = (av[1], av[2], av[3])
    beta = Float64(get(man, "beta", 0.0))
    return SDIO.DeliveredOperator(:factored, nw, op, alphas, beta, nothing, man, String(sub_dir))
end

end # module JointCompress
