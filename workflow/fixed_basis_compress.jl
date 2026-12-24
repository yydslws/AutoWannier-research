"""
  FixedBasisCompress
Tasks 138–140 fixed-basis compression, smooth neighbor-subspace pruning, and risk-probe selection:
- Task 139: Fixed k-independent column-orthonormal compression `H_m(k) = T' H_delivered(k) T`
 preserving exact `alphas`, `beta`, Fourier R-indices, and zero-recompute identity;
 Weinstein/cofactor single-column screening; below/above/mixed block deletion.
- Task 140: Synchronous neighbor-subspace smoothing in the free complement with strict frozen-rank
 feasibility check and polar alignment to mother smooth gauge across periodic edges.
- Task 138: High-information + uniform-coverage off-grid risk probe selector comparing competing
 models (`H0`, `D`, candidates) without touching any known/hardcoded coordinates.
"""
module FixedBasisCompress
using LinearAlgebra
_safe_svd(A; full::Bool=false) = try svd(A; full=full) catch; svd(A; full=full, alg=LinearAlgebra.QRIteration()) end
export compress_factored_operator, compress_delivered_operator,
   weinstein_cofactor_val, weinstein_single_col_screen,
   rank_fixed_basis_directions, match_1to1_window,
   greedy_fixed_basis_compress, smooth_neighbor_subspace_prune,
   select_high_info_probes
"""Exact 1-to-1 greedy-sorted matched window evaluation preventing sp/ms cancellation."""
function match_1to1_window(ref_e::AbstractVector{<:Real}, mod_e::AbstractVector{<:Real},
                           win::Tuple{Real,Real}; tol_eV::Float64=0.05,
                           ef::Union{Nothing,Real}=nothing, near_hw::Float64=0.05)
  wlo, whi = Float64(win[1]), Float64(win[2])
  r_all = sort(Float64.(ref_e)); m_all = sort(Float64.(mod_e))
  # Restrict to buffered band [wlo - tol_eV, whi + tol_eV] for O(k^2) exact 1D optimal matching
  r_sub = Float64[x for x in r_all if (wlo - tol_eV) <= x <= (whi + tol_eV)]
  m_sub = Float64[x for x in m_all if (wlo - tol_eV) <= x <= (whi + tol_eV)]
  nr, nm = length(r_sub), length(m_sub)
  # Exact DP maximizing (n_matched, -sum_abs_err) with monotonic 1D assignment (optimal for |a-b|!)
  dp_c = zeros(Int, nr + 1, nm + 1)
  dp_e = zeros(Float64, nr + 1, nm + 1)
  tr = zeros(Int8, nr + 1, nm + 1) # 1=skip r, 2=skip m, 3=match
  for i in 1:nr, j in 1:nm
    # Option 1: skip r_sub[i]
    bc, be, bt = dp_c[i, j + 1], dp_e[i, j + 1], Int8(1)
    # Option 2: skip m_sub[j]
    if dp_c[i + 1, j] > bc || (dp_c[i + 1, j] == bc && dp_e[i + 1, j] < be)
      bc, be, bt = dp_c[i + 1, j], dp_e[i + 1, j], Int8(2)
    end
    # Option 3: match (i, j) if within tol_eV
    d = abs(r_sub[i] - m_sub[j])
    if d <= tol_eV
      mc, me = dp_c[i, j] + 1, dp_e[i, j] + d
      if mc > bc || (mc == bc && me < be)
        bc, be, bt = mc, me, Int8(3)
      end
    end
    dp_c[i + 1, j + 1] = bc; dp_e[i + 1, j + 1] = be; tr[i + 1, j + 1] = bt
  end
  used_r = falses(nr); used_m = falses(nm); errs = Float64[]
  i, j = nr, nm
  while i > 0 && j > 0
    t = tr[i + 1, j + 1]
    if t == 3
      used_r[i] = true; used_m[j] = true
      if wlo <= r_sub[i] <= whi
        push!(errs, abs(r_sub[i] - m_sub[j]) * 1000.0)
      end
      i -= 1; j -= 1
    elseif t == 1
      i -= 1
    else
      j -= 1
    end
  end
  ms = 0; near_ms = 0; sp = 0; near_sp = 0
  for ii in 1:nr
    if (wlo <= r_sub[ii] <= whi) && !used_r[ii]
      ms += 1; (!isnothing(ef) && abs(r_sub[ii] - Float64(ef)) <= near_hw) && (near_ms += 1)
    end
  end
  for jj in 1:nm
    if (wlo <= m_sub[jj] <= whi) && !used_m[jj]
      sp += 1; (!isnothing(ef) && abs(m_sub[jj] - Float64(ef)) <= near_hw) && (near_sp += 1)
    end
  end
  rms = isempty(errs) ? 0.0 : sqrt(sum(abs2, errs) / length(errs))
  maxe = isempty(errs) ? 0.0 : maximum(errs)
  return (; sp, ms, near_sp, near_ms, rms_meV=rms, max_meV=maxe, n_matched=length(errs), n_ref=count(x -> wlo <= x <= whi, r_sub))
end
"""Task 139: Compress a factored shifted operator `op` by a k-independent column-orthonormal matrix
`T` (nw x m, T' T = I_m): `H0(R) -> T' H0(R) T` and `F_a(R) -> T' F_a(R) T`."""
function compress_factored_operator(op::NamedTuple, T::AbstractMatrix{<:Number})
  nw = op.nw
  Tc = Matrix{ComplexF64}(T)
  size(Tc, 1) == nw || throw(ArgumentError("T rows $(size(Tc,1)) != op.nw $nw"))
  m = size(Tc, 2)
  Td = Matrix{ComplexF64}(Tc')
  function _compress_flat(flat::Matrix{ComplexF64})
    ncols = size(flat, 2)
    out = Matrix{ComplexF64}(undef, m * m, ncols)
    tmp = Matrix{ComplexF64}(undef, m, nw)
    blk = Matrix{ComplexF64}(undef, m, m)
    @inbounds for r in 1:ncols
      M = reshape(@view(flat[:, r]), nw, nw)
      mul!(tmp, Td, M)
      mul!(blk, tmp, Tc)
      out[:, r] .= vec(blk)
    end
    return out
  end
  H0_c = _compress_flat(op.H0_flat)
  F_c = Dict{Int,Matrix{ComplexF64}}()
  for (ax, Fa) in op.F_axes
    F_c[ax] = _compress_flat(Fa)
  end
  return (; nw=m, nR=op.nR, R_mat=copy(op.R_mat), H0_flat=H0_c, F_axes=F_c,
       F_ridx=deepcopy(op.F_ridx), axis_L=deepcopy(op.axis_L),
       pairs_kept=op.pairs_kept, pairs_total=op.pairs_total)
end
"""Compress a `DeliveredOperator` (:factored or :hr) by k-independent `T` (nw x m)."""
function compress_delivered_operator(deliv, T::AbstractMatrix{<:Number})
  Tc = Matrix{ComplexF64}(T)
  m = size(Tc, 2)
  if deliv.mode == :factored
    op_c = compress_factored_operator(deliv.op, Tc)
    return typeof(deliv)(:factored, m, op_c, deliv.alphas, deliv.beta, nothing,
              merge(deliv.manifest, Dict{String,Any}("compressed_from_nw"=>deliv.nw, "nw"=>m)),
              deliv.model_dir)
  else
    hr = deliv.hr
    nw = hr.nw; Td = Matrix{ComplexF64}(Tc')
    H_c = Matrix{ComplexF64}(undef, m * m, hr.nR)
    tmp = Matrix{ComplexF64}(undef, m, nw); blk = Matrix{ComplexF64}(undef, m, m)
    @inbounds for r in 1:hr.nR
      mul!(tmp, Td, reshape(@view(hr.H_flat[:, r]), nw, nw))
      mul!(blk, tmp, Tc)
      H_c[:, r] .= vec(blk)
    end
    hr_c = (; nw=m, nR=hr.nR, R_mat=copy(hr.R_mat), H_flat=H_c)
    return typeof(deliv)(:hr, m, nothing, deliv.alphas, deliv.beta, hr_c,
              merge(deliv.manifest, Dict{String,Any}("compressed_from_nw"=>deliv.nw, "nw"=>m)),
              deliv.model_dir)
  end
end
"""Task 139 Weinstein / cofactor identity: `f(z) = d' (zI - H)^{-1} d = sum_i |u_i' d|^2 / (z - lam_i)`."""
function weinstein_cofactor_val(evals::AbstractVector{<:Real}, weights::AbstractVector{<:Real}, z::Real)
  s = 0.0
  zf = Float64(z)
  @inbounds for i in eachindex(evals)
    wi = Float64(weights[i])
    wi <= 1e-18 && continue
    dz = zf - Float64(evals[i])
    abs(dz) < 1e-14 && return sign(dz >= 0 ? 1.0 : -1.0) * Inf
    s += wi / dz
  end
  return s
end
"""Screen deleting unit vector `d` from `(evals, evecs)` using the Weinstein identity."""
function weinstein_single_col_screen(evals::AbstractVector{<:Real}, evecs::AbstractMatrix{<:Number},
                  d::AbstractVector{<:Number}, win::Tuple{Real,Real};
                  deg_tol::Float64=1e-9)
  ev = Float64.(evals)
  dn = Vector{ComplexF64}(d); dn ./= max(1e-18, norm(dn))
  w = abs2.(evecs' * dn)
  wlo, whi = Float64(win[1]), Float64(win[2])
  ord = sortperm(ev)
  p_e = Float64[]; p_w = Float64[]
  n_locked_in_win = 0
  for idx in ord
    ei = ev[idx]; wi = w[idx]
    if wi <= 1e-14
      (wlo <= ei <= whi) && (n_locked_in_win += 1)
      continue
    end
    if !isempty(p_e) && abs(ei - p_e[end]) <= deg_tol
      p_w[end] += wi
      (wlo <= ei <= whi) && (n_locked_in_win += 1)
    else
      push!(p_e, ei); push!(p_w, wi)
    end
  end
  n_new_roots_in_win = 0
  n_orig_in_win = count(x -> wlo <= x <= whi, ev)
  for j in 1:(length(p_e) - 1)
    a = p_e[j]; b = p_e[j + 1]
    b < wlo && continue
    a > whi && continue
    fa = a >= wlo ? Inf : weinstein_cofactor_val(p_e, p_w, wlo)
    fb = b <= whi ? -Inf : weinstein_cofactor_val(p_e, p_w, whi)
    if fa >= 0.0 && fb <= 0.0
      n_new_roots_in_win += 1
    end
  end
  n_pred_in_win = n_locked_in_win + n_new_roots_in_win
  w_in_win = sum(w[i] for i in eachindex(ev) if wlo <= ev[i] <= whi; init=0.0)
  w_below = sum(w[i] for i in eachindex(ev) if ev[i] < wlo; init=0.0)
  w_above = sum(w[i] for i in eachindex(ev) if ev[i] > whi; init=0.0)
  return (; n_orig_in_win, n_pred_in_win, delta_in_win=(n_pred_in_win - n_orig_in_win),
       w_in_win, w_below, w_above, mixes_sides=(w_below > 1e-3 && w_above > 1e-3))
end
"""Rank fixed-basis directions in `H_list` by accumulated window-projector weight (:all, :below, :above)."""
function rank_fixed_basis_directions(H_list::AbstractVector{<:AbstractMatrix{<:Number}},
                  win::Tuple{Real,Real};
                  weights::Union{Nothing,AbstractVector{<:Real}}=nothing,
                  win_buf::Float64=0.05, mode::Symbol=:all, deg_tol::Float64=1e-4)
  nw = size(H_list[1], 1)
  P_win = zeros(ComplexF64, nw, nw)
  P_lo = zeros(ComplexF64, nw, nw)
  P_hi = zeros(ComplexF64, nw, nw)
  wlo, whi = Float64(win[1]) - win_buf, Float64(win[2]) + win_buf
  wt_sum = 0.0
  for (ik, Hk) in enumerate(H_list)
    wk = isnothing(weights) ? 1.0 : Float64(weights[ik])
    wt_sum += wk
    F = eigen(Hermitian(0.5 .* (Hk .+ Hk')))
    sel_w = findall(x -> wlo <= x <= whi, F.values)
    sel_l = findall(x -> x < wlo, F.values)
    sel_h = findall(x -> x > whi, F.values)
    !isempty(sel_w) && (Z = F.vectors[:, sel_w]; mul!(P_win, Z, Z', wk, 1.0))
    !isempty(sel_l) && (Z = F.vectors[:, sel_l]; mul!(P_lo, Z, Z', wk, 1.0))
    !isempty(sel_h) && (Z = F.vectors[:, sel_h]; mul!(P_hi, Z, Z', wk, 1.0))
  end
  inv_w = 1.0 / max(1e-18, wt_sum)
  P_win .*= inv_w; P_lo .*= inv_w; P_hi .*= inv_w
  Op = mode == :below ? (P_win .+ 0.5 .* P_hi) : (mode == :above ? (P_win .+ 0.5 .* P_lo) : P_win)
  F = eigen(Hermitian(0.5 .* (Op .+ Op')))
  ev = Float64.(real.(F.values))
  V = Matrix{ComplexF64}(F.vectors)
  blocks = Vector{UnitRange{Int}}()
  i = 1
  while i <= nw
    j = i
    while j < nw && abs(ev[j + 1] - ev[i]) <= deg_tol * max(1.0, abs(ev[i]))
      j += 1
    end
    push!(blocks, i:j)
    i = j + 1
  end
  return (; evals=ev, vecs=V, blocks, P_win, P_lo, P_hi)
end
"""Task 139 greedy fixed-basis compression starting from `I_nw`."""
function greedy_fixed_basis_compress(H_train::AbstractVector{<:AbstractMatrix{<:Number}},
                  ref_train::AbstractVector{<:AbstractVector{<:Real}},
                  win::Tuple{Real,Real};
                  modes::Tuple=(:below, :above, :all),
                  max_steps::Int=40, max_cands_per_mode::Int=8,
                  tol_meV::Float64=10.0, ef::Union{Nothing,Real}=nothing,
                  deg_tol::Float64=1e-4, match_tol_eV::Float64=0.10)
  nw0 = size(H_train[1], 1)
  T_cur = Matrix{ComplexF64}(I, nw0, nw0)
  H_cur = [Matrix{ComplexF64}(H) for H in H_train]
  trace = NamedTuple[]
  function _eval_T(T_sub::Matrix{ComplexF64})
    tot_sp = 0; tot_ms = 0; tot_nsp = 0; tot_nms = 0
    sq_sum = 0.0; n_m = 0; max_e = 0.0
    for ik in eachindex(H_cur)
      Hm = T_sub' * H_cur[ik] * T_sub
      ev = Float64.(eigvals(Hermitian(0.5 .* (Hm .+ Hm'))))
      st = match_1to1_window(ref_train[ik], ev, win; tol_eV=match_tol_eV, ef=ef)
      tot_sp += st.sp; tot_ms += st.ms; tot_nsp += st.near_sp; tot_nms += st.near_ms
      sq_sum += (st.rms_meV^2) * st.n_matched; n_m += st.n_matched
      max_e = max(max_e, st.max_meV)
    end
    rms = n_m > 0 ? sqrt(sq_sum / n_m) : 0.0
    return (; sp=tot_sp, ms=tot_ms, near_sp=tot_nsp, near_ms=tot_nms, rms_meV=rms, max_meV=max_e)
  end
  base_st = _eval_T(Matrix{ComplexF64}(I, nw0, nw0))
  push!(trace, (; step=0, nw=nw0, mode=:base, del_size=0, sp=base_st.sp, ms=base_st.ms,
          rms_meV=round(base_st.rms_meV; digits=3), max_meV=round(base_st.max_meV; digits=3)))
  for step in 1:max_steps
    m_cur = size(T_cur, 2)
    m_cur <= 2 && break
    best = nothing
    for md in modes
      rk = rank_fixed_basis_directions(H_cur, win; mode=md, deg_tol=deg_tol)
      n_try = min(max_cands_per_mode, length(rk.blocks))
      for bi in 1:n_try
        blk = rk.blocks[bi]
        length(blk) >= m_cur && continue
        keep = setdiff(1:m_cur, collect(blk))
        T_sub = rk.vecs[:, keep]
        st = _eval_T(T_sub)
        if st.sp == 0 && st.ms == 0 && st.rms_meV <= tol_meV
          score = (st.rms_meV, st.max_meV, -length(blk))
          if isnothing(best) || score < best.score
            best = (; score, mode=md, del_size=length(blk), T_sub, st)
          end
        end
      end
    end
    isnothing(best) && break
    T_cur = T_cur * best.T_sub
    H_cur = [best.T_sub' * H * best.T_sub for H in H_cur]
    push!(trace, (; step, nw=size(T_cur, 2), mode=best.mode, del_size=best.del_size,
            sp=best.st.sp, ms=best.st.ms, rms_meV=round(best.st.rms_meV; digits=3),
            max_meV=round(best.st.max_meV; digits=3)))
  end
  return (; T=T_cur, nw_final=size(T_cur, 2), n_deleted=(nw0 - size(T_cur, 2)), trace)
end
"""Task 140: Smooth synchronous neighbor-subspace pruning with strict frozen-rank feasibility guard
and polar gauge alignment to mother reference `T_ref` / multi-neighbor overlaps across periodic edges."""
function smooth_neighbor_subspace_prune(U_list::AbstractVector{<:AbstractMatrix{<:Number}},
                    neighbor_edges::AbstractVector,
                    frz_list::AbstractVector{<:AbstractVector{<:Integer}},
                    target_nw::Int;
                    T_ref::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
                    n_sweeps::Int=6, alpha_mix::Float64=0.5)
  nk = length(U_list)
  nb, nw0 = size(U_list[1])
  F_list = Vector{Matrix{ComplexF64}}(undef, nk)
  Z_list = Vector{Matrix{ComplexF64}}(undef, nk)
  nf_list = Vector{Int}(undef, nk)
  for ik in 1:nk
    Uk = Matrix{ComplexF64}(U_list[ik])
    frz = filter(i -> 1 <= i <= nb, unique(Int.(frz_list[ik])))
    if isempty(frz)
      F_list[ik] = zeros(ComplexF64, nb, 0); Z_list[ik] = Uk; nf_list[ik] = 0
    else
      Cf = zeros(ComplexF64, nb, length(frz))
      for (j, fi) in enumerate(frz); Cf[fi, j] = 1.0; end
      Ff = svd(Uk' * Cf; full=true)
      nf = min(nw0, count(>(1e-8), Ff.S))
      F_list[ik] = Uk * Ff.U[:, 1:nf]
      Z_list[ik] = nf < nw0 ? Uk * Ff.U[:, (nf+1):nw0] : zeros(ComplexF64, nb, 0)
      nf_list[ik] = nf
    end
  end
  max_nf = maximum(nf_list)
  if target_nw < max_nf
    return (; ok=false, reason="target_nw_below_frozen_rank", max_frozen_rank=max_nf,
         U_out=Matrix{ComplexF64}[])
  end
  target_nw >= nw0 && return (; ok=true, reason="no_prune_needed", max_frozen_rank=max_nf,
                 U_out=[Matrix{ComplexF64}(U) for U in U_list])
  U_cur = Vector{Matrix{ComplexF64}}(undef, nk)
  for ik in 1:nk
    kfree = target_nw - nf_list[ik]
    Uk = Matrix{ComplexF64}(U_list[ik]); Zk = Z_list[ik]
    if kfree == 0
      U_cur[ik] = F_list[ik]
    elseif !isnothing(T_ref) && size(T_ref, 1) == nw0 && size(T_ref, 2) >= target_nw
      G = Zk' * (Uk * Matrix{ComplexF64}(T_ref))
      Fg = _safe_svd(G)
      U_cur[ik] = hcat(F_list[ik], Zk * Fg.U[:, 1:kfree])
    else
      nfr = size(Zk, 2)
      Bk = zeros(ComplexF64, nfr, nfr)
      for (jn, M_kn, w_kn) in neighbor_edges[ik]
        size(F_list[jn], 2) == 0 && continue
        A = Zk' * (Matrix{ComplexF64}(M_kn) * F_list[jn])
        Bk .+= (Float64(w_kn) / max(1, size(F_list[jn], 2))) .* (A * A')
      end
      FB = eigen(Hermitian(0.5 .* (Bk .+ Bk')))
      perm = sortperm(FB.values; rev=true)
      U_cur[ik] = hcat(F_list[ik], Zk * FB.vectors[:, perm[1:kfree]])
    end
  end
  for _sw in 1:n_sweeps
    U_next = Vector{Matrix{ComplexF64}}(undef, nk)
    for ik in 1:nk
      kfree = target_nw - nf_list[ik]
      if kfree == 0
        U_next[ik] = F_list[ik]; continue
      end
      Zk = Z_list[ik]; nfr = size(Zk, 2)
      Bk = zeros(ComplexF64, nfr, nfr)
      Sself = Zk' * U_cur[ik]
      Bk .+= (1.0 - alpha_mix) .* (Sself * Sself')
      w_tot = 0.0
      B_nbr = zeros(ComplexF64, nfr, nfr)
      for (jn, M_kn, w_kn) in neighbor_edges[ik]
        wk = Float64(w_kn); w_tot += wk
        A = Zk' * (Matrix{ComplexF64}(M_kn) * U_cur[jn])
        B_nbr .+= wk .* (A * A')
      end
      w_tot > 0.0 && (Bk .+= (alpha_mix / w_tot) .* B_nbr)
      FB = eigen(Hermitian(0.5 .* (Bk .+ Bk')))
      perm = sortperm(FB.values; rev=true)
      U_next[ik] = hcat(F_list[ik], Zk * FB.vectors[:, perm[1:kfree]])
    end
    U_cur = U_next
  end
  U_aligned = Vector{Matrix{ComplexF64}}(undef, nk)
  for ik in 1:nk
    Uk = Matrix{ComplexF64}(U_list[ik])
    if !isnothing(T_ref) && size(T_ref, 1) == nw0 && size(T_ref, 2) == target_nw
      Aref = U_cur[ik]' * (Uk * Matrix{ComplexF64}(T_ref))
      if !all(isfinite, Aref)
        U_aligned[ik] = copy(U_cur[ik]); continue
      end
      Fa = _safe_svd(Aref)
      rk = count(x -> isfinite(x) && x > 1e-8 * max(1.0, Fa.S[1]), Fa.S)
      if rk == target_nw
        U_aligned[ik] = U_cur[ik] * (Fa.U * Fa.Vt)
      elseif rk > 0
        W = Fa.U[:, 1:rk] * Fa.Vt[1:rk, :] .+ Fa.U[:, (rk+1):target_nw] * Fa.Vt[(rk+1):target_nw, :]
        U_aligned[ik] = U_cur[ik] * Matrix{ComplexF64}(qr(W).Q)
      else
        U_aligned[ik] = copy(U_cur[ik])
      end
    else
      U_aligned[ik] = copy(U_cur[ik])
    end
  end
  for _ga in 1:2
    U_g = Vector{Matrix{ComplexF64}}(undef, nk)
    for ik in 1:nk
      Acc = zeros(ComplexF64, target_nw, target_nw)
      for (jn, M_kn, w_kn) in neighbor_edges[ik]
        Acc .+= Float64(w_kn) .* (U_aligned[ik]' * (Matrix{ComplexF64}(M_kn) * U_aligned[jn]))
      end
      if norm(Acc) > 1e-10
        Fa = _safe_svd(Acc)
        U_g[ik] = U_aligned[ik] * (Fa.U * Fa.Vt)
      else
        U_g[ik] = U_aligned[ik]
      end
    end
    U_aligned = U_g
  end
  return (; ok=true, reason="ok", max_frozen_rank=max_nf, U_out=U_aligned)
end
"""Task 138: Select high-information + uniform-coverage unlabelled off-grid probe k-points."""
function select_high_info_probes(ks_pool::AbstractVector{<:AbstractVector{<:Real}},
                cand_evals_list::AbstractVector{<:AbstractVector{<:AbstractVector{<:Real}}},
                win::Tuple{Real,Real};
                n_pick::Int=6, n_cover::Int=2,
                existing_ks::AbstractVector{<:AbstractVector{<:Real}}=Vector{Float64}[])
  np = length(ks_pool)
  np == 0 && return (; idxs=Int[], scores=Float64[], reasons=String[])
  n_tot = min(np, max(1, n_pick))
  n_cov = min(n_tot, max(0, n_cover))
  n_inf = n_tot - n_cov
  wlo, whi = Float64(win[1]), Float64(win[2])
  nc = length(cand_evals_list)
  scores = zeros(Float64, np)
  for i in 1:np
    cnts = [count(x -> wlo <= x <= whi, cand_evals_list[c][i]) for c in 1:nc]
    cnt_spread = nc >= 2 ? Float64(maximum(cnts) - minimum(cnts)) : 0.0
    ediff = 0.0; dm = 0.0
    if nc >= 2
      e1 = Float64.(cand_evals_list[1][i])
      for c in 2:nc
        st = match_1to1_window(e1, Float64.(cand_evals_list[c][i]), (wlo, whi); tol_eV=0.05)
        dm = max(dm, Float64(st.sp + st.ms)); ediff = max(ediff, st.max_meV / 1000.0)
      end
    end
    ev1 = sort(Float64.(cand_evals_list[1][i]))
    in1 = Float64[x for x in ev1 if wlo <= x <= whi]
    edge_prox = isempty(ev1) ? 0.0 : exp(-minimum(min(abs(x - wlo), abs(x - whi)) for x in ev1) / 0.015)
    n_cl = 0
    for j in 1:(length(in1) - 1)
      (in1[j + 1] - in1[j] < 0.005) && (n_cl += 1)
    end
    scores[i] = 10.0 * max(cnt_spread, dm) + 15.0 * min(ediff, 0.2) + 1.5 * edge_prox + 0.15 * n_cl
  end
  _tdist(a, b) = sqrt(sum(c -> (d = abs(mod(Float64(a[c]) - Float64(b[c]) + 0.5, 1.0) - 0.5); d * d), 1:3))
  chosen = Int[]; reasons = String[]
  used = falses(np)
  for _ in 1:n_inf
    best_i = 0; best_s = -Inf
    for i in 1:np
      used[i] && continue
      dmin = isempty(chosen) ? 1.0 : minimum(_tdist(ks_pool[i], ks_pool[j]) for j in chosen)
      s_eff = scores[i] * (0.25 + 0.75 * min(1.0, dmin / 0.12))
      if s_eff > best_s
        best_s = s_eff; best_i = i
      end
    end
    best_i == 0 && break
    used[best_i] = true; push!(chosen, best_i); push!(reasons, "high_info")
  end
  anchors = vcat([Float64.(k) for k in existing_ks], [Float64.(ks_pool[j]) for j in chosen])
  for _ in 1:n_cov
    best_i = 0; best_d = -Inf
    for i in 1:np
      used[i] && continue
      dmin = isempty(anchors) ? 1.0 : minimum(_tdist(ks_pool[i], a) for a in anchors)
      if dmin > best_d
        best_d = dmin; best_i = i
      end
    end
    best_i == 0 && break
    used[best_i] = true; push!(chosen, best_i); push!(reasons, "coverage")
    push!(anchors, Float64.(ks_pool[best_i]))
  end
  return (; idxs=chosen, scores=[scores[i] for i in chosen], reasons)
end
end # module FixedBasisCompress
