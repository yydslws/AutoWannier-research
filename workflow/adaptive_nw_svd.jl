"""
    AdaptiveNWSVD

Tasks 89 & 96: Generate data-driven NW dimensions, Split/Joint mode candidates, and explicit
Split global bounds `l` directly from neighbor target-state overlap matrices:
    X_k = (I - F_k F_k') [sqrt(w_{kq}) M(k, q) F_q]_{q ~ k}
Task 96 adds:
- Mode-separated frontiers (Joint vs Split never mixed on a single tail-sum curve!).
- Small-matrix Ritz spectrum `V' diag(E) V` pre-screen exposing upper/lower hybrid spurious states
  (explicitly catching the 3-level counterexample `H=diag(0.02,-1,+1)`).
- Safe empty-frozen handling and multiple legal Split starts `l` per `NW`.
- Bidirectional upper/lower cluster-aware shift/trim proposals (replacing fixed -8/-4 snapping).
- Optional 2-hop neighbor transport when 1-hop tail is small yet target cluster still splits.
"""
module AdaptiveNWSVD

using LinearAlgebra

export compute_neighbor_target_svds, score_split_and_joint_candidates,
       select_pareto_candidates, overlap_with_missing_directions,
       screen_small_matrix_ritz, propose_initial_svd_candidates,
       propose_subspace_refinement, compute_two_hop_residual,
       adjacent_cluster_step, adjacent_cluster_info, propose_active_subspace_candidates

"""Build `X_k` for every k-point using cross-k overlap matrices `M(k, q)` and neighbor weights
`w_kq`, returning squared singular values (and optionally left singular vectors `U_joint/U_lo/U_hi`
for small-matrix Ritz pre-screening)."""
function compute_neighbor_target_svds(
    data, frz::AbstractVector{<:AbstractVector{<:Integer}}; keep_vectors::Bool=false,
)
    nk = length(data.E)
    sv_joint = Vector{Vector{Float64}}(undef, nk)
    sv_lo = Vector{Vector{Float64}}(undef, nk)
    sv_hi = Vector{Vector{Float64}}(undef, nk)
    u_joint = keep_vectors ? Vector{Matrix{ComplexF64}}(undef, nk) : nothing
    u_lo = keep_vectors ? Vector{Matrix{ComplexF64}}(undef, nk) : nothing
    u_hi = keep_vectors ? Vector{Matrix{ComplexF64}}(undef, nk) : nothing
    lo_idxs = Vector{Vector{Int}}(undef, nk)
    hi_idxs = Vector{Vector{Int}}(undef, nk)
    tot_sq = zeros(Float64, nk)
    fk_cnt = Int[length(frz[k]) for k in 1:nk]
    for ik in 1:nk
        nb_k = length(data.E[ik])
        f_idx = Int.(frz[ik])
        lo_idx = isempty(f_idx) ? Int[] : collect(1:(first(f_idx) - 1))
        hi_idx = isempty(f_idx) ? collect(1:nb_k) : collect((last(f_idx) + 1):nb_k)
        lo_idxs[ik] = lo_idx; hi_idxs[ik] = hi_idx
        nbrs = data.K[ik].neighbors
        wsum = sum(nb_i -> max(0.0, Float64(nb_i.weight)), nbrs)
        cols = Matrix{ComplexF64}[]
        for nb_i in nbrs
            fq = Int.(frz[nb_i.k_index])
            isempty(fq) && continue
            w = wsum > 0 ? sqrt(max(0.0, Float64(nb_i.weight)) / wsum) : 1.0 / sqrt(max(1, length(nbrs)))
            blk = w .* Matrix{ComplexF64}(@view(nb_i.overlap[:, fq]))
            !isempty(f_idx) && (blk[f_idx, :] .= 0.0)
            push!(cols, blk)
        end
        if isempty(cols)
            sv_joint[ik] = Float64[]; sv_lo[ik] = Float64[]; sv_hi[ik] = Float64[]
            if keep_vectors
                u_joint[ik] = zeros(ComplexF64, nb_k, 0)
                u_lo[ik] = zeros(ComplexF64, length(lo_idx), 0)
                u_hi[ik] = zeros(ComplexF64, length(hi_idx), 0)
            end
            tot_sq[ik] = 0.0
            continue
        end
        X = hcat(cols...)
        tot_sq[ik] = sum(abs2, X)
        if keep_vectors
            Fj = svd(X)
            sv_joint[ik] = Float64.(Fj.S .^ 2); u_joint[ik] = Matrix{ComplexF64}(Fj.U)
            if isempty(lo_idx)
                sv_lo[ik] = Float64[]; u_lo[ik] = zeros(ComplexF64, 0, 0)
            else
                Fl = svd(@view(X[lo_idx, :]))
                sv_lo[ik] = Float64.(Fl.S .^ 2); u_lo[ik] = Matrix{ComplexF64}(Fl.U)
            end
            if isempty(hi_idx)
                sv_hi[ik] = Float64[]; u_hi[ik] = zeros(ComplexF64, 0, 0)
            else
                Fh = svd(@view(X[hi_idx, :]))
                sv_hi[ik] = Float64.(Fh.S .^ 2); u_hi[ik] = Matrix{ComplexF64}(Fh.U)
            end
        else
            sv_joint[ik] = Float64.(svdvals(X) .^ 2)
            sv_lo[ik] = isempty(lo_idx) ? Float64[] : Float64.(svdvals(@view(X[lo_idx, :])) .^ 2)
            sv_hi[ik] = isempty(hi_idx) ? Float64[] : Float64.(svdvals(@view(X[hi_idx, :])) .^ 2)
        end
    end
    return (; nk, fk_cnt, tot_sq, sv_joint, sv_lo, sv_hi, lo_idxs, hi_idxs,
              u_joint, u_lo, u_hi)
end

@inline function _tail_sum(sq::Vector{Float64}, keep::Int)
    keep >= length(sq) && return 0.0
    s = 0.0
    @inbounds for i in (keep + 1):length(sq); s += sq[i]; end
    return s
end

"""Task 96.3: Small-matrix Ritz pre-screen `V' diag(E) V` for frozen states + extra orthogonal
directions `V_extra` at one k-point. Exposes upper/lower hybrid spurious levels inside `[wlo, whi]`
and returns energy variance of each extra direction (explicitly catches 3-level counterexample!)."""
function screen_small_matrix_ritz(
    ek::AbstractVector{<:Real}, frz_idx::AbstractVector{<:Integer},
    V_extra::AbstractMatrix, win::Tuple{Real,Real};
    edge::Float64=0.015,
)
    nb = length(ek); wlo, whi = Float64(win[1]), Float64(win[2])
    nf = length(frz_idx); ne = size(V_extra, 2)
    V = zeros(ComplexF64, nb, nf + ne)
    for (j, fi) in enumerate(frz_idx); V[fi, j] = 1.0; end
    if ne > 0
        @views V[:, (nf + 1):end] .= V_extra
        # Ensure exact orthonormal basis (frozen states untouched)
        Q_ext = V[:, (nf + 1):end]
        !isempty(frz_idx) && (Q_ext[frz_idx, :] .= 0.0)
        F_qr = qr(Q_ext)
        @views V[:, (nf + 1):end] .= Matrix(F_qr.Q)[:, 1:ne]
    end
    H_sub = Hermitian(V' * (Float64.(ek) .* V))
    evals = sort!(Float64.(eigvals(H_sub)))
    n_in_ritz = count(x -> (wlo - edge) <= x <= (whi + edge), evals)
    n_in_exact = count(x -> wlo <= x <= whi, evals)
    spurious_est = max(0, n_in_exact - nf)
    # Task 108: Basis-invariant cross-window subspace coupling:
    # Let V_lo = V_ext[ek < wlo, :], V_hi = V_ext[ek > whi, :].
    # ||V_lo * V_hi^dagger||_F^2 = tr((V_lo^dagger V_lo)(V_hi^dagger V_hi)) is strictly invariant
    # under any right-unitary rotation V_ext -> V_ext * U (fixes 4-level basis-rotation counterexample).
    V_ext_orth = ne > 0 ? view(V, :, (nf + 1):(nf + ne)) : zeros(ComplexF64, nb, 0)
    lo_rows = findall(x -> Float64(x) < wlo, ek)
    hi_rows = findall(x -> Float64(x) > whi, ek)
    cross_coupling = 0.0
    max_cross_mix = 0.0
    if ne > 0 && !isempty(lo_rows) && !isempty(hi_rows)
        V_lo = @view V_ext_orth[lo_rows, :]
        V_hi = @view V_ext_orth[hi_rows, :]
        M_lh = V_lo * V_hi'
        sv_lh = svdvals(M_lh)
        cross_coupling = sum(abs2, sv_lh)
        max_cross_mix = isempty(sv_lh) ? 0.0 : Float64(first(sv_lh)^2)
    end
    # Basis-invariant trace energy variance of extra subspace (diagnostic only)
    vars = Float64[]
    for j in 1:ne
        col = view(V, :, nf + j)
        w2 = abs2.(col)
        mu = sum(w2 .* Float64.(ek))
        push!(vars, sum(w2 .* (Float64.(ek) .- mu) .^ 2))
    end
    return (; evals, n_frozen=nf, n_in_exact, n_in_ritz, spurious_est,
              max_extra_var=(isempty(vars) ? 0.0 : maximum(vars)), extra_vars=vars,
              cross_coupling, max_cross_mix)
end

"""Evaluate Joint `r` and Split `(r, l)` allocations in SEPARATE frontiers (Task 96.2), handling
empty frozen sets safely and optionally returning multiple distinct legal Split starts `l`."""
function score_split_and_joint_candidates(
    svds, r_range, offs::AbstractVector{<:Integer}, frz::AbstractVector{<:AbstractVector{<:Integer}};
    step::Int=4, spinful::Bool=false, include_alt_bounds::Bool=false,
)
    nk = svds.nk
    has_empty_frz = any(isempty, frz)
    bk = has_empty_frz ? Int[] : Int[Int(offs[k]) + first(frz[k]) for k in 1:nk]
    ck = has_empty_frz ? Int[] : Int[Int(offs[k]) + last(frz[k]) for k in 1:nk]
    nb_min = minimum(k -> svds.fk_cnt[k] + length(svds.lo_idxs[k]) + length(svds.hi_idxs[k]), 1:nk)
    # Joint bounds never blocked by Split feasibility!
    j_lo = max(1, maximum(svds.fk_cnt))
    # Task 103.1: Joint upper bound depends ONLY on per-k available space, NEVER blocked by Split r_range!
    j_hi = max(j_lo, nb_min)
    spinful && isodd(j_lo) && (j_lo += 1)
    spinful && isodd(j_hi) && (j_hi -= 1)
    j_grid = sort!(unique(filter(x -> j_lo <= x <= j_hi, vcat(collect(j_lo:step:j_hi), [j_lo, j_hi]))))
    spinful && filter!(iseven, j_grid)

    joint_rows = NamedTuple[]
    for nw in j_grid
        jmax = 0.0; jmean = 0.0
        for ik in 1:nk
            rk = _tail_sum(svds.sv_joint[ik], max(0, nw - svds.fk_cnt[ik])) / max(1e-12, svds.tot_sq[ik])
            rk > jmax && (jmax = rk); jmean += rk
        end
        push!(joint_rows, (; mode=:joint, nw, start_l=0, mean_res=jmean / nk, max_res=jmax,
                             lo_res=0.0, hi_res=0.0, cost=Float64(nw)^2))
    end

    split_rows = NamedTuple[]
    if !has_empty_frz && !isnothing(r_range) && get(r_range, :ok, true)
        hi = spinful && isodd(r_range.nw_hi) ? r_range.nw_hi - 1 : r_range.nw_hi
        lo = spinful && isodd(r_range.nw_lo) ? r_range.nw_lo + 1 : r_range.nw_lo
        r_grid = sort!(unique(filter(x -> lo <= x <= hi,
            vcat(collect(lo:step:hi), [lo, hi, 8 * fld(hi, 8)]))))
        spinful && filter!(iseven, r_grid)
        for nw in r_grid
            l_lo = max(r_range.A, r_range.C - nw + 1)
            l_hi = min(r_range.B, r_range.D - nw + 1)
            l_lo > l_hi && continue
            cand_ls = NamedTuple[]
            for l in l_lo:l_hi
                rmax = 0.0; rmean = 0.0; mlo = 0.0; mhi = 0.0
                for ik in 1:nk
                    rl = _tail_sum(svds.sv_lo[ik], max(0, bk[ik] - l)) / max(1e-12, svds.tot_sq[ik])
                    rh = _tail_sum(svds.sv_hi[ik], max(0, (l + nw - 1) - ck[ik])) / max(1e-12, svds.tot_sq[ik])
                    rt = rl + rh
                    rt > rmax && (rmax = rt)
                    rmean += rt; mlo += rl; mhi += rh
                end
                rmean /= nk; mlo /= nk; mhi /= nk
                push!(cand_ls, (; l, rmax, rmean, mlo, mhi))
            end
            sort!(cand_ls; by=x -> (round(x.rmax; digits=12), x.rmean))
            b0 = first(cand_ls)
            push!(split_rows, (; mode=:split, nw, start_l=b0.l, l_lo, l_hi,
                                 mean_res=b0.rmean, max_res=b0.rmax, lo_res=b0.mlo, hi_res=b0.mhi, cost=Float64(nw)^2))
            if include_alt_bounds && length(cand_ls) > 1
                # Task 108: Keep up to 2 distinct alternative legal starts with comparable coverage
                # residual (within 1.25x + 1e-3 of best) and distinct upper/lower balance.
                near_opt = filter(x -> x.l != b0.l && abs(x.l - b0.l) >= 2 && x.rmax <= max(1.25 * b0.rmax, b0.rmax + 1e-3), cand_ls)
                if !isempty(near_opt)
                    # Prefer one lower-shifted (less upper contamination) and one upper-shifted (less lower)
                    alts = NamedTuple[]
                    low_sh = filter(x -> x.l < b0.l, near_opt)
                    hi_sh = filter(x -> x.l > b0.l, near_opt)
                    !isempty(low_sh) && push!(alts, argmin(x -> (x.mhi, x.rmax), low_sh))
                    !isempty(hi_sh) && push!(alts, argmin(x -> (x.mlo, x.rmax), hi_sh))
                    for a_l in alts
                        push!(split_rows, (; mode=:split, nw, start_l=a_l.l, l_lo, l_hi,
                                             mean_res=a_l.rmean, max_res=a_l.rmax, lo_res=a_l.mlo, hi_res=a_l.mhi, cost=Float64(nw)^2))
                    end
                end
            end
        end
    end
    return (; split_rows, joint_rows)
end

"""Mode-specific Pareto frontier selection `(cost, max_res)`."""
function select_pareto_candidates(rows::AbstractVector; min_drop::Float64=1e-7)
    isempty(rows) && return (; pareto=rows, anchor=nothing, best_marginal=nothing, top_coverage=nothing, proposals=rows)
    sorted = sort(collect(rows); by=x -> (Float64(x.cost), Float64(x.max_res)))
    pareto = Any[]
    best_r = Inf
    for row in sorted
        if Float64(row.max_res) < best_r - min_drop
            push!(pareto, row); best_r = Float64(row.max_res)
        end
    end
    anchor = pareto[1]; top_cov = pareto[end]; best_marg = top_cov; best_slope = -1.0
    for row in pareto[2:end]
        dc = max(1.0, Float64(row.cost) - Float64(anchor.cost))
        sl = (Float64(anchor.max_res) - Float64(row.max_res)) / dc
        if sl > best_slope; best_slope = sl; best_marg = row; end
    end
    proposals = Any[anchor]
    best_marg.nw != anchor.nw && push!(proposals, best_marg)
    !(top_cov.nw in (p.nw for p in proposals)) && push!(proposals, top_cov)
    return (; pareto, anchor, best_marginal=best_marg, top_coverage=top_cov, proposals)
end

"""Task 96.1: Propose initial Split `(nw, explicit_B_min)` candidates from neighbor SVD Pareto
frontier + small-matrix Ritz pre-screen (returning top-down screen order for metals)."""
function propose_initial_svd_candidates(
    data, frz::AbstractVector{<:AbstractVector{<:Integer}}, r_range, offs::AbstractVector{<:Integer},
    win::Tuple{Real,Real}; spinful::Bool=false,
)
    svds = compute_neighbor_target_svds(data, frz; keep_vectors=false)
    sc = score_split_and_joint_candidates(svds, r_range, offs, frz; step=4, spinful=spinful)
    pf_s = select_pareto_candidates(sc.split_rows)
    pf_j = select_pareto_candidates(sc.joint_rows)
    # Pick 3 physically grounded Split anchors: low-residual knee (<=0.005), near-saturation (<=1e-4), and top feasible
    nws = Int[]
    bmins = Dict{Int,Int}()
    if !isempty(pf_s.pareto)
        for thr in (0.005, 5e-4, 1e-6)
            idx = findfirst(r -> r.max_res <= thr, pf_s.pareto)
            row = isnothing(idx) ? pf_s.top_coverage : pf_s.pareto[idx]
            if !(row.nw in nws)
                push!(nws, row.nw); bmins[row.nw] = row.start_l
            end
        end
        # Ensure high-coverage upper feasible point is available if distinct
        hi_row = last(sc.split_rows)
        if !(hi_row.nw in nws)
            push!(nws, hi_row.nw); bmins[hi_row.nw] = hi_row.start_l
        end
    end
    sort!(nws)
    return (; nws, bmins, split_pareto=pf_s, joint_pareto=pf_j, svds)
end

"""Task 96.4: Bidirectional cluster-aware Split boundary/dimension refinement proposal from
projection intruder diagnostics (replacing fixed -8/-4 snapping & pinned B_lo)."""
function propose_subspace_refinement(
    nw_cur::Int, bmin_cur::Int, r_range;
    upper_intruder::Bool=false, lower_intruder::Bool=false,
    step_cluster::Int=8, tested_identities=Set{Tuple{Int,Int}}(),
)
    proposals = NamedTuple[]
    l_lo_cur = max(r_range.A, r_range.C - nw_cur + 1)
    l_hi_cur = min(r_range.B, r_range.D - nw_cur + 1)
    if upper_intruder && !lower_intruder
        # Option 1: same-NW downward shift (if legal l < bmin_cur exists!)
        if bmin_cur > l_lo_cur
            l_shift = max(l_lo_cur, bmin_cur - max(2, div(bmin_cur - l_lo_cur, 2)))
            !((nw_cur, l_shift) in tested_identities) && push!(proposals, (; action=:shift_down_same_nw, nw=nw_cur, bmin=l_shift))
        end
        # Option 2: trim upper edge keeping bmin_cur fixed (data-driven cluster step)
        nw_trim = nw_cur - step_cluster
        if nw_trim >= r_range.nw_lo
            l_t = clamp(bmin_cur, max(r_range.A, r_range.C - nw_trim + 1), min(r_range.B, r_range.D - nw_trim + 1))
            !((nw_trim, l_t) in tested_identities) && push!(proposals, (; action=:trim_upper_keep_bmin, nw=nw_trim, bmin=l_t))
        end
    elseif lower_intruder && !upper_intruder
        # Option 1: same-NW upward shift (if legal l > bmin_cur exists!)
        if bmin_cur < l_hi_cur
            l_shift = min(l_hi_cur, bmin_cur + max(2, div(l_hi_cur - bmin_cur, 2)))
            !((nw_cur, l_shift) in tested_identities) && push!(proposals, (; action=:shift_up_same_nw, nw=nw_cur, bmin=l_shift))
        end
        # Option 2: trim lower edge keeping top edge (bmin_cur + nw_cur - 1) fixed
        nw_trim = nw_cur - step_cluster
        if nw_trim >= r_range.nw_lo
            top_cur = bmin_cur + nw_cur - 1
            l_t = clamp(top_cur - nw_trim + 1, max(r_range.A, r_range.C - nw_trim + 1), min(r_range.B, r_range.D - nw_trim + 1))
            !((nw_trim, l_t) in tested_identities) && push!(proposals, (; action=:trim_lower_keep_top, nw=nw_trim, bmin=l_t))
        end
    end
    return proposals
end

"""Task 96.6: Optional 2-hop neighbor transport residual when 1-hop tail is small yet target cluster
breaks across adjacent k-points."""
function compute_two_hop_residual(data, frz::AbstractVector{<:AbstractVector{<:Integer}}, keep_masks::AbstractVector{<:AbstractVector{Bool}})
    nk = length(data.E)
    max_2hop = 0.0
    for ik in 1:nk
        unkept_k = findall(!, keep_masks[ik])
        isempty(unkept_k) && continue
        # Transport 1-hop unkept directions from neighbors q to k via M(k, q)
        rem_sq = 0.0; tot_sq = 0.0
        for nb_i in data.K[ik].neighbors
            q = nb_i.k_index
            unkept_q = findall(!, keep_masks[q])
            isempty(unkept_q) && continue
            blk = @view(nb_i.overlap[unkept_k, unkept_q])
            rem_sq += sum(abs2, blk)
            tot_sq += sum(abs2, @view(nb_i.overlap[:, unkept_q]))
        end
        r2 = tot_sq > 1e-12 ? (rem_sq / tot_sq) : 0.0
        r2 > max_2hop && (max_2hop = r2)
    end
    return max_2hop
end

"""Compute overlap of a missed target eigenvector `v_miss` with unkept lower/upper blocks to guide
the next candidate direction."""
function overlap_with_missing_directions(v_miss::AbstractVector, lo_idx::AbstractVector{Int}, hi_idx::AbstractVector{Int})
    w_lo = isempty(lo_idx) ? 0.0 : Float64(sum(abs2, view(v_miss, lo_idx)))
    w_hi = isempty(hi_idx) ? 0.0 : Float64(sum(abs2, view(v_miss, hi_idx)))
    side = w_lo > w_hi ? :lower : (w_hi > w_lo ? :upper : :balanced)
    return (; w_lo, w_hi, side)
end

include("adaptive_nw_candidates.jl")

end # module AdaptiveNWSVD
