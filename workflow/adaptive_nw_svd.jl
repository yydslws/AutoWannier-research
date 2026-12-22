"""
    AdaptiveNWSVD

Task 89: Generate data-driven NW dimensions and Split `(r, l)` lower/upper allocations directly
from the neighbor target-state overlap matrix:
    X_k = (I - F_k F_k') [sqrt(w_{kq}) M(k, q) F_q]_{q ~ k}
using thin SVDs, tail-sum residuals, and Pareto frontier selection (no fixed cumulative threshold,
no hardcoded material names or NWs).
"""
module AdaptiveNWSVD

using LinearAlgebra

export compute_neighbor_target_svds, score_split_and_joint_candidates,
       select_pareto_candidates, overlap_with_missing_directions

"""Build `X_k` for every k-point using actual cross-k overlap matrices `M(k, q)` and neighbor
weights `w_kq`, returning squared singular values for Joint and Split lower/upper blocks."""
function compute_neighbor_target_svds(data, frz::AbstractVector{<:AbstractVector{<:Integer}})
    nk = length(data.E)
    sv_joint = Vector{Vector{Float64}}(undef, nk)
    sv_lo = Vector{Vector{Float64}}(undef, nk)
    sv_hi = Vector{Vector{Float64}}(undef, nk)
    tot_sq = zeros(Float64, nk)
    fk_cnt = Int[length(frz[k]) for k in 1:nk]
    for ik in 1:nk
        nb_k = length(data.E[ik])
        f_idx = Int.(frz[ik])
        lo_idx = isempty(f_idx) ? collect(1:nb_k) : collect(1:(first(f_idx) - 1))
        hi_idx = isempty(f_idx) ? Int[] : collect((last(f_idx) + 1):nb_k)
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
            continue
        end
        Xk = hcat(cols...)
        sv_joint[ik] = svdvals(Xk) .^ 2
        tot_sq[ik] = sum(sv_joint[ik])
        sv_lo[ik] = isempty(lo_idx) ? Float64[] : (svdvals(@view(Xk[lo_idx, :])) .^ 2)
        sv_hi[ik] = isempty(hi_idx) ? Float64[] : (svdvals(@view(Xk[hi_idx, :])) .^ 2)
    end
    return (; sv_joint, sv_lo, sv_hi, tot_sq, fk_cnt, nk)
end

@inline function _tail_sum(sq::Vector{Float64}, keep::Int)
    keep >= length(sq) && return 0.0
    s = 0.0
    @inbounds for i in (keep + 1):length(sq)
        s += sq[i]
    end
    return s
end

"""Evaluate Joint `r` and all legal Split `(r, l)` allocations over `[nw_lo, nw_hi]`."""
function score_split_and_joint_candidates(
    svds, r_range, offs::AbstractVector{<:Integer}, frz::AbstractVector{<:AbstractVector{<:Integer}};
    step::Int=4, spinful::Bool=false,
)
    nk = svds.nk
    bk = Int[Int(offs[k]) + first(frz[k]) for k in 1:nk]
    ck = Int[Int(offs[k]) + last(frz[k]) for k in 1:nk]
    hi = spinful && isodd(r_range.nw_hi) ? r_range.nw_hi - 1 : r_range.nw_hi
    lo = spinful && isodd(r_range.nw_lo) ? r_range.nw_lo + 1 : r_range.nw_lo
    r_grid = sort!(unique(filter(x -> lo <= x <= hi,
        vcat(collect(lo:step:hi), [lo, hi, 8 * fld(hi, 8)]))))
    spinful && filter!(iseven, r_grid)

    joint_rows = NamedTuple[]
    split_rows = NamedTuple[]
    for nw in r_grid
        # Joint
        jmax = 0.0; jmean = 0.0
        for ik in 1:nk
            rk = _tail_sum(svds.sv_joint[ik], max(0, nw - svds.fk_cnt[ik])) / max(1e-12, svds.tot_sq[ik])
            rk > jmax && (jmax = rk); jmean += rk
        end
        push!(joint_rows, (; mode=:joint, nw, start_l=0, mean_res=jmean / nk, max_res=jmax,
                             lo_res=0.0, hi_res=0.0, cost=Float64(nw)^2))
        # Split: scan all legal l in [max(A, C-nw+1), min(B, D-nw+1)]
        l_lo = max(r_range.A, r_range.C - nw + 1)
        l_hi = min(r_range.B, r_range.D - nw + 1)
        l_lo > l_hi && continue
        best_l = l_lo; bmax = Inf; bmean = Inf; blo = 0.0; bhi = 0.0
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
            if (rmax < bmax - 1e-12) || (abs(rmax - bmax) <= 1e-12 && rmean < bmean)
                best_l = l; bmax = rmax; bmean = rmean; blo = mlo; bhi = mhi
            end
        end
        push!(split_rows, (; mode=:split, nw, start_l=best_l, l_lo, l_hi,
                             mean_res=bmean, max_res=bmax, lo_res=blo, hi_res=bhi, cost=Float64(nw)^2))
    end
    return (; split_rows, joint_rows)
end

"""Task 89.2 Pareto front selection (NO fixed cumulative energy threshold):
returns undominated `(cost, max_res)` frontier, lowest-cost anchor, and the candidate giving
the largest drop in worst-k residual per unit added cost relative to the anchor."""
function select_pareto_candidates(rows::AbstractVector; min_drop::Float64=1e-7)
    isempty(rows) && return (; pareto=rows, anchor=nothing, best_marginal=nothing, proposals=rows)
    sorted = sort(collect(rows); by=x -> (Float64(x.cost), Float64(x.max_res)))
    pareto = Any[]
    best_r = Inf
    for row in sorted
        if Float64(row.max_res) < best_r - min_drop
            push!(pareto, row)
            best_r = Float64(row.max_res)
        end
    end
    anchor = pareto[1]
    best_marg = pareto[end]
    best_slope = -1.0
    for row in pareto[2:end]
        dc = max(1.0, Float64(row.cost) - Float64(anchor.cost))
        sl = (Float64(anchor.max_res) - Float64(row.max_res)) / dc
        if sl > best_slope
            best_slope = sl; best_marg = row
        end
    end
    # Also include high-coverage upper frontier point (lowest max_res) as distinct option if different
    top_cov = pareto[end]
    proposals = Any[anchor]
    best_marg.nw != anchor.nw && push!(proposals, best_marg)
    !(top_cov.nw in (p.nw for p in proposals)) && push!(proposals, top_cov)
    return (; pareto, anchor, best_marginal=best_marg, top_coverage=top_cov, proposals)
end

"""Compute overlap of a missed target eigenvector `v_miss` with unkept lower/upper blocks to guide
the next candidate direction (increase lower quota, upper quota, or switch mode)."""
function overlap_with_missing_directions(v_miss::AbstractVector, lo_idx::AbstractVector{Int}, hi_idx::AbstractVector{Int})
    w_lo = isempty(lo_idx) ? 0.0 : Float64(sum(abs2, view(v_miss, lo_idx)))
    w_hi = isempty(hi_idx) ? 0.0 : Float64(sum(abs2, view(v_miss, hi_idx)))
    side = w_lo > w_hi ? :lower : (w_hi > w_lo ? :upper : :balanced)
    return (; w_lo, w_hi, side)
end

end # module AdaptiveNWSVD
