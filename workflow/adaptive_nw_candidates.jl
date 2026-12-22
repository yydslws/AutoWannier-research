# Companion active candidate generator & cluster-step helper for AdaptiveNWSVD (Task 103):
# - Turns on SVD vector retention (`keep_vectors=true`), orthogonalizes extra directions against
#   frozen states, drops dependent cols, and scores candidates via `screen_small_matrix_ritz`.
# - Generates both Split (multiple legal starts `l` per NW) and Joint (unblocked by Split bounds)
#   candidates directly from observed changes in `(ritz_spurious, svd_res, cluster_multiplicity)`.
# - Computes true adjacent complete-cluster step sizes at lower/upper Split boundaries.

"""Compute the size of the complete degenerate/near-degenerate cluster immediately adjacent to
global band index `edge_idx` (side=:lower looks at `edge_idx - 1` downward; side=:upper looks
at `edge_idx + 1` upward) across all k-points."""
function adjacent_cluster_step(
    E::AbstractVector{<:AbstractVector{<:Real}},
    offs::AbstractVector{<:Integer},
    edge_idx::Int;
    side::Symbol=:upper, cluster_tol_eV::Float64=0.015, min_step::Int=2, max_step::Int=16,
)
    nk = length(E)
    nk == 0 && return min_step
    best_step = min_step
    for ik in 1:nk
        ek = E[ik]; off = Int(offs[ik]); nb_k = length(ek)
        loc = edge_idx - off
        if side == :upper
            # Count how many bands starting at `loc` (moving down into slice) form one cluster
            (1 <= loc <= nb_k) || continue
            j = loc
            while j > 1 && (loc - j + 1) < max_step && abs(Float64(ek[j]) - Float64(ek[j - 1])) <= cluster_tol_eV
                j -= 1
            end
            st = loc - j + 1
            st > best_step && (best_step = st)
        else
            (1 <= loc <= nb_k) || continue
            j = loc
            while j < nb_k && (j - loc + 1) < max_step && abs(Float64(ek[j + 1]) - Float64(ek[j])) <= cluster_tol_eV
                j += 1
            end
            st = j - loc + 1
            st > best_step && (best_step = st)
        end
    end
    return clamp(best_step, min_step, max_step)
end

"""Screen one candidate `(mode, nw, start_l)` across sampled k-points using retained SVD left
singular vectors + `screen_small_matrix_ritz`, orthogonalizing extra directions against frozen
states and dropping linearly dependent columns."""
function _screen_candidate_ritz(
    data, svds, frz, offs, win::Tuple{Real,Real},
    mode::Symbol, nw::Int, start_l::Int;
    sample_ks::Vector{Int}=Int[], dep_tol::Float64=1e-10,
)
    nk = svds.nk
    ks_use = isempty(sample_ks) ? unique(round.(Int, range(1, nk; length=min(nk, 8)))) : sample_ks
    tot_spur = 0; max_var = 0.0; max_cm = 0.0; n_screened = 0
    for ik in ks_use
        ek = Float64.(data.E[ik]); nb_k = length(ek)
        f_idx = Int.(frz[ik]); nf_k = length(f_idx)
        n_ext = max(0, nw - nf_k)
        V_raw = if mode == :joint
            U_j = svds.u_joint[ik]
            n_take = min(n_ext, size(U_j, 2))
            n_take > 0 ? Matrix{ComplexF64}(@view(U_j[:, 1:n_take])) : zeros(ComplexF64, nb_k, 0)
        else
            # Split: take n_lo from lower SVD block and n_hi from upper SVD block
            off = Int(offs[ik])
            b_k = isempty(f_idx) ? (off + 1) : (off + first(f_idx))
            c_k = isempty(f_idx) ? off : (off + last(f_idx))
            n_lo = max(0, b_k - start_l)
            n_hi = max(0, (start_l + nw - 1) - c_k)
            lo_i = svds.lo_idxs[ik]; hi_i = svds.hi_idxs[ik]
            U_l = svds.u_lo[ik]; U_h = svds.u_hi[ik]
            nl_t = min(n_lo, size(U_l, 2)); nh_t = min(n_hi, size(U_h, 2))
            V_sp = zeros(ComplexF64, nb_k, nl_t + nh_t)
            if nl_t > 0
                @views V_sp[lo_i, 1:nl_t] .= U_l[:, 1:nl_t]
            end
            if nh_t > 0
                @views V_sp[hi_i, (nl_t + 1):(nl_t + nh_t)] .= U_h[:, 1:nh_t]
            end
            V_sp
        end
        # Orthogonalize against frozen states and drop linearly dependent columns via thin SVD
        if size(V_raw, 2) > 0
            !isempty(f_idx) && (V_raw[f_idx, :] .= 0.0)
            F = svd(V_raw)
            keep = findall(>(dep_tol), F.S)
            V_ext = isempty(keep) ? zeros(ComplexF64, nb_k, 0) : Matrix{ComplexF64}(@view(F.U[:, keep]))
        else
            V_ext = V_raw
        end
        sc_r = screen_small_matrix_ritz(ek, f_idx, V_ext, win)
        tot_spur += sc_r.spurious_est
        sc_r.max_extra_var > max_var && (max_var = sc_r.max_extra_var); sc_r.max_cross_mix > max_cm && (max_cm = sc_r.max_cross_mix)
        n_screened += 1
    end
    return (; ritz_spurious=tot_spur, max_extra_var=max_var, max_cross_mix=max_cm, n_screened)
end

"""Task 103.1–103.4: Actively generate `(mode, nw, start_l, ritz_spurious, max_res, cost)`
candidates from the same AO spectrum using SVD vector retention + small-matrix Ritz pre-screen.
- Split and Joint are scored independently; Joint is NEVER blocked by Split infeasibility.
- When Split has no legal global slice (wide frozen index span, small per-k `nf(k)`), directly
  proposes Joint candidates!
- Returns up to `max_cands` Pareto-nondominated proposals spanning cost vs accuracy (no hardcoded
  3-threshold snapping), plus any outer-band deficit needed for Task 102."""
function propose_active_subspace_candidates(
    data, frz::AbstractVector{<:AbstractVector{<:Integer}},
    r_range, offs::AbstractVector{<:Integer}, win::Tuple{Real,Real};
    spinful::Bool=false, step::Int=4, max_cands::Int=4,
    include_alt_bounds::Bool=true,
)
    svds = compute_neighbor_target_svds(data, frz; keep_vectors=true)
    sc = score_split_and_joint_candidates(svds, r_range, offs, frz;
                                          step=step, spinful=spinful,
                                          include_alt_bounds=include_alt_bounds)
    nk = svds.nk
    sample_ks = unique(round.(Int, range(1, nk; length=min(nk, 8))))

    # Screen Pareto + knee rows on Split and Joint frontiers via small-matrix Ritz
    function _pick_frontier_anchors(rows)
        isempty(rows) && return NamedTuple[]
        pf = select_pareto_candidates(rows).pareto
        isempty(pf) && return NamedTuple[]
        # Select distinct points where max_res drops meaningfully (relative drop >= 25%) + endpoints
        chosen = NamedTuple[first(pf)]
        prev_res = first(pf).max_res
        for r in pf[2:end]
            if r.max_res <= 0.75 * max(prev_res, 1e-12) || (r.max_res <= 1e-3 && prev_res > 1e-3)
                push!(chosen, r); prev_res = r.max_res
            end
        end
        last(pf) != last(chosen) && push!(chosen, last(pf))
        # Keep top coverage + sharpest residual knees (cap <= 6 to screen cheaply)
        if length(chosen) > 6
            idxs = unique(round.(Int, range(1, length(chosen); length=6)))
            chosen = chosen[idxs]
        end
        return chosen
    end

    split_anchors = _pick_frontier_anchors(sc.split_rows)
    joint_anchors = _pick_frontier_anchors(sc.joint_rows)

    screened_split = NamedTuple[]
    for r in split_anchors
        rz = _screen_candidate_ritz(data, svds, frz, offs, win, :split, r.nw, r.start_l; sample_ks)
        push!(screened_split, (; mode=:split, nw=r.nw, start_l=r.start_l,
                                 mean_res=r.mean_res, max_res=r.max_res, cost=r.cost,
                                 ritz_spurious=rz.ritz_spurious, max_extra_var=rz.max_extra_var, max_cross_mix=rz.max_cross_mix,
                                 outer_nb_deficit=Int(get(r, :outer_nb_deficit, 0))))
    end
    screened_joint = NamedTuple[]
    for r in joint_anchors
        rz = _screen_candidate_ritz(data, svds, frz, offs, win, :joint, r.nw, 0; sample_ks)
        push!(screened_joint, (; mode=:joint, nw=r.nw, start_l=0,
                                 mean_res=r.mean_res, max_res=r.max_res, cost=r.cost,
                                 ritz_spurious=rz.ritz_spurious, max_extra_var=rz.max_extra_var, max_cross_mix=rz.max_cross_mix,
                                 outer_nb_deficit=0))
    end

    # Rank combined pool: 0-Ritz-spurious first, then residual tier (<=0.02 vs >0.02), then lowest max_res & cost!
    all_screened = vcat(screened_split, screened_joint)
    # Physical hybridization guard: cross-window energy variance > 0.50 eV^2 signals upper+lower mixing
    _is_hybrid(c) = (c.ritz_spurious > 0 || c.max_cross_mix >= 0.05)
    sort!(all_screened; by=c -> (_is_hybrid(c) ? 1 : 0, c.ritz_spurious, round(c.max_extra_var; digits=2),
                                 c.max_res > 0.02 ? 1 : 0, round(c.max_res; digits=4), c.nw))

    # Build final compact active candidate list (prefer high-coverage non-hybrid candidates; keep distinct (mode, nw, start_l))
    selected = NamedTuple[]
    seen = Set{Tuple{Symbol,Int,Int}}()
    function _add!(c)
        key = (c.mode, c.nw, c.start_l)
        key in seen && return
        push!(seen, key); push!(selected, c)
    end
    clean_pool = filter(c -> !_is_hybrid(c), all_screened)
    if isempty(clean_pool)
        clean_pool = filter(c -> c.ritz_spurious == 0, all_screened)
    end
    work_pool = isempty(clean_pool) ? all_screened : clean_pool
    if !isempty(work_pool)
        # Pick top-coverage (lowest max_res) first, then next distinct lower-cost knee(s)
        by_res = sort(work_pool; by=c -> (round(c.max_res; digits=5), c.nw))
        _add!(first(by_res))
        for c in by_res[2:end]
            length(selected) >= max_cands && break
            if all(s -> abs(s.nw - c.nw) >= 4 || s.mode != c.mode || s.start_l != c.start_l, selected)
                _add!(c)
            end
        end
    end

    # Legacy-compatible fields (`nws`, `bmins`) plus full active proposals
    nws = Int[c.nw for c in selected]
    bmins = Dict{Int,Int}(c.nw => c.start_l for c in selected if c.mode == :split)
    modes = Dict{Int,Symbol}(c.nw => c.mode for c in selected)
    return (; proposals=selected, nws, bmins, modes,
              screened_split, screened_joint,
              split_pareto=select_pareto_candidates(sc.split_rows),
              joint_pareto=select_pareto_candidates(sc.joint_rows),
              split_feasible=!isempty(sc.split_rows),
              joint_feasible=!isempty(sc.joint_rows),
              svds)
end
