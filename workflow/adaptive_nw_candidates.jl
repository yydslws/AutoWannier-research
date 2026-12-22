# Companion active candidate generator & cluster-step helper for AdaptiveNWSVD (Task 103):
# - Turns on SVD vector retention (`keep_vectors=true`), orthogonalizes extra directions against
#   frozen states, drops dependent cols, and scores candidates via `screen_small_matrix_ritz`.
# - Generates both Split (multiple legal starts `l` per NW) and Joint (unblocked by Split bounds)
#   candidates directly from observed changes in `(ritz_spurious, svd_res, cluster_multiplicity)`.
# - Computes true adjacent complete-cluster step sizes at lower/upper Split boundaries.

"""Task 107.2-107.3: Inspect complete degenerate / near-degenerate clusters at global band `edge_idx`
using true per-k `offs`. Explicitly flags `truncated=true` if any k-point hits `max_step` while the
next gap is still <= `cluster_tol_eV` (never masquerading a cap hit as a complete cluster), and
reports k-points where cutting at `edge_idx` splits an exact (`<= exact_tol_eV`) or near degeneracy."""
function adjacent_cluster_info(
    E::AbstractVector{<:AbstractVector{<:Real}},
    offs::AbstractVector{<:Integer},
    edge_idx::Int;
    side::Symbol=:upper, cluster_tol_eV::Float64=0.015, exact_tol_eV::Float64=1e-4,
    min_step::Int=2, max_step::Int=16,
)
    nk = length(E)
    nk == 0 && return (; step=min_step, truncated=false, exact_split_ks=Int[], near_split_ks=Int[],
                         per_k_steps=Int[], max_exact_step=1, clean_cuts=Int[])
    per_k_steps = zeros(Int, nk)
    exact_split_ks = Int[]; near_split_ks = Int[]
    truncated = false; max_exact_step = 1
    for ik in 1:nk
        ek = E[ik]; off = Int(offs[ik]); nb_k = length(ek)
        loc = edge_idx - off
        (1 <= loc <= nb_k) || continue
        if side == :upper
            if loc < nb_k
                gc = abs(Float64(ek[loc + 1]) - Float64(ek[loc]))
                gc <= exact_tol_eV && push!(exact_split_ks, ik)
                gc <= cluster_tol_eV && push!(near_split_ks, ik)
            end
            # Exact-degeneracy cluster width moving inward
            je = loc
            while je > 1 && abs(Float64(ek[je]) - Float64(ek[je - 1])) <= exact_tol_eV
                je -= 1
            end
            max_exact_step = max(max_exact_step, loc - je + 1)
            j = loc
            while j > 1 && (loc - j + 1) < max_step && abs(Float64(ek[j]) - Float64(ek[j - 1])) <= cluster_tol_eV
                j -= 1
            end
            if j > 1 && (loc - j + 1) >= max_step && abs(Float64(ek[j]) - Float64(ek[j - 1])) <= cluster_tol_eV
                truncated = true
            end
            per_k_steps[ik] = loc - j + 1
        else
            if loc > 1
                gc = abs(Float64(ek[loc]) - Float64(ek[loc - 1]))
                gc <= exact_tol_eV && push!(exact_split_ks, ik)
                gc <= cluster_tol_eV && push!(near_split_ks, ik)
            end
            je = loc
            while je < nb_k && abs(Float64(ek[je + 1]) - Float64(ek[je])) <= exact_tol_eV
                je += 1
            end
            max_exact_step = max(max_exact_step, je - loc + 1)
            j = loc
            while j < nb_k && (j - loc + 1) < max_step && abs(Float64(ek[j + 1]) - Float64(ek[j])) <= cluster_tol_eV
                j += 1
            end
            if j < nb_k && (j - loc + 1) >= max_step && abs(Float64(ek[j + 1]) - Float64(ek[j])) <= cluster_tol_eV
                truncated = true
            end
            per_k_steps[ik] = j - loc + 1
        end
    end
    # Rank nearby global cuts (within min_step..max_step inward) by fewest exact-degeneracy splits across k
    clean_cuts = Int[]
    cut_scores = Tuple{Int,Int,Int,Int}[]  # (n_exact_split, n_near_split, step, g_cand)
    for st in min_step:max_step
        g_cand = side == :upper ? (edge_idx - st) : (edge_idx + st)
        n_ex = 0; n_nr = 0
        for ik in 1:nk
            ek = E[ik]; off = Int(offs[ik]); nb_k = length(ek)
            loc = g_cand - off
            if side == :upper && 1 <= loc < nb_k
                gc = abs(Float64(ek[loc + 1]) - Float64(ek[loc]))
                gc <= exact_tol_eV && (n_ex += 1)
                gc <= cluster_tol_eV && (n_nr += 1)
            elseif side != :upper && 1 < loc <= nb_k
                gc = abs(Float64(ek[loc]) - Float64(ek[loc - 1]))
                gc <= exact_tol_eV && (n_ex += 1)
                gc <= cluster_tol_eV && (n_nr += 1)
            end
        end
        n_ex == 0 && push!(clean_cuts, g_cand)
        push!(cut_scores, (n_ex, n_nr, st, g_cand))
    end
    sort!(cut_scores)
    raw_step = isempty(per_k_steps) ? min_step : maximum(per_k_steps)
    # Prefer verified exact-split-free or minimum-exact-split cut when cluster search is truncated at max_step!
    good_cs = filter(x -> 4 <= x[3] <= 12, cut_scores)
    best_min_split_step = isempty(good_cs) ? (isempty(cut_scores) ? min_step : first(cut_scores)[3]) : first(good_cs)[3]
    step_out = truncated ? best_min_split_step : clamp(raw_step, min_step, max_step)
    return (; step=step_out, raw_step, truncated, exact_split_ks, near_split_ks,
              per_k_steps, max_exact_step, clean_cuts, cut_scores, best_min_split_step)
end

function adjacent_cluster_step(
    E::AbstractVector{<:AbstractVector{<:Real}},
    offs::AbstractVector{<:Integer},
    edge_idx::Int;
    side::Symbol=:upper, cluster_tol_eV::Float64=0.015, min_step::Int=2, max_step::Int=16,
)
    info = adjacent_cluster_info(E, offs, edge_idx; side=side, cluster_tol_eV=cluster_tol_eV,
                                 min_step=min_step, max_step=max_step)
    return clamp(info.raw_step, min_step, max_step)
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
    tot_spur = 0; max_var = 0.0; max_cm = 0.0; max_cc = 0.0; n_screened = 0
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
        sc_r.max_extra_var > max_var && (max_var = sc_r.max_extra_var)
        sc_r.max_cross_mix > max_cm && (max_cm = sc_r.max_cross_mix)
        cc_k = Float64(get(sc_r, :cross_coupling, sc_r.max_cross_mix))
        cc_k > max_cc && (max_cc = cc_k)
        n_screened += 1
    end
    return (; ritz_spurious=tot_spur, max_extra_var=max_var, max_cross_mix=max_cm, cross_coupling=max_cc, n_screened)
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
    time_budget_s::Union{Nothing,Float64}=nothing, est_cand_s::Float64=120.0,
    divergent_ks::Union{Nothing,AbstractVector{<:Integer}}=nothing,
)
    if !isnothing(time_budget_s) && isfinite(time_budget_s) && est_cand_s > 0.0
        max_cands = clamp(floor(Int, time_budget_s / max(30.0, est_cand_s)), 2, max(max_cands, 6))
    end
    svds = compute_neighbor_target_svds(data, frz; keep_vectors=true)
    sc = score_split_and_joint_candidates(svds, r_range, offs, frz;
                                          step=step, spinful=spinful,
                                          include_alt_bounds=include_alt_bounds)
    nk = svds.nk
    # Task 115: prioritize multiplicity-extreme / user-divergent k-points alongside uniform spread
    frz_lens = Int[length(f) for f in frz]
    ext_ks = Int[argmin(frz_lens), argmax(frz_lens)]
    div_in = isnothing(divergent_ks) ? Int[] : filter(k -> 1 <= k <= nk, Int.(divergent_ks))
    unif_ks = unique(round.(Int, range(1, nk; length=min(nk, 8))))
    sample_ks = unique(vcat(div_in, ext_ks, unif_ks))[1:min(nk, max(8, length(div_in) + 4))]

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

    # Include alt-bound rows for top Split anchors (Task 108: keep distinct same-NW starts with comparable res)
    if include_alt_bounds && !isempty(split_anchors)
        anchor_nws = Set{Int}(r.nw for r in split_anchors)
        seen_sa = Set{Tuple{Int,Int}}((r.nw, r.start_l) for r in split_anchors)
        for r in sc.split_rows
            if (r.nw in anchor_nws) && !((r.nw, r.start_l) in seen_sa)
                push!(split_anchors, r); push!(seen_sa, (r.nw, r.start_l))
            end
        end
    end

    # Task 109.3: Estimate real outer_nb_deficit when available spectrum caps coverage (max_res still > 0.02)
    nb_min_avail = minimum(length, data.E)
    screened_split = NamedTuple[]
    for r in split_anchors
        rz = _screen_candidate_ritz(data, svds, frz, offs, win, :split, r.nw, r.start_l; sample_ks)
        at_bound = !isnothing(r_range) && get(r_range, :ok, false) && (r.start_l <= r_range.A + 1 || (r.start_l + r.nw - 1) >= r_range.D - 1)
        nb_def = (at_bound && r.max_res > 0.02) ? max(16, 8 * cld(round(Int, 100 * r.max_res), 8)) : 0
        push!(screened_split, (; mode=:split, nw=r.nw, start_l=r.start_l,
                                 mean_res=r.mean_res, max_res=r.max_res, lo_res=r.lo_res, hi_res=r.hi_res, cost=r.cost,
                                 ritz_spurious=rz.ritz_spurious, max_extra_var=rz.max_extra_var,
                                 max_cross_mix=rz.max_cross_mix, cross_coupling=rz.cross_coupling,
                                 outer_nb_deficit=nb_def))
    end
    screened_joint = NamedTuple[]
    for r in joint_anchors
        rz = _screen_candidate_ritz(data, svds, frz, offs, win, :joint, r.nw, 0; sample_ks)
        nb_def = (r.nw >= nb_min_avail - 4 && r.max_res > 0.02) ? max(16, 8 * cld(round(Int, 100 * r.max_res), 8)) : 0
        push!(screened_joint, (; mode=:joint, nw=r.nw, start_l=0,
                                 mean_res=r.mean_res, max_res=r.max_res, lo_res=0.0, hi_res=0.0, cost=r.cost,
                                 ritz_spurious=rz.ritz_spurious, max_extra_var=rz.max_extra_var,
                                 max_cross_mix=rz.max_cross_mix, cross_coupling=rz.cross_coupling,
                                 outer_nb_deficit=nb_def))
    end

    # Task 108: Rank primarily by real Ritz in-window multiplicity (`ritz_spurious`), then use
    # basis-invariant `cross_coupling` to schedule trial order (never discarding Ritz-clean Joint!).
    all_screened = vcat(screened_split, screened_joint)
    sort!(all_screened; by=c -> (c.ritz_spurious > 0 ? 1 : 0, c.ritz_spurious,
                                 c.cross_coupling >= 0.05 ? 1 : 0, round(c.cross_coupling; digits=4),
                                 c.max_res > 0.02 ? 1 : 0, round(c.max_res; digits=4), c.nw))

    # Build compact active proposal list preserving independent (mode, nw, start_l) identities
    selected = NamedTuple[]
    seen = Set{Tuple{Symbol,Int,Int}}()
    function _add!(c)
        key = (c.mode, c.nw, c.start_l)
        key in seen && return
        push!(seen, key); push!(selected, c)
    end
    ritz_clean = filter(c -> c.ritz_spurious == 0, all_screened)
    work_pool = isempty(ritz_clean) ? all_screened : ritz_clean
    if !isempty(work_pool)
        by_ord = sort(work_pool; by=c -> (c.cross_coupling >= 0.05 ? 1 : 0, round(c.max_res; digits=5), round(c.cross_coupling; digits=4), c.nw))
        _add!(first(by_ord))
        # Task 115: Keep best Ritz-clean opponent from OTHER mode AND best same-NW alt boundary
        # (do not discard Joint on arbitrary 0.05/1.25x cutoffs; allow NW±1..2 cluster boundaries!)
        other_mode = first(by_ord).mode == :split ? :joint : :split
        opp = filter(c -> c.mode == other_mode && c.ritz_spurious == 0, work_pool)
        if !isempty(opp) && length(selected) < max_cands
            best_opp = first(sort(opp; by=c -> (round(c.cross_coupling; digits=4), round(c.max_res; digits=5), c.nw)))
            _add!(best_opp)
        end
        for c in by_ord[2:end]
            length(selected) >= max_cands && break
            if all(s -> (s.mode != c.mode) || (abs(s.nw - c.nw) >= 1) || (s.nw == c.nw && s.start_l != c.start_l), selected)
                _add!(c)
            end
        end
    end

    # Legacy-compatible fields (`nws`, `bmins`, `modes`) + full lossless `proposals`
    nws = Int[c.nw for c in selected]
    bmins = Dict{Int,Int}()
    modes = Dict{Int,Symbol}()
    for c in selected
        haskey(modes, c.nw) || (modes[c.nw] = c.mode)
        (c.mode == :split && !haskey(bmins, c.nw)) && (bmins[c.nw] = c.start_l)
    end
    return (; proposals=selected, nws, bmins, modes,
              screened_split, screened_joint,
              split_pareto=select_pareto_candidates(sc.split_rows),
              joint_pareto=select_pareto_candidates(sc.joint_rows),
              split_feasible=!isempty(sc.split_rows),
              joint_feasible=!isempty(sc.joint_rows),
              svds)
end
