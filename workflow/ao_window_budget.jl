# Closed-loop upstream AO eigensolve budgeting and Sylvester-inertia window bracketing.
#
# Replaces fixed sparse `num_band = 48/64` guesses and unbridled dense-supercell
# band retention with:
#   1. Gamma + BZ-corner Sylvester inertia state counting inside `[wlo, whi]`.
#   2. Bandwidth/span-aware + RAM-bounded initial `num_band` sizing.
#   3. Closed-loop outer `num_band` expansion when `WindowBracket.brackets_window`
#      finds missed states at any training k-point.

module AOWindowBudget

export probe_window_state_counts,
       recommend_initial_num_band,
       next_bracket_num_band

function _ram_nb_cap(n_ao::Int, ram_budget_gb::Float64, nk::Int;
                     is_dense::Bool=false, is_3d::Bool=false,
                     max_sparse_cap::Int=320)::Int
    nk_eff = max(1, nk)
    if is_dense
        n_bvec = is_3d ? 14 : 6
        nb_ov = floor(Int, sqrt((0.15 * ram_budget_gb * 1e9) / max(1.0, Float64(nk_eff * n_bvec * 16))))
        return clamp(nb_ov, 96, max(96, n_ao))
    end
    # Solver eigenvalue/eigenvector + neighbor overlap storage ~32 B/complex entry
    budget_entries = (0.35 * ram_budget_gb * 1e9) / (32.0 * nk_eff)
    # Solve 14*nb^2 + n_ao*nb <= budget_entries
    disc = Float64(n_ao)^2 + 56.0 * max(0.0, budget_entries)
    nb_fit = floor(Int, (-Float64(n_ao) + sqrt(disc)) / 28.0)
    return clamp(nb_fit, 48, min(max(48, n_ao - 2), max_sparse_cap))
end

"""
    probe_window_state_counts(win, periodic_axes, inertia_fn; hex_plane=false)

Evaluate `inertia_fn(kvec, shift)` below `win[1]` and above `win[2]` at Gamma and one
BZ corner to estimate `nf_est = max_k(n_hi - n_lo)` and `n_span_est = max_k(n_hi) - min_k(n_lo)`.
"""
function probe_window_state_counts(
    win::Union{Tuple{<:Real,<:Real},AbstractVector{<:Real}},
    periodic_axes,
    inertia_fn::Function;
    hex_plane::Bool=false,
    gap_tol_eV::Float64=0.05,
    probe_gaps::Bool=true,
)
    wlo = Float64(win[1]) - 1e-4
    whi = Float64(win[2]) + 1e-4
    per = [i for i in 1:3 if Bool(periodic_axes[i])]
    kpts = Vector{Float64}[Float64[0.0, 0.0, 0.0]]
    if !isempty(per)
        k_c = Float64[0.0, 0.0, 0.0]
        if hex_plane && length(per) >= 2
            k_c[per[1]] = 1.0 / 3.0
            k_c[per[2]] = 1.0 / 3.0
        else
            for ax in per
                k_c[ax] = 0.5
            end
        end
        push!(kpts, k_c)
        if length(per) == 3
            k_x = Float64[0.0, 0.0, 0.0]
            k_x[per[1]] = 0.5
            push!(kpts, k_x)
        end
    end

    n_los = Int[]
    n_his = Int[]
    counts = Int[]
    for kv in kpts
        nl = Int(inertia_fn(kv, wlo))
        nh = Int(inertia_fn(kv, whi))
        push!(n_los, nl)
        push!(n_his, nh)
        push!(counts, max(0, nh - nl))
    end
    nf_est = isempty(counts) ? 0 : maximum(counts)
    nf_min = isempty(counts) ? 0 : minimum(counts)
    n_span_est = isempty(n_his) ? 0 : max(nf_est, maximum(n_his) - minimum(n_los))
    lo_gap = nothing; hi_gap = nothing
    if probe_gaps && !isempty(kpts) && gap_tol_eV > 0.0
        lo_ok = true; hi_ok = true
        for (i, kv) in enumerate(kpts)
            Int(inertia_fn(kv, wlo - gap_tol_eV)) != n_los[i] && (lo_ok = false)
            Int(inertia_fn(kv, whi + gap_tol_eV)) != n_his[i] && (hi_ok = false)
        end
        lo_gap = lo_ok; hi_gap = hi_ok
    end
    return (; nf_est, nf_min, counts, n_span_est, n_lo_min=minimum(n_los), n_hi_max=maximum(n_his),
              lo_gap, hi_gap, probe_kpts=kpts)
end

"""
    recommend_initial_num_band(n_ao, nf_est, n_span_est; is_dense, lu_mem_gb,
                               ram_budget_gb, nk, nf_hint=4, is_3d_periodic=false) -> Int

Choose an initial outer-window `num_band` balancing spectral coverage with memory/runtime.
Primitive dense cells (`is_dense && n_ao <= 256`) keep full `n_ao`; dense supercells
trim high virtual states (keeping `<= 256` unless `n_span_est` requires more); sparse
supercells scale above `max(nf_est, n_span_est)` cleanly within the node RAM budget.
"""
function recommend_initial_num_band(
    n_ao::Int,
    nf_est::Int,
    n_span_est::Int;
    is_dense::Bool,
    lu_mem_gb::Float64,
    ram_budget_gb::Float64,
    nk::Int,
    nf_hint::Int=4,
    is_3d_periodic::Bool=false,
)::Int
    (is_dense && n_ao <= 256) && return n_ao
    cap = _ram_nb_cap(n_ao, ram_budget_gb, nk; is_dense=is_dense, is_3d=is_3d_periodic,
                      max_sparse_cap=(max(nf_est, n_span_est) >= 24 ? 384 : 320))
    base_span = max(nf_est, n_span_est)
    if is_dense
        min_need = max(128, 12 * max(nf_hint, base_span, 8), ceil(Int, 1.8 * max(base_span, 1)))
        soft_cap = max(256, base_span + 64)
        return clamp(min_need, min(n_ao, 96), min(n_ao, cap, soft_cap))
    end
    req = if is_3d_periodic && (n_span_est > nf_est || nf_est >= 12)
        nw_est = clamp(max(ceil(Int, 2.0 * max(nf_est, nf_hint, 1)), ceil(Int, 1.35 * max(base_span, 1))), 64, 224)
        # Task 3: keep >= 256 outer-buffer headroom on cheap-LU 3D metals (fixes Cu_4x4x4_Ni NB=128 regression)
        nb_floor_m = lu_mem_gb <= 1.5 ? 256 : 128
        max(nb_floor_m, ceil(Int, 1.8 * nw_est), base_span + 64)
    elseif n_span_est > nf_est || nf_est >= 12
        max(64, ceil(Int, 2.2 * max(base_span, nf_hint, 1)), base_span + 32)
    else
        base_f = max(nf_est, nf_hint, 1)
        lu_min = lu_mem_gb <= 1.0 ? 64 : 48
        max(lu_min, ceil(Int, 3.0 * base_f) + 16)
    end
    floor_need = min(max(48, base_span + 16), max(48, n_ao - 2))
    return clamp(req, min(floor_need, cap), min(n_ao - 2, cap))
end

"""
    next_bracket_num_band(cur_nb, n_ao; lu_mem_gb=0.5, ram_budget_gb=64.0,
                          nk=8, is_dense=false, is_3d_periodic=false) -> Union{Int,Nothing}

Return the next enlarged outer `num_band` when `WindowBracket.brackets_window` reports
an unbracketed target window, or `nothing` if already at the RAM/dimension cap.
"""
function next_bracket_num_band(
    cur_nb::Int,
    n_ao::Int;
    lu_mem_gb::Float64=0.5,
    ram_budget_gb::Float64=64.0,
    nk::Int=8,
    is_dense::Bool=false,
    is_3d_periodic::Bool=false,
)::Union{Int,Nothing}
    hard_cap = is_dense ? n_ao : min(n_ao - 2, _ram_nb_cap(n_ao, ram_budget_gb, nk; is_dense=false, is_3d=is_3d_periodic, max_sparse_cap=384))
    hard_cap = max(hard_cap, min(n_ao - 2, cur_nb))
    cur_nb >= hard_cap && return nothing
    prop = min(hard_cap, max(ceil(Int, 1.6 * cur_nb), cur_nb + 32))
    return prop > cur_nb ? prop : nothing
end

end # module AOWindowBudget
