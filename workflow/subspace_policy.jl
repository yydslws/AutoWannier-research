# Single source of truth for frozen-margin headroom and index-consistent split-pool policy.
#
# Solves BOTH sides of the 3D metal / dispersive band-edge trade-off simultaneously:
#   1. Index-Consistent Split Pooling: picks one constant global band slice [B_min..B_max]
#      of width N_W >= N_span = max_k(b_hi) - min_k(b_lo) + 1 and sets
#        nrv[k] = b_lo[k] - B_min,   nrc[k] = B_max - b_hi[k]
#      so valence (< wlo) and conduction (> whi) buffer pools NEVER mix across E_F
#      (zero Rayleigh-quotient ghosts) AND global band boundaries stay constant across k
#      (eliminating the 50/50 split dimensional branch cut / sigma_min(M) ~ 0).
#      On single-side VBM-only / CBM-only windows, sets B_max = max(b_hi) (nrc = 0) or
#      B_min = min(b_lo) (nrv = 0) so zero buffer bands jump across the band gap.
#   2. Safe fallback to unsplit `joint_manifold` when N_W < N_span or global offsets
#      are unavailable on varying-nf / gapless / single-side windows.
#   3. Caps automatic `frozen_margin` to preserve >= 30% unfrozen buffer when nf(k) varies.

module SubspacePolicy

export choose_frozen_margin,
       compute_index_consistent_split_pools,
       resolve_subspace_opt_mode

"""
    choose_frozen_margin(E, win, nw; requested_margin=nothing, allow_margin=true,
                         min_unfrozen_frac=0.30, candidates=(0.5, 0.3, 0.15)) -> Float64

Select the largest safe frozen-window margin `m` (eV) around `win = (wlo, whi)`.
When the target band count `nf(k)` varies across k-points (gapless metals or
dispersive band-edge windows), preserves at least `min_unfrozen_frac` (default 30%)
unfrozen buffer headroom (`nfz <= floor(Int, (1 - min_unfrozen_frac) * nw)`).
Explicit `requested_margin` overrides the automatic cap as long as `nfz <= nw - 1`.
"""
function choose_frozen_margin(
    E::AbstractVector{<:AbstractVector{<:Real}},
    win::Union{Nothing,Tuple{<:Real,<:Real},AbstractVector{<:Real}},
    nw::Int;
    requested_margin::Union{Nothing,Real}=nothing,
    allow_margin::Bool=true,
    min_unfrozen_frac::Float64=0.30,
    candidates=(0.5, 0.3, 0.15),
    gap_tol_eV::Float64=0.01,
)::Float64
    (!allow_margin || isnothing(win) || isempty(E) || nw <= 1) && return 0.0
    wlo, whi = Float64(win[1]), Float64(win[2])
    nf_k = Int[count(x -> wlo <= Float64(x) <= whi, e) for e in E]
    nf_varies = minimum(nf_k) != maximum(nf_k)

    if !isnothing(requested_margin)
        m = Float64(requested_margin)
        m <= 0.0 && return 0.0
        nfz = maximum(e -> count(x -> (wlo - m) <= Float64(x) <= (whi + m), e), E)
        return nfz <= nw - 1 ? m : 0.0
    end

    if nf_varies
        frz_win = Vector{Int}[findall(x -> wlo <= Float64(x) <= whi, e) for e in E]
        if !any(isempty, frz_win)
            lo_g, hi_g, _, _ = _side_gap_flags(E, frz_win, gap_tol_eV)
            # On gapless two-sided metals (both edges cut dispersive bands), an automatic margin
            # never reaches a gap and instead inflates global N_span while starving split pools.
            (!lo_g && !hi_g) && return 0.0
        end
    end

    max_nfz = nf_varies ? min(nw - 1, floor(Int, (1.0 - min_unfrozen_frac) * nw)) : (nw - 1)
    max_nfz < maximum(nf_k) && return 0.0

    for m_raw in candidates
        m = Float64(m_raw)
        nfz = maximum(e -> count(x -> (wlo - m) <= Float64(x) <= (whi + m), e), E)
        if nfz <= max_nfz
            return m
        end
    end
    return 0.0
end

function _side_gap_flags(
    E::AbstractVector{<:AbstractVector{<:Real}},
    frz_per_k::AbstractVector{<:AbstractVector{<:Integer}},
    gap_tol_eV::Float64;
    b_lo::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    b_hi::Union{Nothing,AbstractVector{<:Integer}}=nothing,
)
    min_e_lo = Inf
    max_e_below = -Inf
    max_e_hi = -Inf
    min_e_above = Inf
    has_below = false
    has_above = false
    for k in eachindex(E)
        ek = E[k]
        fk = frz_per_k[k]
        i_lo = Int(first(fk))
        i_hi = Int(last(fk))
        min_e_lo = min(min_e_lo, Float64(ek[i_lo]))
        max_e_hi = max(max_e_hi, Float64(ek[i_hi]))
        if i_lo > 1
            has_below = true
            max_e_below = max(max_e_below, Float64(ek[i_lo - 1]))
        end
        if i_hi < length(ek)
            has_above = true
            min_e_above = min(min_e_above, Float64(ek[i_hi + 1]))
        end
    end
    lo_idx_const = isnothing(b_lo) || (minimum(b_lo) == maximum(b_lo))
    hi_idx_const = isnothing(b_hi) || (minimum(b_hi) == maximum(b_hi))
    lo_gapped = !has_below || (lo_idx_const && (min_e_lo - max_e_below) >= gap_tol_eV)
    hi_gapped = !has_above || (hi_idx_const && (min_e_above - max_e_hi) >= gap_tol_eV)
    return lo_gapped, hi_gapped, has_below, has_above
end

"""
    compute_index_consistent_split_pools(E, frz_per_k, global_offsets, nw;
                                         gap_tol_eV=0.01) -> NamedTuple or Nothing

Compute global-index-consistent split buffer dimensions `(nrv, nrc)` over a single
constant global band slice `[B_min..B_max]` of width `nw`:
  - `b_lo[k] = global_offsets[k] + first(frz_per_k[k])`
  - `b_hi[k] = global_offsets[k] + last(frz_per_k[k])`
  - `n_span = maximum(b_hi) - minimum(b_lo) + 1`
  - `nrv[k] = b_lo[k] - B_min`, `nrc[k] = B_max - b_hi[k]`

Returns `nothing` if `nw < n_span`, any `frz_per_k[k]` is empty/non-contiguous, or the
outer band counts `length(E[k])` cannot accommodate a constant global slice `[B_min..B_max]`.
"""
function compute_index_consistent_split_pools(
    E::AbstractVector{<:AbstractVector{<:Real}},
    frz_per_k::AbstractVector{<:AbstractVector{<:Integer}},
    global_offsets::AbstractVector{<:Integer},
    nw::Int;
    gap_tol_eV::Float64=0.01,
    b_min_shift_frac::Float64=0.0,
    explicit_B_min::Union{Nothing,Int}=nothing,
)
    nk = length(E)
    (nk == 0 || length(frz_per_k) != nk || length(global_offsets) != nk || nw <= 0) && return nothing

    b_lo = Vector{Int}(undef, nk)
    b_hi = Vector{Int}(undef, nk)
    b_min_lo = typemin(Int)
    b_min_hi = typemax(Int)
    for k in 1:nk
        fk = frz_per_k[k]
        isempty(fk) && return nothing
        f1 = Int(first(fk))
        f2 = Int(last(fk))
        (f2 - f1 + 1 == length(fk)) || return nothing
        off_k = Int(global_offsets[k])
        nb_k = length(E[k])
        b_lo[k] = off_k + f1
        b_hi[k] = off_k + f2
        # Local outer-band capacity constraints:
        #   nrv[k] = b_lo[k] - B_min <= f1 - 1       => B_min >= off_k + 1
        #   nrc[k] = B_min + nw - 1 - b_hi[k] <= nb_k - f2 => B_min <= off_k + nb_k - nw + 1
        b_min_lo = max(b_min_lo, off_k + 1)
        b_min_hi = min(b_min_hi, off_k + nb_k - nw + 1)
    end

    min_b_lo = minimum(b_lo)
    max_b_hi = maximum(b_hi)
    n_span = max_b_hi - min_b_lo + 1
    nw < n_span && return nothing

    # Global frozen-coverage constraints:
    #   nrv[k] >= 0 => B_min <= min_b_lo
    #   nrc[k] >= 0 => B_min >= max_b_hi - nw + 1
    b_min_lo = max(b_min_lo, max_b_hi - nw + 1)
    b_min_hi = min(b_min_hi, min_b_lo)
    b_min_lo > b_min_hi && return nothing

    lo_gapped, hi_gapped, _, _ = _side_gap_flags(E, frz_per_k, gap_tol_eV; b_lo=b_lo, b_hi=b_hi)
    if hi_gapped && !lo_gapped
        # VBM-only band-edge window: keep buffer strictly in valence (nrc = 0 when b_hi const)
        policy = "vbm_valence_only"
        b_min_ideal = max_b_hi - nw + 1
    elseif lo_gapped && !hi_gapped
        # CBM-only band-edge window: keep buffer strictly in conduction (nrv = 0 when b_lo const)
        policy = "cbm_conduction_only"
        b_min_ideal = min_b_lo
    else
        # Two-sided metal or isolated manifold: symmetric excess padding around [min_b_lo..max_b_hi]
        policy = (lo_gapped && hi_gapped) ? "isolated_symmetric" : "metal_symmetric"
        excess = nw - n_span
        b_min_ideal = min_b_lo - (excess ÷ 2)
    end

    B0 = clamp(b_min_ideal, b_min_lo, b_min_hi)
    # Task 31: move the global start by a fraction of the excess (NW - N_span); negative gives
    # the LOWER side more dimensions, positive the upper side. Same global slice at every k.
    shift = round(Int, b_min_shift_frac * (nw - n_span))
    B_min = isnothing(explicit_B_min) ? clamp(B0 + shift, b_min_lo, b_min_hi) : clamp(Int(explicit_B_min), b_min_lo, b_min_hi)
    B_max = B_min + nw - 1
    nrv = Int[b_lo[k] - B_min for k in 1:nk]
    nrc = Int[B_max - b_hi[k] for k in 1:nk]
    if !(any(>(0), nrv) || any(>(0), nrc))
        return nothing
    end
    return (; B_min, B_max, n_span, nrv, nrc, policy, B0, B_lo=b_min_lo, B_hi=b_min_hi)
end

"""
    resolve_subspace_opt_mode(requested_mode, E, win, frz_bounds, ef;
                              target_local_ids=nothing, global_offsets=nothing, nw=nothing,
                              force_split=false, gap_tol_eV=0.01) -> (mode, reason, split_plan)

Resolve the safest subspace optimization mode for `requested_mode == "split_joint_manifold"`:
  1. When `global_offsets` and `nw` are supplied and `nw >= N_span` fits inside the outer
     band manifold, returns `("split_joint_manifold", "index_consistent_<policy>", plan)` so
     both Rayleigh-quotient ghosts AND dimensional branch cuts are eliminated simultaneously!
  2. Otherwise, falls back to unsplit `"joint_manifold"` whenever `nf(k)` varies, any k has
     empty frozen set, or the window is gapless / single-side band-edge; preserves legacy
     `"split_joint_manifold"` strictly for isolated constant-`nf` gapped manifolds.
"""
function resolve_subspace_opt_mode(
    requested_mode::AbstractString,
    E::AbstractVector{<:AbstractVector{<:Real}},
    win::Union{Nothing,Tuple{<:Real,<:Real},AbstractVector{<:Real}},
    frz_bounds::Union{Nothing,AbstractVector{<:Real}},
    ef::Real;
    target_local_ids::Union{Nothing,AbstractVector{<:AbstractVector{<:Integer}}}=nothing,
    global_offsets::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    nw::Union{Nothing,Integer}=nothing,
    force_split::Bool=false,
    gap_tol_eV::Float64=0.01,
    b_min_shift_frac::Float64=0.0,
    explicit_B_min::Union{Nothing,Int}=nothing,
)
    mode_s = String(requested_mode)
    if mode_s != "split_joint_manifold" || force_split || isempty(E)
        return mode_s, "unchanged", nothing
    end

    ef_f = Float64(ef)
    frz_per_k = Vector{Vector{Int}}(undef, length(E))
    if !isnothing(target_local_ids)
        for k in eachindex(E)
            frz_per_k[k] = sort(Int[Int(i) for i in target_local_ids[k]])
        end
    elseif !isnothing(frz_bounds) && length(frz_bounds) == 2
        lo_f = ef_f + Float64(frz_bounds[1])
        hi_f = ef_f + Float64(frz_bounds[2])
        for k in eachindex(E)
            frz_per_k[k] = findall(x -> lo_f <= Float64(x) <= hi_f, E[k])
        end
    elseif !isnothing(win) && length(win) == 2
        lo_f, hi_f = Float64(win[1]), Float64(win[2])
        for k in eachindex(E)
            frz_per_k[k] = findall(x -> lo_f <= Float64(x) <= hi_f, E[k])
        end
    else
        return mode_s, "unchanged", nothing
    end

    any(isempty, frz_per_k) && return "joint_manifold", "empty_frozen_k", nothing

    nf_min = minimum(length, frz_per_k)
    nf_max = maximum(length, frz_per_k)
    nf_varies = (nf_min != nf_max)
    lo_gapped, hi_gapped, _, _ = _side_gap_flags(E, frz_per_k, gap_tol_eV)

    if !isnothing(global_offsets) && !isnothing(nw)
        plan = compute_index_consistent_split_pools(
            E, frz_per_k, global_offsets, Int(nw); gap_tol_eV=gap_tol_eV, b_min_shift_frac=b_min_shift_frac,
            explicit_B_min=explicit_B_min
        )
        if !isnothing(plan)
            return "split_joint_manifold", "index_consistent_" * plan.policy, plan
        end
        if nf_varies || !(lo_gapped && hi_gapped)
            return "joint_manifold", "insufficient_span_for_split", nothing
        end
    end

    if nf_varies
        return "joint_manifold", "varying_nf_across_k", nothing
    end
    if !(lo_gapped && hi_gapped)
        reason = (!lo_gapped && !hi_gapped) ? "gapless_window" : "single_side_band_edge"
        return "joint_manifold", reason, nothing
    end
    return "split_joint_manifold", "isolated_constant_nf", nothing
end

end # module SubspacePolicy
