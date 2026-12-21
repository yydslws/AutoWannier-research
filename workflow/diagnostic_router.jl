# Orthogonal error attribution, monotonic N_W escalation, and anisotropic k-mesh router.
#
# Prevents blind simultaneous parameter inflation (especially expensive supercell
# k-mesh refinement on top of disentanglement failures or insufficient N_W).

module DiagnosticRouter

using LinearAlgebra
include(joinpath(@__DIR__, "trial_compare.jl"))   # task 28: one source for "did this change help"
include(joinpath(@__DIR__, "diagnose_metal.jl"))  # tasks 37/39: metal branch of diagnose_failure

export axis_hr_edge_meV,
       propose_anisotropic_kmesh,
       propose_nw_escalation,
       action_made_progress,
       evaluate_global_gain,
       diagnose_failure

function _is_hex_plane(B::AbstractMatrix{<:Real}, periodic_axes)::Bool
    active = [i for i in 1:3 if Bool(periodic_axes[i])]
    length(active) < 2 && return false
    b1 = @view(B[:, active[1]])
    b2 = @view(B[:, active[2]])
    n1 = sqrt(sum(abs2, b1))
    n2 = sqrt(sum(abs2, b2))
    (n1 < 1e-12 || n2 < 1e-12) && return false
    cos12 = sum(b1 .* b2) / (n1 * n2)
    return abs(n1 / n2 - 1.0) < 0.05 && abs(abs(cos12) - 0.5) < 0.08
end

function _read_hr_cells_and_maxabs(hr_path::AbstractString)
    isfile(hr_path) || return Tuple{NTuple{3,Int},Float64}[]
    lines = readlines(hr_path)
    length(lines) < 4 && return Tuple{NTuple{3,Int},Float64}[]
    nr = tryparse(Int, strip(lines[3]))
    (isnothing(nr) || nr <= 0) && return Tuple{NTuple{3,Int},Float64}[]
    nw_lines = cld(nr, 15)
    idx = 4 + nw_lines
    cell_max = Dict{NTuple{3,Int},Float64}()
    for lno in idx:length(lines)
        ps = split(lines[lno])
        length(ps) < 7 && continue
        r1 = tryparse(Int, ps[1]); r2 = tryparse(Int, ps[2]); r3 = tryparse(Int, ps[3])
        re = tryparse(Float64, ps[6]); imv = tryparse(Float64, ps[7])
        (isnothing(r1) || isnothing(r2) || isnothing(r3) || isnothing(re) || isnothing(imv)) && continue
        key = (r1, r2, r3)
        val = hypot(re, imv)
        val > get(cell_max, key, 0.0) && (cell_max[key] = val)
    end
    return [(k, v) for (k, v) in cell_max]
end

"""
    axis_hr_edge_meV(hr_source, H_R_blocks, mesh, periodic_axes) -> Vector{Float64}

Compute per-axis boundary hopping amplitude `max_{|R_a| >= floor(N_a/2)} |H_W(R)|` in meV.
Accepts either a `wannier90_hr.dat` path (`hr_source::AbstractString`) or `(cells, H_R_blocks)`.
"""
function axis_hr_edge_meV(
    hr_source,
    H_R_blocks,
    mesh::AbstractVector{<:Integer},
    periodic_axes,
)::Vector{Float64}
    pairs = if hr_source isa AbstractString && isnothing(H_R_blocks)
        _read_hr_cells_and_maxabs(hr_source)
    elseif hr_source isa AbstractVector && !isnothing(H_R_blocks)
        Tuple{NTuple{3,Int},Float64}[
            ((Int(c[1]), Int(c[2]), Int(c[3])), maximum(abs, H_R_blocks[i]))
            for (i, c) in enumerate(hr_source) if !isempty(H_R_blocks[i])
        ]
    elseif hr_source isa AbstractDict
        Tuple{NTuple{3,Int},Float64}[
            ((Int(c[1]), Int(c[2]), Int(c[3])), maximum(abs, blk))
            for (c, blk) in hr_source if !isempty(blk)
        ]
    else
        Tuple{NTuple{3,Int},Float64}[]
    end
    out = zeros(Float64, 3)
    isempty(pairs) && return out
    for ax in 1:3
        Bool(periodic_axes[ax]) || continue
        m = max(1, Int(mesh[ax]))
        r_cut = max(1, fld(m, 2))
        mx = 0.0
        for (c, v) in pairs
            abs(c[ax]) >= r_cut && v > mx && (mx = v)
        end
        out[ax] = mx * 1000.0
    end
    return out
end

"""
    propose_anisotropic_kmesh(mesh, periodic_axes, B, axis_edge_meV, tol_meV; ...) -> Union{Vector{Int},Nothing}

Selectively refine ONLY periodic axes whose Wigner-Seitz boundary hopping exceeds
`max(0.5 * tol_meV, 0.5)` meV (or all active axes if `force_all_active=true` and `axis_edge_meV` is zero).
Supports hexagonal `1->3->6->9->12`, 3D `1->2->3->4->5->6->8`, and 2D/1D `1->2->4->6->8` ladders within RAM/node caps.
"""
function propose_anisotropic_kmesh(
    mesh::AbstractVector{<:Integer},
    periodic_axes,
    B::AbstractMatrix{<:Real},
    axis_edge_meV::AbstractVector{<:Real},
    tol_meV::Real;
    is_dense::Bool=false,
    lu_mem_gb::Float64=0.5,
    ram_budget_gb::Float64=64.0,
    force_all_active::Bool=false,
    nk_fits::Function=(m -> false),
)::Union{Vector{Int},Nothing}
    active = [Bool(periodic_axes[i]) for i in 1:3]
    ndim = count(active)
    ndim == 0 && return nothing
    if ndim == 3 && !is_dense && lu_mem_gb > 0.35 * ram_budget_gb
        return nothing
    elseif !is_dense && lu_mem_gb > 0.65 * ram_budget_gb
        return nothing
    end
    hex = _is_hex_plane(B, active)
    per_idx = findall(active)
    hex_axes = (hex && length(per_idx) >= 2) ? per_idx[1:2] : Int[]
    edge_thr = max(0.5 * Float64(tol_meV), 0.5)
    has_edge_signal = any(i -> active[i] && Float64(axis_edge_meV[i]) > 0.0, 1:3)

    next_mesh = Int[Int(mesh[i]) for i in 1:3]
    for ax in 1:3
        active[ax] || continue
        need_ax = has_edge_signal ? (Float64(axis_edge_meV[ax]) > edge_thr) : force_all_active
        need_ax || continue
        cur = Int(mesh[ax])
        if ax in hex_axes
            if cur < 3
                next_mesh[ax] = 3
            elseif cur < 6
                next_mesh[ax] = 6
            elseif cur < 9
                next_mesh[ax] = 9
            elseif cur < 12
                next_mesh[ax] = 12
            end
        elseif ndim == 3
            if cur < 2
                next_mesh[ax] = 2
            elseif cur < 3
                next_mesh[ax] = 3
            elseif cur < 4
                next_mesh[ax] = 4
            elseif cur < 5
                next_mesh[ax] = 5
            elseif cur < 6
                next_mesh[ax] = 6
            elseif cur < 8
                next_mesh[ax] = 8
            end
        else
            if cur < 2
                next_mesh[ax] = 2
            elseif cur < 4
                next_mesh[ax] = 4
            elseif cur < 6
                next_mesh[ax] = 6
            elseif cur < 8
                next_mesh[ax] = 8
            end
        end
    end
    next_mesh == Int.(mesh) && return nothing
    max_nk = if is_dense
        144
    elseif ndim <= 2 && lu_mem_gb <= min(1.0, 0.05 * ram_budget_gb)
        144
    elseif ndim <= 2 && lu_mem_gb <= max(2.0, 0.25 * ram_budget_gb)
        81
    elseif ndim == 3 && lu_mem_gb <= min(1.0, 0.05 * ram_budget_gb)
        125
    elseif lu_mem_gb <= max(2.0, 0.25 * ram_budget_gb)
        64
    else
        36
    end
    (prod(next_mesh) <= max_nk || nk_fits(next_mesh)) || return nothing   # task 42: resource check may lift the fixed cap
    return next_mesh
end

"""
    propose_nw_escalation(cur_nws, nf, n_span, nb; is_metal=false, spinful=false, max_steps=3)

Propose monotonic upward `N_W` escalation candidates strictly inside `nb_headroom`,
and signal `needs_nb_expand` when reaching larger capacity requires solving more outer AO bands.
"""
function propose_nw_escalation(
    cur_nws::AbstractVector{<:Integer},
    nf::Int,
    n_span::Int,
    nb::Int;
    is_metal::Bool=false,
    spinful::Bool=false,
    max_steps::Int=3,
)
    cur_max = isempty(cur_nws) ? max(nf, n_span) : maximum(Int, cur_nws)
    headroom = nb > 6 ? min(nb - 2, floor(Int, 0.85 * nb)) : (nb - 1)
    headroom = max(headroom, max(nf, 1))
    step_inc = max(8, nf)
    cands = Int[]
    w = max(cur_max + step_inc, ceil(Int, 1.5 * max(cur_max, 1)), n_span)
    first_desired = spinful && isodd(w) ? w + 1 : w
    cur_w = first_desired
    while length(cands) < max_steps && cur_w <= headroom
        w_adj = spinful && isodd(cur_w) ? (cur_w + 1 <= headroom ? cur_w + 1 : cur_w - 1) : cur_w
        if w_adj > cur_max && !(w_adj in cands)
            push!(cands, w_adj)
        end
        nxt = max(cur_w + step_inc, ceil(Int, 1.5 * cur_w))
        nxt <= cur_w && (nxt = cur_w + (spinful ? 2 : 1))
        cur_w = nxt
    end
    meta_cap = is_metal ? max(n_span + 24, 192) : max(n_span + 16, 48)
    needs_nb_expand = isempty(cands) || (first_desired > headroom && cur_max < min(meta_cap, 3 * cur_max))
    return (; candidates=cands, needs_nb_expand, desired_nw=first_desired, headroom=headroom)
end

"""
    action_made_progress(prev_rms, prev_missing, prev_ghosts, cur_rms, cur_missing, cur_ghosts, tol_meV) -> Bool

Return `true` only if the action meaningfully reduced missing or spurious bands without a
material rise of the other class, or reduced RMS while neither count rose. A trade-off
(e.g. Split 0/79 -> Joint 135/0) is NOT progress of the action: both results are kept and the
route comparison decides (TrialCompare.compare_trials).
"""
function action_made_progress(
    prev_rms::Float64,
    prev_missing::Int,
    prev_ghosts::Int,
    cur_rms::Float64,
    cur_missing::Int,
    cur_ghosts::Int,
    tol_meV::Real,
)::Bool
    isfinite(cur_rms) || return false
    isfinite(prev_rms) || return true
    rms_gain = (prev_rms - cur_rms) > max(0.05 * prev_rms, 0.25 * Float64(tol_meV))
    (prev_missing == typemax(Int) || prev_ghosts == typemax(Int)) &&
        return rms_gain || cur_missing < prev_missing || cur_ghosts < prev_ghosts
    v = TrialCompare.compare_trials(
        Dict{String,Any}("rms" => prev_rms, "sp" => prev_ghosts, "ms" => prev_missing),
        Dict{String,Any}("rms" => cur_rms, "sp" => cur_ghosts, "ms" => cur_missing);
        tol_meV=tol_meV, count_abs=1, count_rel=0.0,
    )
    v === :tradeoff && return false
    counts_not_worse = cur_missing <= prev_missing && cur_ghosts <= prev_ghosts
    return v === :improved || (rms_gain && counts_not_worse)
end

"""
    evaluate_global_gain(rms_old, ms_old, gh_old, rms_new, ms_new, gh_new, dt_s, tol_meV;
                         no_gain_streak=0, has_untried_kmesh=false, kmesh_refined_once=false)

Track global time-normalized progress `G = (RMS_old - RMS_new) / dt`. Stop returning the
best model once `no_gain_streak` reaches the global cap, unless an untried physically
justified k-mesh refinement remains (`force_kmesh_first=true`).
"""
function evaluate_global_gain(
    rms_old::Float64,
    ms_old::Int,
    gh_old::Int,
    rms_new::Float64,
    ms_new::Int,
    gh_new::Int,
    dt_s::Real,
    tol_meV::Real;
    no_gain_streak::Int=0,
    has_untried_kmesh::Bool=false,
    kmesh_refined_once::Bool=false,
)
    tol = Float64(tol_meV)
    dt = max(Float64(dt_s), 1e-3)
    gain_meV_per_s = (isfinite(rms_old) && isfinite(rms_new)) ? (rms_old - rms_new) / dt : Inf
    disc_improved = (ms_old < typemax(Int) && ms_new < ms_old) || (gh_old < typemax(Int) && gh_new < gh_old)
    disc_non_worse = ms_new <= ms_old && gh_new <= gh_old
    rms_enough = !isfinite(rms_old) || (isfinite(rms_new) && (rms_old - rms_new) > max(0.03 * rms_old, 0.15 * tol))
    rate_enough = !isfinite(gain_meV_per_s) || dt < 60.0 || (gain_meV_per_s * 60.0 >= 0.05 * tol)
    global_prog = isfinite(rms_new) && (disc_improved || (disc_non_worse && rms_enough && rate_enough))
    new_streak = global_prog ? 0 : (no_gain_streak + 1)
    limit = kmesh_refined_once ? 2 : 3
    should_stop = false
    force_kmesh_first = false
    if new_streak >= limit
        if has_untried_kmesh
            force_kmesh_first = true
        else
            should_stop = true
        end
    end
    return (; global_prog, new_streak, gain_meV_per_s, should_stop, force_kmesh_first)
end

"""
    diagnose_failure(best_res; tol_meV, nf, n_span, nb, nw_saturated, axis_edge_meV,
                     next_mesh, can_expand_nb, converged_opt=true, ao_bracket_ok=true,
                     prev_rms=Inf, prev_missing=typemax(Int), prev_ghosts=typemax(Int),
                     action_stall_counts=Dict{String,Int}(), exhausted_actions=Set{String}(),
                     coarse_mesh=false) -> Dict{String,Any}

Map measured Wannier metrics onto one orthogonal root cause and targeted single action.
Never recommends k-mesh refinement when `ghosts > 2` or `m_min_sv < sv_kmesh_thr`.
Automatically switches to the next viable action family once an action stalls twice
(`action_stall_counts[fam] >= 2`), and emits `diminishing_returns` only when no
meaningful RMS / missing / ghost improvement remains across viable actions.
"""
function diagnose_failure(
    best_res::Union{Nothing,AbstractDict};
    tol_meV::Real,
    nf::Int,
    n_span::Int,
    nb::Int,
    nw_saturated::Bool,
    axis_edge_meV::AbstractVector{<:Real},
    next_mesh::Union{Nothing,AbstractVector{<:Integer}},
    can_expand_nb::Bool,
    converged_opt::Bool=true,
    ao_bracket_ok::Bool=true,
    prev_rms::Float64=Inf,
    prev_missing::Int=typemax(Int),
    prev_ghosts::Int=typemax(Int),
    action_stall_counts::AbstractDict{String,Int}=Dict{String,Int}(),
    exhausted_actions::AbstractSet{String}=Set{String}(),
    coarse_mesh::Bool=false,
    metal_nw_step_weak::Bool=false,
    metal_on_refined::Bool=false,
    metal_search=nothing,
)::Dict{String,Any}
    avail(fam::String) = !(fam in exhausted_actions) && get(action_stall_counts, fam, 0) < 2
    stalled_any = any(v -> v >= 2, values(action_stall_counts))
    tol = Float64(tol_meV)
    max_edge = isempty(axis_edge_meV) ? 0.0 : Float64(maximum(axis_edge_meV))
    stalls_dict = Dict{String,Int}(k => v for (k, v) in action_stall_counts if v > 0)

    if !ao_bracket_ok || isnothing(best_res)
        diag, act, fam = if can_expand_nb && avail("expand_num_band")
            ("ao_coverage_insufficient", "expand_num_band", "expand_num_band")
        elseif stalled_any
            ("diminishing_returns", "stop_report_boundary", "stop")
        else
            ("boundary_reached", "stop_report_boundary", "stop")
        end
        return Dict{String,Any}(
            "diagnosis" => diag,
            "recommended_action" => act,
            "action_family" => fam,
            "rms_meV" => nothing, "ghosts" => nothing, "missing" => nothing, "num_wann" => nothing,
            "m_min_sv" => nothing,
            "max_axis_edge_meV" => round(max_edge; digits=4),
            "next_mesh" => isnothing(next_mesh) ? nothing : collect(Int, next_mesh),
            "stalled_actions" => stalls_dict,
        )
    end

    em = get(best_res, "edge_match", nothing)
    if !isnothing(em)
        return _diagnose_metal(best_res, em; tol=tol, nf=nf, n_span=n_span, nw_saturated=nw_saturated,
                               next_mesh=next_mesh, can_expand_nb=can_expand_nb, converged_opt=converged_opt,
                               avail=avail, stall=action_stall_counts, max_edge=max_edge, stalls_dict=stalls_dict,
                               nw_step_weak=metal_nw_step_weak, on_refined=metal_on_refined, search=metal_search)
    end
    rms = Float64(something(get(best_res, "target_rms_meV", Inf), Inf))
    gh = Int(something(get(best_res, "spurious_count", get(best_res, "ghost_states", 0)), 0))
    ms = Int(something(get(best_res, "unmatched_targets", get(best_res, "missing_count", 0)), 0))
    nw = Int(get(best_res, "num_wann", nf))
    m_min = Float64(something(get(best_res, "m_min_sv", 1.0), 1.0))

    sv_kmesh_thr = coarse_mesh ? 0.12 : 0.25
    edge_thr = max(0.5 * tol, 0.5)
    progressed = !isfinite(prev_rms) || action_made_progress(prev_rms, prev_missing, prev_ghosts, rms, ms, gh, tol)

    diag, act, fam = if gh > 2 || m_min < 0.10
        if gh == 0 && ms == 0 && coarse_mesh && !isnothing(next_mesh) && max_edge > max(5.0 * tol, 10.0) && avail("refine_kmesh")
            ("kmesh_aliasing", "refine_anisotropic_kmesh", "refine_kmesh")
        elseif avail("disentangle")
            ("disentanglement_failure", "switch_disentanglement_or_smooth_freeze", "disentangle")
        elseif !isnothing(next_mesh) && max_edge > edge_thr && avail("refine_kmesh")
            ("kmesh_aliasing", "refine_anisotropic_kmesh", "refine_kmesh")
        elseif !nw_saturated && avail("escalate_nw")
            ("capacity_insufficient", "escalate_nw", "escalate_nw")
        elseif can_expand_nb && (!ao_bracket_ok || nw_saturated) && avail("expand_num_band")
            (ao_bracket_ok ? "capacity_insufficient" : "ao_coverage_insufficient", "expand_num_band", "expand_num_band")
        elseif !converged_opt && avail("polish_opt")
            ("optimizer_unconverged", "polish_optimizer_budget", "polish_opt")
        elseif stalled_any || (isfinite(prev_rms) && !progressed)
            ("diminishing_returns", "stop_report_boundary", "stop")
        else
            ("boundary_reached", "stop_report_boundary", "stop")
        end
    elseif nw < max(nf, n_span) && avail("escalate_nw")
        act_c = (nw_saturated && can_expand_nb) ? "expand_nw_and_outer_nb" : "escalate_nw"
        ("capacity_insufficient", act_c, "escalate_nw")
    elseif gh == 0 && ms == 0 && m_min >= sv_kmesh_thr && !isnothing(next_mesh) && max_edge > max(2.0 * tol, 2.0) && avail("refine_kmesh")
        ("kmesh_aliasing", "refine_anisotropic_kmesh", "refine_kmesh")
    elseif ((ms > 0 && !nw_saturated) || (m_min >= sv_kmesh_thr && rms > tol && !nw_saturated && max_edge <= max(1.0, 2.0 * tol))) && avail("escalate_nw")
        act_c = (nw_saturated && can_expand_nb) ? "expand_nw_and_outer_nb" : "escalate_nw"
        ("capacity_insufficient", act_c, "escalate_nw")
    elseif gh == 0 && ms == 0 && rms <= 2.0 * tol && max_edge <= max(2.0 * tol, 2.0) && !converged_opt && avail("polish_opt")
        ("optimizer_unconverged", "polish_optimizer_budget", "polish_opt")
    elseif gh <= 2 && m_min >= sv_kmesh_thr && !isnothing(next_mesh) && (max_edge > edge_thr || nw_saturated || !avail("escalate_nw")) && avail("refine_kmesh")
        ("kmesh_aliasing", "refine_anisotropic_kmesh", "refine_kmesh")
    elseif nw_saturated && can_expand_nb && (ms > 0 || rms > tol || max_edge <= max(2.0 * tol, 2.0)) && avail("expand_num_band")
        ("capacity_insufficient", "expand_num_band", "expand_num_band")
    elseif !nw_saturated && rms > tol && avail("escalate_nw")
        ("capacity_insufficient", "escalate_nw", "escalate_nw")
    elseif (gh > 0 || ms > 0 || rms > tol) && avail("disentangle")
        ("disentanglement_failure", "switch_disentanglement_or_smooth_freeze", "disentangle")
    elseif !converged_opt && avail("polish_opt")
        ("optimizer_unconverged", "polish_optimizer_budget", "polish_opt")
    elseif stalled_any || (isfinite(prev_rms) && !progressed)
        ("diminishing_returns", "stop_report_boundary", "stop")
    else
        ("boundary_reached", "stop_report_boundary", "stop")
    end

    return Dict{String,Any}(
        "diagnosis" => diag,
        "recommended_action" => act,
        "action_family" => fam,
        "rms_meV" => isfinite(rms) ? rms : nothing,
        "ghosts" => gh,
        "missing" => ms,
        "num_wann" => nw,
        "m_min_sv" => m_min,
        "max_axis_edge_meV" => round(max_edge; digits=4),
        "next_mesh" => isnothing(next_mesh) ? nothing : collect(Int, next_mesh),
        "stalled_actions" => stalls_dict,
    )
end

end # module DiagnosticRouter
