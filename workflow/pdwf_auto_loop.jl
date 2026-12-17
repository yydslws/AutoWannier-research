# Single-AO-solve in-memory unsupervised self-check & auto-optimization loop (PDWFAutoLoop).
#
# Reuses the cached eigenstate pool (E, C, S, K) and precomputed S(k) C(k) in RAM to:
#   1. Compute native non-orthogonal LCAO projectability p_{nk}(A) once per shell subset A.
#   2. Sweep (pmax, pmin) thresholds in memory (seconds per trial, zero extra AO solves, zero disk I/O).
#   3. Evaluate the 3-criterion UnsupervisedGate (spread, |H_W(R_edge)| < 1 meV, coarse-grid ghosts/missing).
#   4. Escalate N_W upward along complete atomic shells (metals up to >= 0.75 * N_atom) if gate fails.

module PDWFAutoLoop

using LinearAlgebra
using ..LCAOProjectability
using ..UnsupervisedGate
using ..OuterBufferPolicy
using ..SubspacePolicy

export run_inmemory_search!

function _trial_cfg(base_cfg::AbstractDict, nw::Int, pmax::Float64, pmin::Float64,
                    sub_mode::String, win, use_ob::Bool, E_vec;
                    screening_iters::Int=200, screening_seconds::Float64=25.0,
                    split_plan=nothing)
    c = deepcopy(Dict{String,Any}(base_cfg))
    c["num_wann"] = nw
    c["init_method"] = "lcao_pdwf"
    c["scdm_frozen"] = false
    c["pdwf_pmax"] = pmax
    c["pdwf_pmin"] = pmin
    c["screening_mode"] = true
    c["subspace_opt_mode"] = sub_mode
    c["use_MLWF"] = true
    c["mlwf_optimizer"] = get(base_cfg, "mlwf_optimizer", "lbfgs")
    c["mlwf_iterations"] = min(Int(get(base_cfg, "mlwf_iterations", 400)), 300)
    c["mlwf_seconds"] = min(Float64(get(base_cfg, "mlwf_seconds", 120.0)), screening_seconds)
    if sub_mode == "damped_smv"
        c["subspace_opt_alpha"] = 0.5
        c["subspace_opt_lambda"] = 0.0
        c["subspace_opt_prox"] = 0.0
        c["subspace_opt_iters"] = screening_iters
        c["subspace_opt_seconds"] = screening_seconds
    elseif sub_mode in ("split_joint_manifold", "joint_manifold")
        c["subspace_opt_optimizer"] = "lbfgs"
        c["subspace_opt_iters"] = screening_iters
        c["subspace_opt_seconds"] = screening_seconds
        c["subspace_opt_post_mlwf"] = true
        c["subspace_opt_post_mlwf_iters"] = min(screening_iters, 200)
        c["subspace_opt_post_mlwf_seconds"] = screening_seconds
        if sub_mode == "split_joint_manifold" && !isnothing(split_plan)
            c["subspace_opt_split_nrv"] = split_plan.nrv
            c["subspace_opt_split_nrc"] = split_plan.nrc
        elseif sub_mode == "joint_manifold" && use_ob && !isnothing(win)
            c["subspace_opt_target_window_eV"] = [Float64(win[1]), Float64(win[2])]
            c["subspace_opt_ghost_weight"] = Float64(get(base_cfg, "subspace_opt_ghost_weight", 5.0))
            c["subspace_opt_ghost_guard_eV"] = Float64(get(base_cfg, "subspace_opt_ghost_guard_eV", 0.02))
            c["subspace_opt_energy_weight"] = Float64(get(base_cfg, "subspace_opt_energy_weight", 0.5))
            c["subspace_opt_energy_tau_eV"] = OuterBufferPolicy.recommend_energy_tau(
                E_vec, (Float64(win[1]), Float64(win[2])), nw
            )
        end
    end
    return c
end

"""
    run_inmemory_search!(pre, d, base_cfg, data, mesh, ef, win, target_ids, opts; ...)

Run the complete in-memory LCAO-PDWF + UnsupervisedGate self-check & auto-escalation loop.
Returns the winning configuration, initial subspace bundle, gate diagnostics, and trial log.
"""
function run_inmemory_search!(
    pre::AbstractString,
    d,
    base_cfg::AbstractDict,
    data,
    mesh::AbstractVector{<:Integer},
    ef::Float64,
    win,
    target_ids,
    opts::AbstractDict;
    isspinful::Bool=false,
    periodic_axes=nothing,
    is_metal::Bool=false,
    nw_init::Int=8,
    global_offsets_fn::Union{Nothing,Function}=nothing,
    parse_shells_fn::Function,
    job_run_fn::Function,
)
    t0 = time()
    # Helper to slice data uniformly across all k-points by per-k index lists or shared UnitRange
    function _slice_data_per_k(dat, keep_k::Vector{Vector{Int}}, offset_shift::Int=0)
        K_sl = [typeof(kp)(kp.k_index, kp.n_neighbors,
                    [typeof(nb)(nb.k_index, nb.b_vector, nb.weight, nb.overlap[keep_k[ik], keep_k[nb.k_index]])
                     for nb in kp.neighbors])
                for (ik, kp) in enumerate(dat.K)]
        return merge(dat, (;
            E=[dat.E[ik][keep_k[ik]] for ik in eachindex(dat.E)],
            C=[dat.C[ik][:, keep_k[ik]] for ik in eachindex(dat.C)],
            K=K_sl,
            offset=dat.offset + offset_shift,
        ))
    end

    # Single-side band-gap isolation (pure spectral geometry, zero material hardcoding):
    # On a VBM-only valence-edge window (global gap >= 0.10 eV above whi) or CBM-only conduction-edge
    # window (global gap >= 0.10 eV below wlo), exclude opposite-side bands across the fundamental gap
    # whenever the same-side pool already covers nw_init with buffer headroom (prevents cross-gap ghosts!).
    if !isnothing(win)
        wlo_g, whi_g = Float64(win[1]), Float64(win[2])
        gap_thr = 0.10
        hi_gapped = all(e -> !any(x -> whi_g < x < whi_g + gap_thr, e), data.E) &&
                    any(e -> any(x -> x >= whi_g + gap_thr, e), data.E)
        lo_gapped = all(e -> !any(x -> wlo_g - gap_thr < x < wlo_g, e), data.E) &&
                    any(e -> any(x -> x <= wlo_g - gap_thr, e), data.E)
        nf_win_max = maximum(e -> count(x -> wlo_g <= x <= whi_g, e), data.E)
        if hi_gapped && !lo_gapped
            val_cnts = [count(x -> x <= whi_g + 0.05, e) for e in data.E]
            n_val = minimum(val_cnts)
            if n_val >= max(nf_win_max + 4, 16) && n_val < length(data.E[1])
                keep_v = [collect((val_cnts[ik] - n_val + 1):val_cnts[ik]) for ik in eachindex(data.E)]
                data = _slice_data_per_k(data, keep_v, val_cnts[1] - n_val)
                nw_cap_v = max(nf_win_max + 4, floor(Int, 0.72 * n_val))
                if nw_init > nw_cap_v
                    nw_init = isspinful ? (iseven(nw_cap_v) ? nw_cap_v : nw_cap_v - 1) : nw_cap_v
                end
                @info "PDWFAutoLoop isolated VBM valence-only pool ($n_val bands <= $(round(whi_g+0.05; digits=3)) eV; nw_init=$nw_init; excluded conduction bands across gap)"
            end
        elseif lo_gapped && !hi_gapped
            cond_ids = [findall(x -> x >= wlo_g - 0.05, e) for e in data.E]
            n_cond = minimum(length, cond_ids)
            if n_cond >= max(nf_win_max + 4, 16) && n_cond < length(data.E[1])
                keep_c = [cond_ids[ik][1:n_cond] for ik in eachindex(data.E)]
                data = _slice_data_per_k(data, keep_c, first(cond_ids[1]) - 1)
                nw_cap_c = max(nf_win_max + 4, floor(Int, 0.72 * n_cond))
                if nw_init > nw_cap_c
                    nw_init = isspinful ? (iseven(nw_cap_c) ? nw_cap_c : nw_cap_c - 1) : nw_cap_c
                end
                @info "PDWFAutoLoop isolated CBM conduction-only pool ($n_cond bands >= $(round(wlo_g-0.05; digits=3)) eV; nw_init=$nw_init; excluded valence bands across gap)"
            end
        end
    end
    # On full-dense cells (nb_avail >> nw), trim extreme deep-core / high-virtual states outside
    # a generous outer envelope around win so disentanglement cannot mix -20 eV and +40 eV states.
    if !isnothing(win) && length(data.E[1]) > max(4 * max(nw_init, 32), 180)
        wlo_d, whi_d = Float64(win[1]), Float64(win[2])
        pad_d = max(5.0, 2.0 * (whi_d - wlo_d))
        lo_idx = minimum(e -> something(findfirst(x -> x >= wlo_d - pad_d, e), 1), data.E)
        hi_idx = maximum(e -> something(findlast(x -> x <= whi_d + pad_d, e), length(e)), data.E)
        min_span = min(length(data.E[1]), max(3 * max(nw_init, 32), 120))
        if hi_idx - lo_idx + 1 < min_span
            mid_i = fld(lo_idx + hi_idx, 2)
            lo_idx = clamp(mid_i - fld(min_span, 2), 1, max(1, length(data.E[1]) - min_span + 1))
            hi_idx = min(length(data.E[1]), lo_idx + min_span - 1)
        end
        if lo_idx > 1 || hi_idx < length(data.E[1])
            rng_d = lo_idx:hi_idx
            K_sl = [typeof(kp)(kp.k_index, kp.n_neighbors,
                        [typeof(nb)(nb.k_index, nb.b_vector, nb.weight, nb.overlap[rng_d, rng_d]) for nb in kp.neighbors])
                    for kp in data.K]
            data = merge(data, (;
                E=[e[rng_d] for e in data.E],
                C=[c[:, rng_d] for c in data.C],
                K=K_sl,
                offset=data.offset + lo_idx - 1,
            ))
            @info "PDWFAutoLoop trimmed dense outer band pool to $rng_d ($(length(rng_d)) bands around target window)"
        end
    end
    nb_avail = length(data.E[1])
    n_atoms = length(d.counts)
    lat_mat = Matrix{Float64}(2π * inv(Matrix{Float64}(d.B))')
    global_offsets = if !isnothing(global_offsets_fn)
        try
            global_offsets_fn(data)
        catch
            nothing
        end
    else
        nothing
    end

    # 1. Precompute S(k) C(k) ONCE in RAM + sparse shell ranking (zero dense S^{1/2})
    SC = LCAOProjectability.precompute_SC(data.S, data.C)
    shells = parse_shells_fn(pre, d.counts; spinful=isspinful)
    tgt_ids_k = if !isnothing(win)
        [findall(x -> win[1] <= x <= win[2], e) for e in data.E]
    elseif !isnothing(target_ids)
        [Int.(v) for v in target_ids]
    else
        [Int[] for _ in data.E]
    end
    nf_max = max(1, maximum(length, tgt_ids_k))
    shell_info = LCAOProjectability.select_target_chemical_shells(
        shells, d.counts, data.E, data.C, data.S, tgt_ids_k; SC=SC
    )

    # 2. Upward complete-shell N_W escalation ladder
    ladder = LCAOProjectability.recommend_shell_nw_ladder(
        shell_info, nw_init, nb_avail, n_atoms;
        is_metal=is_metal, spinful=isspinful, max_tiers=4, nf_max=nf_max
    )
    p_grid = UnsupervisedGate.default_p_grid()
    entangled = !isnothing(win) && OuterBufferPolicy.is_entangled_window(data.E, win)

    # Cache exact projectability by orbital subset A_ids across (nw, pmax, pmin) trials
    proj_cache = Dict{Tuple{Vector{Int},Bool},Any}()
    function _get_proj(A_ids::Vector{Int}, need_A::Bool)
        key = (A_ids, need_A)
        if !haskey(proj_cache, key)
            proj_cache[key] = LCAOProjectability.compute_projectability(
                SC, data.S, A_ids; need_A=need_A, counts=d.counts
            )
        end
        return proj_cache[key]
    end

    # Map shell_ladder sizes for exact complete-shell matching
    exact_shell_by_dim = Dict{Int,Vector{Int}}()
    for s_orbs in shell_info.shell_ladder
        exact_shell_by_dim[length(s_orbs)] = s_orbs
    end

    # Screening time budget scales gently with problem size so search finishes in seconds
    screen_iters = Int(get(opts, "pdwf_screen_iters", 180))
    screen_secs = Float64(get(opts, "pdwf_screen_seconds", 25.0))
    max_total_secs = Float64(get(opts, "pdwf_loop_max_seconds", 300.0))

    trials = Dict{String,Any}[]
    best = nothing
    gate_passed = false
    trial_idx = 0

    for nw_try in ladder.tiers
        nw_try <= nb_avail || continue
        exact_A = get(exact_shell_by_dim, nw_try, nothing)
        A_ids = isnothing(exact_A) ? shell_info.active_ids : exact_A
        need_A = !isnothing(exact_A) && (length(exact_A) == nw_try)
        proj = _get_proj(A_ids, need_A)

        seen_cls = Set{Tuple{Vector{Vector{Int}},Vector{Vector{Int}},String}}()
        sub_modes = if nw_try >= nb_avail
            String["none"]
        elseif need_A
            String["damped_smv"]
        elseif entangled
            String["joint_manifold", "damped_smv"]
        else
            String["damped_smv", "joint_manifold"]
        end

        for (pmax, pmin) in p_grid
            (time() - t0) > max_total_secs && !isnothing(best) && break
            cls = try
                LCAOProjectability.classify_states_by_projectability(
                    proj.p, data.E, nw_try; pmax=pmax, pmin=pmin, win=win, target_ids=tgt_ids_k
                )
            catch err
                @warn "PDWFAutoLoop classification skipped (nw=$nw_try, pmax=$pmax, pmin=$pmin): $(sprint(showerror, err))"
                continue
            end

            init = try
                LCAOProjectability.build_projectability_initial_subspace(
                    data.E, data.C, data.S, SC, A_ids, proj.p, cls, nw_try;
                    win=win, A_proj=proj.A
                )
            catch err
                @warn "PDWFAutoLoop init skipped (nw=$nw_try, pmax=$pmax, pmin=$pmin): $(sprint(showerror, err))"
                continue
            end

            # Resolve Index-Consistent Split Pooling (ICS) when global band offsets are known:
            # eliminates Rayleigh-quotient ghosts on metals, alloys, and wide near-Ef windows.
            ics_plan = nothing
            if cls.frozen_min < nw_try && nw_try < nb_avail && !isnothing(global_offsets) && all(!isempty, cls.frozen)
                _, _, ics_plan = SubspacePolicy.resolve_subspace_opt_mode(
                    "split_joint_manifold", data.E, win, nothing, ef;
                    target_local_ids=cls.frozen, global_offsets=global_offsets, nw=nw_try
                )
            end
            # If all nw directions are already frozen across every k, no subspace opt needed
            modes_here = if cls.frozen_min == nw_try
                String["none"]
            elseif !isnothing(ics_plan)
                unique(vcat(String["split_joint_manifold"], sub_modes))
            else
                sub_modes
            end
            for sm in modes_here
                (time() - t0) > max_total_secs && !isnothing(best) && break
                sig = (cls.frozen, cls.outer, sm)
                sig in seen_cls && continue
                push!(seen_cls, sig)

                trial_idx += 1
                cfg_t = _trial_cfg(base_cfg, nw_try, pmax, pmin, sm, win, entangled, data.E;
                                   screening_iters=screen_iters, screening_seconds=screen_secs,
                                   split_plan=(sm == "split_joint_manifold" ? ics_plan : nothing))
                t_tr = time()
                stats = try
                    job_run_fn(cfg_t, data, init, cls; in_memory=true)
                catch err
                    push!(trials, Dict{String,Any}(
                        "trial" => trial_idx, "num_wann" => nw_try, "pmax" => pmax, "pmin" => pmin,
                        "subspace_opt_mode" => sm, "lcao_mode" => init.mode,
                        "status" => "error", "error" => sprint(showerror, err),
                        "seconds" => round(time() - t_tr; digits=3),
                    ))
                    continue
                end
                U_fin = stats["U_final"]
                p_2d_cnt = !isnothing(periodic_axes) ? count(Bool, periodic_axes) : count(>(1), mesh)
                L_per_m = [norm(@view(lat_mat[:, ax])) for ax in 1:3 if Int(mesh[ax]) > 1 && (isnothing(periodic_axes) || Bool(periodic_axes[ax]))]
                is_moire_g = (p_2d_cnt == 2) && !isempty(L_per_m) && (sum(L_per_m) / length(L_per_m) > 10.0) && !shell_info.is_localized
                gate = UnsupervisedGate.evaluate_gate(
                    U_fin, data, mesh, lat_mat, win, ef;
                    periodic_axes=periodic_axes, target_local_ids=tgt_ids_k, is_moire=is_moire_g
                )
                dt = round(time() - t_tr; digits=3)

                rec = Dict{String,Any}(
                    "trial" => trial_idx,
                    "num_wann" => nw_try,
                    "pmax" => pmax,
                    "pmin" => pmin,
                    "subspace_opt_mode" => sm,
                    "lcao_mode" => init.mode,
                    "n_projectors" => length(A_ids),
                    "frozen_range" => [cls.frozen_min, cls.frozen_max],
                    "outer_min" => cls.outer_min,
                    "low_p_in_window" => cls.low_p_in_window,
                    "passed" => gate["passed"],
                    "reasons" => gate["reasons"],
                    "ongrid_spurious" => gate["ongrid"]["ongrid_spurious"],
                    "ongrid_missing" => gate["ongrid"]["ongrid_missing"],
                    "ongrid_rms_meV" => round(gate["ongrid"]["ongrid_rms_meV"]; digits=4),
                    "max_H_edge_meV" => round(gate["hr_decay"]["max_H_edge_meV"]; digits=4),
                    "omega_i_per_w" => round(gate["spread"]["omega_i_per_w"]; digits=4),
                    "omega_d_per_w" => round(gate["spread"]["omega_d_per_w"]; digits=4),
                    "m_min_sv" => round(gate["spread"]["m_min_sv"]; digits=5),
                    "seconds" => dt,
                )
                push!(trials, rec)
                @info "PDWFAutoLoop trial #$trial_idx (nw=$nw_try, p=($pmax,$pmin), $sm/$(init.mode)): passed=$(gate["passed"]), sp/ms=$(gate["ongrid"]["ongrid_spurious"])/$(gate["ongrid"]["ongrid_missing"]), H_edge=$(round(gate["hr_decay"]["max_H_edge_meV"]; digits=3)) meV, sv=$(round(gate["spread"]["m_min_sv"]; digits=4)), $(dt)s"

                if isnothing(best) || UnsupervisedGate.is_better_gate(gate, best.gate)
                    best = (; cfg=cfg_t, init, cls, gate, nw=nw_try, U=U_fin, stats, A_ids, pmax, pmin, sm)
                end

                if gate["passed"]
                    gate_passed = true
                    break
                end
            end
            gate_passed && break
        end
        gate_passed && break
    end

    isnothing(best) && error("PDWFAutoLoop: all $(length(trials)) in-memory trials failed")

    shell_summary = Dict{String,Any}(
        "is_localized" => shell_info.is_localized,
        "ipr_fraction" => round(shell_info.ipr_fraction; digits=5),
        "active_shell_dim" => length(shell_info.active_ids),
        "shell_ladder_dims" => [length(v) for v in shell_info.shell_ladder],
        "nw_ladder_tiers" => ladder.tiers,
        "metal_target_nw" => ladder.metal_target_nw,
        "needs_nb_expand" => ladder.needs_nb_expand,
    )

    return (;
        best,
        data_used=data,
        gate_passed,
        trials,
        shell_summary,
        total_search_seconds=round(time() - t0; digits=3),
    )
end

end # module PDWFAutoLoop
