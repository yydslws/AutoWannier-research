# Task 64/68/73/74: Reusable in-memory shifted-correction candidate selection loop.

function _ordered_unique_floats(vals::AbstractVector{<:Real})
    out = Float64[]
    for v in vals
        fv = Float64(v)
        any(x -> abs(x - fv) < 1e-9, out) || push!(out, fv)
    end
    return out
end

"""Task 64/68/73/74: Reusable in-memory shifted-correction candidate selection loop.
Preserves `alphas` priority order from `ShiftedProbe`, evaluates fuller retention first, stops early
on clean pass for short-path purposes, tries midpoint `alpha=0.60` ONLY on complementary spur/miss
between `0.50` and `0.75`, and uses cost-aware 2-stage divergence tie-breaking."""
function run_shifted_auto_select(
    m, D_items::AbstractVector, ref::AbstractDict;
    tol_meV::Float64=10.0, expected_query_k::Union{Nothing,Real}=nothing,
    purpose::AbstractString="path",
    alphas::AbstractVector{<:Real}=Float64[0.5, 0.75, 1.0],
    keep_fracs::AbstractVector{<:Real}=Float64[1.0, 0.75, 0.5],
    betas::AbstractVector{<:Real}=Float64[0.0],
    need_export_hr::Bool=false, cold_load::Bool=false,
    need_build_d::Bool=false, build_d_s::Float64=0.0,
    rank_mode::Symbol=:proj, ao_ref_fn=nothing, exclude_ks_div=nothing,
    t_ao_per_k_s::Float64=32.0,
)
    SC = _get_sc(); SS = _get_ss(); EM = _get_em(); SP = _get_probe()
    t0 = time()
    win = (Float64(ref["window"][1]), Float64(ref["window"][2]))
    ef = Float64(something(get(ref, "true_ef", nothing), ref["ef"]))
    ks = [Float64.(k) for k in ref["points"]]
    nk = length(ks)

    alphas_ord = _ordered_unique_floats(alphas)
    kfs_desc = sort!(_ordered_unique_floats(keep_fracs); rev=true)
    is_short_path = (lowercase(String(purpose)) in ("path", "fermi", "dos") && (isnothing(expected_query_k) || Float64(expected_query_k) <= 2000.0))

    base_hr = SC.rebuild_base_hr(m; verify_path=nothing)
    P_avg = rank_mode == :proj ? SC.compute_window_projector(m.Hb, win) : nothing

    kf_top = first(kfs_desc)
    op_top = SC.prepare_factored_operator(m, D_items; keep_frac=kf_top, rank_mode=rank_mode,
                                          win=win, base_hr=base_hr, P_avg=P_avg, compact=true)
    nk > 0 && SC.eval_corrected_kpoints(op_top, ks[1:1]; alphas=(0.0, 0.0, 0.0))
    t_b = @elapsed ev_base = SC.eval_corrected_kpoints(op_top, ks; alphas=(0.0, 0.0, 0.0))
    em_base = EM.score_reference(ref, ev_base)

    cands = Any[Dict{Symbol,Any}(
        :id => "raw", :is_base => true, :alpha => 0.0, :beta => 0.0, :keep_frac => 0.0,
        :edge_match => em_base, :build_extra_s => 0.0, :export_s => 0.0, :load_s => 0.0,
        :query_s_per_k => t_b / max(1, nk), :op => op_top,
    )]

    early_stopped_kf = false
    tried_midpoint = false
    for (kf_i, kf) in enumerate(kfs_desc)
        op = kf_i == 1 ? op_top : SC.prepare_factored_operator(
            m, D_items; keep_frac=kf, rank_mode=rank_mode, win=win,
            base_hr=base_hr, P_avg=P_avg, compact=true,
        )
        costs = SS.estimate_remaining_costs(; need_build_d, build_d_s, need_export_hr, cold_load, keep_frac=kf)
        t_pre = @elapsed pre = SC.precompute_kpoint_terms(op, ks)
        a_rep = isempty(alphas_ord) ? 1.0 : alphas_ord[1]
        tq_rep = @elapsed _ = SC.eval_corrected_kpoints(op, ks; alphas=(a_rep, a_rep, a_rep))
        q_per_k = tq_rep / max(1, nk)

        kf_ems = Dict{Float64,Any}()
        kf_clean_found = false
        for b_raw in betas
            b = Float64(b_raw)
            for a in (b == 0.0 ? alphas_ord : Float64[1.0])
                ev = SC.eval_precomputed_kpoints(pre; alphas=(a, a, a), beta=b)
                em = EM.score_reference(ref, ev)
                cid = b == 0.0 ? @sprintf("a%.2f_kf%d", a, round(Int, 100 * kf)) :
                                 @sprintf("b%.2f_kf%d", b, round(Int, 100 * kf))
                push!(cands, Dict{Symbol,Any}(
                    :id => cid, :is_base => false, :alpha => a, :beta => b, :keep_frac => kf,
                    :edge_match => em, :build_extra_s => costs.build_extra_s,
                    :export_s => costs.export_s, :load_s => costs.load_s,
                    :query_s_per_k => q_per_k, :precompute_s => t_pre, :op => op,
                ))
                b == 0.0 && (kf_ems[a] = em)
                if em["true_spurious"] == 0 && em["true_missing"] == 0 && em["rms_meV"] <= tol_meV
                    kf_clean_found = true
                    # Task 83.1: on kf_i == 1 (full retention), finish evaluating all alphas_ord on pre
                    # before early-stopping compressed keep_frac tiers.
                end
            end
        end
        if haskey(kf_ems, 0.5) && haskey(kf_ems, 0.75) && !haskey(kf_ems, 0.6)
            d50 = SS.defect_tuple(kf_ems[0.5]); d75 = SS.defect_tuple(kf_ems[0.75])
            a_mid = !kf_clean_found ? SS.complementary_midpoint_alpha(kf_ems[0.5], kf_ems[0.75]; a_mid=0.60) :
                    (((d50.total == 0 && d75.sp > 0) || (d75.total == 0 && d50.ms > 0)) ? 0.60 : nothing)
            if !isnothing(a_mid)
                tried_midpoint = true
                ev_m = SC.eval_precomputed_kpoints(pre; alphas=(a_mid, a_mid, a_mid), beta=0.0)
                em_m = EM.score_reference(ref, ev_m)
                cid_m = @sprintf("a%.2f_kf%d", a_mid, round(Int, 100 * kf))
                push!(cands, Dict{Symbol,Any}(
                    :id => cid_m, :is_base => false, :alpha => a_mid, :beta => 0.0, :keep_frac => kf,
                    :edge_match => em_m, :build_extra_s => costs.build_extra_s,
                    :export_s => costs.export_s, :load_s => costs.load_s,
                    :query_s_per_k => q_per_k, :precompute_s => t_pre, :op => op,
                ))
                kf_ems[a_mid] = em_m
                if em_m["true_spurious"] == 0 && em_m["true_missing"] == 0 && em_m["rms_meV"] <= tol_meV
                    kf_clean_found = true
                end
            end
        end
        # Task 118: When beta=0 fails to achieve 0/0 clean (e.g., 3D zone-corner over-correction where
        # s_x+s_y+s_z > 1 pushes a window-edge state out or pulls an intruder in), scan 3D cross-term
        # damping beta > 0 directly on the ALREADY-precomputed `pre` (< 30 ms, zero extra AO/D cost!).
        if !kf_clean_found && length(D_items) >= 2 && all(b -> abs(Float64(b)) < 1e-9, betas)
            a_scan_b = _ordered_unique_floats(vcat(alphas_ord, Float64[0.50, 0.60, 0.75, 1.0]))
            for b_d in (0.50, 0.75, 0.85, 1.0)
                for a_d in a_scan_b
                    ev_b = SC.eval_precomputed_kpoints(pre; alphas=(a_d, a_d, a_d), beta=b_d)
                    em_b = EM.score_reference(ref, ev_b)
                    cid_b = @sprintf("a%.2f_b%.2f_kf%d", a_d, b_d, round(Int, 100 * kf))
                    push!(cands, Dict{Symbol,Any}(
                        :id => cid_b, :is_base => false, :alpha => a_d, :beta => b_d, :keep_frac => kf,
                        :edge_match => em_b, :build_extra_s => costs.build_extra_s,
                        :export_s => costs.export_s, :load_s => costs.load_s,
                        :query_s_per_k => q_per_k, :precompute_s => t_pre, :op => op,
                    ))
                    if em_b["true_spurious"] == 0 && em_b["true_missing"] == 0 && em_b["rms_meV"] <= tol_meV
                        kf_clean_found = true
                    end
                end
            end
        end
        if kf_clean_found && is_short_path && kf_i == 1
            early_stopped_kf = true
            break
        end
    end

    sel = SS.select_corrected_candidate(em_base, cands; tol_meV=tol_meV, expected_query_k=expected_query_k)
    extra_ao_info = nothing

    w0 = sel.winner
    if !w0[:is_base] && sel.status == "passed" && w0[:keep_frac] < 0.74 &&
       !isnothing(SP) && isdefined(SP, :find_divergent_kpoints)
        heavier = filter(c -> !c[:is_base] && c[:alpha] == w0[:alpha] && c[:beta] == w0[:beta] &&
                              c[:keep_frac] >= 0.74 && c[:edge_match]["true_missing"] == 0 &&
                              c[:edge_match]["true_spurious"] == 0 && c[:edge_match]["rms_meV"] <= tol_meV, cands)
        if !isempty(heavier)
            sort!(heavier; by=c -> c[:keep_frac])
            c_hi = first(heavier)
            wa = (Float64(w0[:alpha]), Float64(w0[:alpha]), Float64(w0[:alpha]))
            wb = Float64(w0[:beta])
            excl = isnothing(exclude_ks_div) ? ks : vcat(ks, exclude_ks_div)
            div_res = SP.find_divergent_kpoints(
                klist -> SC.eval_corrected_kpoints(w0[:op], klist; alphas=wa, beta=wb),
                klist -> SC.eval_corrected_kpoints(c_hi[:op], klist; alphas=wa, beta=wb),
                collect(m.mesh_L), excl, win, ef; n_scan=128, n_pick=4,
            )
            q_save_pk = max(0.0, Float64(c_hi[:query_s_per_k]) - Float64(w0[:query_s_per_k]))
            if isdefined(SP, :run_staged_divergence_tiebreak)
                rescore_fn = r_a -> begin
                    ksa = [Float64.(k) for k in r_a["points"]]
                    emb = EM.score_reference(r_a, SC.eval_corrected_kpoints(op_top, ksa; alphas=(0.0, 0.0, 0.0)))
                    ca = Any[]
                    for c in cands
                        if c[:is_base]
                            c2 = copy(c); c2[:edge_match] = emb; push!(ca, c2)
                        else
                            aa = (Float64(c[:alpha]), Float64(c[:alpha]), Float64(c[:alpha]))
                            ev_a = SC.eval_corrected_kpoints(c[:op], ksa; alphas=aa, beta=Float64(c[:beta]))
                            c2 = copy(c); c2[:edge_match] = EM.score_reference(r_a, ev_a); push!(ca, c2)
                        end
                    end
                    return emb, ca
                end
                select_fn = (emb, ca) -> SS.select_corrected_candidate(emb, ca; tol_meV=tol_meV, expected_query_k=expected_query_k)
                tb = SP.run_staged_divergence_tiebreak(
                    div_res, ref, ks, isnothing(ao_ref_fn) ? (_ -> error("ao_ref_fn missing")) : ao_ref_fn,
                    rescore_fn, select_fn;
                    light_id=w0[:id], full_id=c_hi[:id],
                    expected_query_k=expected_query_k, query_save_s_per_k=q_save_pk,
                    ao_cost_per_pt_s=t_ao_per_k_s,
                )
                if !isnothing(tb.promoted_full_id)
                    cands_full = filter(c -> c[:id] != w0[:id], cands)
                    sel = select_fn(em_base, cands_full)
                elseif !isnothing(tb.cands_aug)
                    cands = tb.cands_aug; em_base = tb.em_base_aug; sel = tb.sel_aug
                end
                extra_ao_info = Dict{String,Any}(
                    "light_id" => w0[:id], "heavy_id" => c_hi[:id],
                    "action" => String(tb.action), "reason" => tb.reason,
                    "n_scanned" => div_res.n_scanned, "n_picked" => tb.n_ao_solved,
                    "stages_run" => tb.stages_run, "picked_kpoints" => tb.picked_kpoints,
                    "ao_seconds" => round(tb.ao_seconds; digits=2),
                    "winner_before" => w0[:id], "winner_after" => sel.winner[:id],
                )
            end
        end
    elseif !w0[:is_base] && sel.status == "passed" && w0[:keep_frac] >= 0.74 &&
           !isnothing(SP) && isdefined(SP, :find_divergent_kpoints)
        # Task 83.2: same-keep_frac multi-alpha divergence tie-break on 128 ordinary k-points (0 -> 2 -> max 4 AO pts)
        alts = filter(c -> !c[:is_base] && abs(Float64(c[:keep_frac]) - Float64(w0[:keep_frac])) < 1e-6 &&
                           abs(Float64(c[:beta]) - Float64(w0[:beta])) < 1e-6 &&
                           abs(Float64(c[:alpha]) - Float64(w0[:alpha])) > 1e-6 &&
                           c[:edge_match]["true_missing"] == 0 && c[:edge_match]["true_spurious"] == 0 &&
                           c[:edge_match]["rms_meV"] <= tol_meV, cands)
        if !isempty(alts)
            sort!(alts; by=c -> (Float64(c[:edge_match]["rms_meV"]), -Float64(c[:alpha])))
            c_alt = first(alts)
            wa0 = (Float64(w0[:alpha]), Float64(w0[:alpha]), Float64(w0[:alpha]))
            wa1 = (Float64(c_alt[:alpha]), Float64(c_alt[:alpha]), Float64(c_alt[:alpha]))
            wb0 = Float64(w0[:beta])
            excl = isnothing(exclude_ks_div) ? ks : vcat(ks, exclude_ks_div)
            div_res = SP.find_divergent_kpoints(
                klist -> SC.eval_corrected_kpoints(w0[:op], klist; alphas=wa0, beta=wb0),
                klist -> SC.eval_corrected_kpoints(c_alt[:op], klist; alphas=wa1, beta=wb0),
                collect(m.mesh_L), excl, win, ef; n_scan=128, n_pick=4,
            )
            has_prio = div_res.has_unmatched || div_res.has_cluster_diff || div_res.has_real_near_ef
            if !has_prio || isnothing(ao_ref_fn) || !isdefined(SP, :run_staged_divergence_tiebreak)
                extra_ao_info = Dict{String,Any}(
                    "mode" => "same_kf_alpha_tiebreak",
                    "light_id" => w0[:id], "heavy_id" => c_alt[:id],
                    "action" => has_prio ? "no_ao_fn_keep_winner" : "no_priority_divergence_zero_ao",
                    "reason" => has_prio ? "ao_ref_fn_not_provided" : "zero_priority_divergence",
                    "n_scanned" => div_res.n_scanned, "n_divergent" => div_res.n_divergent,
                    "n_picked" => 0, "stages_run" => 0, "picked_kpoints" => Vector{Float64}[],
                    "ao_seconds" => 0.0, "winner_before" => w0[:id], "winner_after" => w0[:id],
                )
            else
                rescore_fn = r_a -> begin
                    ksa = [Float64.(k) for k in r_a["points"]]
                    emb = EM.score_reference(r_a, SC.eval_corrected_kpoints(op_top, ksa; alphas=(0.0, 0.0, 0.0)))
                    ca = Any[]
                    for c in cands
                        if c[:is_base]
                            c2 = copy(c); c2[:edge_match] = emb; push!(ca, c2)
                        else
                            aa = (Float64(c[:alpha]), Float64(c[:alpha]), Float64(c[:alpha]))
                            ev_a = SC.eval_corrected_kpoints(c[:op], ksa; alphas=aa, beta=Float64(c[:beta]))
                            c2 = copy(c); c2[:edge_match] = EM.score_reference(r_a, ev_a); push!(ca, c2)
                        end
                    end
                    return emb, ca
                end
                select_fn = (emb, ca) -> SS.select_corrected_candidate(emb, ca; tol_meV=tol_meV, expected_query_k=expected_query_k)
                tb = SP.run_staged_divergence_tiebreak(
                    div_res, ref, ks, ao_ref_fn, rescore_fn, select_fn;
                    light_id=w0[:id], full_id=c_alt[:id],
                    expected_query_k=expected_query_k, query_save_s_per_k=0.0,
                    ao_cost_per_pt_s=t_ao_per_k_s, both_pass=true,
                )
                if !isnothing(tb.cands_aug)
                    cands = tb.cands_aug; em_base = tb.em_base_aug; sel = tb.sel_aug
                end
                extra_ao_info = Dict{String,Any}(
                    "mode" => "same_kf_alpha_tiebreak",
                    "light_id" => w0[:id], "heavy_id" => c_alt[:id],
                    "action" => String(tb.action), "reason" => tb.reason,
                    "n_scanned" => div_res.n_scanned, "n_divergent" => div_res.n_divergent,
                    "n_picked" => tb.n_ao_solved, "stages_run" => tb.stages_run,
                    "picked_kpoints" => tb.picked_kpoints, "ao_seconds" => round(tb.ao_seconds; digits=2),
                    "winner_before" => w0[:id], "winner_after" => sel.winner[:id],
                )
            end
        end
    end

    w = sel.winner
    w_a = Float64(w[:alpha]); w_b = Float64(w[:beta]); w_alphas = (w_a, w_a, w_a)
    summary = Dict{String,Any}(
        "winner_id" => w[:id], "is_base" => w[:is_base], "status" => sel.status,
        "alpha" => w_a, "beta" => w_b, "keep_frac" => Float64(w[:keep_frac]),
        "alphas_order_used" => alphas_ord, "early_stopped_fuller_kf" => early_stopped_kf,
        "tried_midpoint_alpha" => tried_midpoint, "purpose" => String(purpose),
        "total_delivery_time_s" => round(sel.total_time_s; digits=3),
        "expected_query_k" => expected_query_k,
        "need_export_hr" => need_export_hr, "cold_load" => cold_load,
        "selection_elapsed_s" => round(time() - t0; digits=3),
        "winner_edge_match" => w[:edge_match], "base_edge_match" => em_base,
        "rejected" => sel.rejected, "divergence_tiebreak" => extra_ao_info,
        "all_candidates" => [Dict{String,Any}(
            "id" => c[:id], "alpha" => c[:alpha], "beta" => c[:beta], "keep_frac" => c[:keep_frac],
            "rms_meV" => c[:edge_match]["rms_meV"],
            "sp" => c[:edge_match]["true_spurious"], "ms" => c[:edge_match]["true_missing"],
            "near_sp" => c[:edge_match]["near_ef_spurious"], "near_ms" => c[:edge_match]["near_ef_missing"],
            "deep_sp" => get(c[:edge_match], "deep_spurious", 0), "deep_ms" => get(c[:edge_match], "deep_missing", 0),
            "query_s_per_k" => round(Float64(c[:query_s_per_k]); sigdigits=4),
        ) for c in cands],
    )
    return (; sel, winner=w, winner_op=w[:op], winner_alphas=w_alphas, winner_beta=w_b,
              summary, cands, em_base, extra_ao_info)
end
