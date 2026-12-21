module ShiftedAutoHook

using LinearAlgebra
using JSON
using Printf

export run_shifted_auto_select, maybe_run_shifted_correction!,
       apply_shifted_final_deliverables!

function _pmod(sym::Symbol)
    pm = parentmodule(@__MODULE__)
    isdefined(pm, sym) ? getfield(pm, sym) : (isdefined(Main, sym) ? getfield(Main, sym) : nothing)
end
_get_sc() = (m = _pmod(:ShiftedCorrection); isnothing(m) && error("ShiftedCorrection required"); m)
_get_ss() = (m = _pmod(:ShiftedSelect); isnothing(m) && error("ShiftedSelect required"); m)
_get_probe() = _pmod(:ShiftedProbe)
function _get_em()
    m = _pmod(:EdgeMatch)
    if isnothing(m)
        fl = _pmod(:FewbandLib)
        !isnothing(fl) && isdefined(fl, :EdgeMatch) && (m = getfield(fl, :EdgeMatch))
    end
    isnothing(m) && error("EdgeMatch required")
    return m
end

"""Task 64 & 68: Reusable in-memory shifted-correction candidate selection loop.
Uses compacted factored operators and precomputed `H0(k)` + `F_a(k)` per `keep_frac`."""
function run_shifted_auto_select(
    m, D_items::AbstractVector, ref::AbstractDict;
    tol_meV::Float64=10.0, expected_query_k::Float64=1000.0,
    alphas::AbstractVector{<:Real}=Float64[0.5, 0.75, 1.0],
    keep_fracs::AbstractVector{<:Real}=Float64[0.5, 0.75, 1.0],
    betas::AbstractVector{<:Real}=Float64[0.0],
    need_export_hr::Bool=false, cold_load::Bool=false,
    need_build_d::Bool=false, build_d_s::Float64=0.0,
    rank_mode::Symbol=:proj, ao_ref_fn=nothing, exclude_ks_div=nothing,
)
    SC = _get_sc(); SS = _get_ss(); EM = _get_em(); SP = _get_probe()
    t0 = time()
    win = (Float64(ref["window"][1]), Float64(ref["window"][2]))
    ef = Float64(something(get(ref, "true_ef", nothing), ref["ef"]))
    ks = [Float64.(k) for k in ref["points"]]
    nk = length(ks)

    base_hr = SC.rebuild_base_hr(m; verify_path=nothing)
    P_avg = rank_mode == :proj ? SC.compute_window_projector(m.Hb, win) : nothing
    kfs_sorted = sort!(unique(Float64.(keep_fracs)))
    ops_by_kf = Dict{Float64,Any}(
        kf => SC.prepare_factored_operator(m, D_items; keep_frac=kf, rank_mode=rank_mode,
                                           win=win, base_hr=base_hr, P_avg=P_avg, compact=true)
        for kf in kfs_sorted
    )
    op_ref = ops_by_kf[last(kfs_sorted)]
    nk > 0 && SC.eval_corrected_kpoints(op_ref, ks[1:1]; alphas=(0.0, 0.0, 0.0))
    t_b = @elapsed ev_base = SC.eval_corrected_kpoints(op_ref, ks; alphas=(0.0, 0.0, 0.0))
    em_base = EM.score_reference(ref, ev_base)

    cands = Any[Dict{Symbol,Any}(
        :id => "raw", :is_base => true, :alpha => 0.0, :beta => 0.0, :keep_frac => 0.0,
        :edge_match => em_base, :build_extra_s => 0.0, :export_s => 0.0, :load_s => 0.0,
        :query_s_per_k => t_b / max(1, nk), :op => op_ref,
    )]

    for kf in kfs_sorted
        op = ops_by_kf[kf]
        costs = SS.estimate_remaining_costs(; need_build_d, build_d_s, need_export_hr, cold_load, keep_frac=kf)
        t_pre = @elapsed pre = SC.precompute_kpoint_terms(op, ks)
        a_rep = isempty(alphas) ? 1.0 : Float64(alphas[1])
        tq_rep = @elapsed _ = SC.eval_corrected_kpoints(op, ks; alphas=(a_rep, a_rep, a_rep))
        q_per_k = tq_rep / max(1, nk)

        for b_raw in betas
            b = Float64(b_raw)
            for a in (b == 0.0 ? Float64.(alphas) : Float64[1.0])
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
            end
        end
    end

    sel = SS.select_corrected_candidate(em_base, cands; tol_meV=tol_meV, expected_query_k=expected_query_k)
    extra_ao_info = nothing

    # Task 65 divergence tie-breaker between light (kf < 0.75) and heavier passing candidate
    w0 = sel.winner
    if !w0[:is_base] && sel.status == "passed" && w0[:keep_frac] < 0.74 &&
       !isnothing(SP) && isdefined(SP, :find_divergent_kpoints) && !isnothing(ao_ref_fn)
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
            if !isempty(div_res.kpoints)
                t_div_ao = @elapsed div_ao_full = ao_ref_fn(div_res.kpoints)
                ref_aug = deepcopy(Dict{String,Any}(string(k) => v for (k, v) in ref))
                ref_aug["points"] = vcat(ks, div_res.kpoints)
                ref_aug["ref_full"] = vcat(ref["ref_full"], div_ao_full)
                ks_aug = ref_aug["points"]
                em_b_aug = EM.score_reference(ref_aug, SC.eval_corrected_kpoints(op_ref, ks_aug; alphas=(0.0, 0.0, 0.0)))
                cands_aug = Any[]
                for c in cands
                    if c[:is_base]
                        c2 = copy(c); c2[:edge_match] = em_b_aug; push!(cands_aug, c2)
                    else
                        aa = (Float64(c[:alpha]), Float64(c[:alpha]), Float64(c[:alpha]))
                        ev_a = SC.eval_corrected_kpoints(c[:op], ks_aug; alphas=aa, beta=Float64(c[:beta]))
                        c2 = copy(c); c2[:edge_match] = EM.score_reference(ref_aug, ev_a); push!(cands_aug, c2)
                    end
                end
                sel_aug = SS.select_corrected_candidate(em_b_aug, cands_aug; tol_meV=tol_meV, expected_query_k=expected_query_k)
                extra_ao_info = Dict{String,Any}(
                    "light_id" => w0[:id], "heavy_id" => c_hi[:id],
                    "n_scanned" => div_res.n_scanned, "n_picked" => length(div_res.kpoints),
                    "picked_kpoints" => div_res.kpoints, "ao_seconds" => round(t_div_ao; digits=2),
                    "winner_before" => w0[:id], "winner_after" => sel_aug.winner[:id],
                    "light_aug_em" => first(c[:edge_match] for c in cands_aug if c[:id] == w0[:id]),
                    "heavy_aug_em" => first(c[:edge_match] for c in cands_aug if c[:id] == c_hi[:id]),
                )
                sel = sel_aug
            end
        end
    end

    w = sel.winner
    w_a = Float64(w[:alpha]); w_b = Float64(w[:beta]); w_alphas = (w_a, w_a, w_a)
    summary = Dict{String,Any}(
        "winner_id" => w[:id], "is_base" => w[:is_base], "status" => sel.status,
        "alpha" => w_a, "beta" => w_b, "keep_frac" => Float64(w[:keep_frac]),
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

"""Task 64: Entry hook called from `workflow/fewband.jl` right after 4^3 metal base selection
and BEFORE `_step_kmesh_refine!`. Clean base (0/0, RMS <= tol) returns immediately with zero D cost."""
function maybe_run_shifted_correction!(;
    base_res::AbstractDict, U::AbstractArray{<:Number,3}, cand_data,
    cand_mesh::AbstractVector{<:Integer}, d_solver, bloch_sparse_fn,
    Rs::AbstractVector{NTuple{3,Int}}, degs::AbstractVector{<:Real},
    ref::AbstractDict, work_dir::AbstractString, cand_dir::AbstractString="",
    tol_meV::Float64=10.0, expected_query_k::Float64=1000.0,
    export_corrected_hr::Bool=false, shifted_d_dir::Union{Nothing,AbstractString}=nothing,
    alphas_default::Vector{Float64}=Float64[0.5, 0.75, 1.0],
    keep_fracs::Vector{Float64}=Float64[0.5, 0.75, 1.0],
    betas::Vector{Float64}=Float64[0.0], refine_cost_s::Float64=NaN, ao_ref_fn=nothing,
)
    SC = _get_sc(); SS = _get_ss(); SP = _get_probe()
    t_hook0 = time()
    base_em = get(base_res, "edge_match", nothing)
    if isnothing(base_em)
        return (; triggered=false, applied=false, passed=false, deliver_residual=false,
                  reason="no_edge_match", d_computed=false, elapsed_s=0.0,
                  summary=Dict{String,Any}("triggered" => false, "reason" => "no_edge_match"))
    end
    trig0 = SS.decide_correction_trigger(base_em; tol_meV=tol_meV)
    if trig0.action in (:deliver_base, :keep_edge_residual)
        return (; triggered=false, applied=false, passed=(trig0.action == :deliver_base),
                  deliver_residual=(trig0.action == :keep_edge_residual),
                  reason=trig0.reason, d_computed=false, elapsed_s=time() - t_hook0,
                  summary=Dict{String,Any}("triggered" => false, "applied" => false, "d_computed" => false,
                                           "reason" => trig0.reason, "elapsed_s" => 0.0))
    end

    # Only construct in-memory BaseWannierModel & W = C * U when probing actually triggers!
    t_mem = @elapsed begin
        m = SC.build_base_model_in_memory(U, cand_data.E, cand_data.ks, cand_mesh, d_solver.n, Rs, degs;
                                          model_dir=cand_dir)
        W = SC.build_W_in_memory(U, cand_data.C)
    end
    @info "ShiftedAutoHook: built in-memory H_b & W (nw=$(m.nw), nk=$(m.nk), n_ao=$(m.n_ao)) in $(round(t_mem; digits=2))s"

    # Task 66 local gauge-consistent H0 / (H0+P)/2 / P probe
    probe_summary = Dict{String,Any}("skipped" => true)
    alphas_try = copy(alphas_default)
    t_probe = 0.0
    if !isnothing(SP) && isdefined(SP, :probe_local_projection)
        t_probe = @elapsed probe_res = SP.probe_local_projection(
            m, W, d_solver, bloch_sparse_fn, ref, base_em; tol_meV=tol_meV, refine_cost_s=refine_cost_s,
        )
        probe_summary = probe_res.summary
        @info "ShiftedAutoHook: probe action=$(probe_res.action) viable=$(probe_res.viable) reason=$(probe_res.reason) alphas=$(probe_res.suggested_alphas) ($(round(t_probe; digits=2))s)"
        if !probe_res.viable
            return (; triggered=true, applied=false, passed=false, deliver_residual=false,
                      reason="probe_$(probe_res.reason)", d_computed=false, elapsed_s=time() - t_hook0,
                      summary=Dict{String,Any}(
                          "triggered" => true, "applied" => false, "d_computed" => false,
                          "reason" => "probe_$(probe_res.reason)", "probe" => probe_summary,
                          "mem_build_s" => round(t_mem; digits=2), "probe_s" => round(t_probe; digits=2),
                          "elapsed_s" => round(time() - t_hook0; digits=2),
                      ))
        end
        !isempty(probe_res.suggested_alphas) && (alphas_try = sort!(unique(vcat(Float64.(probe_res.suggested_alphas), alphas_default))))
    end

    # Compute or reuse shifted D_axis{1,2,3}.h5 with TRS-96 check
    mkpath(work_dir)
    D_items = Any[]; d_paths = String[]; d_computed = false
    trs_info = Dict{String,Any}("checked" => false)
    t_d_total = 0.0
    reuse_ok = !isnothing(shifted_d_dir) && !isempty(shifted_d_dir) &&
               all(ax -> isfile(joinpath(shifted_d_dir, "D_axis$(ax).h5")), 1:3)
    if reuse_ok
        t_d_total = @elapsed for ax in 1:3
            p = joinpath(shifted_d_dir, "D_axis$(ax).h5")
            push!(d_paths, p); push!(D_items, SC.load_d_file(p))
        end
        @info "ShiftedAutoHook: loaded existing D_axis{1,2,3}.h5 from $(shifted_d_dir) in $(round(t_d_total; digits=2))s"
    else
        d_computed = true
        t_trs = @elapsed trs_chk = SC.check_trs_compatibility(m, W, d_solver, bloch_sparse_fn, 1; n_pairs=3)
        use_trs = trs_chk.compatible
        trs_info = Dict{String,Any}(
            "checked" => true, "compatible" => use_trs, "max_rel_diff" => trs_chk.max_rel_diff,
            "pair_diffs" => trs_chk.pair_diffs, "n_deltas_reused" => length(trs_chk.deltas),
            "check_s" => round(t_trs; digits=2), "expected_shifted_points" => use_trs ? div(3 * m.nk, 2) : 3 * m.nk,
        )
        @info "ShiftedAutoHook: TRS compatible=$(use_trs) max_rel=$(round(trs_chk.max_rel_diff; sigdigits=3)) ($(round(t_trs; digits=2))s) -> $(use_trs ? 96 : 192) pts"
        t_d_total = @elapsed for ax in 1:3
            p = joinpath(work_dir, "D_axis$(ax).h5")
            item = SC.compute_shift_axis(m, W, d_solver, bloch_sparse_fn, ax, p;
                                         trs_half=use_trs, precomputed_deltas=(ax == 1 ? trs_chk.deltas : nothing))
            push!(d_paths, p); push!(D_items, item)
        end
        @info "ShiftedAutoHook: computed 3 shifted D axes in $(round(t_d_total; digits=1))s (trs_half=$(use_trs))"
    end
    W = nothing

    sel_res = run_shifted_auto_select(
        m, D_items, ref; tol_meV=tol_meV, expected_query_k=expected_query_k,
        alphas=alphas_try, keep_fracs=keep_fracs, betas=betas,
        need_export_hr=export_corrected_hr, cold_load=export_corrected_hr,
        need_build_d=false, build_d_s=0.0, rank_mode=:proj, ao_ref_fn=ao_ref_fn,
    )
    w = sel_res.winner
    applied = !Bool(w[:is_base])
    passed = (sel_res.sel.status == "passed")
    deliver_residual = (sel_res.sel.status == "edge_residual")
    t_tot = time() - t_hook0
    summary = Dict{String,Any}(
        "triggered" => true, "applied" => applied, "passed" => passed,
        "status" => sel_res.sel.status, "deliver_residual" => deliver_residual,
        "base_nw" => m.nw, "base_nb" => m.nb, "base_mesh" => collect(m.mesh_L),
        "winner_id" => w[:id], "alpha" => Float64(w[:alpha]), "beta" => Float64(w[:beta]),
        "keep_frac" => Float64(w[:keep_frac]), "d_computed" => d_computed,
        "d_files" => d_paths, "trs_check" => trs_info, "probe" => probe_summary,
        "selection" => sel_res.summary, "exported_hr" => false,
        "operator_mode" => applied ? "factored_in_memory" : "base",
        "timing" => Dict{String,Any}(
            "mem_build_s" => round(t_mem; digits=2), "probe_s" => round(t_probe; digits=2),
            "d_build_s" => round(t_d_total; digits=2), "select_s" => sel_res.summary["selection_elapsed_s"],
            "hook_total_s" => round(t_tot; digits=2),
        ),
    )
    @info "ShiftedAutoHook: winner=$(w[:id]) status=$(sel_res.sel.status) rms=$(round(w[:edge_match]["rms_meV"]; digits=2)) meV sp/ms=$(w[:edge_match]["true_spurious"])/$(w[:edge_match]["true_missing"]) near=$(w[:edge_match]["near_ef_spurious"])/$(w[:edge_match]["near_ef_missing"]) total=$(round(t_tot; digits=1))s"
    return (; triggered=true, applied, passed, deliver_residual, reason=sel_res.sel.status,
              d_computed, elapsed_s=t_tot, m, D_items, d_paths,
              winner_op=sel_res.winner_op, winner_alphas=sel_res.winner_alphas,
              winner_beta=sel_res.winner_beta, winner_keep_frac=Float64(w[:keep_frac]),
              winner_em=w[:edge_match], status=sel_res.sel.status, summary)
end

"""Deliver final bands, updated metrics/report, and optional `wannier90_hr.dat` export."""
function apply_shifted_final_deliverables!(out::AbstractString, sh_res, kpath_meta, ref_full,
                                           ef::Float64, win, report::AbstractDict; export_hr::Bool=false)
    SC = _get_sc()
    if !isnothing(kpath_meta)
        SC.write_shifted_kpath_band_overlay!(out, sh_res.winner_op, sh_res.winner_alphas,
                                             sh_res.winner_beta, kpath_meta, ref_full, ef, win)
        report["bands_overlay_csv"] = "bands_overlay.csv"
    end
    em = deepcopy(sh_res.winner_em)
    report["edge_match"] = em
    haskey(em, "rms_meV") && (report["target_rms_meV"] = em["rms_meV"])
    haskey(em, "max_meV") && (report["target_max_meV"] = em["max_meV"])
    exp_s = 0.0
    if export_hr && sh_res.winner_beta == 0.0
        meta = SC.export_corrected_hr(
            sh_res.m, sh_res.D_items, out; keep_frac=sh_res.winner_keep_frac, rank_mode=:proj,
            win=win, alphas=sh_res.winner_alphas, copy_meta=false,
            updated_edge_match=em, selection_summary=sh_res.summary["selection"],
        )
        exp_s = Float64(meta["export_seconds"])
        sh_res.summary["exported_hr"] = true
        sh_res.summary["exported_nR"] = meta["exported_nR"]
        sh_res.summary["export_seconds"] = exp_s
    else
        sh_res.summary["exported_hr"] = false
        sh_res.summary["export_seconds"] = 0.0
    end
    sh_res.summary["d_files"] = [isfile(p) ? joinpath("shifted_correction", basename(p)) : p for p in get(sh_res.summary, "d_files", String[])]
    report["shifted_correction"] = sh_res.summary
    open(io -> JSON.print(io, sh_res.summary, 2), joinpath(out, "shifted_correction_summary.json"), "w")
    mpath = joinpath(out, "metrics.json")
    if isfile(mpath)
        mdoc = JSON.parsefile(mpath)
        mdoc["base_edge_match"] = get(mdoc, "edge_match", nothing)
        mdoc["edge_match"] = em
        haskey(em, "rms_meV") && (mdoc["target_rms_meV"] = em["rms_meV"])
        haskey(em, "max_meV") && (mdoc["target_max_meV"] = em["max_meV"])
        mdoc["shifted_correction"] = sh_res.summary
        open(io -> JSON.print(io, mdoc, 2), mpath, "w")
    end
    return (; export_seconds=exp_s)
end

end # module ShiftedAutoHook
