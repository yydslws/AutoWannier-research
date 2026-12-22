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
_get_sdio() = _pmod(:ShiftedDeliveryIO)
_get_dgs() = _pmod(:DefectGuidedSelect)
function _get_em()
    m = _pmod(:EdgeMatch)
    if isnothing(m)
    fl = _pmod(:FewbandLib)
    !isnothing(fl) && isdefined(fl, :EdgeMatch) && (m = getfield(fl, :EdgeMatch))
    end
    isnothing(m) && error("EdgeMatch required")
    return m
end

include("shifted_auto_select.jl")
include("shifted_hook_helpers.jl")

"""Task 64/70/74: Entry hook called from `workflow/fewband.jl` right after 4^3 metal base selection
and BEFORE `_step_kmesh_refine!`. Clean base returns immediately; edge-only base sets
`deliver_residual=true, applied=false` for purpose-aware stop without marking clean pass."""
function maybe_run_shifted_correction!(;
    base_res::AbstractDict, U::AbstractArray{<:Number,3}, cand_data,
    cand_mesh::AbstractVector{<:Integer}, d_solver, bloch_sparse_fn,
    Rs::AbstractVector{NTuple{3,Int}}, degs::AbstractVector{<:Real},
    ref::AbstractDict, work_dir::AbstractString, cand_dir::AbstractString="",
    tol_meV::Float64=10.0, expected_query_k::Union{Nothing,Real}=nothing,
    purpose::AbstractString="path",
    export_corrected_hr::Bool=false, shifted_d_dir::Union{Nothing,AbstractString}=nothing,
    alphas_default::Vector{Float64}=Float64[0.5, 0.75, 1.0],
    keep_fracs::Vector{Float64}=Float64[1.0, 0.75, 0.5],
    betas::Vector{Float64}=Float64[0.0],
    n_uncached_555_pts::Int=0, has_next_mesh::Bool=false,
    t_ao_miss_s_per_k::Float64=25.0, t_same_mesh_cand_s::Float64=360.0,
    d_axis_mode::Symbol=:sequential, d_max_threads::Int=min(12, max(1, Threads.nthreads())),
    ao_ref_fn=nothing,
    probe_ks::Vector{Vector{Float64}}=Vector{Float64}[],
    probe_ao_eigs::Vector{Vector{Float64}}=Vector{Float64}[],
    probe_P_mats::Vector{Matrix{ComplexF64}}=Matrix{ComplexF64}[],
    probe_P_clean_flags::Vector{Bool}=Bool[],
    probe_P_em=nothing,
    precomputed_trs_chk=nothing,
    precomputed_trs_meta=nothing,
    B_recip=nothing, periodic_axes=(true, true, true),
)
    SC = _get_sc(); SS = _get_ss(); SP = _get_probe()
    t_hook0 = time()
    base_em = get(base_res, "edge_match", nothing)
    if isnothing(base_em)
    return (; triggered=false, applied=false, passed=false, deliver_residual=false,
          reason="no_edge_match", d_computed=false, elapsed_s=0.0,
          summary=Dict{String,Any}("triggered" => false, "reason" => "no_edge_match"))
    end
    trig0 = SS.decide_correction_trigger(base_em; tol_meV=tol_meV, purpose=purpose)
    if trig0.action in (:deliver_base, :keep_edge_residual)
    return (; triggered=false, applied=false, passed=(trig0.action == :deliver_base),
          deliver_residual=(trig0.action == :keep_edge_residual),
          reason=trig0.reason, d_computed=false, elapsed_s=time() - t_hook0,
          summary=Dict{String,Any}("triggered" => false, "applied" => false, "d_computed" => false,
                       "deliver_residual" => (trig0.action == :keep_edge_residual),
                       "reason" => trig0.reason, "elapsed_s" => 0.0))
    end

    t_mem = @elapsed begin
    m = SC.build_base_model_in_memory(U, cand_data.E, cand_data.ks, cand_mesh, d_solver.n, Rs, degs;
                      model_dir=cand_dir)
    W = SC.build_W_in_memory(U, cand_data.C)
    end
    @info "ShiftedAutoHook: built in-memory H_b & W (nw=$(m.nw), nk=$(m.nk), n_ao=$(m.n_ao)) in $(round(t_mem; digits=2))s"

    probe_res = nothing; probe_summary = Dict{String,Any}("skipped" => true)
    alphas_try = copy(alphas_default); t_probe = 0.0
    if !isnothing(probe_P_em) && !isempty(probe_P_mats)
    probe_res, probe_summary, alphas_try = _reuse_pred_probe_result(probe_P_em, probe_P_clean_flags, alphas_default; tol_meV=tol_meV)
    @info "ShiftedAutoHook: reused pre-D P probe ($(probe_summary["reason"]), rms=$(probe_summary["p_rms_meV"]) meV, 0.0s)"
    elseif !isnothing(SP) && isdefined(SP, :probe_local_projection)
    t_probe = @elapsed probe_res = SP.probe_local_projection(
        m, W, d_solver, bloch_sparse_fn, ref, base_em; tol_meV=tol_meV, purpose=purpose,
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
    !isempty(probe_res.suggested_alphas) && (alphas_try = _ordered_unique_floats(vcat(probe_res.suggested_alphas, alphas_default)))
    if !isnothing(_get_dgs()) && isdefined(_get_dgs(), :classify_defect_next_action)
        p_em_d = hasproperty(probe_res, :em_P) ? probe_res.em_P : nothing
        d_dec = _get_dgs().classify_defect_next_action(base_em; tol_meV=tol_meV, proj_em=p_em_d,
                               purpose=purpose, already_corrected=false)
        probe_summary["defect_next_action"] = String(d_dec.action)
        probe_summary["defect_next_reason"] = d_dec.reason
    end
    end

    D_items = Any[]; d_paths = String[]; d_computed = false
    trs_info = Dict{String,Any}("checked" => false)
    cost_summary = Dict{String,Any}()
    t_d_total = 0.0; t_d_load = 0.0; t_ao_est = max(1.0, Float64(t_ao_miss_s_per_k))
    DGS = _get_dgs()
    reuse_ok = !isnothing(shifted_d_dir) && !isempty(shifted_d_dir) &&
           all(ax -> isfile(joinpath(shifted_d_dir, "D_axis$(ax).h5")), 1:3)
    if reuse_ok
    cost_est = !isnothing(DGS) ?
        DGS.estimate_separated_costs(; d_already_cached=true, t_ao_miss_s_per_k=t_ao_est,
                     t_same_mesh_cand_s=t_same_mesh_cand_s,
                     has_next_mesh=has_next_mesh, n_uncached_next_pts=n_uncached_555_pts) :
        SS.estimate_d_vs_refine_cost(; t_single_k_s=0.0, n_remaining_d_pts=0, d_concurrency=1,
                     d_already_cached=true, n_uncached_555_pts=(has_next_mesh ? n_uncached_555_pts : 0),
                     t_ao_solve_per_k_s=t_ao_est)
    cost_summary = Dict{String,Any}("d_already_cached" => true, "corr_cost_s" => cost_est.corr_cost_s,
                    "same_mesh_adj_s" => round(t_same_mesh_cand_s; digits=1),
                    "has_next_mesh" => has_next_mesh,
                    "refine_cost_s" => isfinite(cost_est.refine_cost_s) ? round(cost_est.refine_cost_s; digits=1) : nothing)
    t_d_load = @elapsed for ax in 1:3
        p = abspath(joinpath(shifted_d_dir, "D_axis$(ax).h5"))
        push!(d_paths, p); push!(D_items, SC.load_d_file(p))
    end
    t_d_total = t_d_load
    @info "ShiftedAutoHook: loaded cached D_axis{1,2,3}.h5 from $(shifted_d_dir) in $(round(t_d_load; digits=2))s"
    else
    t_trs_call = @elapsed trs_chk = isnothing(precomputed_trs_chk) ?
        SC.check_trs_compatibility(m, W, d_solver, bloch_sparse_fn, 1; n_pairs=3, max_threads=d_max_threads) :
        precomputed_trs_chk
    tm_trs = _resolve_trs_timing(trs_chk, t_trs_call, precomputed_trs_meta, d_max_threads)
    t_trs = tm_trs.t_trs_real
    use_trs = trs_chk.compatible
    rep_cnt = count_remaining_shifted_reps(m.mesh_L, m.kb, trs_chk.deltas; trs_half=use_trs)
    n_tot_pts = rep_cnt.total_reps; n_trs_pts = tm_trs.n_trs_pts; n_rem_pts = rep_cnt.remaining_reps
    d_rate = t_trs / n_trs_pts
    t_ao_est = max(t_ao_est, 1.5 * d_rate)
    conc = tm_trs.conc
    cost_est = !isnothing(DGS) ?
        DGS.estimate_separated_costs(; d_already_cached=false, trs_batch_wall_s=t_trs,
                     n_trs_batch_pts=n_trs_pts, n_remaining_d_pts=n_rem_pts,
                     d_parallel_scale=1.0, t_ao_miss_s_per_k=t_ao_est,
                     t_same_mesh_cand_s=t_same_mesh_cand_s,
                     has_next_mesh=has_next_mesh, n_uncached_next_pts=n_uncached_555_pts) :
        SS.estimate_d_vs_refine_cost(; t_single_k_s=d_rate, n_remaining_d_pts=n_rem_pts,
                     d_concurrency=1, d_already_cached=false,
                     n_uncached_555_pts=(has_next_mesh ? n_uncached_555_pts : 0),
                     t_ao_solve_per_k_s=t_ao_est, efficiency=1.0)
    cost_summary = Dict{String,Any}(
        "d_already_cached" => false, "d_concurrent_s_per_pt" => round(d_rate; digits=2),
        "trs_batch_wall_s" => round(t_trs; digits=2), "trs_batch_pts" => n_trs_pts,
        "d_concurrency" => conc, "n_remaining_d_pts" => n_rem_pts,
        "t_ao_miss_s_per_k" => round(t_ao_est; digits=2),
        "same_mesh_adj_s" => round(t_same_mesh_cand_s; digits=1),
        "has_next_mesh" => has_next_mesh,
        "n_uncached_next_pts" => has_next_mesh ? n_uncached_555_pts : 0,
        "corr_cost_s" => round(cost_est.corr_cost_s; digits=1),
        "refine_cost_s" => isfinite(cost_est.refine_cost_s) ? round(cost_est.refine_cost_s; digits=1) : nothing,
    )
    trs_info = Dict{String,Any}(
        "checked" => true, "compatible" => use_trs, "max_rel_diff" => trs_chk.max_rel_diff,
        "pair_diffs" => trs_chk.pair_diffs, "n_deltas_reused" => length(trs_chk.deltas),
        "check_s" => round(t_trs; digits=2), "expected_shifted_points" => n_tot_pts,
    )
    @info "ShiftedAutoHook: TRS compatible=$(use_trs) max_rel=$(round(trs_chk.max_rel_diff; sigdigits=3)) ($(round(t_trs; digits=2))s) | cost corr=$(round(cost_est.corr_cost_s; digits=0))s vs refine=$(round(cost_est.refine_cost_s; digits=0))s"
    if !isnothing(probe_res)
        trig_c = SS.decide_correction_trigger(base_em; tol_meV=tol_meV, probe_result=probe_res, purpose=purpose,
                          corr_cost_s=cost_est.corr_cost_s, refine_cost_s=cost_est.refine_cost_s)
        if trig_c.action != :run_correction
        return (; triggered=true, applied=false, passed=false, deliver_residual=false,
              reason=trig_c.reason, d_computed=false, elapsed_s=time() - t_hook0,
              summary=Dict{String,Any}(
                  "triggered" => true, "applied" => false, "d_computed" => false,
                  "reason" => trig_c.reason, "probe" => probe_summary,
                  "trs_check" => trs_info, "cost_comparison" => cost_summary,
                  "elapsed_s" => round(time() - t_hook0; digits=2),
              ))
        end
    end
    d_computed = true
    d_run = SC.compute_all_shift_axes(m, W, d_solver, bloch_sparse_fn, work_dir;
                      trs_half=use_trs, precomputed_axis1=trs_chk.deltas,
                      mode=d_axis_mode, max_threads=d_max_threads, save_h5=true)
    D_items = d_run.items; d_paths = d_run.paths; t_d_total = d_run.wall_s
    @info "ShiftedAutoHook: computed 3 shifted D axes ($(d_run.mode)) in $(round(t_d_total; digits=1))s"
    end
    W = nothing

    alpha_ls_info = nothing
    AAF = _pmod(:AdaptiveAlphaFit)
    if !isnothing(AAF) && !isempty(probe_ks) && length(probe_ks) == length(probe_P_mats) && haskey(ref, "window")
    try
        win_fit = (Float64(ref["window"][1]), Float64(ref["window"][2]))
        op_fit = SC.prepare_factored_operator(m, D_items; keep_frac=1.0, win=win_fit, compact=true)
        pre_fit = SC.precompute_kpoint_terms(op_fit, probe_ks)
        sym_g = isnothing(B_recip) ? [[1, 2, 3]] : AAF.reciprocal_axis_symmetry_groups(B_recip, periodic_axes)
        items_fit = NamedTuple[]
        for ik in eachindex(probe_ks)
        (!isempty(probe_P_clean_flags) && ik <= length(probe_P_clean_flags) && !probe_P_clean_flags[ik]) && continue
        P_k = probe_P_mats[ik]
        ep_k, vp_k = eigen(Hermitian(P_k))
        inw = findall(x -> win_fit[1] - 0.05 <= x <= win_fit[2] + 0.05, ep_k)
        isempty(inw) && continue
        Z_k = Matrix{ComplexF64}(vp_k[:, inw])
        H0_ik = reshape(view(pre_fit.H0_k, :, ik), pre_fit.nw, pre_fit.nw)
        R_k = P_k - H0_ik
        A_k = ntuple(ax -> haskey(pre_fit.F_k, ax) ? ((2.0 * pre_fit.s_axes[ax, ik]) .* reshape(view(pre_fit.F_k[ax], :, ik), pre_fit.nw, pre_fit.nw)) : zeros(ComplexF64, pre_fit.nw, pre_fit.nw), 3)
        push!(items_fit, (; R=R_k, Z=Z_k, A=A_k, weight=1.0))
        end
        if !isempty(items_fit)
        afit = AAF.fit_alpha_from_projection(items_fit; sym_groups=sym_g)
        if afit.ok
            a_ls = round(Float64(afit.alpha_scalar_box); digits=2)
            added = (0.35 <= a_ls <= 1.05 && all(x -> abs(x - a_ls) > 0.02, alphas_try))
            added && push!(alphas_try, a_ls)
            alpha_ls_info = Dict{String,Any}(
            "ok" => true, "alpha_scalar_unconstrained" => round(afit.alpha_scalar; digits=4),
            "alpha_scalar_box" => a_ls, "alpha_vec_box" => round.(afit.alpha_vec_box; digits=4),
            "rel_res_scalar" => round(afit.rel_res_scalar; digits=4),
            "added_to_grid" => added, "n_probe_k" => length(items_fit),
            )
            @info "ShiftedAutoHook: Task 91.3 data-driven alpha_ls=$(a_ls) (unconstrained=$(round(afit.alpha_scalar; digits=3)), added=$(added))"
        end
        end
    catch err
        @warn "ShiftedAutoHook: alpha_ls fit skipped: $(sprint(showerror, err))"
    end
    end

    ref_sel = ref
    if !isempty(probe_ks) && length(probe_ks) == length(probe_ao_eigs) && haskey(ref, "points") && haskey(ref, "ref_full")
    _kk(kv) = (round(Int, mod(Float64(kv[1]), 1.0)*1e4), round(Int, mod(Float64(kv[2]), 1.0)*1e4), round(Int, mod(Float64(kv[3]), 1.0)*1e4))
    _ex = Set(_kk(p) for p in ref["points"])
    _add_p = Vector{Float64}[]; _add_e = Vector{Float64}[]
    for j in eachindex(probe_ks)
        _kk(probe_ks[j]) in _ex && continue
        push!(_ex, _kk(probe_ks[j])); push!(_add_p, probe_ks[j]); push!(_add_e, probe_ao_eigs[j])
    end
    if !isempty(_add_p)
        ref_sel = deepcopy(ref)
        ref_sel["points"] = vcat([Float64.(p) for p in ref["points"]], _add_p)
        ref_sel["ref_full"] = vcat([Float64.(e) for e in ref["ref_full"]], _add_e)
    end
    end
    sel_res = run_shifted_auto_select(
    m, D_items, ref_sel; tol_meV=tol_meV, expected_query_k=expected_query_k, purpose=purpose,
    alphas=alphas_try, keep_fracs=keep_fracs, betas=betas,
    need_export_hr=export_corrected_hr, cold_load=export_corrected_hr,
    need_build_d=false, build_d_s=0.0, rank_mode=:proj, ao_ref_fn=ao_ref_fn,
    t_ao_per_k_s=t_ao_est,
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
    "d_files" => d_paths, "d_axis_mode" => String(d_axis_mode),
    "trs_check" => trs_info, "cost_comparison" => cost_summary,
    "probe" => probe_summary, "alpha_ls_fit" => alpha_ls_info, "selection" => sel_res.summary,
    "exported_hr" => false, "operator_mode" => applied ? "factored_in_memory" : "base",
    "timing" => Dict{String,Any}(
        "mem_build_s" => round(t_mem; digits=2), "probe_s" => round(t_probe; digits=2),
        "d_build_s" => d_computed ? round(t_d_total; digits=2) : 0.0,
        "d_load_s" => d_computed ? 0.0 : round(t_d_load; digits=2),
        "select_s" => sel_res.summary["selection_elapsed_s"],
        "hook_total_s" => round(t_tot; digits=2),
    ),
    )
    @info "ShiftedAutoHook: winner=$(w[:id]) status=$(sel_res.sel.status) rms=$(round(w[:edge_match]["rms_meV"]; digits=2)) meV sp/ms=$(w[:edge_match]["true_spurious"])/$(w[:edge_match]["true_missing"]) near=$(w[:edge_match]["near_ef_spurious"])/$(w[:edge_match]["near_ef_missing"]) total=$(round(t_tot; digits=1))s"
    p_em_f = !isnothing(probe_P_em) ? probe_P_em : (!isnothing(probe_res) && hasproperty(probe_res, :em_P) ? probe_res.em_P : nothing)
    p_dirty_f = isnothing(p_em_f) ? nothing : (Int(get(p_em_f, "true_spurious", 0)) + Int(get(p_em_f, "true_missing", 0)) > 0)
    return (; triggered=true, applied, passed, deliver_residual, reason=sel_res.sel.status,
          d_computed, elapsed_s=t_tot, m, D_items, d_paths,
          winner_op=sel_res.winner_op, winner_alphas=sel_res.winner_alphas,
          winner_beta=sel_res.winner_beta, winner_keep_frac=Float64(w[:keep_frac]),
          winner_em=w[:edge_match], winner_query_s_per_k=Float64(get(w, :query_s_per_k, NaN)),
          p_dirty=p_dirty_f, status=sel_res.sel.status, summary)
end

"""Deliver self-contained factored `H_k_wann.h5` (Task 76), bands, unified delivery manifest (Task 75),
updated metrics/report preserving final independent `final_em` (Task 76.3), and optional HR export."""
function apply_shifted_final_deliverables!(out::AbstractString, sh_res, kpath_meta, ref_full,
                       ef::Float64, win, report::AbstractDict;
                       export_hr::Bool=false,
                       final_em::Union{Nothing,AbstractDict}=nothing)
    SC = _get_sc(); SDIO = _get_sdio()
    if hasproperty(sh_res, :m) && !isnothing(sh_res.m)
    SC.save_hk_wann_with_meta(
        joinpath(out, "H_k_wann.h5"), sh_res.m.Hb, sh_res.m.kb, sh_res.m.Rs, sh_res.m.degs,
        sh_res.m.mesh_L; nb=sh_res.m.nb, n_ao=sh_res.m.n_ao,
    )
    end
    if !isnothing(kpath_meta)
    SC.write_shifted_kpath_band_overlay!(out, sh_res.winner_op, sh_res.winner_alphas,
                         sh_res.winner_beta, kpath_meta, ref_full, ef, win)
    report["bands_overlay_csv"] = "bands_overlay.csv"
    end
    em = isnothing(final_em) ? deepcopy(sh_res.winner_em) : deepcopy(final_em)
    if !isnothing(final_em)
    report["selection_edge_match"] = deepcopy(sh_res.winner_em)
    end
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
    sh_res.summary["exported_hr"] = true; sh_res.summary["exported_nR"] = meta["exported_nR"]
    sh_res.summary["export_seconds"] = exp_s
    else
    sh_res.summary["exported_hr"] = false; sh_res.summary["export_seconds"] = 0.0
    report["required_files"] = ["H_k_wann.h5", "shifted_delivery_manifest.json", "wannier90_centres.xyz", "reference.json", "metrics.json"]
    end
    if !isnothing(SDIO)
    sh_res.summary["d_files"] = SDIO.canonicalize_delivery_d_paths(out, String[string(x) for x in get(sh_res.summary, "d_files", String[])])
    SDIO.write_delivery_manifest(out, sh_res.summary, win, ef)
    end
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
