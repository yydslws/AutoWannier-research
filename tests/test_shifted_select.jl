using Test
using LinearAlgebra
include(joinpath(@__DIR__, "..", "workflow", "shifted_select.jl"))
using .ShiftedSelect

@testset "ShiftedSelect Task 61/62/66/68 decision table, separate near-E_F guards & cost accounting" begin
    # 1. Clean models deliver directly (Cu4, Cu7)
    em_cu6_264 = Dict("rms_meV" => 5.18, "true_spurious" => 0, "true_missing" => 0,
                      "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    @test decide_correction_trigger(em_cu6_264).action == :deliver_base

    em_cu4 = Dict("rms_meV" => 9.29, "true_spurious" => 0, "true_missing" => 0,
                  "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    @test decide_correction_trigger(em_cu4).action == :deliver_base

    # 2. Edge-only residual with clean E_F keeps residual
    em_edge = Dict("rms_meV" => 6.0, "true_spurious" => 0, "true_missing" => 1,
                   "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    @test decide_correction_trigger(em_edge).action == :keep_edge_residual

    # 3. Deep misses trigger projection probe -> run_correction when P or (H0+P)/2 recovers and is cheaper
    em_al5_base = Dict("rms_meV" => 7.95, "true_spurious" => 0, "true_missing" => 3,
                       "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 2)
    @test decide_correction_trigger(em_al5_base).action == :probe_projection
    em_al5_p = Dict("rms_meV" => 4.16, "true_spurious" => 0, "true_missing" => 0,
                    "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    @test decide_correction_trigger(em_al5_base; proj_em=em_al5_p, corr_cost_s=600.0, refine_cost_s=2700.0).action == :run_correction
    @test decide_correction_trigger(em_al5_base; proj_em=em_al5_base).action == :adjust_nw_nb_mesh

    # 3b. Task 66.2: P adds spur (Cu6 NW264 risk), but half_em (H0+P)/2 recovers -> must NOT falsely reject!
    em_p_bad = Dict("rms_meV" => 4.5, "true_spurious" => 2, "true_missing" => 0,
                    "near_ef_spurious" => 2, "near_ef_missing" => 0, "deep_spurious" => 2, "deep_missing" => 0)
    @test decide_correction_trigger(em_al5_base; proj_em=em_p_bad, half_em=em_al5_p, corr_cost_s=600.0, refine_cost_s=2700.0).action == :run_correction

    # 3c. Task 66.3: 0/0 defects but RMS > 10 meV -> P reducing RMS <= 10 must trigger run_correction
    em_hi_rms = Dict("rms_meV" => 12.4, "true_spurious" => 0, "true_missing" => 0,
                     "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    em_lo_rms = Dict("rms_meV" => 6.2, "true_spurious" => 0, "true_missing" => 0,
                     "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    @test decide_correction_trigger(em_hi_rms).action == :probe_projection
    @test decide_correction_trigger(em_hi_rms; proj_em=em_lo_rms, corr_cost_s=600.0, refine_cost_s=2700.0).action == :run_correction

    # 4. Cu6 NW264 over-correction guard
    em_cu6_264_corr = Dict("rms_meV" => 4.34, "true_spurious" => 1, "true_missing" => 0,
                           "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 1, "deep_missing" => 0)
    sel_264 = select_corrected_candidate(em_cu6_264, [
        Dict(:id => "raw", :is_base => true, :edge_match => em_cu6_264, :query_s_per_k => 0.010),
        Dict(:id => "corr100", :is_base => false, :edge_match => em_cu6_264_corr, :query_s_per_k => 0.015),
    ])
    @test sel_264.winner[:id] == "raw"
    @test sel_264.status == "passed"
    @test length(sel_264.rejected) == 1 && sel_264.rejected[1]["reason"] == "breaks_clean_base_model"

    # 4b. Task 66.4: Near-E_F miss MUST NOT cancel against newly introduced near-E_F spurious!
    em_near_ms = Dict("rms_meV" => 7.0, "true_spurious" => 0, "true_missing" => 1,
                      "near_ef_spurious" => 0, "near_ef_missing" => 1, "deep_spurious" => 0, "deep_missing" => 1)
    em_near_sp = Dict("rms_meV" => 4.0, "true_spurious" => 1, "true_missing" => 0,
                      "near_ef_spurious" => 1, "near_ef_missing" => 0, "deep_spurious" => 1, "deep_missing" => 0)
    sel_cancel = select_corrected_candidate(em_near_ms, [
        Dict(:id => "raw", :is_base => true, :edge_match => em_near_ms),
        Dict(:id => "swap_ms_for_sp", :is_base => false, :edge_match => em_near_sp),
    ])
    @test sel_cancel.winner[:id] == "raw"
    @test any(r -> r["id"] == "swap_ms_for_sp" && r["reason"] == "new_near_ef_spurious", sel_cancel.rejected)

    # 5. Task 68: remaining-cost accounting (in-memory factored = 0 export/load; exported = real 272s/60.3s)
    c_mem = estimate_remaining_costs(; need_build_d=false, need_export_hr=false, cold_load=false, keep_frac=1.0)
    @test c_mem.build_extra_s == 0.0 && c_mem.export_s == 0.0 && c_mem.load_s == 0.0
    c_exp = estimate_remaining_costs(; need_build_d=true, build_d_s=600.0, need_export_hr=true, cold_load=true, keep_frac=1.0)
    @test c_exp.build_extra_s == 600.0 && isapprox(c_exp.export_s, 272.0; atol=1e-6) && isapprox(c_exp.load_s, 60.3; atol=1e-6)

    # 6. Cu6 NW240: 50% vs 100% both 0/0 -> cheaper remaining delivery time wins
    em_240_base = Dict("rms_meV" => 7.14, "true_spurious" => 0, "true_missing" => 5,
                       "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 3)
    em_240_50 = Dict("rms_meV" => 4.87, "true_spurious" => 0, "true_missing" => 0,
                     "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    em_240_100 = Dict("rms_meV" => 4.81, "true_spurious" => 0, "true_missing" => 0,
                      "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    sel_240 = select_corrected_candidate(em_240_base, [
        Dict(:id => "raw", :is_base => true, :edge_match => em_240_base, :query_s_per_k => 0.0078),
        Dict(:id => "corr50", :is_base => false, :edge_match => em_240_50, :export_s => 0.0, :load_s => 0.0, :query_s_per_k => 0.0097),
        Dict(:id => "corr100", :is_base => false, :edge_match => em_240_100, :export_s => 0.0, :load_s => 0.0, :query_s_per_k => 0.0121),
    ]; expected_query_k=1000.0)
    @test sel_240.winner[:id] == "corr50"
    @test sel_240.status == "passed"

    # 7. Residual status distinction: edge-only vs deep residual
    em_al5_50 = Dict("rms_meV" => 5.32, "true_spurious" => 1, "true_missing" => 0,
                     "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 1, "deep_missing" => 0)
    sel_al5 = select_corrected_candidate(em_al5_base, [
        Dict(:id => "raw", :is_base => true, :edge_match => em_al5_base),
        Dict(:id => "corr50", :is_base => false, :edge_match => em_al5_50),
    ])
    @test sel_al5.winner[:id] == "corr50"
    @test sel_al5.status == "best_with_residual"
end

include(joinpath(@__DIR__, "..", "workflow", "shifted_correction.jl"))
include(joinpath(@__DIR__, "..", "workflow", "edge_match.jl"))
include(joinpath(@__DIR__, "..", "workflow", "shifted_auto_hook.jl"))
using .ShiftedCorrection
using .EdgeMatch
using .ShiftedAutoHook

@testset "ShiftedAutoHook early-exit and in-memory auto-select" begin
    # 1. Early-exit branch (Cu4 / Cu7): clean 0/0 <= 10 meV returns immediately with zero D cost
    em_clean = Dict("rms_meV" => 3.47, "true_spurious" => 0, "true_missing" => 0,
                    "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    res_early = maybe_run_shifted_correction!(;
        base_res=Dict("edge_match" => em_clean),
        U=zeros(ComplexF64, 2, 2, 1),
        cand_data=nothing,
        cand_mesh=[4, 4, 4],
        d_solver=nothing,
        bloch_sparse_fn=nothing,
        Rs=NTuple{3,Int}[(0, 0, 0)],
        degs=[1.0],
        ref=Dict("points" => Any[], "ref_full" => Any[], "window" => [0.0, 1.0], "ef" => 0.5),
        work_dir="/tmp/unused_early_exit",
        tol_meV=10.0,
    )
    @test !res_early.triggered && !res_early.applied && res_early.passed && !res_early.d_computed

    # 2. In-memory run_shifted_auto_select with compacted factored operator & zero export/load cost
    Rs = NTuple{3,Int}[(0, 0, 0), (1, 0, 0), (-1, 0, 0)]
    degs = ones(Float64, 3)
    ks_mat = zeros(Float64, 3, 4)
    for b in 1:4; ks_mat[1, b] = (b - 1) / 4.0; end
    U = zeros(ComplexF64, 2, 2, 4)
    for b in 1:4; U[1, 1, b] = 1.0; U[2, 2, b] = 1.0; end
    E = [Float64[0.0, 0.5] for _ in 1:4]
    m_mem = build_base_model_in_memory(U, E, ks_mat, [4, 1, 1], 4, Rs, degs)
    D_arr = zeros(ComplexF64, 2, 2, 3)
    D_arr[:, :, 1] = ComplexF64[0.02 0.0; 0.0 -0.02]
    Dmap = hermitianize_d_map(D_arr, Rs, degs)
    D_items = [(; axis=1, L=4, Dmap=Dmap, nw=2)]
    ref = Dict(
        "window" => [-0.2, 0.7], "ef" => 0.25, "true_ef" => 0.25,
        "points" => [[0.125, 0.0, 0.0], [0.375, 0.0, 0.0]],
        "ref_full" => [[-1.0, 0.04, 0.46, 2.0], [-1.0, 0.04, 0.46, 2.0]],
    )
    sel_res = run_shifted_auto_select(m_mem, D_items, ref;
        tol_meV=10.0, alphas=[0.5, 1.0], keep_fracs=[0.5, 1.0],
        need_export_hr=false, cold_load=false)
    @test sel_res.sel.status == "passed"
    @test !sel_res.winner[:is_base]
    @test sel_res.winner[:export_s] == 0.0 && sel_res.winner[:load_s] == 0.0
    @test sel_res.winner[:edge_match]["rms_meV"] < 1e-6
end

include(joinpath(@__DIR__, "..", "workflow", "shifted_delivery_io.jl"))
using .ShiftedDeliveryIO

@testset "Tasks 70/74/75 cost model, alpha order, complementary 0.60 & unified delivery IO" begin
    # 1. Task 74 pre-D cost model: fresh D vs cached D load-only
    c_fresh = estimate_d_vs_refine_cost(; t_single_k_s=10.0, n_remaining_d_pts=186, d_concurrency=8,
                                        d_already_cached=false, n_uncached_555_pts=63)
    c_cache = estimate_d_vs_refine_cost(; t_single_k_s=10.0, n_remaining_d_pts=186, d_concurrency=8,
                                        d_already_cached=true, d_load_s=1.5, n_uncached_555_pts=0)
    @test c_fresh.corr_cost_s > 200.0 && c_fresh.corr_cost_s < c_fresh.refine_cost_s
    @test c_cache.corr_cost_s == 1.5 && c_cache.cheaper

    # 2. Task 74 complementary midpoint alpha=0.60 trigger
    em_50_ms = Dict("rms_meV" => 6.0, "true_spurious" => 0, "true_missing" => 1,
                    "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 1)
    em_75_sp = Dict("rms_meV" => 6.0, "true_spurious" => 1, "true_missing" => 0,
                    "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 1, "deep_missing" => 0)
    em_clean = Dict("rms_meV" => 5.0, "true_spurious" => 0, "true_missing" => 0,
                    "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    @test complementary_midpoint_alpha(em_50_ms, em_75_sp) == 0.60
    @test isnothing(complementary_midpoint_alpha(em_clean, em_75_sp))
    @test isnothing(complementary_midpoint_alpha(em_50_ms, em_50_ms))

    # 3. Task 74 preserve suggested_alphas order & early-stop at fuller kf on short path
    Rs = NTuple{3,Int}[(0, 0, 0), (1, 0, 0), (-1, 0, 0)]
    degs = ones(Float64, 3)
    ks_mat = zeros(Float64, 3, 4)
    for b in 1:4; ks_mat[1, b] = (b - 1) / 4.0; end
    U = zeros(ComplexF64, 2, 2, 4)
    for b in 1:4; U[1, 1, b] = 1.0; U[2, 2, b] = 1.0; end
    E = [Float64[0.0, 0.5] for _ in 1:4]
    m_mem = build_base_model_in_memory(U, E, ks_mat, [4, 1, 1], 4, Rs, degs)
    D_arr = zeros(ComplexF64, 2, 2, 3); D_arr[:, :, 1] = ComplexF64[0.02 0.0; 0.0 -0.02]
    D_items = [(; axis=1, L=4, Dmap=hermitianize_d_map(D_arr, Rs, degs), nw=2)]
    ref = Dict("window" => [-0.2, 0.7], "ef" => 0.25, "true_ef" => 0.25,
               "points" => [[0.125, 0.0, 0.0]], "ref_full" => [[-1.0, 0.04, 0.46, 2.0]])
    sel_ord = run_shifted_auto_select(m_mem, D_items, ref; tol_meV=10.0, purpose="path",
        alphas=[1.0, 0.75, 0.5], keep_fracs=[0.5, 0.75, 1.0])
    @test sel_ord.summary["alphas_order_used"] == [1.0, 0.75, 0.5]
    @test sel_ord.summary["early_stopped_fuller_kf"] == true
    @test sel_ord.winner[:id] == "a1.00_kf100"

    # 4. Task 75 external cache path preservation (NEVER rewrite external path to nonexistent local path)
    mktempdir() do td
        ext_dir = joinpath(td, "ext_cache"); out_dir = joinpath(td, "model_out")
        mkpath(ext_dir); mkpath(joinpath(out_dir, "shifted_correction"))
        p_ext = joinpath(ext_dir, "D_axis1.h5"); write(p_ext, "dummy")
        p_loc = joinpath(out_dir, "shifted_correction", "D_axis2.h5"); write(p_loc, "dummy")
        canon = canonicalize_delivery_d_paths(out_dir, [p_ext, p_loc])
        @test canon[1] == abspath(p_ext)
        @test canon[2] == joinpath("shifted_correction", "D_axis2.h5")
        @test resolve_d_file_path(out_dir, canon[1]) == abspath(p_ext)
        @test resolve_d_file_path(out_dir, canon[2]) == abspath(p_loc)
    end
end
