using Test
using LinearAlgebra
include(joinpath(@__DIR__, "..", "workflow", "shifted_select.jl"))
using .ShiftedSelect

@testset "ShiftedSelect Task 61/62 decision table & candidate guards" begin
    # 1. Clean models deliver directly (Cu6 NW264, Cu7 NW464, Cu4 NW192)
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

    # 3. Deep misses trigger projection probe -> run_correction when P recovers and is cheaper
    em_al5_base = Dict("rms_meV" => 7.95, "true_spurious" => 0, "true_missing" => 3,
                       "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 2)
    @test decide_correction_trigger(em_al5_base).action == :probe_projection
    em_al5_p = Dict("rms_meV" => 4.16, "true_spurious" => 0, "true_missing" => 0,
                    "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    @test decide_correction_trigger(em_al5_base; proj_em=em_al5_p, corr_cost_s=600.0, refine_cost_s=2700.0).action == :run_correction
    # If P cannot recover -> adjust NW/NB/mesh
    @test decide_correction_trigger(em_al5_base; proj_em=em_al5_base).action == :adjust_nw_nb_mesh

    # 4. Cu6 NW264 over-correction guard: lower RMS (4.34 vs 5.18) MUST NOT replace clean base when adding spurious!
    em_cu6_264_corr = Dict("rms_meV" => 4.34, "true_spurious" => 1, "true_missing" => 0,
                           "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 1, "deep_missing" => 0)
    sel_264 = select_corrected_candidate(em_cu6_264, [
        Dict(:id => "raw", :is_base => true, :edge_match => em_cu6_264, :query_s_per_k => 0.010),
        Dict(:id => "corr100", :is_base => false, :edge_match => em_cu6_264_corr, :query_s_per_k => 0.015),
    ])
    @test sel_264.winner[:id] == "raw"
    @test sel_264.status == "passed"
    @test length(sel_264.rejected) == 1 && sel_264.rejected[1]["reason"] == "breaks_clean_base_model"

    # 5. Cu6 NW240: 50% vs 100% both achieve 0/0 -> cheaper total delivery time (50%) wins!
    em_240_base = Dict("rms_meV" => 7.14, "true_spurious" => 0, "true_missing" => 5,
                       "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 3)
    em_240_50 = Dict("rms_meV" => 4.87, "true_spurious" => 0, "true_missing" => 0,
                     "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    em_240_100 = Dict("rms_meV" => 4.81, "true_spurious" => 0, "true_missing" => 0,
                      "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 0, "deep_missing" => 0)
    sel_240 = select_corrected_candidate(em_240_base, [
        Dict(:id => "raw", :is_base => true, :edge_match => em_240_base, :query_s_per_k => 0.0078),
        Dict(:id => "corr50", :is_base => false, :edge_match => em_240_50, :export_s => 104.0, :load_s => 27.4, :query_s_per_k => 0.0097),
        Dict(:id => "corr100", :is_base => false, :edge_match => em_240_100, :export_s => 202.0, :load_s => 46.0, :query_s_per_k => 0.0121),
    ]; expected_query_k=1000.0)
    @test sel_240.winner[:id] == "corr50"
    @test sel_240.status == "passed"

    # 6. Al5: 1 non-Fermi residual -> marked best_with_residual (NOT passed!)
    em_al5_50 = Dict("rms_meV" => 5.32, "true_spurious" => 1, "true_missing" => 0,
                     "near_ef_spurious" => 0, "near_ef_missing" => 0, "deep_spurious" => 1, "deep_missing" => 0)
    sel_al5 = select_corrected_candidate(em_al5_base, [
        Dict(:id => "raw", :is_base => true, :edge_match => em_al5_base),
        Dict(:id => "corr50", :is_base => false, :edge_match => em_al5_50, :export_s => 200.0, :load_s => 40.0, :query_s_per_k => 0.0142),
    ])
    @test sel_al5.winner[:id] == "corr50"
    @test sel_al5.status == "best_with_residual"
end
