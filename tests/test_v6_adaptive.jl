using Test

include(joinpath(@__DIR__, "..", "workflow", "fewband_lib.jl"))
include(joinpath(@__DIR__, "..", "workflow", "ao_window_budget.jl"))
using .FewbandLib
using .AOWindowBudget

@testset "V6 Adaptive Compression & Metal Budgeting" begin
    @testset "1. Unified is_compression_feasible & selector rollback invariant" begin
        tol = 2.0
        base = Dict{String,Any}(
            "num_wann" => 38, "target_rms_meV" => 0.90, "target_max_meV" => 2.1,
            "unmatched_targets" => 0, "excess_window_states" => 0,
            "m_min_sv" => 0.95,
        )
        # Borderline RMS (0.85 * tol < rms <= tol) must be rejected by compression feasibility
        rej_rms = Dict{String,Any}(
            "num_wann" => 21, "target_rms_meV" => 1.85, "target_max_meV" => 3.0,
            "unmatched_targets" => 0, "excess_window_states" => 0,
            "m_min_sv" => 0.95, "compression_trial" => true, "compression_accepted" => false,
        )
        @test !FewbandLib.is_compression_feasible(rej_rms, tol; safety_margin=0.80, max_ratio=2.5)
        @test FewbandLib.choose_candidate([base, rej_rms]; tol_meV=tol) === base

        # Borderline Max error (> 2.5 * tol) must also be rejected
        rej_max = Dict{String,Any}(
            "num_wann" => 24, "target_rms_meV" => 1.10, "target_max_meV" => 5.6,
            "unmatched_targets" => 0, "excess_window_states" => 0,
            "m_min_sv" => 0.95, "compression_trial" => true, "compression_accepted" => false,
        )
        @test !FewbandLib.is_compression_feasible(rej_max, tol; safety_margin=0.80, max_ratio=2.5)
        @test FewbandLib.choose_candidate([base, rej_rms, rej_max]; tol_meV=tol) === base

        # Clean smaller candidate within both RMS <= 0.80*tol and Max <= 2.5*tol is accepted
        ok_small = Dict{String,Any}(
            "num_wann" => 28, "target_rms_meV" => 1.20, "target_max_meV" => 3.4,
            "unmatched_targets" => 0, "excess_window_states" => 0,
            "m_min_sv" => 0.95, "compression_trial" => true, "compression_accepted" => true,
        )
        @test FewbandLib.is_compression_feasible(ok_small, tol; safety_margin=0.80, max_ratio=2.5)
        @test FewbandLib.choose_candidate([base, rej_rms, rej_max, ok_small]; tol_meV=tol) === ok_small
    end

    @testset "2. Discontinuous or defect-bearing compression trials rejected" begin
        tol = 2.0
        bad_sv = Dict{String,Any}(
            "num_wann" => 20, "target_rms_meV" => 0.5, "target_max_meV" => 1.0,
            "unmatched_targets" => 0, "excess_window_states" => 0,
            "m_min_sv" => 0.05,
        )
        @test !FewbandLib.is_compression_feasible(bad_sv, tol)
        bad_ms = merge(copy(bad_sv), Dict("m_min_sv" => 0.95, "unmatched_targets" => 1))
        @test !FewbandLib.is_compression_feasible(bad_ms, tol)
    end

    @testset "3. 3D metal initial NW & NB sizing stays proportional (avoids 94 NW / 384 NB extremes)" begin
        # Cu_6x6x6_Ni-like: nf=64, n_span=78, n_ao=12096
        nb_cu6 = AOWindowBudget.recommend_initial_num_band(
            12096, 64, 78; is_dense=false, lu_mem_gb=2.0, ram_budget_gb=88.0, nk=64, nf_hint=4, is_3d_periodic=true
        )
        @test 220 <= nb_cu6 <= 300
        params = Dict{String,Any}("num_band" => nb_cu6)
        cands_cu6 = FewbandLib.num_wann_candidates(Dict{String,Any}(), params, 64;
                                                   auto_escalate=true, min_nw=78, n_ao=12096, metal_3d=true)
        @test first(cands_cu6) >= 120
        @test maximum(cands_cu6) < nb_cu6
    end
end
