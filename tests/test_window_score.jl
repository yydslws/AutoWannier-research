using Test

const REPO_ROOT = dirname(@__DIR__)
include(joinpath(REPO_ROOT, "workflow", "fewband_score.jl"))
include(joinpath(REPO_ROOT, "workflow", "fewband_lib.jl"))

using .FewbandScore
using .FewbandLib: choose_candidate, judge_quality

@testset "WindowScore strict in-window matching & candidate selection" begin
    @testset "1. Escaped Wannier bands increment unmatched_targets even when nw >= nt" begin
        # Window [1.0, 2.0], 3 AO target bands inside window, nw = 6 Wannier bands,
        # but 2 Wannier bands escaped outside [1.0, 2.0] (only 1.50 stays inside).
        data = Dict{String,Any}(
            "points" => [[0.11, 0.22, 0.0], [0.33, 0.44, 0.0]],
            "ref" => [[1.20, 1.50, 1.80], [1.20, 1.80]],
            "ref_full" => [[0.50, 1.20, 1.50, 1.80, 2.50], [0.50, 1.20, 1.80, 2.50]],
            "ef" => 1.50,
            "true_ef" => 1.50,
            "hw" => nothing,
            "window" => [1.0, 2.0],
        )
        wann_all = [
            [0.20, 0.80, 1.50, 2.30, 2.80, 3.50], # only 1 in-window -> 2 missing, 0 ghosts
            [0.40, 1.20, 1.55, 1.80, 2.60, 3.10], # 3 in-window vs 2 target -> 0 missing, 1 ghost
        ]
        m = score_energies(wann_all, 6, data)
        @test m["unmatched_targets"] == 2
        @test m["missing_count"] == 2
        @test m["matched_targets"] == 3
        @test m["spurious_count"] == 1
        @test m["excess_window_states"] == 1
        # target_rms_meV remains finite (matched in-window RMS) so choose_candidate never returns nothing
        @test !isnothing(m["target_rms_meV"])
        @test isapprox(m["target_rms_meV"], 0.0; atol=1e-12)
        status, reasons = judge_quality(m, Dict("tolerance_meV" => 2.0, "max_ghost_states" => 0))
        @test status == "failed"
        @test any(r -> occursin("unmatched target", r), reasons)
    end

    @testset "2. choose_candidate stops picking band-starved smallest N_W" begin
        data = Dict{String,Any}(
            "points" => [[0.11, 0.22, 0.0]],
            "ref" => [[1.10, 1.30, 1.50, 1.70, 1.90]],
            "ref_full" => [[0.50, 1.10, 1.30, 1.50, 1.70, 1.90, 2.50]],
            "ef" => 1.50,
            "true_ef" => 1.50,
            "hw" => nothing,
            "window" => [1.0, 2.0],
        )
        # Small nw=6: 3 bands escaped outside [1.0, 2.0] -> 3 missing, 0 ghosts, bad_count = 3
        m_small = score_energies([[0.1, 0.5, 1.10, 1.50, 2.4, 2.9]], 6, data)
        m_small["num_wann"] = 6
        # Larger nw=10: all 5 targets captured cleanly inside window, 1 ghost -> 0 missing, 1 ghost, bad_count = 1
        m_large = score_energies([[0.1, 0.4, 1.10, 1.30, 1.40, 1.50, 1.70, 1.90, 2.4, 2.9]], 10, data)
        m_large["num_wann"] = 10
        @test m_small["unmatched_targets"] == 3
        @test m_small["spurious_count"] == 0
        @test m_large["unmatched_targets"] == 0
        @test m_large["spurious_count"] == 1

        chosen = choose_candidate([m_small, m_large])
        @test !isnothing(chosen)
        @test chosen["num_wann"] == 10
    end

    @testset "3. Boundary crossing diagnostic preserved without masking missing bands" begin
        data = Dict{String,Any}(
            "points" => [[0.0, 0.0, 0.0]],
            "ref" => [[-1.0, 1.0]],
            "ref_full" => [[-1.0, 1.0, 2.51]],
            "ef" => 0.0,
            "true_ef" => 0.0,
            "hw" => nothing,
            "window" => [-2.5, 2.5],
        )
        m = score_energies([[-1.0, 0.0, 1.0, 2.48]], 4, data)
        @test m["unmatched_targets"] == 0
        @test m["boundary_crossing_states"] == 1
        @test m["excess_window_states"] == 1
        @test m["spurious_count"] == 1
    end
end
