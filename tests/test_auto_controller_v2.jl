using Test, LinearAlgebra

const REPO_ROOT = dirname(@__DIR__)
include(joinpath(REPO_ROOT, "workflow", "ao_window_budget.jl"))
include(joinpath(REPO_ROOT, "workflow", "diagnostic_router.jl"))
include(joinpath(REPO_ROOT, "workflow", "fewband_lib.jl"))

using .AOWindowBudget
using .DiagnosticRouter
using .FewbandLib: choose_candidate, select_gap_isolated_count_bands

@testset "AutoController V2: AOWindowBudget & DiagnosticRouter" begin
    @testset "1. AOWindowBudget probe & initial num_band sizing" begin
        # Mock inertia: Gamma has 40 states in [wlo, whi], BZ corner has shifted 12 -> n_span=48, nf=40
        p = probe_window_state_counts(
            (7.9, 8.3), [true, true, true],
            (kv, sh) -> begin
                is_g = all(abs.(kv) .< 1e-8)
                if sh < 8.0
                    return is_g ? 100 : 108
                else
                    return is_g ? 140 : 148
                end
            end;
            hex_plane=false,
        )
        @test p.nf_est == 40
        @test p.n_span_est == 48
        @test length(p.probe_kpts) == 3

        # Primitive dense cell keeps full n_ao
        @test recommend_initial_num_band(24, 4, 4; is_dense=true, lu_mem_gb=0.01, ram_budget_gb=64.0, nk=216) == 24

        # Dense supercell (TBG76/TBG148 scale) trims bloat <= 256 instead of keeping 528/1014
        nb_tbg76 = recommend_initial_num_band(988, 0, 0; is_dense=true, lu_mem_gb=0.1, ram_budget_gb=64.0, nk=36, nf_hint=4)
        @test 96 <= nb_tbg76 <= 256
        nb_tbg148 = recommend_initial_num_band(1924, 0, 0; is_dense=true, lu_mem_gb=0.2, ram_budget_gb=64.0, nk=9, nf_hint=4)
        @test 96 <= nb_tbg148 <= 256

        # Metallic Al5-like sparse cell lifts num_band well above nf_est=58 / n_span_est=68
        nb_al5 = recommend_initial_num_band(6487, 58, 68; is_dense=false, lu_mem_gb=0.5, ram_budget_gb=88.0, nk=8, is_3d_periodic=true)
        @test nb_al5 >= 140

        # Narrow isolated defect Si_4x4x4_VSi stays compact
        nb_si = recommend_initial_num_band(6643, 3, 3; is_dense=false, lu_mem_gb=0.4, ram_budget_gb=88.0, nk=8, is_3d_periodic=true)
        @test 48 <= nb_si <= 96

        # Closed-loop bracketing expansion
        @test next_bracket_num_band(48, 6487; ram_budget_gb=88.0, nk=8) >= 80
        @test isnothing(next_bracket_num_band(384, 6487; ram_budget_gb=88.0, nk=8))
    end

    @testset "2. DiagnosticRouter anisotropic H(R) edge & k-mesh refinement" begin
        cells = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0), (0, 2, 0)]
        # Axis 1 already decayed at |R_1| >= 1 (0.1 meV); axis 2 still strong (8.5 meV)
        blks = [
            fill(ComplexF64(1.0), 2, 2),
            fill(ComplexF64(0.0001), 2, 2),
            fill(ComplexF64(0.0085), 2, 2),
            fill(ComplexF64(0.00005), 2, 2),
            fill(ComplexF64(0.0020), 2, 2),
        ]
        ed = axis_hr_edge_meV(cells, blks, [2, 2, 1], [true, true, false])
        @test ed[1] < 0.5
        @test ed[2] > 5.0
        @test ed[3] == 0.0

        B_rect = diagm([0.2, 0.2, 0.1])
        m_aniso = propose_anisotropic_kmesh([2, 2, 1], [true, true, false], B_rect, ed, 1.0; is_dense=false, lu_mem_gb=0.2, ram_budget_gb=88.0)
        @test m_aniso == [2, 4, 1]  # refines ONLY axis 2!

        # File reader round-trip via wannier90_hr.dat
        mktempdir() do tmp
            hp = joinpath(tmp, "wannier90_hr.dat")
            open(hp, "w") do io
                println(io, "test header")
                println(io, "1")
                println(io, "2")
                println(io, "1 1")
                println(io, "0 0 0 1 1 0.5 0.0")
                println(io, "0 1 0 1 1 0.004 0.0")
            end
            ed_f = axis_hr_edge_meV(hp, nothing, [2, 2, 1], [true, true, false])
            @test ed_f ≈ [0.0, 4.0, 0.0]
        end

        # 3D ladder 2->3->4->5 for dense/light sparse; hex 3->6->9->12
        @test propose_anisotropic_kmesh([2, 2, 2], [true, true, true], B_rect, [0.0, 0.0, 0.0], 1.0;
                                        is_dense=false, lu_mem_gb=0.4, ram_budget_gb=88.0, force_all_active=true) == [3, 3, 3]
        @test propose_anisotropic_kmesh([3, 3, 3], [true, true, true], B_rect, [0.0, 0.0, 0.0], 1.0;
                                        is_dense=false, lu_mem_gb=0.4, ram_budget_gb=88.0, force_all_active=true) == [4, 4, 4]
        @test propose_anisotropic_kmesh([4, 4, 4], [true, true, true], B_rect, [0.0, 0.0, 0.0], 1.0;
                                        is_dense=false, lu_mem_gb=0.4, ram_budget_gb=88.0, force_all_active=true) == [5, 5, 5]
        @test propose_anisotropic_kmesh([4, 4, 4], [true, true, true], B_rect, [5.0, 5.0, 5.0], 1.0;
                                        is_dense=true, lu_mem_gb=0.1, ram_budget_gb=88.0) == [5, 5, 5]
        B_hex = [1.0 -0.5 0.0; 0.0 sqrt(3)/2 0.0; 0.0 0.0 1.0]
        @test propose_anisotropic_kmesh([3, 3, 1], [true, true, false], B_hex, [3.0, 3.0, 0.0], 2.0;
                                        is_dense=false, lu_mem_gb=0.2, ram_budget_gb=88.0) == [6, 6, 1]
        @test propose_anisotropic_kmesh([6, 6, 1], [true, true, false], B_hex, [3.0, 3.0, 0.0], 2.0;
                                        is_dense=false, lu_mem_gb=0.2, ram_budget_gb=88.0) == [9, 9, 1]
        @test propose_anisotropic_kmesh([9, 9, 1], [true, true, false], B_hex, [3.0, 3.0, 0.0], 2.0;
                                        is_dense=false, lu_mem_gb=0.2, ram_budget_gb=88.0) == [12, 12, 1]
        @test propose_anisotropic_kmesh([6, 6, 1], [true, true, false], B_hex, [3.0, 3.0, 0.0], 2.0;
                                        is_dense=false, lu_mem_gb=4.0, ram_budget_gb=88.0) == [9, 9, 1]
        @test isnothing(propose_anisotropic_kmesh([9, 9, 1], [true, true, false], B_hex, [3.0, 3.0, 0.0], 2.0;
                                                  is_dense=false, lu_mem_gb=4.0, ram_budget_gb=88.0))

        # Memory budget tiers for 3D sparse supercell:
        # moderate (lu_mem_gb=4.0 -> max_nk=64) steps 2->3->4 and blocks 4->5;
        # heavy (lu_mem_gb=30.0 -> max_nk=36) steps 2->3 and blocks 3->4; >0.35*ram refuses.
        @test propose_anisotropic_kmesh([2, 2, 2], [true, true, true], B_rect, [5.0, 5.0, 5.0], 1.0;
                                        is_dense=false, lu_mem_gb=4.0, ram_budget_gb=88.0) == [3, 3, 3]
        @test propose_anisotropic_kmesh([3, 3, 3], [true, true, true], B_rect, [5.0, 5.0, 5.0], 1.0;
                                        is_dense=false, lu_mem_gb=4.0, ram_budget_gb=88.0) == [4, 4, 4]
        @test isnothing(propose_anisotropic_kmesh([4, 4, 4], [true, true, true], B_rect, [5.0, 5.0, 5.0], 1.0;
                                                  is_dense=false, lu_mem_gb=4.0, ram_budget_gb=88.0))
        @test propose_anisotropic_kmesh([2, 2, 2], [true, true, true], B_rect, [5.0, 5.0, 5.0], 1.0;
                                        is_dense=false, lu_mem_gb=30.0, ram_budget_gb=88.0) == [3, 3, 3]
        @test isnothing(propose_anisotropic_kmesh([2, 2, 2], [true, true, true], B_rect, [5.0, 5.0, 5.0], 1.0;
                                                  is_dense=false, lu_mem_gb=40.0, ram_budget_gb=88.0))
    end

    @testset "3. Monotonic N_W escalation & orthogonal error attribution" begin
        esc = propose_nw_escalation([8, 12, 16], 4, 4, 128; is_metal=false, spinful=false, max_steps=3)
        @test !isempty(esc.candidates)
        @test all(>(16), esc.candidates)
        @test maximum(esc.candidates) <= floor(Int, 0.85 * 128)
        @test !esc.needs_nb_expand

        # Post-refinement escalation from coarse nw=8 inside nb=128
        esc_post = propose_nw_escalation([8], 4, 4, 128; max_steps=3)
        @test length(esc_post.candidates) == 3
        @test issorted(esc_post.candidates; lt=<)
        @test esc_post.candidates[end] >= 36 && esc_post.candidates[end] <= floor(Int, 0.85 * 128)

        # Saturated inside nb=48 triggers outer nb expansion signal
        esc_sat = propose_nw_escalation([38], 19, 24, 48; is_metal=true, spinful=false)
        @test esc_sat.needs_nb_expand

        # Disentanglement failure: ghosts > 2 or m_min_sv < 0.10 NEVER recommends kmesh refinement
        d_dis = diagnose_failure(
            Dict("target_rms_meV" => 51.0, "spurious_count" => 35, "missing_count" => 5, "num_wann" => 38, "m_min_sv" => 0.0);
            tol_meV=1.0, nf=19, n_span=24, nb=48, nw_saturated=true,
            axis_edge_meV=[8.0, 8.0, 8.0], next_mesh=[6, 6, 6], can_expand_nb=true, converged_opt=true,
        )
        @test d_dis["diagnosis"] == "disentanglement_failure"
        @test d_dis["recommended_action"] != "refine_anisotropic_kmesh"

        # Clean smooth subspace + large real-space boundary -> kmesh aliasing
        d_km = diagnose_failure(
            Dict("target_rms_meV" => 12.3, "spurious_count" => 0, "missing_count" => 0, "num_wann" => 5, "m_min_sv" => 0.50);
            tol_meV=1.0, nf=3, n_span=3, nb=48, nw_saturated=false,
            axis_edge_meV=[6.2, 6.2, 6.2], next_mesh=[4, 4, 4], can_expand_nb=true, converged_opt=true,
        )
        @test d_km["diagnosis"] == "kmesh_aliasing"
        @test d_km["recommended_action"] == "refine_anisotropic_kmesh"

        # Clean smooth subspace + small real-space boundary + unsaturated N_W -> capacity insufficient
        d_cap = diagnose_failure(
            Dict("target_rms_meV" => 14.0, "spurious_count" => 0, "unmatched_targets" => 0, "num_wann" => 8, "m_min_sv" => 0.60);
            tol_meV=2.0, nf=4, n_span=4, nb=64, nw_saturated=false,
            axis_edge_meV=[0.2, 0.2, 0.0], next_mesh=[6, 6, 1], can_expand_nb=true, converged_opt=true,
        )
        @test d_cap["diagnosis"] == "capacity_insufficient"
        @test d_cap["recommended_action"] == "escalate_nw"

        # Action progress check: RMS drop OR missing reduction OR ghost reduction
        @test !action_made_progress(10.0, 2, 1, 9.8, 2, 1, 1.0)
        @test action_made_progress(10.0, 2, 1, 9.8, 1, 1, 1.0)
        @test action_made_progress(10.0, 2, 1, 9.8, 2, 0, 1.0)
        @test action_made_progress(10.0, 0, 0, 8.0, 0, 0, 1.0)

        # AO coverage insufficient -> expand_num_band
        d_ao = diagnose_failure(
            Dict("target_rms_meV" => 20.0, "spurious_count" => 0, "unmatched_targets" => 4, "num_wann" => 16, "m_min_sv" => 0.5);
            tol_meV=1.0, nf=4, n_span=4, nb=48, nw_saturated=true,
            axis_edge_meV=[0.1, 0.1, 0.0], next_mesh=nothing, can_expand_nb=true, ao_bracket_ok=false,
        )
        @test d_ao["diagnosis"] == "ao_coverage_insufficient"
        @test d_ao["recommended_action"] == "expand_num_band"

        # Escalating N_W stalled twice while edge |H(R)| still large -> switch to k-mesh refinement
        d_sw = diagnose_failure(
            Dict("target_rms_meV" => 12.0, "spurious_count" => 0, "unmatched_targets" => 0, "num_wann" => 24, "m_min_sv" => 0.5);
            tol_meV=1.0, nf=4, n_span=4, nb=64, nw_saturated=false,
            axis_edge_meV=[8.0, 8.0, 0.0], next_mesh=[6, 6, 1], can_expand_nb=false,
            prev_rms=12.1, prev_missing=0, prev_ghosts=0,
            action_stall_counts=Dict("escalate_nw" => 2),
        )
        @test d_sw["diagnosis"] == "kmesh_aliasing"
        @test d_sw["recommended_action"] == "refine_anisotropic_kmesh"

        # Coarse 2x2x1 mesh with m_min_sv=0.15 >= 0.12 allows kmesh refinement
        d_coarse = diagnose_failure(
            Dict("target_rms_meV" => 159.0, "spurious_count" => 0, "unmatched_targets" => 0, "num_wann" => 8, "m_min_sv" => 0.15);
            tol_meV=2.0, nf=2, n_span=2, nb=64, nw_saturated=false,
            axis_edge_meV=[120.0, 120.0, 0.0], next_mesh=[4, 4, 1], can_expand_nb=false,
            coarse_mesh=true,
        )
        @test d_coarse["diagnosis"] == "kmesh_aliasing"
        @test d_coarse["recommended_action"] == "refine_anisotropic_kmesh"

        # When all viable actions stalled or exhausted without progress -> diminishing_returns
        d_stop = diagnose_failure(
            Dict("target_rms_meV" => 12.0, "spurious_count" => 0, "unmatched_targets" => 0, "num_wann" => 48, "m_min_sv" => 0.5);
            tol_meV=1.0, nf=4, n_span=4, nb=64, nw_saturated=true,
            axis_edge_meV=[0.1, 0.1, 0.0], next_mesh=nothing, can_expand_nb=false, converged_opt=true,
            prev_rms=12.1, prev_missing=0, prev_ghosts=0,
            action_stall_counts=Dict("escalate_nw" => 2),
            exhausted_actions=Set(["disentangle", "refine_kmesh", "expand_num_band", "polish_opt"]),
        )
        @test d_stop["diagnosis"] == "diminishing_returns"
        @test d_stop["recommended_action"] == "stop_report_boundary"

        # 0/0 + ao_bracket_ok=true + large max_edge -> prioritize kmesh over escalate_nw/expand_num_band
        d_kmesh_first = diagnose_failure(
            Dict("target_rms_meV" => 5.0, "spurious_count" => 0, "unmatched_targets" => 0, "num_wann" => 24, "m_min_sv" => 0.45);
            tol_meV=1.0, nf=4, n_span=4, nb=64, nw_saturated=false, ao_bracket_ok=true,
            axis_edge_meV=[6.0, 6.0, 6.0], next_mesh=[4, 4, 4], can_expand_nb=true, converged_opt=true,
        )
        @test d_kmesh_first["diagnosis"] == "kmesh_aliasing"
        @test d_kmesh_first["recommended_action"] == "refine_anisotropic_kmesh"

        # Ghost-stuck with exhausted disentangle + large max_edge -> fall through to refine_anisotropic_kmesh
        d_ghost_kmesh = diagnose_failure(
            Dict("target_rms_meV" => 12.0, "spurious_count" => 18, "unmatched_targets" => 0, "num_wann" => 16, "m_min_sv" => 0.35);
            tol_meV=1.0, nf=12, n_span=12, nb=64, nw_saturated=false, ao_bracket_ok=true,
            axis_edge_meV=[5.5, 5.5, 0.0], next_mesh=[6, 6, 1], can_expand_nb=true, converged_opt=true,
            exhausted_actions=Set(["disentangle"]),
        )
        @test d_ghost_kmesh["diagnosis"] == "kmesh_aliasing"
        @test d_ghost_kmesh["recommended_action"] == "refine_anisotropic_kmesh"

        # Coarse mesh + 0/0 + huge boundary edge -> prioritize kmesh over disentangle even if m_min_sv is low;
        # whereas fine mesh (!coarse_mesh) still tries disentanglement first.
        d_coarse_edge = diagnose_failure(
            Dict("target_rms_meV" => 5.2, "spurious_count" => 0, "unmatched_targets" => 0, "num_wann" => 24, "m_min_sv" => 0.06);
            tol_meV=2.0, nf=5, n_span=5, nb=128, nw_saturated=false, ao_bracket_ok=true,
            axis_edge_meV=[500.0, 500.0, 0.0], next_mesh=[6, 6, 1], can_expand_nb=true, converged_opt=true,
            coarse_mesh=true,
        )
        @test d_coarse_edge["diagnosis"] == "kmesh_aliasing"
        @test d_coarse_edge["recommended_action"] == "refine_anisotropic_kmesh"

        d_fine_low_sv = diagnose_failure(
            Dict("target_rms_meV" => 5.2, "spurious_count" => 0, "unmatched_targets" => 0, "num_wann" => 24, "m_min_sv" => 0.06);
            tol_meV=2.0, nf=5, n_span=5, nb=128, nw_saturated=false, ao_bracket_ok=true,
            axis_edge_meV=[500.0, 500.0, 0.0], next_mesh=[9, 9, 1], can_expand_nb=true, converged_opt=true,
            coarse_mesh=false,
        )
        @test d_fine_low_sv["diagnosis"] == "disentanglement_failure"
        @test d_fine_low_sv["recommended_action"] == "switch_disentanglement_or_smooth_freeze"

        # Global gain-rate stopping & untried justified k-mesh escape
        g_prog = evaluate_global_gain(20.0, 1, 2, 12.0, 0, 0, 120.0, 2.0; no_gain_streak=2, has_untried_kmesh=true)
        @test g_prog.global_prog && g_prog.new_streak == 0 && !g_prog.should_stop && !g_prog.force_kmesh_first

        g_slow = evaluate_global_gain(12.0, 0, 0, 11.95, 0, 0, 600.0, 2.0; no_gain_streak=2, has_untried_kmesh=false, kmesh_refined_once=false)
        @test !g_slow.global_prog && g_slow.new_streak == 3 && g_slow.should_stop && !g_slow.force_kmesh_first

        g_escape = evaluate_global_gain(12.0, 0, 0, 11.95, 0, 0, 600.0, 2.0; no_gain_streak=2, has_untried_kmesh=true, kmesh_refined_once=false)
        @test !g_escape.global_prog && g_escape.new_streak == 3 && !g_escape.should_stop && g_escape.force_kmesh_first

        # Guard: polish_optimizer_budget must NOT fire when ms > 0 or max_edge > max(2*tol, 2.0)
        d_no_pol_ms = diagnose_failure(
            Dict("target_rms_meV" => 0.8, "spurious_count" => 0, "unmatched_targets" => 1, "num_wann" => 108, "m_min_sv" => 0.5);
            tol_meV=2.0, nf=24, n_span=24, nb=128, nw_saturated=false,
            axis_edge_meV=[50.0, 50.0, 50.0], next_mesh=[5, 5, 5], can_expand_nb=true, converged_opt=false,
        )
        @test d_no_pol_ms["recommended_action"] != "polish_optimizer_budget"
        @test d_no_pol_ms["recommended_action"] == "escalate_nw"

        d_no_pol_edge = diagnose_failure(
            Dict("target_rms_meV" => 0.8, "spurious_count" => 0, "unmatched_targets" => 0, "num_wann" => 108, "m_min_sv" => 0.5);
            tol_meV=2.0, nf=24, n_span=24, nb=128, nw_saturated=false,
            axis_edge_meV=[50.0, 50.0, 50.0], next_mesh=[5, 5, 5], can_expand_nb=true, converged_opt=false,
        )
        @test d_no_pol_edge["recommended_action"] == "refine_anisotropic_kmesh"

        # When N_W is saturated inside current nb and disentanglement is exhausted (or 0/0 RMS > tol), expand num_band
        d_sat_dis = diagnose_failure(
            Dict("target_rms_meV" => 30.8, "spurious_count" => 1, "unmatched_targets" => 8, "num_wann" => 58, "m_min_sv" => 1e-4);
            tol_meV=1.0, nf=24, n_span=33, nb=73, nw_saturated=true, ao_bracket_ok=true,
            axis_edge_meV=[62.8, 62.8, 62.8], next_mesh=nothing, can_expand_nb=true,
            exhausted_actions=Set(["disentangle"]),
        )
        @test d_sat_dis["recommended_action"] == "expand_num_band"

        d_sat_rms = diagnose_failure(
            Dict("target_rms_meV" => 6.7, "spurious_count" => 0, "unmatched_targets" => 0, "num_wann" => 20, "m_min_sv" => 0.6);
            tol_meV=1.0, nf=3, n_span=3, nb=48, nw_saturated=true, ao_bracket_ok=true,
            axis_edge_meV=[42.0, 42.0, 42.0], next_mesh=nothing, can_expand_nb=true,
        )
        @test d_sat_rms["recommended_action"] == "expand_num_band"
    end

    @testset "AOWindowBudget 3D k-point probing" begin
        res_3d = AOWindowBudget.probe_window_state_counts(
            (6.9, 7.4), [true, true, true], (kv, sh) -> kv[1] > 0 ? (sh > 7.1 ? 30 : 10) : (sh > 7.1 ? 20 : 10)
        )
        @test length(res_3d.probe_kpts) == 3
    end

    @testset "Constrained min-NW choose_candidate" begin
        cands = [
            Dict{String,Any}("num_wann" => 12, "target_rms_meV" => 2.5, "unmatched_targets" => 0, "excess_window_states" => 0, "m_min_sv" => 0.8),
            Dict{String,Any}("num_wann" => 12, "target_rms_meV" => 0.8, "unmatched_targets" => 0, "excess_window_states" => 1, "m_min_sv" => 0.8),
            Dict{String,Any}("num_wann" => 16, "target_rms_meV" => 1.2, "unmatched_targets" => 0, "excess_window_states" => 0, "m_min_sv" => 0.8),
            Dict{String,Any}("num_wann" => 64, "target_rms_meV" => 0.3, "unmatched_targets" => 0, "excess_window_states" => 0, "m_min_sv" => 0.8),
        ]
        # Under tol_meV=2.0, pick smallest feasible N_W=16 rather than over-resolved N_W=64
        @test choose_candidate(cands; tol_meV=2.0)["num_wann"] == 16
        # Without tol_meV (or when no feasible candidate passes), fall back to lowest RMS among clean candidates
        @test choose_candidate(cands)["num_wann"] == 64
        @test choose_candidate(cands; tol_meV=0.2)["num_wann"] == 64
    end

    @testset "2D vs 3D periodic_axes flag" begin
        @test count(Bool, [true, true, false]) == 2
        @test count(Bool, [true, true, true]) == 3
        E_def = [[-1.0, -0.9999, -0.01, -0.009994, 0.0, 0.05]]
        @test select_gap_isolated_count_bands(E_def, [20730], 20735, 4, 0.0) == 20733:20736
    end
end
