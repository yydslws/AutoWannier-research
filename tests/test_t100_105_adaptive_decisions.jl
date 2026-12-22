using Test
using LinearAlgebra
using SparseArrays

const ROOT = dirname(@__DIR__)
include(joinpath(ROOT, "kmesh.jl"))
include(joinpath(ROOT, "workflow", "edge_match.jl"))
include(joinpath(ROOT, "workflow", "defect_guided_select.jl"))
include(joinpath(ROOT, "workflow", "adaptive_nb_coverage.jl"))
include(joinpath(ROOT, "workflow", "incremental_overlap.jl"))
include(joinpath(ROOT, "workflow", "adaptive_nw_svd.jl"))
include(joinpath(ROOT, "workflow", "adaptive_alpha_fit.jl"))
include(joinpath(ROOT, "workflow", "adaptive_selector.jl"))
include(joinpath(ROOT, "workflow", "adaptive_loop_bridge.jl"))
include(joinpath(ROOT, "workflow", "trs_gauge_align.jl"))
include(joinpath(ROOT, "workflow", "shifted_hook_helpers.jl"))

using .EdgeMatch, .DefectGuidedSelect, .AdaptiveNBCoverage, .IncrementalOverlap
using .AdaptiveNWSVD, .AdaptiveAlphaFit, .AdaptiveSelector, .AdaptiveLoopBridge, .TRSGaugeAlign

@testset "Tasks 100-105 Adaptive Decisions & Counterexamples" begin
    @testset "Task 100: Unified AdaptiveSelector Execution & Cost-Flip Proof" begin
        cur_em = Dict("near_ef_spurious"=>0, "near_ef_missing"=>0, "deep_spurious"=>0, "deep_missing"=>1,
                      "true_spurious"=>0, "true_missing"=>1, "rms_meV"=>14.0)
        # Swap costs of two passing full-model proposals -> DIFFERENT handlers execute & produce different artifacts!
        p_sh_cheap = (; action="shifted_correction", family="shifted_correction",
                        trial_v=(0, 0, 0, 0.0), is_full_model_trial=true, est_cost_s=400.0,
                        params=Dict{String,Any}("tag"=>"D_build"))
        p_rf_exp   = (; action="refine_anisotropic_kmesh", family="refine_kmesh",
                        trial_v=(0, 0, 0, 0.0), is_full_model_trial=true, est_cost_s=1200.0,
                        params=Dict{String,Any}("tag"=>"mesh_555"))
        artifacts_1 = String[]
        handlers_1 = Dict{String,Function}(
            "shifted_correction" => pr -> (push!(artifacts_1, pr["tag"]); (; ran=true, passed=true, stop=true, exhausted=true)),
            "refine_anisotropic_kmesh" => pr -> (push!(artifacts_1, pr["tag"]); (; ran=true, passed=true, stop=true, exhausted=true)),
        )
        d1 = AdaptiveSelector.choose_next_loop_action(cur_em, "expand_num_band", [p_sh_cheap, p_rf_exp]; tol_meV=10.0)
        @test d1.action == "shifted_correction"
        r1 = AdaptiveSelector.execute_loop_action!(d1, handlers_1)
        @test r1.executed == "shifted_correction" && r1.passed && artifacts_1 == ["D_build"]

        # Swap costs: refine now cheaper (300 s vs 900 s) with same fixed fallback router ("expand_num_band")!
        p_sh_exp   = (; action="shifted_correction", family="shifted_correction",
                        trial_v=(0, 0, 0, 0.0), is_full_model_trial=true, est_cost_s=900.0,
                        params=Dict{String,Any}("tag"=>"D_build"))
        p_rf_cheap = (; action="refine_anisotropic_kmesh", family="refine_kmesh",
                        trial_v=(0, 0, 0, 0.0), is_full_model_trial=true, est_cost_s=300.0,
                        params=Dict{String,Any}("tag"=>"mesh_555"))
        artifacts_2 = String[]
        handlers_2 = Dict{String,Function}(
            "shifted_correction" => pr -> (push!(artifacts_2, pr["tag"]); (; ran=true, passed=true, stop=true, exhausted=true)),
            "refine_anisotropic_kmesh" => pr -> (push!(artifacts_2, pr["tag"]); (; ran=true, passed=true, stop=true, exhausted=true)),
        )
        d2 = AdaptiveSelector.choose_next_loop_action(cur_em, "expand_num_band", [p_sh_exp, p_rf_cheap]; tol_meV=10.0)
        @test d2.action == "refine_anisotropic_kmesh"
        r2 = AdaptiveSelector.execute_loop_action!(d2, handlers_2)
        @test r2.executed == "refine_anisotropic_kmesh" && r2.passed && artifacts_2 == ["mesh_555"]

        # Real-cache test: D present (d_cached=true) vs D missing (d_cached=false) flips choice vs escalate_nw!
        diag_res = Dict{String,Any}("edge_match" => cur_em)
        dec_cached, _ = AdaptiveLoopBridge.build_loop_proposals_and_decide(
            AdaptiveSelector, diag_res, "escalate_nw", "escalate_nw";
            can_shifted=true, d_cached=true, nk_cur=64, nw_trs=false, d_concurrency=12,
            t_ao=30.0, t_opt=180.0, t_ov=60.0)
        dec_miss, _ = AdaptiveLoopBridge.build_loop_proposals_and_decide(
            AdaptiveSelector, diag_res, "escalate_nw", "escalate_nw";
            can_shifted=true, d_cached=false, nk_cur=64, nw_trs=false, d_concurrency=12,
            t_ao=30.0, t_opt=180.0, t_ov=60.0)
        @test dec_cached.action == "shifted_correction"
        @test dec_miss.action == "escalate_nw"
        @test dec_cached.est_cost_s < dec_miss.est_cost_s

        # SVD/P-only cue (is_full_model_trial=false) must NOT beat a measured full-model trial
        p_cue = (; action="escalate_nw", trial_v=(0,0,0,0.0), is_full_model_trial=false, est_cost_s=10.0)
        d3 = AdaptiveSelector.choose_next_loop_action(cur_em, "stop_report_boundary", [p_cue, p_sh_exp]; tol_meV=10.0)
        @test d3.action == "shifted_correction"

        # Stop when feasible
        ok_em = Dict("near_ef_spurious"=>0, "near_ef_missing"=>0, "deep_spurious"=>0, "deep_missing"=>0,
                     "true_spurious"=>0, "true_missing"=>0, "rms_meV"=>5.2)
        d_ok = AdaptiveSelector.choose_next_loop_action(ok_em, "refine_anisotropic_kmesh", [p_sh_cheap]; tol_meV=10.0)
        @test d_ok.action == "stop_feasible"
        r_ok = AdaptiveSelector.execute_loop_action!(d_ok, handlers_1)
        @test r_ok.stop && r_ok.passed

        # Exhausted failed action is not re-selected
        exh = Set{String}()
        h_fail = Dict{String,Function}("shifted_correction" => _ -> (; ran=true, passed=false, stop=false, exhausted=true))
        AdaptiveSelector.execute_loop_action!(d1, h_fail; exhausted_actions=exh)
        @test "shifted_correction" in exh
    end

    @testset "Task 101: Full-Spectrum Index Mapping Minimal Counterexample & Degeneracy" begin
        # Exact minimal counterexample from Task 101 spec!
        ao = Float64[0.02]
        ritz = Float64[-1.0, 0.02, 0.08, 1.0]
        rm = EdgeMatch.match_with_edge_indexed(ao, ritz, -0.1, 0.1; edge=0.015, max_in=0.050)
        @test rm.spur_local == [2]
        @test rm.spur_full == [3]        # full-spectrum column 3 (0.08 eV), NOT column 2 (0.02 eV)!
        @test ritz[rm.spur_full[1]] == 0.08
        @test rm.pairs_full == [(1, 2)]

        # Degenerate multiplicity preserved by distinct column indices (no energy reverse lookup!)
        ao_deg = Float64[-1.0, 0.02, 0.02, 1.0]
        w_deg  = Float64[-1.0, 0.02, 0.02, 0.02, 1.0]
        rm_d = EdgeMatch.match_with_edge_indexed(ao_deg, w_deg, -0.1, 0.1)
        @test length(rm_d.spur_full) == 1
        @test rm_d.spur_full[1] in (2, 3, 4)
        @test length(unique([p[2] for p in rm_d.pairs_full])) == 2
        @test !(rm_d.spur_full[1] in [p[2] for p in rm_d.pairs_full])

        # score_reference return_per_k returns full-spectrum AO and Wannier indices
        ref_d = Dict("window"=>[-0.1, 0.1], "ef"=>0.0, "ref_full"=>[[-2.0, -1.0, 0.02, 2.0]])
        em = EdgeMatch.score_reference(ref_d, [ritz]; return_per_k=true)
        @test em["per_k"][1]["spur_wann_indices"] == [3]
        @test em["per_k"][1]["matched_pairs_full"] == [(3, 2)]
    end

    @testset "Task 102: Symmetric Inertia Bracketing Counterexample, Iterative Slice & Incremental Overlap" begin
        # Exact reproducible counterexample from Task 102 spec!
        levels = vcat(collect(-0.48:0.01:-0.39), [-0.10, 0.10, 0.49])
        ifn(sh) = count(<(sh), levels)
        br = AdaptiveNBCoverage.bracket_inertia_radius_for_slab(
            ifn, 0.0, 11, 13; rho0=0.35, growth=1.5, align_block=1)
        @test br.ok
        @test isapprox(br.rho, 0.525; atol=1e-9)
        @test br.cnt_lo == 0
        @test br.cnt_hi == 13
        @test br.sym_count == 13   # NOT 13 - 10 = 3!

        # Resource cap exceeded -> returns ok=false + uncovered_bands
        br_cap = AdaptiveNBCoverage.bracket_inertia_radius_for_slab(
            ifn, 0.0, 11, 13; rho0=0.35, growth=1.5, align_block=1, nb_cap=8)
        @test !br_cap.ok && br_cap.uncovered_bands == [11, 12, 13]

        # Iterative cluster protection across k-points: k2 expands hi -> k1 lacks width -> returns ok=false + deficient_kpoints!
        E_test = [Float64[0.0, 1.0, 2.0, 3.0], Float64[0.0, 1.0, 2.0, 2.00001, 3.0]]
        C_test = [Matrix{ComplexF64}(I, 5, 4), Matrix{ComplexF64}(I, 5, 5)]
        offs_test = [10, 10]
        sl_def = AdaptiveNBCoverage.slice_common_working_width(E_test, C_test, offs_test, 12, 13; deg_tol_eV=1e-4)
        # k2 has degeneracy between band 13 (2.0) and 14 (2.00001), expanding hi to 14; k1 covers 11..14 so ok!
        @test sl_def.ok && sl_def.hi_g == 14
        # Now k1 only covers 11..13 -> k2 expands hi to 14 -> k1 is deficient, MUST NOT cut degenerate pair!
        E_short = [Float64[0.0, 1.0, 2.0], Float64[0.0, 1.0, 2.0, 2.00001, 3.0]]
        C_short = [Matrix{ComplexF64}(I, 5, 3), Matrix{ComplexF64}(I, 5, 5)]
        sl_fail = AdaptiveNBCoverage.slice_common_working_width(E_short, C_short, offs_test, 12, 13; deg_tol_eV=1e-4)
        @test !sl_fail.ok && sl_fail.deficient_kpoints == [1] && sl_fail.hi_g == 14

        # Incremental overlap exactness test on small 2x2x2 mesh (direct slice + unitary rotation + new column!)
        n_ao = 8; mesh = [2, 2, 2]; rlat = Matrix{Float64}(I, 3, 3) * 2π
        pos = zeros(Float64, 3, n_ao); S_R = Dict(Int[0,0,0] => sparse(1.0 * I, n_ao, n_ao))
        ks = kmesh.constructmeshkpts(Int64.(mesh)); nk = size(ks, 2)
        bloch_s(SR, kv) = SR[Int[0,0,0]]
        # Old NB=4 (bands 1..4); new NB=5 (bands 1..5), k=1..4 unchanged, k=5..8 rotated on 1..4 + new col 5
        E_old = [Float64[1.0, 2.0, 3.0, 4.0] for _ in 1:nk]
        Q0 = Matrix{ComplexF64}(qr(randn(ComplexF64, n_ao, 5)).Q)[:, 1:5]
        C_old = [Q0[:, 1:4] for _ in 1:nk]
        offs_old = zeros(Int, nk)
        K_old = kmesh.get_kpoints(Int64.(mesh), rlat, C_old, S_R, pos)
        U_rot = Matrix{ComplexF64}(qr(randn(ComplexF64, 4, 4)).Q)
        C_new = Vector{Matrix{ComplexF64}}(undef, nk)
        unchanged = falses(nk)
        # Slice [1..4] on unchanged k=1..4 -> Wait: common working width [1..5] needs all 5 cols!
        # Let's test k=1..4 unchanged from NB=5 (1..5) and k=5..8 rotated on 1..4 + col 5!
        E_old5 = [ik <= 4 ? Float64[1,2,3,4,5] : Float64[1,2,3,4] for ik in 1:nk]
        C_old5 = [ik <= 4 ? copy(Q0) : copy(Q0[:, 1:4]) for ik in 1:nk]
        K_old5 = kmesh.get_kpoints(Int64.(mesh), rlat, C_old5, S_R, pos)
        for ik in 1:nk
            if ik <= 4
                C_new[ik] = copy(Q0); unchanged[ik] = true
            else
                C_new[ik] = hcat(Q0[:, 1:4] * U_rot, Q0[:, 5:5]); unchanged[ik] = false
            end
        end
        inc = IncrementalOverlap.update_midpoint_overlaps_incremental(
            kmesh, bloch_s, mesh, rlat, S_R, pos, E_old5, C_old5, offs_old, K_old5,
            C_new, 1, 5, unchanged; use_trs_edges=false)
        K_exact = kmesh.get_kpoints(Int64.(mesh), rlat, C_new, S_R, pos)
        max_ov_err = maximum(maximum(abs, inc.K[ik].neighbors[j].overlap .- K_exact[ik].neighbors[j].overlap)
                             for ik in 1:nk for j in 1:inc.K[ik].n_neighbors)
        @test max_ov_err < 1e-12
        @test inc.stats.n_k_unchanged == 4 && inc.stats.n_k_rotated == 4
        @test inc.stats.n_direct_slice > 0 && inc.stats.n_rotated_block > 0
    end

    @testset "Task 103: Joint Unblocked Counterexample & Active SVD+Ritz Generation" begin
        # Wide frozen band-index span across k (k1 frozen=[1,2], k2 frozen=[7,8]), nb=8:
        # Split requires N_W >= 8, so if r_range is infeasible (ok=false), Joint MUST still be proposed directly!
        nk = 2; nb = 8
        E = [Float64[0.01, 0.02, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
             Float64[-1.0, -0.9, -0.8, -0.7, -0.6, -0.5, 0.01, 0.02]]
        frz = [[1, 2], [7, 8]]
        offs = [0, 0]
        M12 = Matrix{ComplexF64}(I, nb, nb)
        K = [kmesh.KPoint(1, 1, [kmesh.Neighbor(2, [1.0,0,0], 1.0, M12)]),
             kmesh.KPoint(2, 1, [kmesh.Neighbor(1, [-1.0,0,0], 1.0, M12')])]
        data_syn = (; E, K)
        r_infeas = (; ok=false, nw_lo=9, nw_hi=8, A=1, B=1, C=8, D=8)
        gen = AdaptiveNWSVD.propose_active_subspace_candidates(data_syn, frz, r_infeas, offs, (0.0, 0.05); step=1, max_cands=3)
        @test !gen.split_feasible
        @test gen.joint_feasible
        @test !isempty(gen.proposals)
        @test all(p -> p.mode == :joint, gen.proposals)

        # Adjacent cluster step detects true degenerate cluster size (6, not hardcoded 8)
        E_cl = [vcat(collect(1.0:0.2:2.0), [3.000, 3.002, 3.004, 3.006, 3.008, 3.010], [4.0])]
        @test AdaptiveNWSVD.adjacent_cluster_step(E_cl, [0], 12; side=:upper, cluster_tol_eV=0.015) == 6
    end

    @testset "Task 104: Decoupled Entanglement vs E_F, Startup Mesh & Directional Error" begin
        # Shifted-high (+0.2 meV above E_F) and brand-new (+0.29 eV above E_F) windows!
        ef = 8.1128
        @test !EdgeMatch.window_crosses_ef((8.113, 8.513), ef)
        @test !EdgeMatch.window_crosses_ef((8.400, 8.800), ef)
        @test EdgeMatch.target_bands_entangled(30, 38, 65)
        @test EdgeMatch.metal_select_active("auto", (8.113, 8.513), ef; entangled=true)
        @test EdgeMatch.metal_select_active("auto", (8.400, 8.800), ef; entangled=true)
        # Isolated semiconductor valence window (constant nf=4, gapped on both sides) -> NOT entangled!
        E_ins = [Float64[-5.0, -3.0, -2.0, -1.0, 2.0, 3.0], Float64[-4.8, -2.9, -1.8, -0.9, 2.1, 3.2]]
        @test !EdgeMatch.is_window_entangled_in_E(E_ins, (-4.0, 0.0))
        # Varying in-window count -> entangled!
        E_met = [Float64[7.9, 8.2, 8.3, 8.6], Float64[7.9, 8.15, 8.25, 8.35, 8.45, 8.6]]
        @test EdgeMatch.is_window_entangled_in_E(E_met, (8.113, 8.513))

        # Startup mesh respects non-periodic=1 and mild-dispersion affordable coarse start
        B_2d = Diagonal([0.32, 0.32, 0.10])
        gm2 = AdaptiveAlphaFit.choose_startup_mesh_adaptive(B_2d, (true, true, false), [2, 2, 1];
            target_entangled=true, nf_min=4, nf_max=5, n_span=6, lu_mem_gb=2.0, ram_budget_gb=64.0)
        @test gm2.mesh[3] == 1 && gm2.mesh[1] == gm2.mesh[2]

        # Directional cluster error flags subspace_adjust_first if P incomplete
        P1 = Matrix{ComplexF64}(I, 3, 3); H1 = 0.99 .* P1; Z1 = P1[:, 1:2]
        de = AdaptiveAlphaFit.evaluate_directional_mesh_error(
            [P1, P1], [H1, H1], [Z1, Z1], [[0.125, 0.0, 0.0], [0.125, 0.125, 0.0]], [4,4,4], [true, false])
        @test de.subspace_adjust_first && de.n_clean == 1 && de.single_axis_max_meV > 0.0
    end

    @testset "Task 105: Pending Cost Guard, Q-Tradeoff & Precomputed TRS Timing" begin
        clean_em = Dict("near_ef_spurious"=>0, "near_ef_missing"=>0, "deep_spurious"=>0, "deep_missing"=>0,
                        "true_spurious"=>0, "true_missing"=>0, "rms_meV"=>4.0)
        c1 = (; idx=1, nw=310, proj_em=clean_em, est_d_cost_s=1123.0, cost_status=:measured, query_s_per_k=0.0247)
        c2 = (; idx=2, nw=304, proj_em=clean_em, est_d_cost_s=1848.0, cost_status=:measured, query_s_per_k=0.0239)
        c3 = (; idx=3, nw=296, proj_em=clean_em, est_d_cost_s=nothing, cost_status=:pending, cost_lo_s=500.0, cost_hi_s=Inf, query_s_per_k=0.022)
        rk = DefectGuidedSelect.select_best_base_for_d([c1, c2, c3]; tol_meV=10.0, Q=nothing)
        # Candidate #3 (:pending) MUST NOT win with a fake 0.0 cost, and MUST appear in pending_can_flip!
        @test rk.winner.idx == 1
        @test 3 in rk.pending_can_flip
        # High Q flips winner from 310 to 304 (exact Cu6 tradeoff!)
        rk_hi = DefectGuidedSelect.select_best_base_for_d([c1, c2]; tol_meV=10.0, Q=1.0e6)
        @test rk_hi.winner.idx == 2

        # Precomputed TRS timing never extrapolates 0.0 s lookup time
        fake_chk = (; compatible=true, deltas=Dict(1=>zeros(2,2), 2=>zeros(2,2), 3=>zeros(2,2), 4=>zeros(2,2), 5=>zeros(2,2), 6=>zeros(2,2)))
        meta = (; trs_check_s=75.0, diag_s=12.0, align_s=0.0, n_trs_pts=6, concurrent_workers=12)
        tm = _resolve_trs_timing(fake_chk, 0.0001, meta, 12)
        @test isapprox(tm.t_trs_real, 75.0; atol=1e-9) && tm.n_trs_pts == 6
    end
end
