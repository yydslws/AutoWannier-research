using Test, LinearAlgebra

const REPO_ROOT = dirname(@__DIR__)
include(joinpath(REPO_ROOT, "workflow/nw_feasible.jl"))
include(joinpath(REPO_ROOT, "workflow/ao_window_budget.jl"))
include(joinpath(REPO_ROOT, "workflow/adaptive_nw_svd.jl"))
include(joinpath(REPO_ROOT, "workflow/adaptive_alpha_fit.jl"))
include(joinpath(REPO_ROOT, "workflow/adaptive_selector.jl"))
include(joinpath(REPO_ROOT, "workflow/adaptive_loop_bridge.jl"))
include(joinpath(REPO_ROOT, "workflow/shifted_select.jl"))
include(joinpath(REPO_ROOT, "workflow/shifted_hook_helpers.jl"))
include(joinpath(REPO_ROOT, "workflow/incremental_nb_expand.jl"))
include(joinpath(REPO_ROOT, "workflow/fewband_lib.jl"))

using .NWFeasible, .AOWindowBudget, .AdaptiveNWSVD, .AdaptiveAlphaFit, .AdaptiveSelector,
      .AdaptiveLoopBridge, .ShiftedSelect, .IncrementalNBExpand, .FewbandLib
const EM = FewbandLib.EdgeMatch

@testset "Tasks 106-111 Adaptive Decisions & Full-Window Precision" begin

    @testset "Task 106: Mutually exclusive defects, cache-driven flip & measured gain" begin
        # Overlapping near-E_F and deep defects must NEVER undercount edge defects!
        ref_ov = Dict{String,Any}(
            "window" => [7.913, 8.313], "ef" => 8.113, "true_ef" => 8.113,
            "ref_full" => [Float64[7.80, 7.92, 8.10, 8.20, 8.30, 8.40]],
        )
        # Missing: 7.92 (edge), 8.10 (near+deep!), 8.20 (deep_only)
        em_ov = EM.score_reference(ref_ov, [Float64[7.80, 8.30, 8.40]])
        @test em_ov["true_missing"] == 3
        @test em_ov["near_ef_missing"] == 1
        @test em_ov["deep_missing"] == 2
        @test em_ov["deep_only_missing"] == 1
        @test em_ov["edge_only_missing"] == 1
        @test em_ov["near_ef_missing"] + em_ov["deep_only_missing"] + em_ov["edge_only_missing"] == em_ov["true_missing"]
        dv = AdaptiveSelector.defect_vector(em_ov; tol_meV=10.0, purpose="full_window")
        @test dv.v[1] == 1 && dv.v[2] == 1 && dv.v[3] == 1  # edge_only=1, NOT max(0, 3-1-2)=0!

        # Cache-coverage flip (exact arithmetic example from spec: 24s/pt, 4 workers, 150s ov+opt)
        em_fail = Dict("rms_meV"=>11.5, "true_spurious"=>0, "true_missing"=>2, "near_ef_spurious"=>0,
                       "near_ef_missing"=>0, "deep_spurious"=>0, "deep_missing"=>2,
                       "deep_only_spurious"=>0, "deep_only_missing"=>2, "edge_only_spurious"=>0, "edge_only_missing"=>0)
        res_f = Dict{String,Any}("candidate_id"=>"c0", "edge_match"=>em_fail, "num_wann"=>280)
        # 63 uncached irr pts -> 63*24/4 + 150 = 528 s > D (~264 s) -> choose shifted_correction
        d_cold, _ = AdaptiveLoopBridge.build_loop_proposals_and_decide(
            AdaptiveSelector, res_f, "refine_anisotropic_kmesh", "refine_kmesh";
            can_shifted=true, nk_cur=64, nw_trs=true, d_batch_wall_s=16.5, d_batch_pts=6,
            nm_cur=[5,5,5], n_unc_ref=63, k_workers=4, t_ao=24.0, t_ov=50.0, t_opt=100.0, p_dirty=false)
        @test d_cold.action == "shifted_correction"
        # 3 uncached irr pts (60/63 cached) -> 3*24/4 + 150 = 168 s < D (~264 s) -> flips to refine_anisotropic_kmesh!
        d_warm, _ = AdaptiveLoopBridge.build_loop_proposals_and_decide(
            AdaptiveSelector, res_f, "refine_anisotropic_kmesh", "refine_kmesh";
            can_shifted=true, nk_cur=64, nw_trs=true, d_batch_wall_s=16.5, d_batch_pts=6,
            nm_cur=[5,5,5], n_unc_ref=3, k_workers=4, t_ao=24.0, t_ov=50.0, t_opt=100.0, p_dirty=false)
        @test d_warm.action == "refine_anisotropic_kmesh"
        @test d_warm.params["missing_compute"] == 3

        # Fixed costs, measured full-model trial fixing missing bands beats cheaper exploratory option
        d_meas, _ = AdaptiveLoopBridge.build_loop_proposals_and_decide(
            AdaptiveSelector, res_f, "escalate_nw", "escalate_nw";
            can_shifted=true, nk_cur=64, nw_trs=true, d_batch_wall_s=16.5, d_batch_pts=6,
            nm_cur=[5,5,5], n_unc_ref=63, k_workers=4, t_ao=24.0, t_ov=50.0, t_opt=100.0,
            measured_trials=Dict{String,Any}("refine_anisotropic_kmesh" => (0, 0, 0, 0.0)))
        @test d_meas.action == "refine_anisotropic_kmesh"
        @test d_meas.source == "adaptive_selector_measured"

        # Per-(model, action) exhaustion: failing D on c0 does NOT block D on c1!
        ex_keys = Set{String}()
        ex_out = AdaptiveSelector.execute_loop_action!(d_cold, Dict{String,Function}(
            "shifted_correction" => prms -> (; ran=true, passed=false, stop=false, exhausted=true)
        ); exhausted_keys=ex_keys)
        @test "c0::shifted_correction" in ex_keys
        res_f2 = Dict{String,Any}("candidate_id"=>"c1", "edge_match"=>em_fail, "num_wann"=>272)
        d_c1, _ = AdaptiveLoopBridge.build_loop_proposals_and_decide(
            AdaptiveSelector, res_f2, "escalate_nw", "escalate_nw";
            can_shifted=true, nk_cur=64, nw_trs=true, d_batch_wall_s=16.5, d_batch_pts=6,
            t_ao=24.0, t_opt=500.0, p_dirty=false, exhausted_keys=ex_keys)
        @test d_c1.action == "shifted_correction"

        # Diagnostic priority: p_dirty=true prefers subspace/switch_mode over D even if D is cheaper
        d_dirty, _ = AdaptiveLoopBridge.build_loop_proposals_and_decide(
            AdaptiveSelector, res_f, "escalate_nw", "escalate_nw";
            can_shifted=true, d_cached=true, can_switch_mode=true, alt_mode="joint_manifold",
            t_opt=200.0, p_dirty=true)
        @test d_dirty.action in ("switch_mode", "escalate_nw")
    end

    @testset "Task 107: Per-k true offsets & truncation-aware cluster inspection" begin
        E = [collect(range(7.0, 9.0; length=304)), collect(range(7.1, 9.1; length=304))]
        frz = [collect(100:120), collect(90:115)]
        offs = Int[607, 629]
        r = NWFeasible.feasible_range(E, frz, offs)
        @test r.ok
        @test hasproperty(r, :offsets)
        @test r.offsets == Int[607, 629]

        # Dense 20-band cluster with 5 meV spacing -> must flag truncated=true at max_step=16!
        e_dense = vcat(collect(range(7.0, 8.0; length=10)), collect(range(8.5, 8.5 + 19*0.005; length=20)))
        info = AdaptiveNWSVD.adjacent_cluster_info([e_dense], [600], 630; side=:upper, cluster_tol_eV=0.015, max_step=16)
        @test info.truncated == true
        @test info.raw_step == 16
        # Exact degeneracy at cut 630-631 must be flagged in exact_split_ks
        e_deg = Float64[7.0, 8.0, 8.5, 8.5, 9.0]
        info_d = AdaptiveNWSVD.adjacent_cluster_info([e_deg], [600], 603; side=:upper, exact_tol_eV=1e-4)
        @test 1 in info_d.exact_split_ks
        @test !(603 in info_d.clean_cuts)
    end

    @testset "Task 108: Unitary-invariant cross-window coupling (4-level counterexample) & multi-bound Split" begin
        ek = Float64[-1.0, 0.02, 1.0, 2.0]
        win = (-0.1, 0.1)
        frz = Int[2]
        # Basis 1: {e1, e3}
        V1 = ComplexF64[1 0; 0 0; 0 1; 0 0]
        r1 = AdaptiveNWSVD.screen_small_matrix_ritz(ek, frz, V1, win)
        # Basis 2: rotated {(e1+e3)/sqrt(2), (-e1+e3)/sqrt(2)} spanning identical subspace!
        s2 = 1.0 / sqrt(2.0)
        V2 = ComplexF64[s2 -s2; 0 0; s2 s2; 0 0]
        r2 = AdaptiveNWSVD.screen_small_matrix_ritz(ek, frz, V2, win)
        # Single hybrid vector {(e1+e3)/sqrt(2)} -> genuine spurious state!
        V3 = reshape(ComplexF64[s2, 0.0, s2, 0.0], 4, 1)
        r3 = AdaptiveNWSVD.screen_small_matrix_ritz(ek, frz, V3, win)

        @test r1.spurious_est == 0 && r2.spurious_est == 0
        @test abs(r1.cross_coupling) < 1e-12 && abs(r2.cross_coupling) < 1e-12
        @test abs(r1.max_cross_mix) < 1e-12 && abs(r2.max_cross_mix) < 1e-12
        @test r3.spurious_est == 1
        @test abs(r3.cross_coupling - 0.25) < 1e-12
        @test abs(r3.max_cross_mix - 0.25) < 1e-12
    end

    @testset "Task 109: Adaptive cold-start NB from inertia slabs (no fixed 1.35/2/3x)" begin
        # Synthetic inertia: linear DOS ~40 states/eV around E_F=8.0
        inertia_lin(kv, sh) = round(Int, 500 + 40.0 * (Float64(sh) - 8.0) + 6.0 * sum(abs, kv))
        est = IncrementalNBExpand.adaptive_initial_nb_from_probe(
            inertia_lin, [[0.0,0.0,0.0], [0.5,0.5,0.5], [0.5,0.0,0.0]], (7.8, 8.2), 8.0, 16, 25, 1000)
        @test est.nb % 8 == 0
        @test est.nb >= est.span_true + 16
        @test est.lo_slab > 0 && est.hi_slab > 0
    end

    @testset "Task 110: Isolated 4-band entanglement guard, missing-irr mesh & directional error" begin
        # Known isolated 4-band window (semiconductor/insulator with gaps on both sides)
        e_iso = Float64[-2.0, -1.5, -1.0, -0.5, 0.1, 0.2, 0.3, 0.4, 2.0, 2.5]
        in_iso(kv, sh) = count(<(Float64(sh)), e_iso)
        pr = AOWindowBudget.probe_window_state_counts((0.0, 0.5), (true, true, true), in_iso)
        @test pr.nf_min == 4 && pr.nf_est == 4 && pr.n_span_est == 4
        @test pr.lo_gap == true && pr.hi_gap == true
        @test EM.target_bands_entangled(pr.nf_min, pr.nf_est, pr.n_span_est; lo_gap=pr.lo_gap, hi_gap=pr.hi_gap) == false
        @test EM.entanglement_status(pr.nf_min, pr.nf_est, pr.n_span_est; lo_gap=pr.lo_gap, hi_gap=pr.hi_gap) == :isolated
        # Missing gap info on uniform counts -> :undetermined, NOT unconditionally true!
        @test EM.entanglement_status(4, 4, 4) == :undetermined
        @test EM.target_bands_entangled(4, 4, 4) == false

        # Startup mesh: finer mesh with MORE raw hits (40/63 -> 23 missing) loses to coarser (30/36 -> 6 missing)!
        B_cu4 = Matrix{Float64}(I, 3, 3) .* 0.40   # target_dk=0.08 -> mesh=[5,5,5], coarse=[4,4,4]
        gm_dec = AdaptiveAlphaFit.choose_startup_mesh_adaptive(
            B_cu4, (true, true, true), [2, 2, 2];
            target_entangled=true, nf_min=20, nf_max=28, n_span=40,
            cached_hits_by_mesh=Dict((5,5,5)=>40, (4,4,4)=>30),
            n_irr_by_mesh=Dict((5,5,5)=>63, (4,4,4)=>36))
        @test gm_dec.mesh == [4, 4, 4]
        @test gm_dec.miss_coarse == 6 && gm_dec.miss_prop == 23

        # Directional error: mixed point does NOT contaminate single-axis errors!
        P1 = ComplexF64[1.0 0.0; 0.0 2.0]; H1 = ComplexF64[1.01 0.0; 0.0 2.0]  # 10 meV / sqrt(2) on axis 1
        P2 = ComplexF64[1.0 0.0; 0.0 2.0]; H2 = ComplexF64[1.001 0.0; 0.0 2.0] # 1 meV / sqrt(2) on axis 2
        Pm = ComplexF64[1.0 0.0; 0.0 2.0]; Hm = ComplexF64[1.05 0.0; 0.0 2.0]  # 50 meV / sqrt(2) on (1,2) mixed
        Z = Matrix{ComplexF64}(I, 2, 2)
        de = AdaptiveAlphaFit.evaluate_directional_mesh_error(
            [P1, P2, Pm], [H1, H2, Hm], [Z, Z, Z],
            [[0.125, 0.0, 0.0], [0.0, 0.125, 0.0], [0.125, 0.125, 0.0]],
            [4, 4, 4], Bool[true, true, true])
        @test de.axis_single_max_meV[1] > 5.0 * de.axis_single_max_meV[2]
        @test de.worst_axis == 1
        @test de.mixed_excess_max_meV > 20.0
    end

    @testset "Task 111: CLI purpose/Q, purpose-aware early stop, exact TRS reps & no final re-sort" begin
        cli = FewbandLib.parse_cli(["/tmp/in", "-o", "/tmp/out", "--purpose", "full_window", "--expected-query-k", "500000"])
        @test cli.overrides["purpose"] == "full_window"
        @test cli.overrides["expected_query_k"] == 500000.0
        cli2 = FewbandLib.parse_cli(["/tmp/in", "-o", "/tmp/out", "--purpose=path", "--query-count=1e6"])
        @test cli2.overrides["purpose"] == "path"
        @test cli2.overrides["expected_query_k"] == 1.0e6

        # Edge-only <= 2 early-stops under path, does NOT early-stop under full_window!
        em_edge = Dict("rms_meV"=>6.03, "true_spurious"=>0, "true_missing"=>2,
                       "near_ef_spurious"=>0, "near_ef_missing"=>0, "deep_spurious"=>0, "deep_missing"=>0)
        @test ShiftedSelect.decide_correction_trigger(em_edge; tol_meV=10.0, purpose="path").action == :keep_edge_residual
        @test ShiftedSelect.decide_correction_trigger(em_edge; tol_meV=10.0, purpose="full_window").action == :probe_projection

        # Exact independent representative count on 4^3 mesh: 3 +-k pairs (6 deltas) deducts 3 reps (96 -> 93, NOT 90!)
        mesh = [4, 4, 4]
        kb = [[i/4, j/4, l/4] for l in 0:3 for j in 0:3 for i in 0:3]
        # Build 3 exact +-k pairs on axis 1 (shifted by [1/8, 0, 0]): k and -k are partners!
        kkey(kv) = ntuple(a -> mod(round(Int, kv[a] * 8), 8), 3)
        ks1 = [k .+ [0.125, 0.0, 0.0] for k in kb]
        kmap = Dict(kkey(ks1[b]) => b for b in 1:64)
        pre_pairs = Dict{Int,Matrix{ComplexF64}}()
        n_p = 0
        for b in 1:64
            pb = kmap[kkey(-ks1[b])]
            if pb > b
                pre_pairs[b] = zeros(ComplexF64, 2, 2)
                pre_pairs[pb] = zeros(ComplexF64, 2, 2)
                n_p += 1
                n_p == 3 && break
            end
        end
        @test length(pre_pairs) == 6
        rc_trs = count_remaining_shifted_reps(mesh, kb, pre_pairs; trs_half=true)
        @test rc_trs.total_reps == 96
        @test rc_trs.reused_reps == 3
        @test rc_trs.remaining_reps == 93
        rc_notrs = count_remaining_shifted_reps(mesh, kb, pre_pairs; trs_half=false)
        @test rc_notrs.total_reps == 192
        @test rc_notrs.reused_reps == 6
        @test rc_notrs.remaining_reps == 186

        # Final choose_candidate preserves preferred_winner & respects rem_build_s + Q*query_s_per_k without NW re-sort!
        r304 = Dict{String,Any}("num_wann"=>304, "target_rms_meV"=>6.0, "rem_build_s"=>1848.0, "query_s_per_k"=>0.02389,
            "edge_match"=>Dict("rms_meV"=>6.0, "true_spurious"=>0, "true_missing"=>0, "near_ef_spurious"=>0, "near_ef_missing"=>0, "deep_spurious"=>0, "deep_missing"=>0))
        r310 = Dict{String,Any}("num_wann"=>310, "target_rms_meV"=>6.1, "rem_build_s"=>1123.0, "query_s_per_k"=>0.02469,
            "edge_match"=>Dict("rms_meV"=>6.1, "true_spurious"=>0, "true_missing"=>0, "near_ef_spurious"=>0, "near_ef_missing"=>0, "deep_spurious"=>0, "deep_missing"=>0))
        @test FewbandLib.choose_candidate([r304, r310]; tol_meV=10.0, Q_query=1e5)["num_wann"] == 310
        @test FewbandLib.choose_candidate([r304, r310]; tol_meV=10.0, Q_query=1.5e6)["num_wann"] == 304
        @test FewbandLib.choose_candidate([r304, r310]; tol_meV=10.0, preferred_winner=r310)["num_wann"] == 310
    end
end
