using Test
using LinearAlgebra
using SparseArrays

const ROOT = dirname(@__DIR__)
include(joinpath(ROOT, "workflow", "edge_match.jl"))
include(joinpath(ROOT, "workflow", "subspace_policy.jl"))
include(joinpath(ROOT, "workflow", "defect_guided_select.jl"))
include(joinpath(ROOT, "workflow", "adaptive_nb_coverage.jl"))
include(joinpath(ROOT, "workflow", "adaptive_nw_svd.jl"))
include(joinpath(ROOT, "workflow", "adaptive_alpha_fit.jl"))
include(joinpath(ROOT, "workflow", "adaptive_selector.jl"))
include(joinpath(ROOT, "workflow", "trs_gauge_align.jl"))
include(joinpath(ROOT, "workflow", "adaptive_pred_select.jl"))

using .EdgeMatch, .SubspacePolicy, .DefectGuidedSelect
using .AdaptiveNBCoverage, .AdaptiveNWSVD, .AdaptiveAlphaFit
using .AdaptiveSelector, .TRSGaugeAlign, .AdaptivePreDSelect

@testset "Tasks 94-99 Adaptive Selection & Main-Loop Integration" begin
    @testset "T94.1 Candidate Identity Allows Same-NW Split vs Joint & Bounds" begin
        c_split = Dict("num_wann"=>272, "outer_nb"=>304, "subspace_opt_mode_effective"=>"split_joint_manifold",
                       "split_plan"=>Dict("B_min"=>630, "B_max"=>901))
        c_joint = Dict("num_wann"=>272, "outer_nb"=>304, "subspace_opt_mode_effective"=>"joint_manifold")
        c_shift = Dict("num_wann"=>272, "outer_nb"=>304, "subspace_opt_mode_effective"=>"split_joint_manifold",
                       "split_plan"=>Dict("B_min"=>634, "B_max"=>905))
        id1 = AdaptivePreDSelect.candidate_identity(c_split, [4,4,4], Dict("init_method"=>"scdm"))
        id2 = AdaptivePreDSelect.candidate_identity(c_joint, [4,4,4], Dict("init_method"=>"scdm"))
        id3 = AdaptivePreDSelect.candidate_identity(c_shift, [4,4,4], Dict("init_method"=>"scdm"))
        @test id1 != id2
        @test id1 != id3
        @test id2 != id3
    end

    @testset "T94.2 EdgeMatch return_per_k" begin
        ref = Dict("window"=>[0.0, 1.0], "ef"=>0.5, "true_ef"=>0.5,
                   "ref_full"=>[[-0.5, 0.2, 0.8, 1.5], [-0.5, 0.3, 0.7, 1.5]])
        wann = [[0.201, 0.801], [0.301, 0.50, 0.701]]
        em = EdgeMatch.score_reference(ref, wann; return_per_k=true)
        @test haskey(em, "per_k")
        @test length(em["per_k"]) == 2
        @test em["per_k"][1]["true_spurious"] == 0
        @test em["per_k"][2]["true_spurious"] == 1
        @test em["per_k"][2]["spur_wann_indices"] == [2]
    end

    @testset "T94.3 Intruder Diagnosis: Unmatched Cluster, w_unknown & Zero-SV Guard" begin
        # 5 AO states, only 3 solved (e_ao), 4 in-window AO states > nw=2 -> min_sigma_inwin MUST be 0.0!
        Sk = sparse(Matrix{ComplexF64}(I, 6, 6))
        Qt = Matrix{ComplexF64}(I, 6, 2)
        e_ao4 = [0.1, 0.2, 0.3, 0.4]
        c_ao4 = Matrix{ComplexF64}(I, 6, 4)
        dg0 = DefectGuidedSelect.diagnose_projection_intruder([0.1, 0.2], Matrix{ComplexF64}(I, 2, 2), Qt, Sk, e_ao4, c_ao4, (0.0, 0.5))
        @test dg0.min_sigma_inwin == 0.0

        # Unknown tail weight: Ritz state lies along AO basis vector 6 (outside truncated 4-column c_ao!)
        Qt2 = zeros(ComplexF64, 6, 2); Qt2[1, 1] = 1.0; Qt2[6, 2] = 1.0
        e_ao_tr = [-0.5, 0.1, 0.8]
        c_ao_tr = zeros(ComplexF64, 6, 3); c_ao_tr[2, 1] = 1.0; c_ao_tr[1, 2] = 1.0; c_ao_tr[3, 3] = 1.0
        dg_unk = DefectGuidedSelect.diagnose_projection_intruder([0.1, 0.25], Matrix{ComplexF64}(I, 2, 2), Qt2, Sk, e_ao_tr, c_ao_tr, (0.0, 0.5); unmatched_p_idxs=[2])
        @test abs(dg_unk.max_wout_unknown - 1.0) < 1e-12
        @test dg_unk.n_checked == 1
    end

    @testset "T95 Bracketed Inertia Radius & Common Working Width Slicing" begin
        # Linear spectrum E_n = 0.05 * n -> I(E) = floor(E / 0.05)
        inert(E) = max(0, floor(Int, E / 0.05))
        br = AdaptiveNBCoverage.bracket_inertia_radius_for_slab(inert, 5.0, 80, 120; rho_init=0.2)
        @test br.ok
        @test br.c_lo < 80
        @test br.c_hi >= 120
        @test br.nb_exact >= 41

        # Variable-width E_full sliced to common contiguous working width without zero-padding
        E_full = [collect(1.0:10.0), collect(2.0:12.0)]
        C_full = [Matrix{ComplexF64}(I, 12, 10), Matrix{ComplexF64}(I, 12, 11)]
        offs = [0, 1]
        sl = AdaptiveNBCoverage.slice_common_working_width(E_full, C_full, offs, 3, 9)
        @test sl.ok
        @test sl.common_width == 7
        @test length(sl.E_work[1]) == 7 && length(sl.E_work[2]) == 7
        @test sl.E_work[1] == sl.E_work[2]
    end

    @testset "T96 3-Level Counterexample (Ritz Pre-Screen), Explicit B_min & Bidirectional Proposals" begin
        # Exact 3-level counterexample from spec: H = diag(0.02, -1.0, +1.0), win = [-0.1, 0.1]
        ek = [-1.0, 0.02, 1.0]
        frz = [2]
        # Joint takes x = (e1 + e3)/sqrt(2) -> Ritz spectrum has 0.0 and 0.02 -> 1 spurious!
        V_joint = reshape(ComplexF64[1/sqrt(2), 0.0, 1/sqrt(2)], 3, 1)
        rz_j = AdaptiveNWSVD.screen_small_matrix_ritz(ek, frz, V_joint, (-0.1, 0.1))
        @test rz_j.spurious_est == 1
        @test rz_j.max_extra_var ≈ 1.0 atol=1e-12
        # Split takes e1 -> Ritz spectrum has -1.0 and 0.02 -> 0 spurious!
        V_split = reshape(ComplexF64[1.0, 0.0, 0.0], 3, 1)
        rz_s = AdaptiveNWSVD.screen_small_matrix_ritz(ek, frz, V_split, (-0.1, 0.1))
        @test rz_s.spurious_est == 0
        @test rz_s.max_extra_var < 1e-12

        # Explicit B_min passed directly to SubspacePolicy
        E_sp = [collect(1.0:12.0), collect(1.0:12.0)]
        plan = SubspacePolicy.compute_index_consistent_split_pools(E_sp, [[5, 6], [5, 6]], [0, 0], 6; explicit_B_min=2)
        @test !isnothing(plan)
        @test plan.B_min == 2 && plan.B_max == 7

        # Bidirectional refinement proposals
        rng = (; A=10, B=20, C=25, D=40, nw_lo=6, nw_hi=31)
        p_up = AdaptiveNWSVD.propose_subspace_refinement(20, 14, rng; upper_intruder=true)
        @test any(x -> x.action == :shift_down_same_nw && x.nw == 20 && x.bmin < 14, p_up)
        @test any(x -> x.action == :trim_upper_keep_bmin && x.nw == 12, p_up)
        p_lo = AdaptiveNWSVD.propose_subspace_refinement(20, 12, rng; lower_intruder=true)
        @test any(x -> x.action == :shift_up_same_nw && x.nw == 20 && x.bmin > 12, p_lo)
    end

    @testset "T97 Directional Cluster Interpolation Error" begin
        P = ComplexF64[1.0 0.0; 0.0 2.0]
        H0 = ComplexF64[1.01 0.0; 0.0 2.01]
        Z = Matrix{ComplexF64}(I, 2, 2)
        @test AdaptiveAlphaFit.directional_cluster_interp_error(P, H0, Z) ≈ 0.01 atol=1e-12
    end

    @testset "T98 TRS Subspace Principal Angles & Cost-Aware Clean Base Ranking" begin
        # Two k-points k and -k with identical subspace up to unitary gauge R -> cos_min == 1.0!
        W = zeros(ComplexF64, 4, 2, 2)
        W[:, :, 1] = ComplexF64[1 0; 0 1; 0 0; 0 0]
        R_rot = ComplexF64[cis(0.7) 0; 0 cis(-1.1)] * ComplexF64[cos(0.4) -sin(0.4); sin(0.4) cos(0.4)]
        W[:, :, 2] = conj.(W[:, :, 1]) * R_rot
        d_mock = (; S=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}())
        dg = TRSGaugeAlign.diagnose_trs_subspaces(W, [[0.25,0.0,0.0], [0.75,0.0,0.0]], [4,4,4], d_mock, (_, _) -> sparse(Matrix{ComplexF64}(I, 4, 4)))
        @test dg.cos_min ≈ 1.0 atol=1e-12
        @test dg.max_gauge_err > 0.1

        # Cost-aware clean tie-break: 96-pt TRS candidate (est_d_cost_s=900) beats 192-pt non-TRS (1800) despite 1.4 meV sub-tol RMS diff!
        em_a = Dict("near_ef_spurious"=>0,"near_ef_missing"=>0,"deep_spurious"=>0,"deep_missing"=>0,"true_spurious"=>0,"true_missing"=>0,"rms_meV"=>3.04)
        em_b = Dict("near_ef_spurious"=>0,"near_ef_missing"=>0,"deep_spurious"=>0,"deep_missing"=>0,"true_spurious"=>0,"true_missing"=>0,"rms_meV"=>1.65)
        cands = [
            (; nw=310, proj_em=em_a, min_sigma_inwin=0.99, max_wout_upper=0.05, max_wout_lower=0.02, upper_spurious=0, lower_spurious=0, est_d_cost_s=900.0, query_s_per_k=0.023),
            (; nw=304, proj_em=em_b, min_sigma_inwin=0.99, max_wout_upper=0.03, max_wout_lower=0.01, upper_spurious=0, lower_spurious=0, est_d_cost_s=1800.0, query_s_per_k=0.021),
        ]
        rk = DefectGuidedSelect.select_best_base_for_d(cands; tol_meV=10.0)
        @test rk.winner.nw == 310
    end

    @testset "T99 AdaptiveSelector Main-Loop Action Controller" begin
        em_def = Dict("near_ef_spurious"=>0,"near_ef_missing"=>2,"deep_spurious"=>0,"deep_missing"=>2,"true_spurious"=>0,"true_missing"=>4,"rms_meV"=>8.0)
        props = [
            (; action="refine_kmesh", trial_v=(0, 0, 0, 0.0), est_cost_s=1800.0),
            (; action="shifted_correction", trial_v=(0, 0, 0, 0.0), est_cost_s=400.0),
        ]
        dec = AdaptiveSelector.choose_next_loop_action(em_def, "refine_kmesh", props; tol_meV=10.0)
        @test dec.action == "shifted_correction"
        @test dec.source == "adaptive_selector_measured"
    end
end
