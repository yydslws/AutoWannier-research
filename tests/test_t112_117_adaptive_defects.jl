using Test
using LinearAlgebra

const ROOT = dirname(@__DIR__)
include(joinpath(ROOT, "workflow/edge_match.jl"))
include(joinpath(ROOT, "workflow/shifted_select.jl"))
include(joinpath(ROOT, "workflow/shifted_probe.jl"))
include(joinpath(ROOT, "workflow/adaptive_selector.jl"))
include(joinpath(ROOT, "workflow/adaptive_loop_bridge.jl"))
include(joinpath(ROOT, "workflow/adaptive_nb_coverage.jl"))
include(joinpath(ROOT, "workflow/incremental_nb_expand.jl"))
include(joinpath(ROOT, "workflow/adaptive_alpha_fit.jl"))
include(joinpath(ROOT, "workflow/discriminative_probe.jl"))

using .EdgeMatch, .ShiftedSelect, .ShiftedProbe, .AdaptiveSelector, .AdaptiveLoopBridge,
      .AdaptiveNBCoverage, .IncrementalNBExpand, .AdaptiveAlphaFit, .DiscriminativeProbe

@testset "Tasks 112-117: Adaptive Selection, Defect Attribution & Full-Window Control" begin

    @testset "T113.1: ShiftedProbe.probe_local_projection accepts purpose without MethodError" begin
        base_em = Dict{String,Any}(
            "rms_meV" => 5.0, "true_spurious" => 0, "true_missing" => 1,
            "near_ef_spurious" => 0, "near_ef_missing" => 0,
            "deep_spurious" => 0, "deep_missing" => 0,
            "deep_only_spurious" => 0, "deep_only_missing" => 0,
            "edge_only_spurious" => 0, "edge_only_missing" => 1,
        )
        ref_dummy = Dict{String,Any}(
            "points" => [[0.25, 0.25, 0.25]],
            "ref_full" => [[-0.5, 0.0, 0.095, 0.5]],
            "window" => [-0.1, 0.1], "ef" => 0.0, "true_ef" => 0.0,
        )
        m_dummy = (; mesh_L=(2,2,2), nw=2, nk=1, n_ao=2,
                     Hb=reshape(Matrix{ComplexF64}(Diagonal([0.0, 0.15])), 2, 2, 1),
                     kb=reshape([0.0,0.0,0.0], 3, 1), Rs=[(0,0,0)], degs=[1.0])
        W_dummy = zeros(ComplexF64, 2, 2, 1)
        W_dummy[1,1,1] = 1.0; W_dummy[2,2,1] = 1.0
        d_dummy = (; H=Matrix{ComplexF64}(Diagonal([0.0, 0.095])), S=Matrix{ComplexF64}(I, 2, 2))
        bloch_id(M, kv) = M

        p_path = ShiftedProbe.probe_local_projection(m_dummy, W_dummy, d_dummy, bloch_id, ref_dummy, base_em;
                                                     base_evals=[[0.0, 0.15]], tol_meV=10.0, purpose="path")
        @test p_path.action == :keep_edge_residual
        @test p_path.viable == false

        p_full = ShiftedProbe.probe_local_projection(m_dummy, W_dummy, d_dummy, bloch_id, ref_dummy, base_em;
                                                     base_evals=[[0.0, 0.15]], tol_meV=10.0, purpose="full_window")
        @test p_full.action == :run_correction
        @test p_full.viable == true
        @test !isempty(p_full.probe_idxs)
    end

    @testset "T113.3-113.5: Measured trials beat cheaper zero-gain action & exact trial signatures" begin
        cur_em = Dict{String,Any}(
            "rms_meV" => 7.0, "true_spurious" => 1, "true_missing" => 2,
            "near_ef_spurious" => 1, "near_ef_missing" => 0,
            "deep_only_spurious" => 0, "deep_only_missing" => 2,
            "edge_only_spurious" => 0, "edge_only_missing" => 0,
        )
        diag_res = Dict{String,Any}("candidate_id" => "default-nw-280", "num_wann" => 280, "edge_match" => cur_em)
        sig_sw = AdaptiveLoopBridge.proposal_trial_signature("default-nw-280", "switch_mode", "nw280_joint_manifold", "full_window", "ref15")
        sig_sh = AdaptiveLoopBridge.proposal_trial_signature("default-nw-280", "shifted_correction", "mesh4x4x4_nw280", "full_window", "ref15")
        mt = Dict{String,Any}(
            sig_sw => Dict("rms_meV"=>7.2, "true_spurious"=>1, "true_missing"=>2, "near_ef_spurious"=>1, "near_ef_missing"=>0, "deep_only_spurious"=>0, "deep_only_missing"=>2, "edge_only_spurious"=>0, "edge_only_missing"=>0),
            sig_sh => Dict("rms_meV"=>4.5, "true_spurious"=>0, "true_missing"=>0, "near_ef_spurious"=>0, "near_ef_missing"=>0, "deep_only_spurious"=>0, "deep_only_missing"=>0, "edge_only_spurious"=>0, "edge_only_missing"=>0),
        )
        dec, diag = AdaptiveLoopBridge.build_loop_proposals_and_decide(
            AdaptiveSelector, diag_res, "escalate_nw", "escalate_nw";
            tol_meV=10.0, purpose="full_window", ref_sig="ref15",
            diag_idx=1, diag_mesh=[4,4,4], spec_nb=304, cur_nw=280, cur_bmin=630, base_id="default-nw-280",
            can_shifted=true, nk_cur=64, nw_trs=true, d_concurrency=12,
            can_switch_mode=true, alt_mode="joint_manifold", alt_bmin=628,
            t_ao=25.0, t_ov=40.0, t_opt=180.0, measured_trials=mt,
        )
        @test dec.action == "shifted_correction"
        @test dec.source == "adaptive_selector_measured"
        p_acts = [p["action"] for p in diag["proposals"]]
        @test "switch_mode" in p_acts
        @test "shift_bound" in p_acts
    end

    @testset "T114.1: Exact asymmetric-DOS synthetic counterexample (nearest-to-sigma vs equal-count)" begin
        e_low20 = collect(range(-4.4, -2.5; length=20))
        e_mid8  = collect(-1.4:0.1:-0.7)          # global indices 21..28
        e_win2  = [-0.005, 0.005]                 # global indices 29..30
        e_hi8   = collect(0.02:0.01:0.09)         # global indices 31..38
        e_hi50  = collect(0.420:0.002:0.518)      # global indices 39..88
        spec = sort!(vcat(e_low20, e_mid8, e_win2, e_hi8, e_hi50))
        @test length(spec) == 88
        inertia_synth(kv, sh) = count(<(Float64(sh)), spec)

        old_est = IncrementalNBExpand.adaptive_initial_nb_from_probe(inertia_synth, [[0.0,0.0,0.0]], (-0.01, 0.01), 0.0, 2, 2, 88)
        @test old_est.nb == 24
        ord_nearest = sortperm(abs.(spec .- 0.0))
        got_old = sort(ord_nearest[1:old_est.nb])
        @test all(i -> !(i in got_old), 21:28)

        new_est = IncrementalNBExpand.demand_driven_initial_nb(AdaptiveNBCoverage, inertia_synth, [[0.0,0.0,0.0]], (-0.01, 0.01), 0.0, 88;
                                                               quantum=8, probe_margin_eV=0.40, min_side_bands=8, tighten_steps=3)
        @test new_est.ok
        @test new_est.req_lo == 21 && new_est.req_hi == 38
        @test new_est.nb >= 68
        got_new = sort(ord_nearest[1:new_est.nb])
        @test first(got_new) <= 21 && last(got_new) >= 38
    end

    @testset "T114.2 & T114.4: Zero missing stays zero & overlap backend auto-dispatch" begin
        E_cov = [collect(range(-1.0, 1.0; length=40)) for _ in 1:8]
        offs = fill(10, 8)
        pl0 = IncrementalNBExpand.plan_nb_expansion_from_demand(AdaptiveNBCoverage, E_cov, offs, 15, 45, 0.0; t_ao_per_k_s=20.0, t_ov_full_s=30.0)
        @test pl0.already_covered
        @test pl0.n_irr_need == 0
        @test pl0.ov_cost_s == 0.0

        be_all = IncrementalNBExpand.choose_overlap_backend(384, 384, 22.64)
        @test be_all.backend == :full_vectorized
        be_part = IncrementalNBExpand.choose_overlap_backend(38, 384, 22.64)
        @test be_part.backend == :incremental
    end

    @testset "T116: Exact 4-level off-grid P pollution counterexample & discriminative probe selection" begin
        D4 = Diagonal(ComplexF64[-1.0, 0.02, 1.0, 2.0])
        S4 = Matrix{ComplexF64}(I, 4, 4)
        X = zeros(ComplexF64, 4, 2); X[2, 1] = 1.0; X[3, 2] = 1.0
        function H_rot(k::Float64)
            th = (pi / 4.0) * sin(4.0 * pi * k)^2
            U = Matrix{ComplexF64}(I, 4, 4)
            c, s = cos(th), sin(th)
            U[1,1] = c; U[1,3] = -s; U[3,1] = s; U[3,3] = c
            return U * D4 * U'
        end
        r0 = DiscriminativeProbe.cluster_ritz_residual(H_rot(0.0), S4, X, (-0.1, 0.1); pad=0.0)
        @test length(r0.inw_evals) == 1
        @test isapprox(r0.inw_evals[1], 0.02; atol=1e-12)
        @test isapprox(r0.max_cluster_res_eV, 0.0; atol=1e-12)

        r18 = DiscriminativeProbe.cluster_ritz_residual(H_rot(0.125), S4, X, (-0.1, 0.1); pad=0.0)
        @test length(r18.inw_evals) == 2
        @test isapprox(r18.inw_evals[1], 0.0; atol=1e-12)
        @test isapprox(r18.inw_evals[2], 0.02; atol=1e-12)
        @test isapprox(r18.max_cluster_res_eV, 1.0; atol=1e-12)

        pool = DiscriminativeProbe.generate_unlabeled_offgrid_pool([4,4,4], 32; seed=12345)
        @test length(pool) == 32
        evA = [[-0.5, 0.01, 0.5] for _ in 1:32]
        evB = [[-0.5, 0.01, 0.5] for _ in 1:32]
        evB[17] = [-0.5, 0.005, 0.02, 0.5]
        sel = DiscriminativeProbe.select_discriminative_offgrid_points(pool, [evA, evB], (-0.1, 0.1), 0.0; n_div=3, n_ord=2)
        @test first(sel.div_idxs) == 17
        @test length(sel.ord_idxs) == 2
    end

    @testset "T117: Exact TRS rep counts, Q=nothing semantics & Q* crossover in choose_metal" begin
        @test AdaptiveLoopBridge.exact_shifted_rep_count([5,5,5]; trs_half=true) == 189
        @test AdaptiveLoopBridge.exact_shifted_rep_count([4,4,4]; trs_half=true) == 96
        @test AdaptiveLoopBridge.exact_shifted_rep_count([5,5,5]; trs_half=false) == 375

        @test ShiftedSelect.total_delivery_time(100.0, 10.0, 5.0, 0.05, nothing) == 115.0
        @test ShiftedSelect.total_delivery_time(100.0, 10.0, 5.0, 0.05, 1000.0) == 165.0

        em_ok = Dict("rms_meV"=>4.0, "true_spurious"=>0, "true_missing"=>0,
                     "near_ef_spurious"=>0, "near_ef_missing"=>0,
                     "deep_only_spurious"=>0, "deep_only_missing"=>0,
                     "edge_only_spurious"=>0, "edge_only_missing"=>0)
        mA = Dict("candidate_id"=>"A_fast_build", "num_wann"=>280, "edge_match"=>em_ok, "rem_build_s"=>100.0, "query_s_per_k_eff"=>0.020)
        mB = Dict("candidate_id"=>"B_fast_query", "num_wann"=>259, "edge_match"=>em_ok, "rem_build_s"=>600.0, "query_s_per_k_eff"=>0.010)
        q_star = AdaptiveSelector.breakeven_query_count(100.0, 0.020, 600.0, 0.010)
        @test isapprox(q_star, 50_000.0; atol=1e-6)
        @test EdgeMatch.choose_metal([mA, mB], 10.0; purpose="full_window", Q_query=nothing, preferred_winner=mB)["candidate_id"] == "A_fast_build"
        @test EdgeMatch.choose_metal([mA, mB], 10.0; purpose="full_window", Q_query=10_000.0, preferred_winner=mB)["candidate_id"] == "A_fast_build"
        @test EdgeMatch.choose_metal([mA, mB], 10.0; purpose="full_window", Q_query=100_000.0, preferred_winner=mA)["candidate_id"] == "B_fast_query"
    end
end
