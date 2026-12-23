using Test
using LinearAlgebra

const REPO = normpath(joinpath(@__DIR__, ".."))
include(joinpath(REPO, "workflow/edge_match.jl"))
include(joinpath(REPO, "workflow/shifted_probe.jl"))
include(joinpath(REPO, "workflow/discriminative_probe.jl"))
include(joinpath(REPO, "workflow/adaptive_alpha_fit.jl"))
include(joinpath(REPO, "workflow/adaptive_nb_coverage.jl"))
include(joinpath(REPO, "workflow/incremental_nb_expand.jl"))
include(joinpath(REPO, "workflow/adaptive_selector.jl"))
include(joinpath(REPO, "workflow/adaptive_loop_bridge.jl"))

const EM = EdgeMatch
const SP = ShiftedProbe
const DP = DiscriminativeProbe
const AAF = AdaptiveAlphaFit
const ANC = AdaptiveNBCoverage
const INB = IncrementalNBExpand
const ALB = AdaptiveLoopBridge

@testset "Tasks 118-123: Defects, Off-grid Sampling, NB Expansion & Control" begin
    @testset "T120: Q=nothing divergence tie-break never throws MethodError" begin
        ks = [[0.18, 0.27, 0.34], [0.41, 0.19, 0.28]]
        ev_light = [[-0.08, 0.0, 0.09], [-0.05, 0.04]]
        ev_full  = [[-0.08, 0.0],       [-0.05, 0.04]]
        div_prio = SP.select_divergent_from_spectra(ks, ev_light, ev_full, (-0.2, 0.2), 0.0; n_pick=2)
        @test div_prio.has_unmatched
        plan_p = SP.plan_divergence_probe(div_prio; expected_query_k=nothing, query_save_s_per_k=0.002, ao_cost_per_pt_s=25.0)
        @test plan_p.query_saving_s == 0.0
        @test plan_p.action == :probe_ao_staged
        @test plan_p.has_priority_div

        # Small non-priority RMS diff with Q=nothing -> skip AO and keep fuller (no crash!)
        ev_l2 = [[-0.12, 0.0, 0.12], [-0.10, 0.08]]
        ev_f2 = [[-0.125, 0.0, 0.12], [-0.10, 0.08]]
        div_np = SP.select_divergent_from_spectra(ks, ev_l2, ev_f2, (-0.2, 0.2), 0.0; n_pick=2)
        @test !div_np.has_unmatched && !div_np.has_real_near_ef
        plan_np = SP.plan_divergence_probe(div_np; expected_query_k=nothing, query_save_s_per_k=0.002, ao_cost_per_pt_s=25.0)
        @test plan_np.query_saving_s == 0.0
        @test plan_np.action == :skip_ao_keep_fuller
    end

    @testset "T119 Step 1: Exact 2-point table (edge-crossing A vs missing-state B)" begin
        pool_ks = [[0.15, 0.25, 0.35], [0.45, 0.55, 0.65]]
        # Point A: (-199, -60, 0, 40, 120) vs (-201, -60, 0, 40, 120) meV -> 2 meV edge crossing, 0 unmatched!
        # Point B: (-120, 0, 90) vs (-120, 0) meV -> 1 real deep missing state!
        ev_m1 = [[-0.199, -0.060, 0.0, 0.040, 0.120], [-0.120, 0.0, 0.090]]
        ev_m2 = [[-0.201, -0.060, 0.0, 0.040, 0.120], [-0.120, 0.0]]
        sel = DP.select_discriminative_offgrid_points(pool_ks, [ev_m1, ev_m2], (-0.2, 0.2), 0.0; n_div=2, n_ord=0)
        sc = Dict(r.idx => r for r in sel.scores)
        @test sc[1].mult_diff == 0
        @test sc[1].near_mult_diff == 0
        @test sc[1].near_ediff_meV == 0.0
        @test isapprox(sc[1].win_ediff_meV, 2.0; atol=0.05)
        @test sc[2].mult_diff == 1
        @test sc[2].near_ediff_meV == 0.0
        @test sc[2].win_ediff_meV == 0.0
        @test sel.div_idxs[1] == 2  # Point B strictly outranks Point A!
    end

    @testset "T119 Step 2: Common-miss counterexample & Sylvester inertia lower bounds" begin
        S = Matrix{ComplexF64}(I, 4, 4)
        X = ComplexF64[1 0 0; 0 1 0; 0 0 0; 0 0 1]
        win = (-0.1, 0.1)
        for (x_val, exp_ms) in ((0.021, 1), (0.30, 0))
            H = Diagonal(ComplexF64[-0.4, 0.020, x_val, 0.45])
            rz = DP.cluster_ritz_residual(Matrix(H), S, X, win)
            @test rz.max_cluster_res_eV < 1e-12  # Ritz residual strictly 0 for both!
            evals_ao = sort([-0.4, 0.020, x_val, 0.45])
            inertia_fn = sh -> count(<=(sh), evals_ao)
            b = DP.inertia_window_defect_bounds(inertia_fn, rz.evals, win; edge=0.015, check_spurious=true,
                                                t_inertia_pair_s=18.5, t_ao_solve_s=24.0)
            @test b.ran && !b.skipped_cost
            @test b.min_missing == exp_ms
            @test b.min_spurious == 0
        end
        # Cost gate: skip when inertia pair is not cheaper than AO solve
        b_skip = DP.inertia_window_defect_bounds(sh -> 0, [0.0], win; t_inertia_pair_s=25.0, t_ao_solve_s=20.0)
        @test !b_skip.ran && b_skip.skipped_cost && b_skip.n_evals == 0
    end

    @testset "T121: 118-state asymmetric-DOS secondary NB expansion counterexample" begin
        # 20 low + 8 mid + 2 win + 8 hi + 80 dense hi (0.420..0.578, step 0.002) = 118 states
        e_low = collect(range(-4.4, -2.5; length=20))
        e_mid = collect(-1.4:0.1:-0.7)
        e_win = [-0.005, 0.005]
        e_hi8 = collect(0.02:0.01:0.09)
        e_d80 = collect(0.420:0.002:0.578)
        evals_full = sort(vcat(e_low, e_mid, e_win, e_hi8, e_d80))
        @test length(evals_full) == 118
        sigma = 0.0
        # Nearest 24 states to sigma=0 -> global indices [29..52] (off=28)
        ord_d = sortperm(abs.(evals_full .- sigma))
        c24 = sort(ord_d[1:24])
        @test first(c24) == 29 && last(c24) == 52
        E_cur = [evals_full[c24]]
        offs_cur = [28]
        req_lo, req_hi = 21, 60  # ±8 around [29, 52]

        # Without inertia_fn: equal-count returns 72 -> nearest 72 is [29..100], STILL MISSING 21..28!
        pl_no_in = INB.plan_nb_expansion_from_demand(ANC, E_cur, offs_cur, req_lo, req_hi, sigma; nb_cap=116)
        @test pl_no_in.nb_new == 72
        c72 = sort(ord_d[1:72])
        @test first(c72) == 29  # missed 21..28!

        # With inertia_fn: exact symmetric-radius bracketing returns 104 (>= 98), covering ALL of [21..60]!
        in_fn_k = (ik, sh) -> count(<(Float64(sh)), evals_full)
        pl_in = INB.plan_nb_expansion_from_demand(ANC, E_cur, offs_cur, req_lo, req_hi, sigma;
                                                  inertia_fn_by_k=in_fn_k, nb_cap=116)
        @test pl_in.nb_new == 104
        @test pl_in.gap_status == :needs_expand_certified
        c104 = sort(ord_d[1:104])
        @test first(c104) <= req_lo && last(c104) >= req_hi

        # Already-covered request returns :covered & 0 missing
        pl_cov = INB.plan_nb_expansion_from_demand(ANC, E_cur, offs_cur, 30, 50, sigma;
                                                   inertia_fn_by_k=in_fn_k, nb_cap=116)
        @test pl_cov.already_covered && pl_cov.gap_status == :covered && pl_cov.n_irr_need == 0
    end

    @testset "T120/122: Canonical ref_sig & isolated per-proposal cfg construction" begin
        pts1 = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
        pts2 = [[0.1, 0.2, 0.3], [0.7, 0.8, 0.9]]
        @test ALB.canonical_ref_sig(pts1, (7.9, 8.3)) != ALB.canonical_ref_sig(pts2, (7.9, 8.3))
        @test ALB.canonical_ref_sig(pts1, (7.9, 8.3)) == ALB.canonical_ref_sig(reverse(pts1), (7.9, 8.3))

        base_cfg = Dict{String,Any}("subspace_opt_mode" => "split_joint_manifold")
        p_s1 = (; mode=:split, nw=225, start_l=704)
        p_s2 = (; mode=:split, nw=225, start_l=701)
        p_j  = (; mode=:joint, nw=225, start_l=0)
        c1 = ALB.build_candidate_cfg(base_cfg, p_s1, Dict{String,Any}())
        c2 = ALB.build_candidate_cfg(base_cfg, p_s2, Dict{String,Any}())
        cj = ALB.build_candidate_cfg(base_cfg, p_j,  Dict{String,Any}())
        @test !haskey(base_cfg, "subspace_opt_split_explicit_bmin")  # base_cfg unmutated!
        @test c1["subspace_opt_split_explicit_bmin"] == 704
        @test c2["subspace_opt_split_explicit_bmin"] == 701
        @test cj["subspace_opt_mode"] == "joint_manifold" && !haskey(cj, "subspace_opt_split_explicit_bmin")
        # User override takes precedence
        cu = ALB.build_candidate_cfg(base_cfg, p_j, Dict{String,Any}("subspace_opt_mode" => "split_joint_manifold"))
        @test cu["subspace_opt_mode"] == "split_joint_manifold"
    end

    @testset "T123: Honest unknown directional axes & consistent Q>0 cost guard" begin
        # Only a mixed-direction point (0.125, 0.125, 0.125) on 4x4x4 -> all 3 single axes MUST stay NaN!
        P1 = [ComplexF64[0.012 0.0; 0.0 0.012]]; H01 = [zeros(ComplexF64, 2, 2)]; Z1 = [Matrix{ComplexF64}(I, 2, 2)]
        d_mix = AAF.evaluate_directional_mesh_error(P1, H01, Z1, [[0.125, 0.125, 0.125]], [4, 4, 4], Bool[true])
        @test d_mix.axis_measured == [false, false, false]
        @test all(isnan, d_mix.axis_max_meV)
        @test d_mix.has_unknown_axes && d_mix.mixed_unattributed && d_mix.needs_directional_probe
        @test isempty(d_mix.recommended_refine_axes)

        # Single-axis probe along x only -> x measured (14 meV), y & z stay NaN (not 0.0!)
        P2 = [ComplexF64[0.014 0.0; 0.0 0.014]]
        d_x = AAF.evaluate_directional_mesh_error(P2, H01, Z1, [[0.125, 0.0, 0.0]], [4, 4, 4], Bool[true])
        @test d_x.axis_measured == [true, false, false]
        @test isapprox(d_x.axis_max_meV[1], 14.0; atol=1e-6)
        @test isnan(d_x.axis_max_meV[2]) && isnan(d_x.axis_max_meV[3])
        @test d_x.worst_axis == 1 && d_x.recommended_refine_axes == [1]

        # Q > 0 cost guard: unmeasured query_s_per_k MUST NOT beat measured model as 0.0!
        em_clean = Dict("rms_meV"=>4.5, "true_missing"=>0, "true_spurious"=>0,
                        "near_ef_missing"=>0, "near_ef_spurious"=>0, "deep_only_missing"=>0, "deep_only_spurious"=>0)
        r_meas = Dict{String,Any}("candidate_id"=>"m_meas", "num_wann"=>259, "edge_match"=>em_clean,
                                  "rem_build_s"=>0.0, "query_s_per_k_eff"=>0.014)
        r_unm  = Dict{String,Any}("candidate_id"=>"m_unm",  "num_wann"=>275, "edge_match"=>em_clean,
                                  "rem_build_s"=>0.0)
        w = EM.choose_metal([r_unm, r_meas], 10.0; purpose="full_window", Q_query=100_000.0)
        @test w["candidate_id"] == "m_meas"
    end
end
