using Test, LinearAlgebra, Random

const REPO_T138 = dirname(@__DIR__)
include(joinpath(REPO_T138, "workflow", "adaptive_selector.jl"))
include(joinpath(REPO_T138, "workflow", "adaptive_loop_bridge.jl"))
include(joinpath(REPO_T138, "workflow", "subspace_recovery.jl"))
include(joinpath(REPO_T138, "workflow", "fixed_basis_compress.jl"))
include(joinpath(REPO_T138, "workflow", "fewband_score.jl"))
include(joinpath(REPO_T138, "workflow", "shifted_correction.jl"))

using .AdaptiveSelector
using .AdaptiveLoopBridge
using .SubspaceRecovery
using .FixedBasisCompress
using .FewbandScore
using .ShiftedCorrection

@testset "Tasks 138-144: auto-selection, fixed-T compression, smooth pruning & crossings" begin
    # 1. Task 138: trial_params_tag encodes BOTH nw and nb for expand_nw_and_outer_nb + distinct init tags
    t1 = AdaptiveLoopBridge.trial_params_tag("expand_nw_and_outer_nb"; nw=259, nb=264)
    t2 = AdaptiveLoopBridge.trial_params_tag("expand_nw_and_outer_nb"; nw=259, nb=328)
    @test t1 != t2
    @test t1 == "nw259_nb264" && t2 == "nw259_nb328"
    @test AdaptiveLoopBridge.trial_params_tag("dir_expand_nw"; nw=229) == "nw229_dir"
    @test AdaptiveLoopBridge.trial_params_tag("neighbor_prune_nw"; nw=248) == "nw248_nprune"
    @test AdaptiveLoopBridge.trial_params_tag("escalate_nw"; nw=229) == "nw229"

    # 2. Task 138: require_risk_probe stops premature stop_feasible on full_window
    em_ok = Dict("true_spurious"=>0, "true_missing"=>0, "near_ef_spurious"=>0, "near_ef_missing"=>0, "rms_meV"=>4.5)
    d_fast = AdaptiveSelector.choose_next_loop_action(em_ok, "stop", NamedTuple[]; tol_meV=10.0, purpose="path", require_risk_probe=false)
    d_fw   = AdaptiveSelector.choose_next_loop_action(em_ok, "stop", NamedTuple[]; tol_meV=10.0, purpose="full_window", require_risk_probe=true)
    @test d_fast.action == "stop_feasible"
    @test d_fw.action == "risk_probe_verify"

    # 3. Task 138: select_high_info_probes picks disagreement point + farthest coverage point
    ks_pool = [[0.1 * i, 0.2, 0.3] for i in 1:9]
    ev_m1 = [[0.0, 0.05] for _ in 1:9]
    ev_m2 = [i == 4 ? [0.0, 0.05, 0.08] : [0.0, 0.05] for i in 1:9]  # disagreement at idx 4
    sel = FixedBasisCompress.select_high_info_probes(ks_pool, [ev_m1, ev_m2], (-0.1, 0.1); n_pick=3, n_cover=1)
    @test 4 in sel.idxs
    @test count(==("coverage"), sel.reasons) == 1

    # 4. Task 139: Weinstein cofactor identity across 24 random Hermitian matrices
    rng = MersenneTwister(139)
    max_w_err = 0.0
    for _ in 1:24
        A = randn(rng, ComplexF64, 6, 6); H = Hermitian(0.5 .* (A .+ A'))
        F = eigen(H)
        d = randn(rng, ComplexF64, 6); d ./= norm(d)
        # Orthonormal complement T (6 x 5)
        Qfull = Matrix(qr(hcat(d, randn(rng, ComplexF64, 6, 5))).Q)
        T = Qfull[:, 2:6]
        HT = Hermitian(0.5 .* (T' * H * T .+ (T' * H * T)'))
        evT = eigvals(HT)
        w = abs2.(F.vectors' * d)
        for z in (-3.7, 0.13, 4.2)
            lhs = prod(z .- evT) / prod(z .- F.values)
            rhs = FixedBasisCompress.weinstein_cofactor_val(F.values, w, z)
            max_w_err = max(max_w_err, abs(lhs - rhs) / max(1.0, abs(rhs)))
        end
    end
    @test max_w_err < 1e-11

    # 5. Task 139: 3-level physical counterexample (-1, 0.04, 1) on win [-0.1, 0.1]
    H3 = diagm(0 => [-1.0, 0.04, 1.0])
    F3 = eigen(Hermitian(H3))
    # Deleting (e1 - e3)/sqrt(2) leaves span{e2, (e1+e3)/sqrt(2)} -> spurious 0.0 inside [-0.1, 0.1]!
    d_mix = [1.0, 0.0, -1.0] ./ sqrt(2.0)
    sc_mix = FixedBasisCompress.weinstein_single_col_screen(F3.values, F3.vectors, d_mix, (-0.1, 0.1))
    @test sc_mix.delta_in_win == 1 && sc_mix.mixes_sides
    # Deleting e1 (below-window pure) leaves {e2, e3} -> exact spectrum (0.04, 1.0), 0 spurious!
    sc_lo = FixedBasisCompress.weinstein_single_col_screen(F3.values, F3.vectors, [1.0, 0.0, 0.0], (-0.1, 0.1))
    @test sc_lo.delta_in_win == 0 && !sc_lo.mixes_sides

    # 6. Task 139: compress_factored_operator identity (compress-then-eval == eval-then-compress)
    nw = 6; nR = 3
    R_mat = Float64[0 0 0; 1 0 0; -1 0 0]
    H0_f = zeros(ComplexF64, nw*nw, nR); F1_f = zeros(ComplexF64, nw*nw, nR)
    A0 = randn(rng, ComplexF64, nw, nw); H0_0 = 0.5 .* (A0 .+ A0')
    A1 = randn(rng, ComplexF64, nw, nw)
    H0_f[:, 1] .= vec(H0_0); H0_f[:, 2] .= vec(A1); H0_f[:, 3] .= vec(A1')
    B0 = randn(rng, ComplexF64, nw, nw); B0 = 0.5 .* (B0 .+ B0')
    F1_f[:, 1] .= vec(B0)
    op = (; nw, nR, R_mat, H0_flat=H0_f, F_axes=Dict(1=>F1_f), F_ridx=Dict(1=>collect(1:nR)), axis_L=Dict(1=>4), pairs_kept=1, pairs_total=1)
    T = Matrix(qr(randn(rng, ComplexF64, nw, 4)).Q)[:, 1:4]
    op_c = FixedBasisCompress.compress_factored_operator(op, T)
    ks_t = [[0.13, 0.27, 0.41], [0.44, 0.11, 0.82]]
    ev_c = ShiftedCorrection.eval_corrected_kpoints(op_c, ks_t; alphas=(0.75, 0.0, 0.0), beta=0.0)
    pre_full = ShiftedCorrection.precompute_kpoint_terms(op, ks_t)
    for ik in 1:2
        w1 = 0.75 * 2.0 * pre_full.s_axes[1, ik]
        Hk = reshape(pre_full.H0_k[:, ik] .+ w1 .* pre_full.F_k[1][:, ik], nw, nw)
        ev_proj = eigvals(Hermitian(0.5 .* (T' * Hk * T .+ (T' * Hk * T)')))
        @test maximum(abs.(ev_c[ik] .- ev_proj)) < 1e-12
    end

    # 7. Task 140: frozen-rank infeasibility guard (never truncates frozen columns!)
    U0 = Matrix{ComplexF64}(I, 8, 6)
    res_inf = SubspaceRecovery.select_free_directions_by_neighbor(U0, [1,2,3,4], [U0[:, 1:2]], [1.0]; n_keep=3)
    @test res_inf.ok == false
    edges_toy = [[(2, Matrix{ComplexF64}(I, 8, 8), 1.0)], [(1, Matrix{ComplexF64}(I, 8, 8), 1.0)]]
    pr_inf = FixedBasisCompress.smooth_neighbor_subspace_prune([U0, U0], edges_toy, [[1,2,3,4], [1,2,3]], 3)
    @test pr_inf.ok == false && pr_inf.max_frozen_rank == 4
    pr_ok = FixedBasisCompress.smooth_neighbor_subspace_prune([U0, U0], edges_toy, [[1,2], [1,2]], 4)
    @test pr_ok.ok == true && size(pr_ok.U_out[1]) == (8, 4)

    # 8. Task 141: energy-unit rank proposals respect multiplet & return empty on clean window
    @test isempty(SubspaceRecovery.propose_energy_residual_ranks([[1.2, 0.5]]; e_floor_meV=5.0))
    r_cands = SubspaceRecovery.propose_energy_residual_ranks([[120.0, 118.0, 35.0, 2.0]]; e_floor_meV=5.0, deg_rel_tol=0.10)
    @test !(1 in r_cands) && (2 in r_cands) && (3 in r_cands)

    # 9. Task 144: global-assignment 1D crossings resolves X-crossing
    s_l = [0.0, 1.0]
    ev_l = [[-0.5, 0.5], [-0.5, 0.5]]
    M_swap = ComplexF64[0.0 1.0; 1.0 0.0]
    cr_ga = SubspaceRecovery.fermi_crossings_1d_global_assign(s_l, ev_l, [M_swap], 0.0; lsa_fn=FewbandScore.linear_sum_assignment)
    @test length(cr_ga) == 2 && all(c -> c.swapped, cr_ga)
end
