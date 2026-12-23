using Test, LinearAlgebra, Random

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))
include(joinpath(REPO_ROOT, "workflow/subspace_recovery.jl"))
include(joinpath(REPO_ROOT, "workflow/metal_search.jl"))
include(joinpath(REPO_ROOT, "workflow/adaptive_selector.jl"))
include(joinpath(REPO_ROOT, "workflow/adaptive_loop_bridge.jl"))

const SR = SubspaceRecovery
const MS = MetalSearch
const AS = AdaptiveSelector
const ALB = AdaptiveLoopBridge

@testset "Tasks 131-137 Subspace Recovery, Unitary Invariance & Loop Fixes" begin
    # 1. Task 132: Exact two-level Rayleigh energy shift identity (S=I, gap=4 eV)
    H2 = ComplexF64[0.0 0.0; 0.0 4.0]
    S2 = ComplexF64[1.0 0.0; 0.0 1.0]
    c_tgt = ComplexF64[1.0, 0.0]
    for (w_in, exp_meV) in ((0.0134, 53.6), (0.0229, 91.6))
        q = reshape(ComplexF64[sqrt(1.0 - w_in), sqrt(w_in)], 2, 1)
        rd = SR.energy_residual_decomposition(H2, S2, c_tgt, 0.0, q)
        @test isapprox(rd.w, w_in; atol=1e-10)
        @test isapprox(rd.delta_R * 1e3, exp_meV; atol=1e-6)
        @test rd.r_P_norm > 0.0
    end

    # 2. Task 132: Spurious Ritz coupling residual detects coupled outer vector
    H3 = ComplexF64[0.0 0.0 0.0; 0.0 0.5 0.3; 0.0 0.3 2.0]
    S3 = Matrix{ComplexF64}(I, 3, 3)
    Q3 = ComplexF64[1.0 0.0; 0.0 1.0; 0.0 0.0]
    V3 = Matrix{ComplexF64}(I, 3, 3)
    sp = SR.spurious_coupling_directions(H3, S3, Q3, V3, reshape(ComplexF64[0.0, 1.0], 2, 1), [0.5])
    @test size(sp.dirs, 2) == 1
    @test isapprox(abs(sp.dirs[3, 1]), 1.0; atol=1e-10)
    @test isapprox(sp.svs[1], 0.3; atol=1e-10)

    # 3. Task 133: Auto global rank proposals avoid splitting near-degenerate SV pairs
    ranks1 = SR.propose_global_ranks([[0.80, 0.79, 0.05, 0.001]]; max_r=6, sv_floor=0.01, deg_rel_tol=0.10)
    @test !(1 in ranks1)
    @test 2 in ranks1
    ranks_spin = SR.propose_global_ranks([[0.9, 0.05]]; max_r=6, step_mult=2)
    @test all(iseven, ranks_spin)

    # 4. Task 133: Uniform-NW expansion across strong + zero-signal k-points (strict NW+r everywhere!)
    rng = MersenneTwister(133)
    nb, nw, r_add, nk = 8, 4, 2, 4
    U_list = [Matrix{ComplexF64}(I, nb, nw) for _ in 1:nk]
    # Only k=1 has strong residual in slots 5,6; k=2,3,4 have ZERO local residual!
    B1 = zeros(ComplexF64, nb, 2); B1[5, 1] = 1.0; B1[6, 2] = 1.0
    B_list = [B1, zeros(ComplexF64, nb, 0), zeros(ComplexF64, nb, 0), zeros(ComplexF64, nb, 0)]
    M_id = Matrix{ComplexF64}(I, nb, nb)
    nbrs = [[(2, M_id), (4, M_id)], [(1, M_id), (3, M_id)], [(2, M_id), (4, M_id)], [(3, M_id), (1, M_id)]]
    U_exp = SR.expand_subspace_uniform_nw(U_list, B_list, nbrs, r_add)
    for ik in 1:nk
        @test size(U_exp[ik]) == (nb, nw + r_add)
        @test norm(U_exp[ik]' * U_exp[ik] - I) < 1e-10
        # All 4 k-points must span directions 5 and 6 via parallel transport!
        P_exp = U_exp[ik] * U_exp[ik]'
        @test real(P_exp[5, 5]) > 1.0 - 1e-10
        @test real(P_exp[6, 6]) > 1.0 - 1e-10
    end

    # 5. Task 134: 4D counterexample + BIT-EXACT unitary invariance under free-block rotation!
    U4_a = Matrix{ComplexF64}(I, 4, 4)
    # Swap free columns 2 and 3 (and apply a random 3x3 unitary rotation on free columns 2..4!)
    R3 = Matrix{ComplexF64}(qr(randn(rng, ComplexF64, 3, 3)).Q)
    U4_b = copy(U4_a); U4_b[:, 2:4] .= U4_a[:, 2:4] * R3
    A_nbr = [reshape(ComplexF64[0.0, 1.0, 0.0, 0.0], 4, 1)]  # neighbor target = e_2
    sel_a = SR.select_free_directions_by_neighbor(U4_a, [1], A_nbr, [1.0]; n_keep=2)
    sel_b = SR.select_free_directions_by_neighbor(U4_b, [1], A_nbr, [1.0]; n_keep=2)
    # Projectors onto retained 2D subspace MUST be identical (both keep span{e_1, e_2})!
    Pa = sel_a.U_new * sel_a.U_new'
    Pb = sel_b.U_new * sel_b.U_new'
    @test norm(Pa - Pb) < 1e-10
    @test real(Pa[1, 1]) > 1.0 - 1e-10 && real(Pa[2, 2]) > 1.0 - 1e-10

    # 6. Task 135 optional conditional bound: signed-crossing lower bound
    # Example: pointwise max in-win = 4, but d_k swings by 3 so bound = 6 > 4!
    @test SR.signed_crossing_lower_bound([0, 3], [2, 2], [2, 1]) == 2 + 4

    # 7. Task 137: X-crossing H(s) = diag(-s, s) on s in [-0.01, +0.01]
    # Sorted evals at both ends are [-0.01, +0.01] -> naive sorted sees 0 crossings!
    # Overlap-tracked sees BOTH crossings (2)!
    s_x = [-0.01, 0.01]
    e_x = [[-0.01, 0.01], [-0.01, 0.01]]
    # At s=-0.01: band 1 is e_2 (E=-0.01), band 2 is e_1 (E=+0.01); at s=+0.01 they swap -> M = [0 1; 1 0]
    M_swap = [ComplexF64[0.0 1.0; 1.0 0.0]]
    @test length(SR.fermi_crossings_1d(s_x, e_x, 0.0)) == 0
    cr_tr = SR.fermi_crossings_1d_tracked(s_x, e_x, M_swap, 0.0)
    @test length(cr_tr) == 2
    @test all(c -> c.swapped && abs(c.s_fermi) < 1e-12, cr_tr)

    # 8. Task 136: descend_nw gentler step (259 does NOT jump to 232!) & separate desc_target_nw in bridge
    dn_259 = MS.descend_nw(259, 73; frac=0.05)
    @test 240 <= dn_259 <= 251
    em_bad = Dict{String,Any}("rms_meV"=>12.0, "true_spurious"=>2, "true_missing"=>1,
        "near_ef_spurious"=>0, "near_ef_missing"=>0, "deep_only_spurious"=>2, "deep_only_missing"=>1)
    em_good = Dict{String,Any}("rms_meV"=>6.0, "true_spurious"=>0, "true_missing"=>0,
        "near_ef_spurious"=>0, "near_ef_missing"=>0, "deep_only_spurious"=>0, "deep_only_missing"=>0)
    mt = Dict{String,Any}()
    # Record a measured win specifically under descend_nw with nw=248 (while esc_target_nw=267!)
    sig_dn = ALB.proposal_trial_signature("c1", "descend_nw", ALB.trial_params_tag("descend_nw"; nw=248), "full_window", "r1")
    ALB.record_best_trial!(mt, sig_dn, em_good, AS; tol_meV=10.0, purpose="full_window")
    dec, ddict = ALB.build_loop_proposals_and_decide(
        AS, Dict{String,Any}("edge_match"=>em_bad), "descend_nw", "descend_nw";
        tol_meV=10.0, purpose="full_window", ref_sig="r1", base_id="c1",
        cur_nw=259, esc_target_nw=267, desc_target_nw=248, measured_trials=mt,
        dir_expand_r=2, p_dirty=true, prune_target_nw=248)
    @test dec.action == "descend_nw"
    @test dec.source == "adaptive_selector_measured"
    # Verify dir_expand_nw and neighbor_prune_nw proposals are registered as peers
    acts = Set(p["action"] for p in ddict["proposals"])
    @test "dir_expand_nw" in acts
    @test "neighbor_prune_nw" in acts
end
