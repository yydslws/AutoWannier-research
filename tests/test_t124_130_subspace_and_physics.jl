using Test
using LinearAlgebra
using Random

const REPO = normpath(joinpath(@__DIR__, ".."))
include(joinpath(REPO, "workflow/nw_feasible.jl"))
include(joinpath(REPO, "workflow/nb_cache_range.jl"))
include(joinpath(REPO, "workflow/adaptive_selector.jl"))
include(joinpath(REPO, "workflow/adaptive_loop_bridge.jl"))
include(joinpath(REPO, "workflow/subspace_recovery.jl"))

const NCR = NBCacheRange
const AS  = AdaptiveSelector
const ALB = AdaptiveLoopBridge
const SR  = SubspaceRecovery

@testset "Tasks 124-130: Bug Fixes, S-Metric Subspace Recovery, Min NW & Physics" begin
    @testset "Fix B & C: Unified trial_params_tag, record_best_trial! & TRS group IDs" begin
        # Refine & escalate keys match between write and read
        bid = "default-nw-232"
        rsig = "n20_w7.913_8.313_abc"
        em_bad = Dict("rms_meV"=>12.0, "true_missing"=>3, "true_spurious"=>1, "near_ef_missing"=>1, "near_ef_spurious"=>0)
        em_good = Dict("rms_meV"=>6.5, "true_missing"=>0, "true_spurious"=>0, "near_ef_missing"=>0, "near_ef_spurious"=>0)
        trials = Dict{String,Any}()
        sig_rf = ALB.proposal_trial_signature(bid, "refine_anisotropic_kmesh", ALB.trial_params_tag("refine_anisotropic_kmesh"; mesh=[5,5,5]), "full_window", rsig)
        ALB.record_best_trial!(trials, sig_rf, em_good, AS; tol_meV=10.0, purpose="full_window")
        # Worse later trial MUST NOT overwrite winning trial!
        @test !ALB.record_best_trial!(trials, sig_rf, em_bad, AS; tol_meV=10.0, purpose="full_window")
        @test trials[sig_rf]["rms_meV"] == 6.5

        sig_esc = ALB.proposal_trial_signature(bid, "escalate_nw", ALB.trial_params_tag("escalate_nw"; nw=248), "full_window", rsig)
        sig_dsc = ALB.proposal_trial_signature(bid, "descend_nw", ALB.trial_params_tag("descend_nw"; nw=216), "full_window", rsig)
        @test sig_esc != sig_dsc
        ALB.record_best_trial!(trials, sig_esc, em_good, AS; tol_meV=10.0, purpose="full_window")
        diag_res = Dict("candidate_id"=>bid, "num_wann"=>232, "edge_match"=>em_bad)
        dec, _ = ALB.build_loop_proposals_and_decide(
            AS, diag_res, "escalate_nw", "escalate_nw"; tol_meV=10.0, purpose="full_window",
            ref_sig=rsig, diag_idx=1, diag_mesh=[4,4,4], spec_nb=232, cur_nw=232,
            nm_cur=[5,5,5], n_unc_ref=62, esc_target_nw=248, measured_trials=trials,
        )
        # Both refine_anisotropic_kmesh and escalate_nw were matched via measured_trials!
        @test dec.action == "escalate_nw"
        @test dec.source == "adaptive_selector_measured"

        # Fix C: real TRS group IDs on 4x4x4 (64 pts -> 36 TRS irreducible groups!)
        ks4 = hcat([[i/4, j/4, l/4] for i in 0:3 for j in 0:3 for l in 0:3]...)
        gids = NCR.trs_group_ids(ks4; trs=true)
        @test length(gids) == 64
        @test length(unique(gids)) == 36
        @test all(x -> 1 <= x <= 36, gids)
    end

    @testset "Task 125: Exact 6x6 random positive-definite S-metric counterexample & unitary invariance" begin
        rng = MersenneTwister(1252026)
        A = randn(rng, ComplexF64, 6, 6)
        S = Matrix{ComplexF64}(Hermitian(A' * A + 1.5 * I))
        F = eigen(Hermitian(S))
        # Build exact S-orthonormal basis E (E' S E = I_6)
        E_s = F.vectors * Diagonal(1.0 ./ sqrt.(F.values))
        @test norm(E_s' * S * E_s - I) < 1e-12

        C_tgt = E_s[:, [1, 2, 3]]     # target cluster dim=3
        Q_cur = E_s[:, [1, 2, 4]]     # current Wannier subspace misses dir 3, carries aux dir 4
        V_out = E_s[:, 1:5]           # outer subspace covers 1..5

        gQ = SR.cluster_coverage_gram(S, C_tgt, Q_cur)
        @test isapprox(sort(gQ.uncovered_evals), [0.0, 0.0, 1.0]; atol=1e-11)
        @test gQ.missing_rank == 1

        loc = SR.local_recoverable_directions(S, C_tgt, Q_cur, V_out)
        @test loc.can_recover_in_V
        @test size(loc.rec_dirs, 2) == 1
        @test isapprox(loc.g_after_add.max_uncovered, 0.0; atol=1e-11)

        # Same-NW replacement: drop dir 4, insert recovered dir 3 -> all 3 singular values = 1.0!
        rep = SR.same_nw_replace_directions(S, Q_cur, loc.rec_dirs, C_tgt)
        @test !rep.skipped && rep.replaced_r == 1 && size(rep.Q_new, 2) == 3
        g_rep = SR.cluster_coverage_gram(S, C_tgt, rep.Q_new)
        @test all(s -> isapprox(s, 1.0; atol=1e-11), g_rep.sigma_vals)

        # Random unitary rotation of target cluster C_tgt gives identical spectrum & full recovery!
        U_rand = Matrix(qr(randn(rng, ComplexF64, 3, 3)).Q)
        C_rot = C_tgt * U_rand
        gQ_r = SR.cluster_coverage_gram(S, C_rot, Q_cur)
        @test isapprox(sort(gQ_r.uncovered_evals), [0.0, 0.0, 1.0]; atol=1e-11)
        loc_r = SR.local_recoverable_directions(S, C_rot, Q_cur, V_out)
        rep_r = SR.same_nw_replace_directions(S, Q_cur, loc_r.rec_dirs, C_rot)
        @test all(s -> isapprox(s, 1.0; atol=1e-11), SR.cluster_coverage_gram(S, C_rot, rep_r.Q_new).sigma_vals)
    end

    @testset "Task 125/126/128: Cross-k transfer, L_K lower bound & backward mother-space pruning" begin
        rng = MersenneTwister(1262026)
        n_ao, nb, nw = 8, 6, 4
        V_mesh = [Matrix(qr(randn(rng, ComplexF64, n_ao, nb)).Q) for _ in 1:2]
        U_mesh = [Matrix{ComplexF64}(I, nb, nw) for _ in 1:2]
        S_cross = [[Matrix{ComplexF64}(I, n_ao, n_ao)] for _ in 1:2]
        R_p = [V_mesh[1][:, 5:5]]
        tr_exp = SR.transfer_missing_directions_to_mesh(V_mesh, U_mesh, S_cross, R_p; r_add=1, mode=:expand)
        @test size(tr_exp.U_new[1]) == (nb, nw + 1)
        @test norm(tr_exp.U_new[1]' * tr_exp.U_new[1] - I) < 1e-11
        tr_rep = SR.transfer_missing_directions_to_mesh(V_mesh, U_mesh, S_cross, R_p; r_add=1, mode=:replace, frz_sets=[[1, 2], [1, 2]])
        @test size(tr_rep.U_new[1]) == (nb, nw)

        @test SR.lower_bound_nw([36, 44, 47, 41]; spinful=false) == 47
        @test SR.lower_bound_nw([36, 44, 47, 41]; spinful=true) == 48

        U_pr = SR.prune_least_contributing_directions(Matrix{ComplexF64}(I, 6, 5), [1, 2], 2)
        @test size(U_pr) == (6, 3)
        @test norm(U_pr' * U_pr - I) < 1e-12
    end

    @testset "Task 127, 129, 130: Non-orthogonal velocity, inertia breakeven & operator invariants" begin
        # Analytic k-dependent 2x2 generalized eigenproblem H(k), S(k)
        H_fn(k) = Hermitian(ComplexF64[1.0 + 0.5*cos(k)  0.2*sin(k); 0.2*sin(k)  1.0 - 0.5*cos(k)])
        S_fn(k) = Hermitian(ComplexF64[1.2 + 0.1*cos(k)  0.05; 0.05  1.2 - 0.1*cos(k)])
        dH_fn(k) = Hermitian(ComplexF64[-0.5*sin(k)  0.2*cos(k); 0.2*cos(k)  0.5*sin(k)])
        dS_fn(k) = Hermitian(ComplexF64[-0.1*sin(k)  0.0; 0.0  0.1*sin(k)])
        k0 = 0.7; h = 1e-5
        F0 = eigen(H_fn(k0), S_fn(k0))
        v_hf = [SR.ao_band_velocity(dH_fn(k0), dS_fn(k0), F0.vectors[:, j:j], F0.values[j])[1] for j in 1:2]
        e_p = eigvals(H_fn(k0 + h), S_fn(k0 + h)); e_m = eigvals(H_fn(k0 - h), S_fn(k0 - h))
        v_fd = (e_p .- e_m) ./ (2 * h)
        @test isapprox(v_hf, v_fd; atol=1e-7)

        # Fermi crossing detection
        cr = SR.fermi_crossings_1d([0.0, 0.5, 1.0], [[-0.2, 0.4], [0.2, 0.6], [0.6, 0.8]], 0.0)
        @test length(cr) == 1 && isapprox(cr[1].s_fermi, 0.25; atol=1e-12) && isapprox(cr[1].v_eVA, 0.8; atol=1e-12)

        # Task 129 inertia screening breakeven p* for Al5 (18.58s vs 23.94s -> 22.39%)
        p_star = SR.inertia_screening_breakeven_p(18.58, 23.94)
        @test isapprox(p_star, 0.22389; atol=1e-3)

        # Task 130 operator invariants: exact under unitary rotation, degraded when dropping a coupled direction
        rng = MersenneTwister(1302026)
        O_ao = Matrix{ComplexF64}(Hermitian(randn(rng, ComplexF64, 6, 6)))
        C_cl = Matrix{ComplexF64}(I, 6, 2)
        U_g = Matrix(qr(randn(rng, ComplexF64, 2, 2)).Q)
        inv_full = SR.cluster_operator_invariants(C_cl * U_g, I, C_cl, O_ao)
        @test inv_full.tr_err < 1e-12 && inv_full.rel_frob2_err < 1e-12
        inv_drop = SR.cluster_operator_invariants(C_cl[:, 1:1], I, C_cl, O_ao)
        @test inv_drop.rel_frob2_err > 1e-2
    end
end
