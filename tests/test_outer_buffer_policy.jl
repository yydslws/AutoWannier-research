using Test, LinearAlgebra, Random

include(joinpath(@__DIR__, "..", "workflow", "outer_buffer_policy.jl"))
using .OuterBufferPolicy

@testset "OuterBufferPolicy (P0 Frozen Inner + Buffered Outer + Ghost Exclusion)" begin
    @testset "1. Candidate-aware outer buffer dimension (M = ceil(1.4 * NW))" begin
        @test recommend_outer_buffer_nb(16, 16, 56790) == 24
        @test recommend_outer_buffer_nb(64, 64, 3584) == 90
        @test recommend_outer_buffer_nb(96, 96, 6487) == 135
        @test recommend_outer_buffer_nb(150, 96, 6487) == 150
        @test recommend_outer_buffer_nb(10, 16, 20) == 18  # capped at n_ao - 2
    end

    @testset "2. Isolation gate: isolated flat/defect stays untouched, entangled triggers" begin
        # Cleanly isolated 4-band flat cluster with 0.3 eV gaps on both sides
        E_iso = [[-0.8, -0.5, -0.02, -0.01, 0.01, 0.02, 0.45, 0.7] for _ in 1:4]
        @test !is_entangled_window(E_iso, (-0.1, 0.1))

        # Varying nf(k) metal
        E_met = [[-0.6, -0.2, 0.0, 0.2, 0.5], [-0.6, -0.3, -0.1, 0.1, 0.3, 0.5]]
        @test is_entangled_window(E_met, (-0.25, 0.25))

        # Constant nf(k) but gapless boundary (< 0.05 eV)
        E_tight = [[-0.60, -0.575, -0.50, -0.42, -0.395, -0.30] for _ in 1:4]
        @test is_entangled_window(E_tight, (-0.57, -0.40))
    end

    @testset "3. Adaptive frozen margin ladder for tight moire & varying-nf windows" begin
        # Tight 170 meV window [-0.57, -0.40] with outer spectrum [-0.80, -0.15], NW=16
        E_moire = [
            collect(range(-0.80, -0.15; length=24)),
            collect(range(-0.79, -0.14; length=24)),
        ]
        m = choose_adaptive_frozen_margin(E_moire, (-0.57, -0.40), 16)
        @test m > 0.0
        # Verify 30% headroom preserved if nf varies, and bracketed inside E
        @test all(e -> first(e) < -0.57 - m && last(e) > -0.40 + m, E_moire)
    end

    @testset "4. Synthetic {-1, +1} complementary Ritz ghost counterexample" begin
        # Frozen band at 0.05 eV; unfrozen below (-1.0) and above (+1.0)
        E = [[-1.0, 0.05, 1.0]]
        # Mix below and above equally -> complementary Ritz eigenvalue at 0.0 eV inside [-0.25, 0.25]!
        Q_ghost = reshape(ComplexF64[1/sqrt(2), 1/sqrt(2)], 2, 1)
        U_ghost = [ComplexF64[
            0.0  Q_ghost[1, 1];
            1.0  0.0;
            0.0  Q_ghost[2, 1]
        ]]
        aud = complementary_ghost_audit(E, U_ghost, [[2]], (-0.25, 0.25))
        @test aud.total_excess_ongrid == 1
        @test aud.total_missing_ongrid == 0
        @test aud.max_frozen_proj_err < 1e-14

        # Unmixed complement (purely -1.0) -> 0 ghosts
        U_clean = [ComplexF64[
            0.0  1.0;
            1.0  0.0;
            0.0  0.0
        ]]
        aud_clean = complementary_ghost_audit(E, U_clean, [[2]], (-0.25, 0.25))
        @test aud_clean.total_excess_ongrid == 0
        @test aud_clean.total_missing_ongrid == 0
    end

    @testset "5. Exact complex directional finite-difference gradient check (< 1e-6)" begin
        rng = MersenneTwister(20261217)
        nu, nr = 10, 4
        e_u = [-1.4, -0.9, -0.55, -0.35, -0.28, 0.29, 0.42, 0.65, 1.1, 1.7]
        wlo, whi = -0.25, 0.25
        guard_eV = 0.02
        tau = 0.6
        a_vec = compute_energy_penalty_weights(e_u, wlo, whi, tau)

        # Random complex Q and random complex direction dQ
        Q = Matrix(qr(randn(rng, ComplexF64, nu, nr)).Q)
        dQ = randn(rng, ComplexF64, nu, nr)
        dQ ./= norm(dQ)
        eps_fd = 1e-6

        # 5a. Smooth energy penalty gradient
        GQ_e = zeros(ComplexF64, nu, nr)
        f0_e = energy_penalty_and_grad!(GQ_e, Q, a_vec, 1.7)
        fp_e = energy_penalty_and_grad!(nothing, Q .+ eps_fd .* dQ, a_vec, 1.7)
        fm_e = energy_penalty_and_grad!(nothing, Q .- eps_fd .* dQ, a_vec, 1.7)
        df_fd_e = (fp_e - fm_e) / (2 * eps_fd)
        df_an_e = real(dot(GQ_e, dQ))
        @test abs(df_fd_e - df_an_e) / max(abs(df_an_e), 1e-12) < 1e-7

        # 5b. Complementary ghost exclusion penalty gradient (ensure at least one Ritz value inside window!)
        GQ_g = zeros(ComplexF64, nu, nr)
        f0_g = complementary_ghost_penalty_and_grad!(GQ_g, Q, e_u, wlo, whi, guard_eV, 2.3)
        @test f0_g > 0.0  # random mixing of negative and positive e_u puts Ritz values inside [-0.25, 0.25]
        fp_g = complementary_ghost_penalty_and_grad!(nothing, Q .+ eps_fd .* dQ, e_u, wlo, whi, guard_eV, 2.3)
        fm_g = complementary_ghost_penalty_and_grad!(nothing, Q .- eps_fd .* dQ, e_u, wlo, whi, guard_eV, 2.3)
        df_fd_g = (fp_g - fm_g) / (2 * eps_fd)
        df_an_g = real(dot(GQ_g, dQ))
        @test abs(df_fd_g - df_an_g) / max(abs(df_an_g), 1e-12) < 1e-6

        # 5c. Complementary ghost exclusion with exclude_rows (keeps target rows free of ghost penalty)
        ex_rows = [3, 6]
        GQ_gx = zeros(ComplexF64, nu, nr)
        f0_gx = complementary_ghost_penalty_and_grad!(GQ_gx, Q, e_u, wlo, whi, guard_eV, 2.3; exclude_rows=ex_rows)
        fp_gx = complementary_ghost_penalty_and_grad!(nothing, Q .+ eps_fd .* dQ, e_u, wlo, whi, guard_eV, 2.3; exclude_rows=ex_rows)
        fm_gx = complementary_ghost_penalty_and_grad!(nothing, Q .- eps_fd .* dQ, e_u, wlo, whi, guard_eV, 2.3; exclude_rows=ex_rows)
        df_fd_gx = (fp_gx - fm_gx) / (2 * eps_fd)
        df_an_gx = real(dot(GQ_gx, dQ))
        @test all(iszero, GQ_gx[ex_rows, :])
        @test abs(df_fd_gx - df_an_gx) / max(abs(df_an_gx), 1e-12) < 1e-6

        # 5d. Spectral coverage penalty gradient (both deficit delta<0 and excess delta>0)
        nb_c, nw_c = 12, 5
        E_c = [-1.1, -0.7, -0.4, -0.2, -0.05, 0.04, 0.16, 0.22, 0.38, 0.65, 1.0, 1.5]
        U_c = Matrix(qr(randn(rng, ComplexF64, nb_c, nw_c)).Q)
        dU_c = randn(rng, ComplexF64, nb_c, nw_c)
        dU_c ./= norm(dU_c)
        for (n_tgt, cm, cs) in ((5.0, 4.0, 4.0), (0.5, 4.0, 4.0))
            GU_c = zeros(ComplexF64, nb_c, nw_c)
            f0_c = spectral_coverage_penalty_and_grad!(GU_c, U_c, E_c, -0.25, 0.25, n_tgt, 0.03, cm, cs)
            @test f0_c > 0.0
            fp_c = spectral_coverage_penalty_and_grad!(nothing, U_c .+ eps_fd .* dU_c, E_c, -0.25, 0.25, n_tgt, 0.03, cm, cs)
            fm_c = spectral_coverage_penalty_and_grad!(nothing, U_c .- eps_fd .* dU_c, E_c, -0.25, 0.25, n_tgt, 0.03, cm, cs)
            df_fd_c = (fp_c - fm_c) / (2 * eps_fd)
            df_an_c = real(dot(GU_c, dU_c))
            @test abs(df_fd_c - df_an_c) / max(abs(df_an_c), 1e-12) < 1e-6
        end

        # 5e. Fermi-level target weighting emphasizes near-Ef states
        wt_f = fermi_target_weights([-0.6, -0.02, 0.01, 0.5], [1, 2, 3, 4], 0.0; alpha=1.5, sigma_eV=0.15)
        @test wt_f[2] > wt_f[1] && wt_f[3] > wt_f[4]
        @test wt_f[2] > 2.4 && wt_f[1] < 1.05
    end
end
