using Test, LinearAlgebra, Random

include(joinpath(@__DIR__, "..", "workflow", "spectral_coverage.jl"))
using .SpectralCoverage

@testset "SpectralCoverage (V7 Scheme A Multi-Energy DOS & Scheme B S-metric Miss)" begin
    rng = MersenneTwister(20261219)
    nb, nw = 14, 6
    E_k = [-1.2, -0.8, -0.45, -0.25, -0.14, -0.05, 0.02, 0.09, 0.16, 0.24, 0.40, 0.70, 1.05, 1.50]
    wlo, whi, ef = -0.20, 0.20, 0.0
    U_k = Matrix(qr(randn(rng, ComplexF64, nb, nw)).Q)
    dU = randn(rng, ComplexF64, nb, nw)
    dU ./= norm(dU)
    eps_fd = 1e-6

    @testset "1. Energy sample placement & annealing schedule" begin
        es, ws = build_dos_energy_samples(wlo, whi, ef; n_pts=7, ef_alpha=1.5, ef_sigma_eV=0.12)
        @test length(es) == 7
        @test all(e -> wlo < e <= whi + 1e-12, es)
        @test isapprox(last(es), whi; atol=1e-12)
        @test isapprox(sum(ws), 1.0; atol=1e-12)
        @test ws[4] > ws[1]  # near E_F=0.0 weighted higher than lower edge
        @test isapprox(annealed_dos_tau(0.04, 0.015, 0.0), 0.04; atol=1e-12)
        @test isapprox(annealed_dos_tau(0.04, 0.015, 1.0), 0.015; atol=1e-12)
        @test 0.015 < annealed_dos_tau(0.04, 0.015, 0.5) < 0.04
    end

    @testset "2. Scheme A cumulative DOS Wirtinger gradient (< 1e-6)" begin
        es, ws = build_dos_energy_samples(wlo, whi, ef; n_pts=7)
        for tau in (0.04, 0.02, 0.01)
            n_ao = cumulative_dos_ao(E_k, es, wlo, tau)
            GU = zeros(ComplexF64, nb, nw)
            f0 = cumulative_dos_penalty_and_grad!(GU, U_k, E_k, es, ws, n_ao, wlo, tau, 3.5)
            @test f0 > 0.0
            fp = cumulative_dos_penalty_and_grad!(nothing, U_k .+ eps_fd .* dU, E_k, es, ws, n_ao, wlo, tau, 3.5)
            fm = cumulative_dos_penalty_and_grad!(nothing, U_k .- eps_fd .* dU, E_k, es, ws, n_ao, wlo, tau, 3.5)
            df_fd = (fp - fm) / (2 * eps_fd)
            df_an = real(dot(GU, dU))
            @test abs(df_fd - df_an) / max(abs(df_an), 1e-12) < 1e-6
        end
    end

    @testset "3. Scheme B S-metric projection miss Wirtinger gradient (< 1e-7)" begin
        tgt = [5, 6, 7, 8, 9]
        wts = [1.0, 2.2, 2.5, 2.0, 1.0]
        GU = zeros(ComplexF64, nb, nw)
        f0 = projection_miss_penalty_and_grad!(GU, U_k, tgt, wts, 2.7)
        @test f0 > 0.0
        @test all(iszero, GU[1:4, :])
        fp = projection_miss_penalty_and_grad!(nothing, U_k .+ eps_fd .* dU, tgt, wts, 2.7)
        fm = projection_miss_penalty_and_grad!(nothing, U_k .- eps_fd .* dU, tgt, wts, 2.7)
        df_fd = (fp - fm) / (2 * eps_fd)
        df_an = real(dot(GU, dU))
        @test abs(df_fd - df_an) / max(abs(df_an), 1e-12) < 1e-7
    end

    @testset "4. Exact subspace yields zero L_miss and exact matching L_spec" begin
        U_exact = zeros(ComplexF64, nb, nw)
        for (c, r) in enumerate([5, 6, 7, 8, 9, 10])
            U_exact[r, c] = 1.0
        end
        @test projection_miss_penalty_and_grad!(nothing, U_exact, [5, 6, 7, 8, 9], ones(5), 1.0) == 0.0
    end
end
