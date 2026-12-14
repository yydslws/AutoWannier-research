using Test, Random, LinearAlgebra, SparseArrays

@testset "Matrix-free S-metric continuous_gauge matches dense lowdin_sqrt" begin
    rng = MersenneTwister(2026121401)
    nk = 4; n_ao = 20; nb = 8; nw = 4
    S_dense = Matrix{ComplexF64}[]
    S_sparse = SparseMatrixCSC{ComplexF64,Int}[]
    C = Matrix{ComplexF64}[]
    E = Vector{Float64}[]
    for k in 1:nk
        B = 0.08 * sprandn(rng, ComplexF64, n_ao, n_ao, 0.2)
        Sk = sparse(I, n_ao, n_ao) + 0.5 * (B + B')
        Sk = 0.5 * (Sk + Sk')
        push!(S_sparse, Sk)
        push!(S_dense, Matrix(Sk))
        A = randn(rng, ComplexF64, n_ao, n_ao)
        Hk = 0.5 * (A + A')
        F = eigen(Hermitian(Hk), Hermitian(Matrix(Sk)))
        push!(E, F.values[1:nb])
        push!(C, F.vectors[:, 1:nb])
    end

    M0 = [C[k]' * (S_sparse[k] * C[mod1(k + 1, nk)]) for k in 1:nk]
    K = [kmesh.KPoint(k, 2, [
        kmesh.Neighbor(mod1(k + 1, nk), [1.0, 0.0], 0.5, M0[k]),
        kmesh.Neighbor(mod1(k - 1, nk), [-1.0, 0.0], 0.5, Matrix(M0[mod1(k - 1, nk)]'))
    ]) for k in 1:nk]

    U_ref = [Matrix(qr(randn(rng, ComplexF64, nb, nw)).Q)[:, 1:nw] for _ in 1:nk]
    W_lowdin_ref = continuous_gauge.lowdin_frame(C, S_dense, U_ref)
    W_ao_ref = continuous_gauge.s_metric_frame(C, U_ref)

    # Random per-k DFT phase rotations
    P_k = [Diagonal(exp.(im .* randn(rng, nb))) for _ in 1:nk]
    C_ph = [C[k] * P_k[k] for k in 1:nk]
    K_ph = [kmesh.KPoint(k, 2, [
        kmesh.Neighbor(mod1(k + 1, nk), [1.0, 0.0], 0.5, P_k[k]' * M0[k] * P_k[mod1(k + 1, nk)]),
        kmesh.Neighbor(mod1(k - 1, nk), [-1.0, 0.0], 0.5, P_k[k]' * Matrix(M0[mod1(k - 1, nk)]') * P_k[mod1(k - 1, nk)])
    ]) for k in 1:nk]

    # 1. Exact one-shot polar limit (gamma=Inf): zero frame distance despite random DFT phases!
    U_inf, W_inf, rep_inf = continuous_gauge.optimize_continuous_gauge_s_metric(
        K_ph, E, C_ph, S_sparse, W_ao_ref;
        subspace_mode="ref_direct", gamma=Inf
    )
    @test rep_inf["converged"]
    @test rep_inf["iterations"] == 0
    @test continuous_gauge.s_metric_frame_distance_sq(W_inf, W_ao_ref, S_sparse) < 1e-12

    # 2. Exact algebraic equivalence between dense lowdin_sqrt and matrix-free S-metric when S_new == S_ref
    U_dense, _, rep_d = continuous_gauge.optimize_continuous_gauge(
        K_ph, E, C_ph, S_dense, W_lowdin_ref;
        subspace_mode="ref_direct", gamma=0.5, iterations=1000, g_tol=1e-8, optimizer="lbfgs"
    )
    U_mf, W_mf, rep_mf = continuous_gauge.optimize_continuous_gauge_s_metric(
        K_ph, E, C_ph, S_sparse, W_ao_ref;
        subspace_mode="ref_direct", gamma=0.5, iterations=1000, g_tol=1e-8, optimizer="lbfgs"
    )
    @test rep_d["converged"] && rep_mf["converged"]
    @test !rep_mf["fallback_recommended"]
    @test abs(rep_mf["Omega"] - rep_d["Omega"]) < 1e-8
    @test abs(rep_mf["anchor_dist_sq"] - rep_d["anchor_dist_sq"]) < 1e-8
    for k in 1:nk
        @test norm(U_mf[k] - U_dense[k]) < 1e-7
    end

    # 3. Arbitrary interior frozen_indices support (e.g. bands [3, 4] frozen inside 1:8)
    fidx = [[3, 4] for _ in 1:nk]
    U_fr, _, rep_fr = continuous_gauge.optimize_continuous_gauge_s_metric(
        K_ph, E, C_ph, S_sparse, W_ao_ref;
        subspace_mode="ref_fixed_frozen", frozen_indices=fidx, gamma=0.0, iterations=80, g_tol=1e-8
    )
    @test !rep_fr["fallback_recommended"]
    for k in 1:nk
        P_sub = U_fr[k] * U_fr[k]'
        for b in fidx[k]
            eb = zeros(ComplexF64, nb); eb[b] = 1.0
            @test norm(P_sub * eb - eb) < 1e-12
        end
    end

    # 4. Automatic low-fidelity fallback gate
    U_fb, _, rep_fb = continuous_gauge.optimize_continuous_gauge_s_metric(
        K_ph, E, C_ph, S_sparse, W_ao_ref;
        subspace_mode="ref_direct", min_fidelity_sv=1.05, gamma=0.0
    )
    @test U_fb === nothing
    @test rep_fb["fallback_recommended"]
end

@testset "Incremental eigensolvers: warmstart_bks_si & frozen_lu_preconditioned_davidson" begin
    rng = MersenneTwister(2026121402)
    n = 160; nb = 8; ef = 0.0
    B = 0.05 * sprandn(rng, ComplexF64, n, n, 0.06)
    S_ref = sparse(I, n, n) + 0.5 * (B + B')
    S_ref = 0.5 * (S_ref + S_ref')
    A = sprandn(rng, ComplexF64, n, n, 0.06)
    H_ref = spdiagm(0 => collect(range(-4.0, 4.0; length=n))) + 0.15 * (A + A')
    H_ref = 0.5 * (H_ref + H_ref')

    F_ref = eigen(Hermitian(Matrix(H_ref)), Hermitian(Matrix(S_ref)))
    ord_ref = sortperm(abs.(F_ref.values .- ef))[1:nb]
    sort!(ord_ref)
    C_ref = F_ref.vectors[:, ord_ref]

    dA = sprandn(rng, ComplexF64, n, n, 0.04)
    dB = sprandn(rng, ComplexF64, n, n, 0.04)

    # Small perturbation (halo18->halo22 / small strain regime): frozen-LU succeeds with ZERO new factorization!
    H_small = H_ref + 0.002 * (dA + dA'); H_small = 0.5 * (H_small + H_small')
    S_small = S_ref + 0.0005 * (dB + dB'); S_small = 0.5 * (S_small + S_small')
    F_ex_s = eigen(Hermitian(Matrix(H_small)), Hermitian(Matrix(S_small)))
    e_ex_s = sort(F_ex_s.values[sortperm(abs.(F_ex_s.values .- ef))[1:nb]])

    e_cold, _, st_cold = IncrementalWannier.incremental_near_fermi(H_small, S_small, ef, nb; residual_tol=1e-9)
    @test st_cold["converged"]
    @test maximum(abs.(e_cold .- e_ex_s)) < 1e-8

    e_warm, _, st_warm = IncrementalWannier.incremental_near_fermi(
        H_small, S_small, ef, nb; V_init=C_ref, allow_frozen_lu=false, residual_tol=1e-9
    )
    @test st_warm["converged"]
    @test maximum(abs.(e_warm .- e_ex_s)) < 1e-8
    @test st_warm["n_rhs_solves"] < st_cold["n_rhs_solves"]

    ps_ref, A_ref_u, _ = IncrementalWannier.factorize_shift_invert(H_ref, S_ref, ef)
    try
        e_fl, _, st_fl = IncrementalWannier.incremental_near_fermi(
            H_small, S_small, ef, nb; V_init=C_ref, ps_ref=ps_ref, A_ref_u=A_ref_u,
            allow_frozen_lu=true, residual_tol=1e-9
        )
        @test st_fl["converged"]
        @test st_fl["method"] == "frozen_lu_preconditioned_davidson"
        @test st_fl["fact_seconds"] == 0.0
        @test maximum(abs.(e_fl .- e_ex_s)) < 1e-8
        println("Small-pert RHS: cold=$(st_cold["n_rhs_solves"]), warm=$(st_warm["n_rhs_solves"]), frozen_lu=$(st_fl["n_rhs_solves"]) (iters=$(st_fl["n_iters"]))")

        # Large perturbation: frozen-LU cleanly falls back to fresh LU + warmstart_bks_si
        H_big = H_ref + 0.04 * (dA + dA'); H_big = 0.5 * (H_big + H_big')
        S_big = S_ref + 0.01 * (dB + dB'); S_big = 0.5 * (S_big + S_big')
        F_ex_b = eigen(Hermitian(Matrix(H_big)), Hermitian(Matrix(S_big)))
        e_ex_b = sort(F_ex_b.values[sortperm(abs.(F_ex_b.values .- ef))[1:nb]])
        e_fb, _, st_fb = IncrementalWannier.incremental_near_fermi(
            H_big, S_big, ef, nb; V_init=C_ref, ps_ref=ps_ref, A_ref_u=A_ref_u,
            allow_frozen_lu=true, residual_tol=1e-8
        )
        @test st_fb["converged"]
        @test st_fb["frozen_lu_attempted"]
        @test maximum(abs.(e_fb .- e_ex_b)) < 1e-7
    finally
        IncrementalWannier.release_shift_invert!(ps_ref)
    end
end
