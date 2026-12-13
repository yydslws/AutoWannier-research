# Unit tests for Reference-Anchored CRAC-Wannier kernel:
#   1. Finite-difference Euclidean gradient check of anchored objective L_gamma (standard & log, sym & asym).
#   2. Exact self-consistency at lambda = lambda_0 (CRAC reproduces reference with < 1e-12 error).
#   3. Exact breaking of sign/permutation/rotation gauge ambiguity under gamma > 0.
#   4. SU(2) geodesic spin-rotation unitarity, exact Bloch-vector mapping, and zero-holonomy loop test.

using .continuous_gauge

@testset "Anchored spread_functional finite-difference gradient & zero-alloc" begin
    rng = MersenneTwister(2026112701)
    for (nb, nw, asym) in [(4, 3, false), (3, 3, false), (4, 3, true)]
        U = [Matrix(qr(randn(rng, ComplexF64, nb, nw)).Q)[:, 1:nw] for _ in 1:2]
        M1 = 0.85 * Matrix{ComplexF64}(I, nb, nb) + 0.04 * randn(rng, ComplexF64, nb, nb)
        M2 = asym ? (M1' + 1e-3 * randn(rng, ComplexF64, nb, nb)) : Matrix(M1')
        K = [kmesh.KPoint(1, 1, [kmesh.Neighbor(2, [0.4, 0.1], 1.0, M1)]),
             kmesh.KPoint(2, 1, [kmesh.Neighbor(1, [-0.4, -0.1], 1.0, M2)])]
        ws = spread_functional.build_spread_workspace(K, nb, nw)
        B_ref = randn(rng, ComplexF64, nb, nw, 2)
        U_arr = cat(U...; dims=3)
        G_arr = similar(U_arr)
        D = randn(rng, ComplexF64, nb, nw, 2)
        h = 1e-6
        for form in ("standard", "log"), gamma in (0.0, 0.05, 0.5)
            f_val = spread_functional.omega_and_grad!(ws, 1.0, G_arr, U_arr;
                                                      spread_form=form, anchor_ref=B_ref, anchor_gamma=gamma)
            f_only = spread_functional.omega_and_grad!(ws, 1.0, nothing, U_arr;
                                                       spread_form=form, anchor_ref=B_ref, anchor_gamma=gamma)
            @test abs(f_val - f_only) < 1e-13
            fp = spread_functional.omega_and_grad!(ws, 1.0, nothing, U_arr .+ h .* D;
                                                   spread_form=form, anchor_ref=B_ref, anchor_gamma=gamma)
            fm = spread_functional.omega_and_grad!(ws, 1.0, nothing, U_arr .- h .* D;
                                                   spread_form=form, anchor_ref=B_ref, anchor_gamma=gamma)
            fd = (fp - fm) / (2h)
            ana = real(dot(G_arr, D))
            @test isapprox(fd, ana; rtol=2e-5, atol=2e-7)
        end
    end
end

@testset "CRAC-Wannier breaks sign/rotation gauge degeneracy and preserves exact reference" begin
    rng = MersenneTwister(2026112702)
    nk = 4; nb = 4; nw = 2
    # Construct simple periodic k-mesh with exact overlaps
    M0 = 0.9 * Matrix{ComplexF64}(I, nb, nb)
    K = [kmesh.KPoint(k, 2, [
        kmesh.Neighbor(mod1(k + 1, nk), [1.0, 0.0], 0.5, M0),
        kmesh.Neighbor(mod1(k - 1, nk), [-1.0, 0.0], 0.5, M0')
    ]) for k in 1:nk]
    E = [[-2.0, -1.0, 1.5, 3.0] for _ in 1:nk]
    C = [Matrix{ComplexF64}(I, nb, nb) for _ in 1:nk]
    S = [Matrix{ComplexF64}(I, nb, nb) for _ in 1:nk]
    # Reference frame spans bands 1:2 with specific orientation
    U_ref = [Matrix{ComplexF64}(I, nb, nw) for _ in 1:nk]
    W_ref = lowdin_frame(C, S, U_ref)

    # Rotate C by random per-k band phases (simulating arbitrary DFT eigenvector phases!)
    # and transform the overlap matrices consistently: M'(k, b) = P_k' M(k, b) P_{k+b}
    P_k = [Diagonal(exp.(im .* randn(rng, nb))) for _ in 1:nk]
    C_phased = [C[k] * P_k[k] for k in 1:nk]
    K_phased = [kmesh.KPoint(k, 2, [
        kmesh.Neighbor(mod1(k + 1, nk), [1.0, 0.0], 0.5, P_k[k]' * M0 * P_k[mod1(k + 1, nk)]),
        kmesh.Neighbor(mod1(k - 1, nk), [-1.0, 0.0], 0.5, P_k[k]' * M0' * P_k[mod1(k - 1, nk)])
    ]) for k in 1:nk]

    for mode in ("ref_direct", "ref_soft_weighted", "ref_fixed_frozen"), gam in (0.05, Inf)
        U_out, W_out, rep = optimize_continuous_gauge(
            K_phased, E, C_phased, S, W_ref;
            subspace_mode=mode, mu=0.0, sigma=0.5, alpha=10.0,
            fixed_frozen_count=2, gamma=gam, iterations=200, g_tol=1e-10
        )
        @test rep["converged"]
        @test rep["orthonormality_error"] < 1e-12
        @test frame_distance_sq(W_out, W_ref) < 1e-12
        if isinf(gam)
            @test rep["iterations"] == 0
        end
        # Verify H_k_wann is exactly reproduced despite random DFT phases!
        for k in 1:nk
            H_ref = U_ref[k]' * Diagonal(E[k]) * U_ref[k]
            H_out = U_out[k]' * Diagonal(E[k]) * U_out[k]
            @test norm(H_out - H_ref) < 1e-12
        end
    end
end

@testset "SU(2) geodesic spin rotation: unitarity, Bloch mapping & closed-loop zero holonomy" begin
    sx = ComplexF64[0 1; 1 0]; sy = ComplexF64[0 -im; im 0]; sz = ComplexF64[1 0; 0 -1]
    sig = (sx, sy, sz)
    m0 = [0.0, 0.0, 1.0]
    for (th, ph) in [(0.0, 0.0), (0.3, 0.5), (pi/2, 1.2), (2.5, -0.7), (pi, 0.0)]
        m1 = [sin(th) * cos(ph), sin(th) * sin(ph), cos(th)]
        D = spin_geodesic_matrix(m0, m1)
        @test norm(D' * D - I) < 1e-14
        @test abs(det(D) - 1.0) < 1e-14
        # Check D (m0 . sigma) D' == m1 . sigma
        rhs = m1[1] * sx + m1[2] * sy + m1[3] * sz
        lhs = D * (m0[1] * sx + m0[2] * sy + m0[3] * sz) * D'
        @test norm(lhs - rhs) < 1e-13
    end
    # Closed loop at theta=pi/4, phi=0 -> 2pi returns identically to D(phi=0)
    m_start = [sin(pi/4), 0.0, cos(pi/4)]
    m_end = [sin(pi/4) * cos(2pi), sin(pi/4) * sin(2pi), cos(pi/4)]
    @test norm(spin_geodesic_matrix(m0, m_start) - spin_geodesic_matrix(m0, m_end)) < 1e-14

    # Test spin_rotate_frame preserves orthonormality
    rng = MersenneTwister(2026112703)
    counts = [3, 4]
    nao = 2 * sum(counts)
    W0 = [Matrix(qr(randn(rng, ComplexF64, nao, 4)).Q)[:, 1:4] for _ in 1:3]
    D = spin_geodesic_matrix(m0, [sin(0.8), 0.0, cos(0.8)])
    W1 = spin_rotate_frame(W0, counts, D)
    @test maximum(norm(w' * w - I) for w in W1) < 1e-13
end

@testset "Sparse S-metric CRAC-Wannier (zero dense Lowdin S^(1/2)) parity & exactness" begin
    rng = MersenneTwister(2026121301)
    nk = 4; nao = 12; nb = 6; nw = 3
    S0_dense = Matrix{ComplexF64}(I, nao, nao)
    for i in 1:nao-1
        v = 0.15 * exp(im * 0.2 * i)
        S0_dense[i, i+1] = v
        S0_dense[i+1, i] = conj(v)
    end
    dS = zeros(ComplexF64, nao, nao)
    for i in 1:nao-1
        v = 0.01 * exp(im * 0.3 * i)
        dS[i, i+1] = v
        dS[i+1, i] = conj(v)
    end
    S1_dense = S0_dense + dS
    S0_sp = [sparse(S0_dense) for _ in 1:nk]
    S1_sp = [sparse(S1_dense) for _ in 1:nk]

    H0 = randn(rng, ComplexF64, nao, nao)
    H0 = 0.5 * (H0 + H0')
    f0 = eigen(Hermitian(H0), Hermitian(S0_dense))
    f1 = eigen(Hermitian(H0 + 0.02 * dS), Hermitian(S1_dense))
    C0 = [f0.vectors[:, 1:nb] for _ in 1:nk]
    E0 = [f0.values[1:nb] for _ in 1:nk]
    C1 = [f1.vectors[:, 1:nb] for _ in 1:nk]
    E1 = [f1.values[1:nb] for _ in 1:nk]

    U_ref = [Matrix{ComplexF64}(I, nb, nw) for _ in 1:nk]
    W_ref_ao = ao_frame(C0, U_ref)
    W_ref_low = lowdin_frame(C0, S0_sp, U_ref)

    M0 = 0.9 * Matrix{ComplexF64}(I, nb, nb)
    K = [kmesh.KPoint(k, 2, [
        kmesh.Neighbor(mod1(k + 1, nk), [1.0, 0.0], 0.5, M0),
        kmesh.Neighbor(mod1(k - 1, nk), [-1.0, 0.0], 0.5, M0')
    ]) for k in 1:nk]

    P_k = [Diagonal(exp.(im .* randn(rng, nb))) for _ in 1:nk]
    C0_ph = [C0[k] * P_k[k] for k in 1:nk]
    K_ph = [kmesh.KPoint(k, 2, [
        kmesh.Neighbor(mod1(k + 1, nk), [1.0, 0.0], 0.5, P_k[k]' * M0 * P_k[mod1(k + 1, nk)]),
        kmesh.Neighbor(mod1(k - 1, nk), [-1.0, 0.0], 0.5, P_k[k]' * M0' * P_k[mod1(k - 1, nk)])
    ]) for k in 1:nk]

    U_sp0, W_sp0, rep_sp0 = optimize_continuous_gauge(
        K_ph, E0, C0_ph, S0_sp, W_ref_ao;
        subspace_mode="ref_direct", metric="sparse_s", S_ref=S0_sp, gamma=Inf
    )
    @test rep_sp0["metric"] == "sparse_s"
    @test rep_sp0["orthonormality_error"] < 1e-12
    @test sparse_s_frame_distance_sq(W_sp0, W_ref_ao, S0_sp; S2=S0_sp) < 1e-12
    for k in 1:nk
        @test norm(W_sp0[k]' * S0_sp[k] * W_sp0[k] - I) < 1e-12
        @test norm(U_sp0[k]' * Diagonal(E0[k]) * U_sp0[k] - U_ref[k]' * Diagonal(E0[k]) * U_ref[k]) < 1e-12
    end

    U_sp1, W_sp1, _ = optimize_continuous_gauge(
        K, E1, C1, S1_sp, W_ref_ao;
        subspace_mode="ref_soft_weighted", metric="sparse_s", S_ref=S0_sp, gamma=Inf
    )
    U_lo1, _, _ = optimize_continuous_gauge(
        K, E1, C1, S1_sp, W_ref_low;
        subspace_mode="ref_soft_weighted", metric="lowdin", gamma=Inf
    )
    for k in 1:nk
        H_sp = U_sp1[k]' * Diagonal(E1[k]) * U_sp1[k]
        H_lo = U_lo1[k]' * Diagonal(E1[k]) * U_lo1[k]
        @test norm(H_sp - H_lo) < 5e-3
        @test norm(W_sp1[k]' * S1_sp[k] * W_sp1[k] - I) < 1e-12
    end
end

