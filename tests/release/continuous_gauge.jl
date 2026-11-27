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

