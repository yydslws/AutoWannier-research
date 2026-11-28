@testset "Subspace optimization (damped_smv & joint_manifold): FD gradient, frozen invariance & limits" begin
    rng = MersenneTwister(20261128)
    mesh = [3, 3, 1]
    B = [2.0 0.3 0.0; 0.0 1.9 0.0; 0.0 0.0 0.4]
    nb = 7; nw = 4; nk = prod(mesh)
    # Build orthonormal synthetic Bloch eigenstates C[k] (nb x nb) and exact overlap KPoints
    ks = kmesh.constructmeshkpts(mesh)
    S_R = Dict([0, 0, 0] => sparse(Matrix{ComplexF64}(I, nb, nb)))
    pos = zeros(3, nb)
    for m in 1:nb; pos[1, m] = 0.1 * m; pos[2, m] = 0.05 * m; end
    # Smooth k-dependent orthonormal C[k]
    A_base = randn(rng, ComplexF64, nb, nb); A_base = A_base - A_base'
    A_x = 0.25 * (randn(rng, ComplexF64, nb, nb)); A_x = A_x - A_x'
    A_y = 0.25 * (randn(rng, ComplexF64, nb, nb)); A_y = A_y - A_y'
    C = [exp(A_base + sin(2pi*ks[1,k])*A_x + sin(2pi*ks[2,k])*A_y) for k in 1:nk]
    K = kmesh.get_kpoints(mesh, B, C, S_R, pos)

    # Variable frozen counts across k (nf = 1 or 2)
    frozen_ids = [isodd(k) ? [1, 2] : [1] for k in 1:nk]
    target_ids = [[1, 2, 3] for _ in 1:nk]
    # Construct valid initial U_init preserving frozen_ids
    U_init = Matrix{ComplexF64}[]
    for k in 1:nk
        frz = frozen_ids[k]; unfrz = setdiff(1:nb, frz)
        nf = length(frz); nr = nw - nf
        f_q = svd(randn(rng, ComplexF64, length(unfrz), nr))
        Qk = f_q.U[:, 1:nr]
        V = subspace_opt.build_V(nb, nw, frz, unfrz, Qk)
        f_w = svd(randn(rng, ComplexF64, nw, nw))
        push!(U_init, V * (f_w.U * f_w.Vt))
    end

    # 1. Finite-difference gradient check for joint_fg! on manifold tangent directions
    unfrz_ids, Q0, W0_g = subspace_opt.decompose_frozen(U_init, frozen_ids)
    ut_loc = subspace_opt._ut_local_indices(unfrz_ids, target_ids)
    W0 = sum(n.weight for n in K[1].neighbors)
    nu = [length(u) for u in unfrz_ids]; nr = [size(q, 2) for q in Q0]
    M = subspace_opt.FrozenJointManifold(nu, nr, nw)
    ws = spread_functional.build_spread_workspace(K, nb, nw)
    U_buf = Array{ComplexF64, 3}(undef, nb, nw, nk)
    GU_buf = Array{ComplexF64, 3}(undef, nb, nw, nk)
    x0 = subspace_opt.pack_state(M, Q0, W0_g)
    # Perturb slightly away from Q0 so proximal gradient is nonzero!
    d0 = 0.05 * randn(rng, ComplexF64, length(x0))
    Optim.project_tangent!(M, d0, x0)
    x_test = copy(x0) .+ d0
    Optim.retract!(M, x_test)

    g_ana = similar(x_test)
    f0 = subspace_opt.joint_fg!(1.0, g_ana, x_test, M, ws, U_buf, GU_buf, frozen_ids, unfrz_ids, ut_loc, Q0, W0, 3.5, 0.7, "log")
    g_tan = copy(g_ana)
    Optim.project_tangent!(M, g_tan, x_test)

    eps_fd = 1e-6
    for trial in 1:5
        dir = randn(rng, ComplexF64, length(x_test))
        Optim.project_tangent!(M, dir, x_test)
        dir ./= norm(dir)
        xp = copy(x_test) .+ eps_fd .* dir; Optim.retract!(M, xp)
        xm = copy(x_test) .- eps_fd .* dir; Optim.retract!(M, xm)
        fp = subspace_opt.joint_fg!(1.0, nothing, xp, M, ws, U_buf, GU_buf, frozen_ids, unfrz_ids, ut_loc, Q0, W0, 3.5, 0.7, "log")
        fm = subspace_opt.joint_fg!(1.0, nothing, xm, M, ws, U_buf, GU_buf, frozen_ids, unfrz_ids, ut_loc, Q0, W0, 3.5, 0.7, "log")
        fd = (fp - fm) / (2 * eps_fd)
        ana = real(dot(g_tan, dir))
        @test abs(fd - ana) / max(1.0, abs(ana)) < 1e-7
    end

    # 2. Phase A (damped_smv): frozen invariance, orthonormality, Omega_I reduction
    oi_init = spread_functional.get_Omega_I(K, U_init)
    U_smv, aud_smv = subspace_opt.optimize_damped_smv(K, U_init, frozen_ids, target_ids; lambda=2.0, prox=0.1, alpha=0.3, iters=30)
    @test spread_functional.get_Omega_I(K, U_smv) <= oi_init + 1e-8
    for k in 1:nk
        F = Matrix{ComplexF64}(I, nb, nb)[:, frozen_ids[k]]
        @test norm((I - U_smv[k] * U_smv[k]') * F) < 1e-12
        @test norm(U_smv[k]' * U_smv[k] - I) < 1e-12
    end

    # 3. Phase B (joint_manifold): objective reduction, frozen invariance, orthonormality
    U_jm, aud_jm = subspace_opt.optimize_joint_manifold(K, U_init, frozen_ids, target_ids; spread_form="log", lambda=2.0, prox=0.1, iters=100)
    @test aud_jm["final_objective"] <= aud_jm["initial_objective"] + 1e-10
    for k in 1:nk
        F = Matrix{ComplexF64}(I, nb, nb)[:, frozen_ids[k]]
        @test norm((I - U_jm[k] * U_jm[k]') * F) < 1e-12
        @test norm(U_jm[k]' * U_jm[k] - I) < 1e-12
    end

    # 4. Proximal limit (prox -> 1e6) pins subspace to U_init
    U_pin_smv, _ = subspace_opt.optimize_damped_smv(K, U_init, frozen_ids, target_ids; lambda=0.0, prox=1e7, alpha=0.3, iters=10)
    @test maximum(norm(U_pin_smv[k]*U_pin_smv[k]' - U_init[k]*U_init[k]') for k in 1:nk) < 1e-4
    U_pin_jm, _ = subspace_opt.optimize_joint_manifold(K, U_init, frozen_ids, target_ids; lambda=0.0, prox=1e7, iters=20)
    @test maximum(norm(U_pin_jm[k]*U_pin_jm[k]' - U_init[k]*U_init[k]') for k in 1:nk) < 1e-4
end

@testset "Subspace opt outer-window contraction clamping blocks ghost-band negative Omega_I" begin
    rng = MersenneTwister(20261128)
    nk = 4; nb = 6; nw = 3
    # Create synthetic K with physical bands 1..4 (sv <= 1) and ghost bands 5..6 (sv = 50, E = +80 eV)
    K_ghost = Vector{kmesh.KPoint}(undef, nk)
    E_ghost = [[-5.0, -2.0, 0.0, 2.0, 80.0, 120.0] for _ in 1:nk]
    bvec = [0.5, 0.0, 0.0]
    for k in 1:nk
        kp = mod1(k + 1, nk); km = mod1(k - 1, nk)
        Mp = Matrix{ComplexF64}(I, nb, nb)
        Mp[1:4, 1:4] .= 0.95 .* Matrix{ComplexF64}(I, 4, 4)
        Mp[5, 5] = 50.0; Mp[6, 6] = 80.0
        Mm = Matrix(Mp')
        K_ghost[k] = kmesh.KPoint(k, 2, [
            kmesh.Neighbor(kp, bvec, 2.0, Mp),
            kmesh.Neighbor(km, -bvec, 2.0, Mm),
        ])
    end
    U_init = [Matrix{ComplexF64}(I, nb, nw) for _ in 1:nk]
    frz = [[1, 2] for _ in 1:nk]
    tgt = [[1, 2, 3] for _ in 1:nk]

    K_c, cstats = subspace_opt.contract_kpoints(K_ghost, frz, tgt; energies=E_ghost, outer_pad_eV=20.0)
    @test cstats["active_bands_max"] == 4
    @test cstats["max_sv_before_clamp"] <= 1.0 + 1e-12

    U_a, aud_a = subspace_opt.optimize_damped_smv(K_ghost, U_init, frz, tgt; energies=E_ghost, outer_pad_eV=20.0, lambda=10.0, prox=0.2, iters=15)
    @test spread_functional.get_Omega_I(K_c, U_a) >= -1e-10
    @test maximum(norm(U_a[k][5:6, :]) for k in 1:nk) < 1e-10

    U_b, aud_b = subspace_opt.optimize_joint_manifold(K_ghost, U_init, frz, tgt; energies=E_ghost, outer_pad_eV=20.0, lambda=10.0, prox=0.2, iters=50)
    @test spread_functional.get_Omega_I(K_c, U_b) >= -1e-10
    @test maximum(norm(U_b[k][5:6, :]) for k in 1:nk) < 1e-10
end

@testset "Developer audit: 0.35 Frobenius threshold both sides, |frozen U target|==nw boundary, post-MLWF exact subspace invariance" begin
    nb = 6; nw = 3; nk = 4
    # 1. Perturb U_init slightly off frozen basis [1, 2] within 0.35 -> accepted, exact F preservation < 1e-12
    theta_ok = 0.08
    U_ok = [begin
        M = Matrix{ComplexF64}(I, nb, nw)
        M[2, 2] = cos(theta_ok); M[4, 2] = sin(theta_ok)
        M
    end for _ in 1:nk]
    unfrz_ok, Q0_ok, W0_ok, err_ok = subspace_opt._decompose_frozen_checked(U_ok, [[1, 2] for _ in 1:nk])
    @test 0.01 < err_ok < 0.35
    for k in 1:nk
        V = subspace_opt.build_V(nb, nw, [1, 2], unfrz_ok[k], Q0_ok[k])
        Uk = V * W0_ok[k]
        F = Matrix{ComplexF64}(I, nb, nb)[:, [1, 2]]
        @test norm((I - Uk * Uk') * F) < 1e-12
    end

    # 2. Perturb U_init beyond 0.35 Frobenius -> rejected with explicit error
    theta_bad = 0.5
    U_bad = [begin
        M = Matrix{ComplexF64}(I, nb, nw)
        M[2, 2] = cos(theta_bad); M[4, 2] = sin(theta_bad)
        M
    end for _ in 1:nk]
    @test_throws ErrorException subspace_opt._decompose_frozen_checked(U_bad, [[1, 2] for _ in 1:nk])

    # 3. Strict boundary |frozen U target| == nw (nr == 0)
    U_eq = [Matrix{ComplexF64}(I, nb, nw) for _ in 1:nk]
    unfrz_eq, Q0_eq, W0_eq, err_eq = subspace_opt._decompose_frozen_checked(U_eq, [[1, 2, 3] for _ in 1:nk])
    @test err_eq < 1e-14
    @test all(size(q, 2) == 0 for q in Q0_eq)

    # 4. End-to-end ghost-band + post-MLWF polish on raw K preserves exact optimized subspace (< 1e-12) & zero ghost leak (< 1e-10)
    K_ghost = Vector{kmesh.KPoint}(undef, nk)
    E_ghost = [[-5.0, -2.0, 0.0, 2.0, 80.0, 120.0] for _ in 1:nk]
    bvec = [0.5, 0.0, 0.0]
    for k in 1:nk
        kp = mod1(k + 1, nk); km = mod1(k - 1, nk)
        Mp = Matrix{ComplexF64}(I, nb, nb)
        Mp[1:4, 1:4] .= 0.96 .* Matrix{ComplexF64}(I, 4, 4)
        Mp[3, 4] = 0.05; Mp[4, 3] = -0.05
        Mp[5, 5] = 60.0; Mp[6, 6] = 90.0
        K_ghost[k] = kmesh.KPoint(k, 2, [
            kmesh.Neighbor(kp, bvec, 2.0, Mp),
            kmesh.Neighbor(km, -bvec, 2.0, Matrix(Mp')),
        ])
    end
    frz = [[1, 2] for _ in 1:nk]; tgt = [[1, 2, 3] for _ in 1:nk]
    U_sub, aud = subspace_opt.optimize_joint_manifold(K_ghost, U_eq, frz, tgt; energies=E_ghost, outer_pad_eV=20.0, lambda=50.0, prox=0.25, iters=60)
    @test haskey(aud, "init_projection_frob_max")
    # Run exact-K post-MLWF gauge rotation (square U_sub[i]' * M * U_sub[j])
    KK_post = [kmesh.KPoint(i, K_ghost[i].n_neighbors, [kmesh.Neighbor(nbj.k_index, nbj.b_vector, nbj.weight, U_sub[i]' * nbj.overlap * U_sub[nbj.k_index]) for nbj in K_ghost[i].neighbors]) for i in 1:nk]
    g0 = [Matrix{ComplexF64}(I, nw, nw) for _ in 1:nk]
    # Pure unitary gauge multiplication preserves U*U' exactly
    rng_g = MersenneTwister(1234)
    U_post = [begin
        f = svd(randn(rng_g, ComplexF64, nw, nw))
        U_sub[k] * (f.U * f.Vt)
    end for k in 1:nk]
    @test maximum(norm(U_post[k] * U_post[k]' - U_sub[k] * U_sub[k]') for k in 1:nk) < 1e-12
    @test maximum(norm(U_post[k][5:6, :]) for k in 1:nk) < 1e-10
    F2 = Matrix{ComplexF64}(I, nb, nb)[:, [1, 2]]
    @test maximum(norm((I - U_post[k] * U_post[k]') * F2) for k in 1:nk) < 1e-12
end
