using Test, Random, LinearAlgebra, SparseArrays

@testset "Phase A2 IncrementalWannier: TRIM real mtype=-2, SymbolicPool, strict <=1e-8 residual" begin
    rng = MersenneTwister(2026121410)
    n = 120; nb = 6; ef = 0.0
    # Real symmetric (TRIM) sparse H, S
    Br = 0.04 * sprandn(rng, Float64, n, n, 0.08)
    Sr = sparse(I, n, n) + 0.5 * (Br + sparse(transpose(Br)))
    Sr = 0.5 * (Sr + sparse(transpose(Sr)))
    Ar = sprandn(rng, Float64, n, n, 0.08)
    Hr = spdiagm(0 => collect(range(-3.0, 3.0; length=n))) + 0.12 * (Ar + sparse(transpose(Ar)))
    Hr = 0.5 * (Hr + sparse(transpose(Hr)))

    # Complex Hermitian (non-TRIM) sparse H, S
    Bc = 0.04 * sprandn(rng, ComplexF64, n, n, 0.08)
    Sc = sparse(I, n, n) + 0.5 * (Bc + sparse(Bc'))
    Sc = 0.5 * (Sc + sparse(Sc'))
    Ac = sprandn(rng, ComplexF64, n, n, 0.08)
    Hc = spdiagm(0 => collect(range(-3.0, 3.0; length=n))) + 0.12 * (Ac + sparse(Ac'))
    Hc = 0.5 * (Hc + sparse(Hc'))

    pool = IncrementalWannier.IncrementalSymbolicPool()
    try
        # Pass ComplexF64-wrapped real symmetric matrices -> must auto-dispatch to REAL_SYM_INDEF (-2)!
        e1, c1, st1 = IncrementalWannier.incremental_near_fermi(
            SparseMatrixCSC{ComplexF64,Int}(Hr), SparseMatrixCSC{ComplexF64,Int}(Sr),
            ef, nb; residual_tol=1e-9, sym_pool=pool
        )
        @test st1["converged"]
        @test st1["is_real"] == true
        @test st1["mtype"] == -2
        @test st1["final_res"] <= 1e-9
        @test st1["reused_phase11"] == false

        # Perturbed real symmetric with same sparsity pattern -> reuses Phase-11 AND warm starts!
        Hr2 = Hr + 0.003 * (Hr - spdiagm(0 => diag(Hr)))
        Hr2 = 0.5 * (Hr2 + sparse(transpose(Hr2)))
        # Multiply V_init by arbitrary complex global phases to verify phase alignment before real cast
        V_ph = c1 * Diagonal(exp.(im .* randn(rng, nb)))
        e2, c2, st2 = IncrementalWannier.incremental_near_fermi(
            SparseMatrixCSC{ComplexF64,Int}(Hr2), SparseMatrixCSC{ComplexF64,Int}(Sr),
            ef, nb; V_init=V_ph, allow_frozen_lu=false, residual_tol=1e-9, sym_pool=pool
        )
        @test st2["converged"]
        @test st2["is_real"] == true
        @test st2["reused_phase11"] == true
        @test st2["final_res"] <= 1e-9
        # Verify exact eigenvalues against dense
        F_ex = eigen(Hermitian(Matrix(Hr2)), Hermitian(Matrix(Sr)))
        e_ex = sort(F_ex.values[sortperm(abs.(F_ex.values .- ef))[1:nb]])
        @test maximum(abs.(e2 .- e_ex)) < 1e-9

        # Non-TRIM complex Hermitian -> COMPLEX_HERM_INDEF (-4) + strict <= 1e-9
        ec1, cc1, stc1 = IncrementalWannier.incremental_near_fermi(
            Hc, Sc, ef, nb; residual_tol=1e-9, sym_pool=pool
        )
        @test stc1["converged"]
        @test stc1["is_real"] == false
        @test stc1["mtype"] == -4
        @test stc1["final_res"] <= 1e-9

        # Same sparsity complex -> Phase-11 reused
        Hc2 = Hc + 0.002 * (Hc - spdiagm(0 => diag(Hc)))
        Hc2 = 0.5 * (Hc2 + sparse(Hc2'))
        ec2, cc2, stc2 = IncrementalWannier.incremental_near_fermi(
            Hc2, Sc, ef, nb; V_init=cc1, allow_frozen_lu=false, residual_tol=1e-9, sym_pool=pool
        )
        @test stc2["converged"]
        @test stc2["reused_phase11"] == true
        @test stc2["final_res"] <= 1e-9
    finally
        IncrementalWannier.release_symbolic_pool!(pool)
    end
end

@testset "ConfigDerivatives: Continuous H_W(R; lambda), Hellmann-Feynman & Lowdin Metric Connection" begin
    rng = MersenneTwister(2026121411)
    # 1D periodic non-orthogonal chain with 8 AOs (isolated 4-band valence + 4-band conduction, separated by gap)
    # Parameter lambda varies BOTH H_R(lambda) and S_R(lambda) smoothly!
    n_ao = 8; nw = 4
    mesh = [6, 1, 1]
    ks = kmesh.constructmeshkpts(mesh)
    nk = size(ks, 2)
    B = Matrix{Float64}(2π * I, 3, 3)

    # Base real-space matrices R = 0, +1, -1
    H0_base = Diagonal([-3.2, -2.6, -2.6, -1.8, 1.6, 2.2, 2.9, 3.5]) + 0.15 * (A -> A + A')(randn(rng, n_ao, n_ao))
    H0_base = ComplexF64.(0.5 * (H0_base + H0_base'))
    H1_base = ComplexF64.(0.25 * randn(rng, n_ao, n_ao))
    H0_deriv = ComplexF64.(0.4 * (A -> A + A')(randn(rng, n_ao, n_ao)))
    H1_deriv = ComplexF64.(0.18 * randn(rng, n_ao, n_ao))

    # Non-trivial overlap S(R; lambda) with strong dS/dlambda != 0!
    S0_base = ComplexF64.(Matrix{Float64}(I, n_ao, n_ao) + 0.08 * (A -> A + A')(randn(rng, n_ao, n_ao)))
    S1_base = ComplexF64.(0.05 * randn(rng, n_ao, n_ao))
    S0_deriv = ComplexF64.(0.15 * (A -> A + A')(randn(rng, n_ao, n_ao)))
    S1_deriv = ComplexF64.(0.08 * randn(rng, n_ao, n_ao))

    function build_hs_k(lam::Float64, kv::AbstractVector{<:Real})
        ph = cis(2π * kv[1])
        H0 = H0_base + lam * H0_deriv
        H1 = H1_base + lam * H1_deriv
        S0 = S0_base + lam * S0_deriv
        S1 = S1_base + lam * S1_deriv
        Hk = H0 + ph * H1 + conj(ph) * H1'
        Sk = S0 + ph * S1 + conj(ph) * S1'
        return 0.5 * (Hk + Hk'), 0.5 * (Sk + Sk')
    end

    function build_dhs_k(kv::AbstractVector{<:Real})
        ph = cis(2π * kv[1])
        dHk = H0_deriv + ph * H1_deriv + conj(ph) * H1_deriv'
        dSk = S0_deriv + ph * S1_deriv + conj(ph) * S1_deriv'
        return 0.5 * (dHk + dHk'), 0.5 * (dSk + dSk')
    end

    lambdas = [-0.002, -0.001, 0.0, 0.001, 0.002]
    configs = ConfigDerivatives.ConfigPoint[]
    for (m, lam) in enumerate(lambdas)
        E_k = Vector{Vector{Float64}}(undef, nk)
        C_k = Vector{Matrix{ComplexF64}}(undef, nk)
        S_k = Vector{Matrix{ComplexF64}}(undef, nk)
        for ik in 1:nk
            Hk, Sk = build_hs_k(lam, ks[:, ik])
            F = eigen(Hermitian(Hk), Hermitian(Sk))
            # Isolated 4-band valence manifold with random per-k DFT phases at every lambda!
            P_rand = Diagonal(exp.(im .* randn(rng, nw)))
            E_k[ik] = Float64.(F.values[1:nw])
            C_k[ik] = Matrix{ComplexF64}(F.vectors[:, 1:nw] * P_rand)
            S_k[ik] = Sk
        end
        # Build neighbor overlaps M(k, k+b) = C(k)' S(k) C(k+b)
        Kpts = [kmesh.KPoint(ik, 2, [
            kmesh.Neighbor(mod1(ik + 1, nk), [1.0, 0.0, 0.0], 0.5, C_k[ik]' * (S_k[ik] * C_k[mod1(ik + 1, nk)])),
            kmesh.Neighbor(mod1(ik - 1, nk), [-1.0, 0.0, 0.0], 0.5, C_k[ik]' * (S_k[ik] * C_k[mod1(ik - 1, nk)])),
        ]) for ik in 1:nk]
        push!(configs, ConfigDerivatives.ConfigPoint(lam, "lam_$m", E_k, C_k, S_k, Kpts, ks, mesh))
    end

    # Initial 4-band isolated valence Wannier frame at configs[1]
    U1 = [Matrix{ComplexF64}(I, nw, nw) for _ in 1:nk]
    sweep = ConfigDerivatives.build_continuous_sweep(
        configs, U1;
        subspace_mode="ref_direct", gamma=0.0, iterations=500, g_tol=1e-10, optimize_first=true
    )

    # 1. Gauge continuity along sweep
    for m in 2:length(lambdas)
        @test sweep.step_metrics[m]["min_sv"] > 0.999
        @test !sweep.step_metrics[m]["used_cold_fallback"]
        @test sweep.step_metrics[m]["hr_diff_rel"] < 0.05
    end

    # 2. Compute central derivative dH_W(R)/dlambda at lambda = 0 (idx = 3)
    dHR = ConfigDerivatives.compute_dH_dlambda(sweep.HR_list, sweep.lambdas, 3; scheme=:central)
    for (r, blk) in dHR
        rm = (-r[1], -r[2], -r[3])
        if haskey(dHR, rm)
            @test norm(blk - dHR[rm]') < 1e-12
        end
    end

    # 3. Verify Wannier Hellmann-Feynman matches EXACT AO Generalized Hellmann-Feynman
    #    c_n' (dH - E_n dS) c_n AND fails if -E_n dS is omitted!
    max_hf_err = 0.0
    max_no_ds_err = 0.0
    for ik in 1:nk
        kv = ks[:, ik]
        Hk, Sk = build_hs_k(0.0, kv)
        dHk, dSk = build_dhs_k(kv)
        whf = ConfigDerivatives.wannier_hellmann_feynman(sweep.HR_list[3], dHR, kv)
        aohf = ConfigDerivatives.ao_generalized_hellmann_feynman(Hk, Sk, dHk, dSk; band_indices=1:nw)
        max_hf_err = max(max_hf_err, maximum(abs.(whf.dE_hf .- aohf.dE_hf)))
        max_no_ds_err = max(max_no_ds_err, maximum(abs.(aohf.dE_no_dS .- aohf.dE_hf)))
    end
    @test max_hf_err < 1e-3
    @test max_no_ds_err > 1e-2  # Confirms -E_n dS/dlambda is genuinely large and required!

    # 4. Verify explicit gauge-covariant Lowdin metric connection identity at Gamma
    H0, S0 = build_hs_k(0.0, ks[:, 1])
    dH0, dS0 = build_dhs_k(ks[:, 1])
    Hw_m = ConfigDerivatives.eval_hr_k(sweep.HR_list[2], ks[:, 1])
    Hw_p = ConfigDerivatives.eval_hr_k(sweep.HR_list[4], ks[:, 1])
    mc = ConfigDerivatives.verify_metric_connection_identity(
        H0, S0, dH0, dS0,
        sweep.W_list[2][1], sweep.W_list[3][1], sweep.W_list[4][1],
        0.001; H_w_minus=Hw_m, H_w_plus=Hw_p
    )
    @test mc["anti_hermitian_err"] < 1e-3
    @test mc["metric_identity_rel_err"] < 1e-3
    @test mc["commutator_diag_max"] < 1e-12
    @test mc["hf_covariant_max_diff"] < 1e-3

    # 5. Band-gap / intra-manifold deformation potential & e-ph coupling
    dp = ConfigDerivatives.compute_deformation_potential(
        sweep.HR_list, sweep.lambdas, ks[:, 1], ks[:, 1], 1, nw; idx=3
    )
    @test dp["hf_vs_fd_rel_err"] < 5e-3
    eph = ConfigDerivatives.compute_eph_coupling(sweep.HR_list[3], dHR, [ks[:, 1], ks[:, 2]])
    @test eph["n_kpts"] == 2
    @test eph["max_diag_g"] > 0.0

    # 6. Cold (random-gauge) vs continuous gauge derivative noise ratio
    HR_cold = [begin
        # Random unitary gauge rotation at each lambda simulates independent cold Wannier basins
        V_rand = Matrix(qr(randn(rng, ComplexF64, nw, nw)).Q)
        U_rot = [sweep.U_list[m][ik] * V_rand for ik in 1:nk]
        IncrementalWannier.build_hr_from_bloch(configs[m].E, U_rot, ks, mesh)
    end for m in 1:length(lambdas)]
    cmp = ConfigDerivatives.compare_cold_vs_continuous_derivatives(sweep.HR_list, HR_cold, sweep.lambdas; idx=3)
    @test cmp["cold_vs_continuous_deriv_noise_ratio"] > 20.0
    @test cmp["mean_step_noise_ratio"] > 20.0

    # 7. Exact co-moving parallel transport limit (gamma=Inf) achieves < 1e-5 Hellmann-Feynman parity!
    sweep_pt = ConfigDerivatives.build_continuous_sweep(
        configs, sweep.U_list[1];
        subspace_mode="ref_direct", gamma=Inf, optimize_first=false
    )
    dHR_pt = ConfigDerivatives.compute_dH_dlambda(sweep_pt.HR_list, sweep_pt.lambdas, 3; scheme=:central)
    max_hf_pt = 0.0
    for ik in 1:nk
        kv = ks[:, ik]
        Hk, Sk = build_hs_k(0.0, kv)
        dHk, dSk = build_dhs_k(kv)
        whf = ConfigDerivatives.wannier_hellmann_feynman(sweep_pt.HR_list[3], dHR_pt, kv)
        aohf = ConfigDerivatives.ao_generalized_hellmann_feynman(Hk, Sk, dHk, dSk; band_indices=1:nw)
        max_hf_pt = max(max_hf_pt, maximum(abs.(whf.dE_hf .- aohf.dE_hf)))
    end
    @test max_hf_pt < 1e-5
end
