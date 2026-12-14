@testset "Phase A2: TRIM real solver, symbolic reuse, gap-gated inertia, dense predicate & Rank 8 fallback" begin
    using LinearAlgebra, SparseArrays, Random

    include(joinpath(@__DIR__, "../../workflow/solver_backend.jl"))
    include(joinpath(@__DIR__, "../../workflow/inertia.jl"))
    include(joinpath(@__DIR__, "../../workflow/mixed_precision_solver.jl"))

    # ------------------------------------------------------------------
    # 1. Sparsity/size-aware dense backend predicate (TBG148-like medium dense vs sparse large)
    # ------------------------------------------------------------------
    @test resolve_eigensolver_backend(Dict(), 256) == "dense_interior"
    @test resolve_eigensolver_backend(Dict(), 1924) == "sparse_interior" # backward-compat without density
    @test resolve_eigensolver_backend(Dict(), 1924; density=0.544) == "dense_interior"
    @test resolve_eigensolver_backend(Dict(), 1924; density=0.05) == "sparse_interior"
    @test resolve_eigensolver_backend(Dict(), 14092; density=0.50) == "sparse_interior" # n > max_dense_n
    @test resolve_eigensolver_backend(Dict("eigensolver" => "sparse_interior"), 1924; density=0.60) == "sparse_interior"

    # Test estimate_bloch_density with real-space blocks
    n_d = 40
    H_dense_blocks = Dict([0, 0, 0] => sparse(ones(Float64, n_d, n_d)))
    @test isapprox(estimate_bloch_density(H_dense_blocks, n_d), 1.0; atol=1e-12)
    @test resolve_eigensolver_backend(Dict(), 1500; H_R=Dict([0, 0, 0] => sparse(I, 1500, 1500))) == "sparse_interior"

    # ------------------------------------------------------------------
    # 2. TRIM real symmetric solver (REAL_SYM_INDEF -2) + free inertia + SOC safety guard
    # ------------------------------------------------------------------
    rng = MersenneTwister(20261214)
    n = 120
    Mr = sprand(rng, Float64, n, n, 0.12)
    Hr = 0.5 * (Mr + transpose(Mr))
    Sr_raw = sprand(rng, Float64, n, n, 0.08)
    Sr = 0.5 * (Sr_raw + transpose(Sr_raw)) + (opnorm(Matrix(0.5 * (Sr_raw + transpose(Sr_raw)))) + 2.0) * sparse(I, n, n)
    ef_r = 0.25
    nb_r = 16

    e_ref_r, c_ref_r = job_scdm_entanglement.near_fermi(ComplexF64.(Hr), ComplexF64.(Sr), ef_r, nb_r; dense=true)
    exact_below_r = occupied_below(Hr, Sr, ef_r)

    inertia_ref = Ref(-1)
    stats_r = Dict{String,Any}()
    sym_pool = job_scdm_entanglement.PardisoSymbolicPool()
    try
        e_trim, c_trim = withenv("AW_SPARSE_SOLVER" => "block_krylov") do
            job_scdm_entanglement.near_fermi(ComplexF64.(Hr), ComplexF64.(Sr), ef_r, nb_r;
                dense=false, sym_pool=sym_pool, inertia_out=inertia_ref, stats=stats_r)
        end
        @test stats_r["is_real"] == true
        @test stats_r["mtype"] == -2
        @test stats_r["reused_phase11"] == false
        @test inertia_ref[] == exact_below_r
        @test maximum(abs.(e_trim .- e_ref_r)) < 1e-11
        @test norm(c_trim' * (Sr * c_trim) - I) < 1e-11

        # Second real solve with identical CSC pattern MUST reuse Phase-11 symbolic analysis!
        stats_r2 = Dict{String,Any}()
        e_trim2, _ = withenv("AW_SPARSE_SOLVER" => "block_krylov") do
            job_scdm_entanglement.near_fermi(ComplexF64.(Hr), ComplexF64.(Sr), ef_r + 0.02, nb_r;
                dense=false, sym_pool=sym_pool, stats=stats_r2)
        end
        @test stats_r2["reused_phase11"] == true
        @test sym_pool.phase11_reused >= 1

        # Complex SOC/magnetic H(k) at Gamma MUST NEVER use REAL_SYM_INDEF (-2)!
        Mc = sprand(rng, ComplexF64, n, n, 0.12)
        Hc = 0.5 * (Mc + Mc')
        @test !job_scdm_entanglement._nf_is_real_symmetric_hs(Hc, Sr)
        stats_c = Dict{String,Any}()
        inertia_c = Ref(-1)
        e_c_ref, _ = job_scdm_entanglement.near_fermi(Hc, ComplexF64.(Sr), ef_r, nb_r; dense=true)
        e_c, c_c = withenv("AW_SPARSE_SOLVER" => "block_krylov") do
            job_scdm_entanglement.near_fermi(Hc, ComplexF64.(Sr), ef_r, nb_r;
                dense=false, sym_pool=sym_pool, inertia_out=inertia_c, stats=stats_c)
        end
        @test stats_c["is_real"] == false
        @test stats_c["mtype"] == -4
        @test inertia_c[] == -1 # complex -4 does not emit real inertia
        @test maximum(abs.(e_c .- e_c_ref)) < 1e-11
        @test norm(c_c' * (Sr * c_c) - I) < 1e-11
    finally
        job_scdm_entanglement.release!(sym_pool)
    end

    # ------------------------------------------------------------------
    # 3. Safe Global-Gap Inertia Reuse: Gapped Insulator vs Gapless Metal vs Band Crossing
    # ------------------------------------------------------------------
    # (3a) Gapped 1D/2D tight-binding insulator (20 bands: 10 valence in [-3.5,-1.0], 10 conduction in [+1.0,+3.5], gap=2.0 eV)
    n_ins = 20
    H0_ins = spdiagm(0 => vcat(collect(range(-3.0, -1.2; length=10)), collect(range(1.2, 3.0; length=10))))
    H1_ins = 0.08 * spdiagm(0 => ones(n_ins))
    H_ins = Dict([0, 0, 0] => H0_ins, [1, 0, 0] => H1_ins, [-1, 0, 0] => H1_ins)
    S_ins = Dict([0, 0, 0] => sparse(1.0I, n_ins, n_ins))
    ks_ins = reduce(hcat, [[kx, 0.0, 0.0] for kx in (0.0, 1/6, 2/6, 3/6, 4/6, 5/6)])
    ef_ins = 0.0
    E_ins = [begin
        Hk = job_scdm_entanglement.bloch_sparse(H_ins, ks_ins[:, ik])
        Sk = job_scdm_entanglement.bloch_sparse(S_ins, ks_ins[:, ik])
        e, _ = job_scdm_entanglement.near_fermi(Hk, Sk, ef_ins, 10; dense=true)
        e
    end for ik in 1:size(ks_ins, 2)]

    diag_ins = Dict{String,Any}()
    below_ins = occupied_below_all(H_ins, S_ins, ks_ins, E_ins, ef_ins;
        bloch_fn=job_scdm_entanglement.bloch_sparse, diag_out=diag_ins)
    below_ins_exact = [occupied_below(job_scdm_entanglement.bloch_sparse(H_ins, ks_ins[:, ik]),
                                      job_scdm_entanglement.bloch_sparse(S_ins, ks_ins[:, ik]), ef_ins)
                       for ik in 1:size(ks_ins, 2)]
    @test diag_ins["mode"] == "global_gap_reuse"
    @test diag_ins["factorizations_run"] == 2 # only anchor Gamma + verify M, NOT 6!
    @test below_ins == below_ins_exact
    @test all(==(10), below_ins)

    # (3b) Odd 3x1 mesh of insulator (no M on mesh) -> off-mesh TRIM M verification still runs only 2 real factorizations!
    ks_odd = reduce(hcat, [[kx, 0.0, 0.0] for kx in (0.0, 1/3, 2/3)])
    E_odd = [begin
        Hk = job_scdm_entanglement.bloch_sparse(H_ins, ks_odd[:, ik])
        Sk = job_scdm_entanglement.bloch_sparse(S_ins, ks_odd[:, ik])
        e, _ = job_scdm_entanglement.near_fermi(Hk, Sk, ef_ins, 10; dense=true)
        e
    end for ik in 1:size(ks_odd, 2)]
    diag_odd = Dict{String,Any}()
    below_odd = occupied_below_all(H_ins, S_ins, ks_odd, E_odd, ef_ins;
        bloch_fn=job_scdm_entanglement.bloch_sparse, diag_out=diag_odd)
    @test diag_odd["mode"] == "global_gap_reuse"
    @test startswith(diag_odd["verify_point"], "offmesh_trim_")
    @test diag_odd["factorizations_run"] == 2
    @test all(==(10), below_odd)

    # (3c) Gapless metal with bands crossing Ef (like Fe / W) -> MUST unconditionally fall back to per-k!
    n_met = 20
    H0_met = spdiagm(0 => collect(range(-2.0, 2.0; length=n_met)))
    H1_met = 0.65 * spdiagm(0 => ones(n_met)) # strong cosine dispersion 1.3 cos(2pi kx) crosses Ef!
    H_met = Dict([0, 0, 0] => H0_met, [1, 0, 0] => H1_met, [-1, 0, 0] => H1_met)
    S_met = Dict([0, 0, 0] => sparse(1.0I, n_met, n_met))
    ks_met = reduce(hcat, [[kx, 0.0, 0.0] for kx in (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)])
    ef_met = 0.0
    E_met = [begin
        Hk = job_scdm_entanglement.bloch_sparse(H_met, ks_met[:, ik])
        Sk = job_scdm_entanglement.bloch_sparse(S_met, ks_met[:, ik])
        e, _ = job_scdm_entanglement.near_fermi(Hk, Sk, ef_met, 12; dense=true)
        e
    end for ik in 1:size(ks_met, 2)]
    diag_met = Dict{String,Any}()
    below_met = occupied_below_all(H_met, S_met, ks_met, E_met, ef_met;
        bloch_fn=job_scdm_entanglement.bloch_sparse, diag_out=diag_met)
    below_met_exact = [occupied_below(job_scdm_entanglement.bloch_sparse(H_met, ks_met[:, ik]),
                                      job_scdm_entanglement.bloch_sparse(S_met, ks_met[:, ik]), ef_met)
                       for ik in 1:size(ks_met, 2)]
    @test diag_met["mode"] == "per_k_fallback"
    @test diag_met["factorizations_run"] == size(ks_met, 2)
    @test below_met == below_met_exact
    @test length(unique(below_met)) > 1 # occupation count genuinely varies with k in a metal!

    # (3d) Coarse-sampled metallic band crossing (deceptive apparent gap on 2-point mesh) -> MUST fall back!
    ks_decep = reduce(hcat, [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    # E(0) has bands at ..., -0.2, +0.2, ...; E(0.5) shifts ALL bands down by 0.6 so band crosses 0.0!
    H0_dec = spdiagm(0 => collect(range(-5.1, 4.9; length=20)))
    H1_dec = 0.20 * spdiagm(0 => ones(20))
    H_dec = Dict([0, 0, 0] => H0_dec, [1, 0, 0] => H1_dec, [-1, 0, 0] => H1_dec)
    S_dec = Dict([0, 0, 0] => sparse(1.0I, 20, 20))
    E_dec = [begin
        Hk = job_scdm_entanglement.bloch_sparse(H_dec, ks_decep[:, ik])
        Sk = job_scdm_entanglement.bloch_sparse(S_dec, ks_decep[:, ik])
        e, _ = job_scdm_entanglement.near_fermi(Hk, Sk, 0.0, 10; dense=true)
        e
    end for ik in 1:2]
    diag_dec = Dict{String,Any}()
    below_dec = occupied_below_all(H_dec, S_dec, ks_decep, E_dec, 0.0;
        bloch_fn=job_scdm_entanglement.bloch_sparse, diag_out=diag_dec)
    below_dec_exact = [occupied_below(job_scdm_entanglement.bloch_sparse(H_dec, ks_decep[:, ik]),
                                      job_scdm_entanglement.bloch_sparse(S_dec, ks_decep[:, ik]), 0.0)
                       for ik in 1:2]
    @test below_dec == below_dec_exact

    # ------------------------------------------------------------------
    # 4. Rank 8 Mixed-Precision (FP32-Pardiso + FP64-IR/GMRES) & Auto-Fallback + Warm-Start
    # ------------------------------------------------------------------
    e_mp, c_mp, info_mp = near_fermi_mixed_precision(ComplexF64.(Hr), ComplexF64.(Sr), ef_r, nb_r;
                                                     mode=:fp32_ir_gmres, allow_fallback=true)
    @test maximum(abs.(e_mp .- e_ref_r)) < 1e-11
    @test info_mp["eig_residual"] < 1e-7
    @test info_mp["s_orth_err"] < 1e-10

    # Forced fallback test: set impossible ir_tol = 1e-30 -> MUST trigger clean FP64 auto-fallback!
    e_fb, c_fb, info_fb = near_fermi_mixed_precision(ComplexF64.(Hr), ComplexF64.(Sr), ef_r, nb_r;
                                                     mode=:fp32_ir, ir_tol=1e-30, max_ir=1, allow_fallback=true)
    @test info_fb["fallback_triggered"] == true
    @test !isempty(info_fb["fallback_reason"])
    @test maximum(abs.(e_fb .- e_ref_r)) < 1e-11
    @test info_fb["eig_residual"] < 1e-7
    @test info_fb["s_orth_err"] < 1e-10

    # BKS warm-start test: passing perturbed eigenvectors as V0 converges to exact same spectrum!
    V0_warm = c_ref_r .+ 1e-2 .* randn(rng, ComplexF64, size(c_ref_r))
    stats_w = Dict{String,Any}()
    e_w, c_w = withenv("AW_SPARSE_SOLVER" => "block_krylov") do
        job_scdm_entanglement.near_fermi(ComplexF64.(Hr), ComplexF64.(Sr), ef_r, nb_r;
                                         dense=false, V0=V0_warm, stats=stats_w)
    end
    @test stats_w["warm_started"] == true
    @test maximum(abs.(e_w .- e_ref_r)) < 1e-11
    @test norm(c_w' * (Sr * c_w) - I) < 1e-11
end
