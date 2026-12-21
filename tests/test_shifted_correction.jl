using Test
using LinearAlgebra

include(joinpath(@__DIR__, "..", "workflow", "shifted_correction.jl"))
using .ShiftedCorrection

@testset "ShiftedCorrection Hermiticity, compaction, precompute, and in-memory model" begin
    L = 4
    nw = 2
    Rs = NTuple{3,Int}[(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    degs = ones(Float64, length(Rs))
    D0 = ComplexF64[0.0 1.0; 1.0 0.0]
    D1 = ComplexF64[0.2 0.1im; -0.1im -0.2]
    D_arr = zeros(ComplexF64, nw, nw, 3)
    D_arr[:, :, 1] = D0
    D_arr[:, :, 2] = D1
    D_arr[:, :, 3] = D1'

    Dmap = hermitianize_d_map(D_arr, Rs[1:3], degs[1:3])
    @test maximum(abs, Dmap[(1, 0, 0)] .- Dmap[(-1, 0, 0)]') < 1e-14

    # Missing -R handled as zero
    Rs_asym = NTuple{3,Int}[(1, 0, 0)]
    D_asym = reshape(copy(D1), 2, 2, 1)
    Dm_a = hermitianize_d_map(D_asym, Rs_asym, [1.0])
    @test haskey(Dm_a, (-1, 0, 0))
    @test maximum(abs, Dm_a[(1, 0, 0)] .- 0.5 .* D1) < 1e-14
    @test maximum(abs, Dm_a[(-1, 0, 0)] .- 0.5 .* D1') < 1e-14

    items = [(; axis=1, L=L, Dmap=Dmap, nw=nw), (; axis=2, L=L, Dmap=Dm_a, nw=nw)]
    corr, nk_kept, nk_tot = build_paired_correction(items; keep_frac=1.0, rank_mode=:frob)
    @test nk_kept == nk_tot
    hchk = check_hr_hermiticity(corr)
    @test hchk.missing_neg == 0
    @test hchk.max_err < 1e-14

    function eval_k(Hmap, k)
        M = zeros(ComplexF64, nw, nw)
        for (r, V) in Hmap
            M .+= V .* cis(2π * (k[1]*r[1] + k[2]*r[2] + k[3]*r[3]))
        end
        return M
    end

    # Original 4^3 grid: exact zero correction
    for i in 0:3, j in 0:3
        k = [i/4.0, j/4.0, 0.0]
        @test maximum(abs, eval_k(corr, k)) < 1e-13
    end

    # Shifted grid of axis 1: equals 2 * sum_R D(R) e^{2pi i k.R}
    ks = [0.125, 0.25, 0.0]
    C_s = eval_k(corr, ks)
    target = 2.0 .* (D0 .+ D1 .* cis(2π * ks[1]) .+ D1' .* cis(-2π * ks[1]))
    @test maximum(abs, C_s .- target) < 1e-13

    # Quarter-grid & general k: Hermitianized == lower-triangle eigenvalues
    for k in ([0.0625, 0.0, 0.0], [0.13, 0.27, 0.41], [0.0625, 0.0625, 0.0])
        Ck = eval_k(corr, k)
        @test maximum(abs, Ck .- Ck') < 1e-13
        e_h = eigvals(Hermitian(0.5 .* (Ck .+ Ck')))
        e_l = eigvals(Hermitian(Ck, :L))
        @test maximum(abs, e_h .- e_l) < 1e-13
    end

    # Paired truncation preserves Hermiticity and zero-on-grid
    corr_half, n_kept, _ = build_paired_correction(items; keep_frac=0.5, rank_mode=:frob)
    @test n_kept < nk_tot
    @test check_hr_hermiticity(corr_half).max_err < 1e-14
    @test maximum(abs, eval_k(corr_half, [0.25, 0.5, 0.0])) < 1e-13

    # Task 64: in-memory BaseWannierModel and W = C * U construction
    mesh = [4, 1, 1]
    nk = 4; nb = 3; n_ao = 5
    ks_mat = zeros(Float64, 3, nk)
    for b in 1:nk; ks_mat[1, b] = (b - 1) / 4.0; end
    U = zeros(ComplexF64, nb, nw, nk)
    E = [Float64[-1.0, 0.2 + 0.1*b, 1.5] for b in 1:nk]
    C = [Matrix{ComplexF64}(I, n_ao, nb) for _ in 1:nk]
    for b in 1:nk
        U[1, 1, b] = 1.0; U[2, 2, b] = 1.0
    end
    m_mem = build_base_model_in_memory(U, E, ks_mat, mesh, n_ao, Rs, degs)
    @test m_mem.nw == nw && m_mem.nb == nb && m_mem.nk == nk && m_mem.mesh_L == (4, 1, 1)
    @test maximum(abs, m_mem.Hb[:, :, 1] .- Diagonal(ComplexF64[-1.0, 0.3])) < 1e-14
    W_mem = build_W_in_memory(U, C)
    @test size(W_mem) == (n_ao, nw, nk)
    @test maximum(abs, W_mem[:, :, 1] .- C[1] * U[:, :, 1]) < 1e-14

    # Task 68: compacted factored operator & precomputed H0/F_a exact equivalence
    op_full = prepare_factored_operator(m_mem, items; keep_frac=0.5, rank_mode=:frob, compact=false)
    op_cmp  = prepare_factored_operator(m_mem, items; keep_frac=0.5, rank_mode=:frob, compact=true)
    @test size(op_cmp.F_axes[1], 2) <= op_cmp.nR
    @test sum(length(v) for v in values(op_cmp.F_ridx)) < length(op_full.F_axes) * op_full.nR

    test_ks = [[0.0625, 0.125, 0.0], [0.13, 0.27, 0.41], [0.125, 0.125, 0.125], [0.25, 0.0, 0.0]]
    pre = precompute_kpoint_terms(op_cmp, test_ks)
    for a in (0.0, 0.5, 0.75, 1.0)
        ev_full = eval_corrected_kpoints(op_full, test_ks; alphas=(a, a, a))
        ev_cmp  = eval_corrected_kpoints(op_cmp, test_ks; alphas=(a, a, a))
        ev_pre  = eval_precomputed_kpoints(pre; alphas=(a, a, a))
        for ik in eachindex(test_ks)
            @test maximum(abs, ev_full[ik] .- ev_cmp[ik]) < 1e-13
            @test maximum(abs, ev_full[ik] .- ev_pre[ik]) < 1e-13
        end
    end
    # Position-dependent beta=0.5 damping equivalence & zero on construction grid
    ev_b1 = eval_corrected_kpoints(op_cmp, test_ks; alphas=(1.0, 1.0, 1.0), beta=0.5)
    ev_b2 = eval_precomputed_kpoints(pre; alphas=(1.0, 1.0, 1.0), beta=0.5)
    ev_0  = eval_precomputed_kpoints(pre; alphas=(0.0, 0.0, 0.0))
    for ik in eachindex(test_ks)
        @test maximum(abs, ev_b1[ik] .- ev_b2[ik]) < 1e-13
    end
    @test maximum(abs, ev_b1[4] .- ev_0[4]) < 1e-13  # [0.25, 0.0, 0.0] is on construction mesh
end
