using Test
using LinearAlgebra

include(joinpath(@__DIR__, "..", "workflow", "shifted_correction.jl"))
using .ShiftedCorrection

@testset "ShiftedCorrection Hermiticity and synthetic 2x2 check" begin
    # Task 52 synthetic 2x2 example: D(R) Hermitian, paired term (1 - exp(2pi i L k_a)) non-Hermitian
    # Quarter-grid k_a = 1/(4L): (1 - exp(i pi/2)) = 1 - i.
    # For D = [0 1; 1 0]:
    #   non-Hermitian H_raw = (1-i) * D -> lower triangle = [0 1+i; 1-i 0], eigs = +-sqrt(2) = +-1.414
    #   Hermitianized 0.5*(H_raw + H_raw') = D -> eigs = +-1.0
    # Paired Hermitianized formula gives D * (1 - cos(pi/2)) = D -> BOTH readers give exact same eigs!
    L = 4
    nw = 2
    Rs = NTuple{3,Int}[(0, 0, 0), (1, 0, 0), (-1, 0, 0)]
    degs = Float64[1.0, 1.0, 1.0]
    D0 = ComplexF64[0.0 1.0; 1.0 0.0]
    D1 = ComplexF64[0.2 0.1im; -0.1im -0.2]
    D_arr = zeros(ComplexF64, nw, nw, 3)
    D_arr[:, :, 1] = D0
    D_arr[:, :, 2] = D1
    D_arr[:, :, 3] = D1'

    Dmap = hermitianize_d_map(D_arr, Rs, degs)
    @test maximum(abs, Dmap[(1, 0, 0)] .- Dmap[(-1, 0, 0)]') < 1e-14

    # Test missing -R handled as zero
    Rs_asym = NTuple{3,Int}[(1, 0, 0)]
    D_asym = reshape(copy(D1), 2, 2, 1)
    Dm_a = hermitianize_d_map(D_asym, Rs_asym, [1.0])
    @test haskey(Dm_a, (-1, 0, 0))
    @test maximum(abs, Dm_a[(1, 0, 0)] .- 0.5 .* D1) < 1e-14
    @test maximum(abs, Dm_a[(-1, 0, 0)] .- 0.5 .* D1') < 1e-14

    # Build paired Hermitianized correction for axes 1,2,3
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
end
