using Test
using LinearAlgebra
using SparseArrays

const ROOT = dirname(@__DIR__)
include(joinpath(ROOT, "workflow", "adaptive_nb_coverage.jl"))
include(joinpath(ROOT, "workflow", "adaptive_nw_svd.jl"))
include(joinpath(ROOT, "workflow", "adaptive_alpha_fit.jl"))
include(joinpath(ROOT, "workflow", "adaptive_selector.jl"))
include(joinpath(ROOT, "workflow", "shifted_correction.jl"))

using .AdaptiveNBCoverage
using .AdaptiveNWSVD
using .AdaptiveAlphaFit
using .AdaptiveSelector
using .ShiftedCorrection

@testset "Tasks 88-92 Adaptive Modules & Lossless D-Kernel" begin
    @testset "T88 AdaptiveNBCoverage" begin
        ek = [1.0, 2.0, 2.00002, 2.00005, 3.0, 4.0, 4.00003, 5.0]
        lo, hi = AdaptiveNBCoverage.protect_degenerate_cluster_bounds(ek, 3, 6; gap_tol=1e-4)
        @test lo == 2
        @test hi == 7

        E_vis = [[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]]
        offs = [10, 12, 9]
        cov = AdaptiveNBCoverage.missing_coverage_kpoints(E_vis, offs, 11, 14)
        @test cov.n_need == 2
        @test cov.need_pts == [2, 3]
        @test length(cov.lo_short) == 1 && cov.lo_short[1] == (2, 2)
        @test length(cov.hi_short) == 1 && cov.hi_short[1] == (3, 1)

        est = AdaptiveNBCoverage.estimate_nb_from_inertia_span(E_vis, offs, 1.5, 11, 14; quantum=4)
        @test est.nb_max >= 4
        ch = AdaptiveNBCoverage.choose_cached_or_missing_nb(Dict(8 => (; ok=true, A=10, D=16)), 11, 14, 12)
        @test ch.source == :cached_tier && ch.nb == 8
    end

    @testset "T89 AdaptiveNWSVD" begin
        nk = 2; nb = 8
        E = [collect(1.0:nb), collect(1.0:nb)]
        M = zeros(ComplexF64, nb, nb)
        M[4, 4] = 0.8; M[5, 5] = 0.8
        M[3, 4] = 0.5; M[6, 5] = 0.25; M[2, 4] = 0.1
        nbr1 = [(; k_index=2, weight=1.0, overlap=M)]
        nbr2 = [(; k_index=1, weight=1.0, overlap=M)]
        K = [(; neighbors=nbr1), (; neighbors=nbr2)]
        data = (; E=E, K=K)
        frz = [[4, 5], [4, 5]]
        svds = AdaptiveNWSVD.compute_neighbor_target_svds(data, frz)
        @test length(svds.sv_joint) == 2
        @test svds.sv_lo[1][1] > svds.sv_hi[1][1]

        rng = (; A=1, B=4, C=5, D=8, nw_lo=2, nw_hi=8)
        sc = AdaptiveNWSVD.score_split_and_joint_candidates(svds, rng, [0, 0], frz; step=1)
        @test !isempty(sc.split_rows)
        @test !isempty(sc.joint_rows)
        @test last(sc.split_rows).max_res < first(sc.split_rows).max_res
        pf = AdaptiveNWSVD.select_pareto_candidates(sc.split_rows)
        @test !isempty(pf.pareto)
        @test pf.pareto[1].nw == 2
    end

    @testset "T91 AdaptiveAlphaFit" begin
        B_cubic = Matrix{Float64}(0.32 * I, 3, 3)
        g_cub = AdaptiveAlphaFit.propose_initial_mesh_from_geometry(B_cubic, (true, true, true); target_dk_invA=0.08)
        @test g_cub.mesh == [4, 4, 4]
        @test g_cub.sym_groups == [[1, 2, 3]]

        B_slab = Matrix(Diagonal([0.32, 0.32, 0.05]))
        g_slab = AdaptiveAlphaFit.propose_initial_mesh_from_geometry(B_slab, (true, true, false); target_dk_invA=0.08)
        @test g_slab.mesh == [4, 4, 1]
        @test g_slab.sym_groups == [[1, 2]]

        A1 = ComplexF64[1 0; 0 -1]; A2 = ComplexF64[0 1; 1 0]; A3 = ComplexF64[2 0; 0 1]
        Z = Matrix{ComplexF64}(I, 2, 2)
        R_sc = 0.88 .* (A1 + A2 + A3)
        fit1 = AdaptiveAlphaFit.fit_alpha_from_projection([(; R=R_sc, Z=Z, A=(A1, A2, A3), weight=1.0)]; sym_groups=[[1,2,3]])
        @test fit1.ok
        @test abs(fit1.alpha_scalar - 0.88) < 1e-12
        @test fit1.rel_res_scalar < 1e-12

        R_vec = 0.70 .* (A1 + A2) .+ 0.40 .* A3
        fit2 = AdaptiveAlphaFit.fit_alpha_from_projection([(; R=R_vec, Z=Z, A=(A1, A2, A3), weight=1.0)]; sym_groups=[[1,2],[3]])
        @test abs(fit2.alpha_vec[1] - 0.70) < 1e-12
        @test abs(fit2.alpha_vec[2] - 0.70) < 1e-12
        @test abs(fit2.alpha_vec[3] - 0.40) < 1e-12

        d_c = AdaptiveAlphaFit.decide_correction_vs_mesh_refine(; proj_viable=true, corr_cost_s=400.0, refine_cost_s=1800.0)
        @test d_c.choice == :shifted_correction
        d_m = AdaptiveAlphaFit.decide_correction_vs_mesh_refine(; proj_viable=false, corr_cost_s=400.0, refine_cost_s=1800.0)
        @test d_m.choice == :mesh_refine
    end

    @testset "T92 AdaptiveSelector" begin
        em_clean = Dict("near_ef_spurious"=>0, "near_ef_missing"=>0, "deep_spurious"=>0, "deep_missing"=>0,
                        "true_spurious"=>0, "true_missing"=>0, "rms_meV"=>6.2)
        em_edge  = Dict("near_ef_spurious"=>0, "near_ef_missing"=>0, "deep_spurious"=>0, "deep_missing"=>0,
                        "true_spurious"=>0, "true_missing"=>2, "rms_meV"=>5.8)
        em_near  = Dict("near_ef_spurious"=>1, "near_ef_missing"=>0, "deep_spurious"=>0, "deep_missing"=>0,
                        "true_spurious"=>1, "true_missing"=>0, "rms_meV"=>4.0)
        @test AdaptiveSelector.is_feasible_model(em_clean; tol_meV=10.0)
        @test !AdaptiveSelector.is_feasible_model(em_edge; tol_meV=10.0)
        @test AdaptiveSelector.defect_vector(em_clean).v < AdaptiveSelector.defect_vector(em_edge).v
        @test AdaptiveSelector.defect_vector(em_edge).v < AdaptiveSelector.defect_vector(em_near).v
        @test AdaptiveSelector.breakeven_Q(100.0, 0.02, 200.0, 0.01) ≈ 10000.0

        cands = [
            (; id="near_bad", em=em_near, rem_build_s=10.0, query_s_per_k=0.01),
            (; id="edge_only", em=em_edge, rem_build_s=50.0, query_s_per_k=0.01),
            (; id="clean_fast", em=em_clean, rem_build_s=80.0, query_s_per_k=0.01),
            (; id="clean_slow", em=em_clean, rem_build_s=200.0, query_s_per_k=0.02),
        ]
        sel = AdaptiveSelector.select_best_model(cands; tol_meV=10.0, Q=1000.0)
        @test sel.winner.id == "clean_fast"
        @test sel.feasible
    end

    @testset "T92 Lossless Small-Matrix P & BLAS GEMM Back-Transform Parity" begin
        n_ao = 24; nw = 6; nk = 8
        A_raw = randn(ComplexF64, n_ao, n_ao)
        Sk = sparse(A_raw' * A_raw + 5.0 * I)
        H_raw = randn(ComplexF64, n_ao, n_ao)
        Hk = sparse(0.5 * (H_raw + H_raw'))
        Q = randn(ComplexF64, n_ao, nw)
        G0 = Hermitian(Q' * (Sk * Q))
        eg0 = eigen(G0)
        Gih0 = (eg0.vectors .* (1.0 ./ sqrt.(max.(eg0.values, 1e-14)))') * eg0.vectors'
        Qt = Q * Gih0
        P_old = Matrix{ComplexF64}(Hermitian(Qt' * (Hk * Qt)))
        buf = Matrix{ComplexF64}(undef, n_ao, nw)
        mul!(buf, Sk, Q); G1 = Hermitian(Q' * buf); eg1 = eigen(G1)
        Gih1 = (eg1.vectors .* (1.0 ./ sqrt.(max.(eg1.values, 1e-14)))') * eg1.vectors'
        mul!(buf, Hk, Q); B1 = Hermitian(Q' * buf)
        P_new = Matrix{ComplexF64}(Hermitian(Gih1 * B1 * Gih1))
        @test maximum(abs.(P_new .- P_old)) < 1e-12

        ks = [[ix/2, iy/2, iz/2] for ix in 0:1, iy in 0:1, iz in 0:1][:]
        Rs = [(rx, ry, rz) for rx in -1:1, ry in -1:1, rz in -1:1][:]
        deltas = [randn(ComplexF64, nw, nw) for _ in 1:nk]
        deltas = [0.5 .* (d + d') for d in deltas]
        DR_ref = [zeros(ComplexF64, nw, nw) for _ in 1:length(Rs)]
        for r in eachindex(Rs)
            R = Rs[r]
            acc = zeros(ComplexF64, nw, nw)
            for ik in 1:nk
                ph = cis(-2pi * (ks[ik][1]*R[1] + ks[ik][2]*R[2] + ks[ik][3]*R[3])) / nk
                acc .+= ph .* deltas[ik]
            end
            DR_ref[r] = acc
        end
        D_flat = Matrix{ComplexF64}(undef, nw * nw, nk)
        for ik in 1:nk; D_flat[:, ik] .= vec(deltas[ik]); end
        Pmat = Matrix{ComplexF64}(undef, nk, length(Rs))
        for r in eachindex(Rs), ik in 1:nk
            R = Rs[r]
            Pmat[ik, r] = cis(-2pi * (ks[ik][1]*R[1] + ks[ik][2]*R[2] + ks[ik][3]*R[3])) / nk
        end
        DR_flat = D_flat * Pmat
        max_d = maximum(r -> maximum(abs.(reshape(view(DR_flat, :, r), nw, nw) .- DR_ref[r])), eachindex(Rs))
        @test max_d < 1e-13
    end
end
