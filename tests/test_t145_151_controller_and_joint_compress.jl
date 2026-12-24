using Test
using LinearAlgebra
using Random

const ROOT = dirname(@__DIR__)
include(joinpath(ROOT, "workflow", "edge_match.jl"))
include(joinpath(ROOT, "workflow", "adaptive_selector.jl"))
include(joinpath(ROOT, "workflow", "shifted_correction.jl"))
include(joinpath(ROOT, "workflow", "shifted_delivery_io.jl"))
include(joinpath(ROOT, "workflow", "fixed_basis_compress.jl"))
include(joinpath(ROOT, "workflow", "joint_compress.jl"))
include(joinpath(ROOT, "workflow", "residual_wiring.jl"))
include(joinpath(ROOT, "workflow", "analytic_velocity.jl"))

@testset "Tasks 145-151: Controller, Joint Block-Inertia Compression, Residual Wiring & Analytic Velocity" begin
    @testset "T145: Edge 30 meV counterexample & unbucketed defect guard" begin
        # 1. Counterexample: window [0, 0.4] eV, AO = [-0.020, 0.200], model = [0.010, 0.200]
        # EdgeMatch allows only 15 meV cross-edge -> MUST report 1 spurious!
        win = (0.0, 0.4)
        em = EdgeMatch.score_reference(Dict("window"=>Float64[win[1], win[2]], "true_ef"=>0.200, "ef"=>0.200, "ref_full"=>[[-0.020, 0.200, 0.600]]), [[0.010, 0.200, 0.600]])
        @test Int(em["true_spurious"]) == 1
        @test Int(em["true_missing"]) == 0
        @test !AdaptiveSelector.is_feasible_model(em; tol_meV=10.0, purpose="full_window")

        # 2. Unbucketed defect bug: all sub-buckets 0, RMS=7, but true_missing=1 -> MUST NOT be feasible!
        fake_em = Dict{String,Any}(
            "near_ef_spurious"=>0, "near_ef_missing"=>0,
            "deep_spurious"=>0, "deep_missing"=>0,
            "deep_only_spurious"=>0, "deep_only_missing"=>0,
            "edge_only_spurious"=>0, "edge_only_missing"=>0,
            "true_spurious"=>0, "true_missing"=>1, "rms_meV"=>7.0,
        )
        @test !AdaptiveSelector.is_feasible_model(fake_em; tol_meV=10.0, purpose="full_window")
        dv = AdaptiveSelector.defect_vector(fake_em; tol_meV=10.0, purpose="full_window")
        @test dv.v[3] == 1
        # 3. Buffered pairwise select_high_info_probes runs cleanly
        ks_p = [[0.1*i, 0.2*i, 0.3*i] for i in 1:6]
        ev_a = [[0.05, 0.20, 0.35] for _ in 1:6]
        ev_b = [i == 3 ? [0.05, 0.20, 0.25, 0.35] : [0.05, 0.20, 0.35] for i in 1:6]
        sel_p = FixedBasisCompress.select_high_info_probes(ks_p, [ev_a, ev_b], win; n_pick=2, n_cover=1)
        @test 3 in sel_p.idxs
    end

    @testset "T149: 3-level joint-deletion counterexample & random-Hermitian block inertia identity" begin
        # 1. Exact 3-level counterexample: H = diag(-1, 0.04, 1), win = [-0.1, 0.1]
        H3 = ComplexF64[-1.0 0.0 0.0; 0.0 0.04 0.0; 0.0 0.0 1.0]
        dp = ComplexF64[1.0, 0.0, 1.0] ./ sqrt(2.0)
        dm = ComplexF64[1.0, 0.0, -1.0] ./ sqrt(2.0)
        win3 = (-0.1, 0.1)
        # Deleting d+ alone -> eigenvalues {0.0, 0.04} -> 1 spurious!
        Tp = JointCompress._orth_complement(reshape(dp, 3, 1))
        ev_p = eigvals(Hermitian(Tp' * H3 * Tp))
        @test count(e -> win3[1] <= e <= win3[2], ev_p) == 2
        # Deleting d- alone -> eigenvalues {0.0, 0.04} -> 1 spurious!
        Tm = JointCompress._orth_complement(reshape(dm, 3, 1))
        ev_m = eigvals(Hermitian(Tm' * H3 * Tm))
        @test count(e -> win3[1] <= e <= win3[2], ev_m) == 2
        # Deleting [d+, d-] jointly -> eigenvalue {0.04} -> exact 0/0!
        Tpm = JointCompress._orth_complement(hcat(dp, dm))
        ev_pm = eigvals(Hermitian(Tpm' * H3 * Tpm))
        @test length(ev_pm) == 1 && isapprox(ev_pm[1], 0.04; atol=1e-13)

        # 2. Random 14x14 Hermitian block-inertia verification for ranks r = 1, 2, 3, 6
        rng = MersenneTwister(149)
        n_ok = 0
        for r in (1, 2, 3, 6)
            for _ in 1:16
                A = randn(rng, ComplexF64, 14, 14)
                H = 0.5 .* (A .+ A')
                F = eigen(Hermitian(H))
                Q = Matrix{ComplexF64}(qr(randn(rng, ComplexF64, 14, r)).Q)[:, 1:r]
                T = JointCompress._orth_complement(Q)
                evT = eigvals(Hermitian(T' * H * T))
                BU = Q' * F.vectors
                for x in (-2.0, 0.15, 2.3)
                    sc = JointCompress.block_inertia_screen(F.values, BU, x)
                    if sc.ok
                        @test sc.n_less == count(<(x), evT)
                        n_ok += 1
                    end
                end
            end
        end
        @test n_ok > 150
    end

    @testset "T148: Standalone compressed delivery save/reload at nw_sub x nw_sub" begin
        rng = MersenneTwister(148)
        nw = 6; nR = 3
        R_mat = Float64[0 0 0; 1 0 0; -1 0 0]
        H0_flat = zeros(ComplexF64, nw * nw, nR)
        A0 = randn(rng, ComplexF64, nw, nw); H00 = 0.5 .* (A0 .+ A0')
        A1 = 0.2 .* randn(rng, ComplexF64, nw, nw)
        H0_flat[:, 1] .= vec(H00); H0_flat[:, 2] .= vec(A1); H0_flat[:, 3] .= vec(A1')
        F1 = zeros(ComplexF64, nw * nw, nR)
        B0 = 0.1 .* randn(rng, ComplexF64, nw, nw); F1[:, 1] .= vec(0.5 .* (B0 .+ B0'))
        op = (; nw, nR, R_mat, H0_flat, F_axes=Dict(1=>F1), F_ridx=Dict(1=>[1,2,3]), axis_L=Dict(1=>4, 2=>4, 3=>4), pairs_kept=Dict(1=>3), pairs_total=Dict(1=>3))
        deliv_p = ShiftedDeliveryIO.DeliveredOperator(:factored, nw, op, (0.75, 0.0, 0.0), 0.5, nothing, Dict{String,Any}(), "")
        T = Matrix{ComplexF64}(qr(randn(rng, ComplexF64, nw, nw - 2)).Q)[:, 1:(nw - 2)]
        deliv_sub = FixedBasisCompress.compress_delivered_operator(deliv_p, T)
        mktempdir() do td
            JointCompress.save_compressed_delivery(td, deliv_sub, T; parent_dir="/tmp/fake_parent")
            reloaded = ShiftedDeliveryIO.load_delivered_operator(td)
            @test reloaded.nw == nw - 2
            ks = [[0.11, 0.23, 0.37], [0.42, 0.17, 0.61]]
            ev_mem = ShiftedDeliveryIO.eval_delivered_kpoints(deliv_sub, ks)
            ev_rel = ShiftedDeliveryIO.eval_delivered_kpoints(reloaded, ks)
            @test maximum(maximum(abs.(ev_mem[i] .- ev_rel[i])) for i in eachindex(ks)) < 1e-13
        end
    end

    @testset "T147 & T150: S-orthonormalization, real seed transport & singular T_ref truncated polar" begin
        rng = MersenneTwister(147)
        n = 10; nw = 5
        S = Matrix{ComplexF64}(I, n, n) .+ 0.05 .* (A -> 0.5 .* (A .+ A'))(randn(rng, ComplexF64, n, n))
        Q_raw = randn(rng, ComplexF64, n, nw)
        ort = ResidualWiring.orthonormalize_S_basis(Q_raw, S)
        @test ort.raw_orth_err > 0.1
        @test norm(ort.Q_orth' * S * ort.Q_orth - Matrix{ComplexF64}(I, nw, nw)) < 1e-12

        # Transport real seeds (r=0 swap and r=2 expand) vs empty seeds
        U_list = [Matrix{ComplexF64}(qr(randn(rng, ComplexF64, 8, 4)).Q)[:, 1:4] for _ in 1:2]
        E_list = [collect(range(-1.0, 2.0; length=8)) for _ in 1:2]
        edges = [[(2, Matrix{ComplexF64}(I, 8, 8))], [(1, Matrix{ComplexF64}(I, 8, 8))]]
        empty_tr = ResidualWiring.transport_seeds_to_mesh(U_list, E_list, [zeros(ComplexF64, 8, 0), zeros(ComplexF64, 8, 0)], edges, (0.0, 0.5); expand_r=2)
        @test !empty_tr.has_seeds
        seed1 = randn(rng, ComplexF64, 8, 2)
        sw_tr = ResidualWiring.transport_seeds_to_mesh(U_list, E_list, [seed1, zeros(ComplexF64, 8, 0)], edges, (0.0, 0.5); expand_r=0, n_swap=1)
        @test sw_tr.ok && sw_tr.nw_out == 4
        ex_tr = ResidualWiring.transport_seeds_to_mesh(U_list, E_list, [seed1, zeros(ComplexF64, 8, 0)], edges, (0.0, 0.5); expand_r=2)
        @test ex_tr.ok && ex_tr.nw_out == 6

        # T150.3: Singular T_ref truncated polar must return finite orthonormal U_out
        edges_w = [[(2, Matrix{ComplexF64}(I, 8, 8), 1.0)], [(1, Matrix{ComplexF64}(I, 8, 8), 1.0)]]
        T_sing = zeros(ComplexF64, 4, 3); T_sing[1, 1] = 1.0 # rank-1 singular reference!
        pr = FixedBasisCompress.smooth_neighbor_subspace_prune(U_list, edges_w, [[2], [2]], 3; T_ref=T_sing)
        @test pr.ok && all(U -> all(isfinite, U) && norm(U' * U - I) < 1e-11, pr.U_out)
    end

    @testset "T151: Analytic dH/dk vs central finite difference with beta cross-terms (< 1e-9)" begin
        rng = MersenneTwister(151)
        nw = 5; nR = 5
        R_mat = Float64[0 0 0; 1 0 0; -1 0 0; 0 1 0; 0 -1 0]
        function _rand_herm_R()
            F = zeros(ComplexF64, nw * nw, nR)
            A0 = randn(rng, ComplexF64, nw, nw); F[:, 1] .= vec(0.5 .* (A0 .+ A0'))
            A1 = 0.2 .* randn(rng, ComplexF64, nw, nw); F[:, 2] .= vec(A1); F[:, 3] .= vec(A1')
            A2 = 0.15 .* randn(rng, ComplexF64, nw, nw); F[:, 4] .= vec(A2); F[:, 5] .= vec(A2')
            return F
        end
        op = (; nw, nR, R_mat, H0_flat=_rand_herm_R(),
                F_axes=Dict(1=>_rand_herm_R(), 2=>_rand_herm_R(), 3=>_rand_herm_R()),
                F_ridx=Dict(1=>collect(1:nR), 2=>collect(1:nR), 3=>collect(1:nR)),
                axis_L=Dict(1=>5, 2=>5, 3=>5))
        deliv = ShiftedDeliveryIO.DeliveredOperator(:factored, nw, op, (0.75, 0.80, 0.65), 0.85, nothing, Dict{String,Any}(), "")
        ks = [[0.13, 0.27, 0.41], [0.31, 0.19, 0.63]]
        res = AnalyticVelocity.eval_delivered_H_and_dH(deliv, ks)
        h = 1e-6
        max_rel = 0.0
        for (ik, k) in enumerate(ks)
            for j in 1:3
                kp = copy(k); kp[j] += h
                km = copy(k); km[j] -= h
                Hp = AnalyticVelocity.eval_delivered_H_and_dH(deliv, [kp]).Hs[1]
                Hm = AnalyticVelocity.eval_delivered_H_and_dH(deliv, [km]).Hs[1]
                dH_fd = (Hp .- Hm) ./ (2 * h)
                rel = norm(res.dH_frac[ik][j] .- dH_fd) / max(1e-12, norm(dH_fd))
                max_rel = max(max_rel, rel)
            end
        end
        @test max_rel < 1e-9
    end
end
