using Test, LinearAlgebra, Random

const REPO_ROOT = dirname(@__DIR__)
include(joinpath(REPO_ROOT, "kmesh.jl"))
include(joinpath(REPO_ROOT, "spread_functional.jl"))
include(joinpath(REPO_ROOT, "maximally_localized.jl"))
include(joinpath(REPO_ROOT, "subspace_opt.jl"))
include(joinpath(REPO_ROOT, "workflow", "subspace_policy.jl"))

using .SubspacePolicy

"""Build a minimal valid 1D KPoints chain for synthetic SplitJointManifold tests."""
function _make_synthetic_kchain(nk::Int, nb::Int; seed::Int=20261217)
    rng = MersenneTwister(seed)
    ks = zeros(Float64, 3, nk)
    for k in 1:nk
        ks[1, k] = (k - 1) / nk
    end
    # Nearly identity overlaps (smooth unitary drift along k) so subspace is genuinely localizable
    A = randn(rng, ComplexF64, nb, nb) * 0.03
    Q_step = exp(0.5 * (A - A'))
    K = Vector{kmesh.KPoint}(undef, nk)
    for k in 1:nk
        kp = mod1(k + 1, nk)
        km = mod1(k - 1, nk)
        nbrs = [
            kmesh.Neighbor(kp, [1.0, 0.0, 0.0], 0.5, Matrix{ComplexF64}(Q_step)),
            kmesh.Neighbor(km, [-1.0, 0.0, 0.0], 0.5, Matrix{ComplexF64}(Q_step')),
        ]
        K[k] = kmesh.KPoint(k, length(nbrs), nbrs)
    end
    return K
end

@testset "SubspacePolicy frozen_margin & Index-Consistent Split Pooling" begin
    @testset "1. choose_frozen_margin preserves >=30% unfrozen buffer when nf(k) varies" begin
        e1 = collect(range(-1.0, 1.0; length=40))
        e2 = vcat(collect(range(-1.0, -0.25; length=10)), collect(range(-0.18, 0.18; length=10)), collect(range(0.25, 1.0; length=20)))
        E_var = [e1, e2]
        @test choose_frozen_margin(E_var, (-0.2, 0.2), 20) == 0.0
        @test choose_frozen_margin(E_var, (-0.2, 0.2), 40) > 0.0
        E_const = [[-1.0, -0.5, 0.0, 0.05, 0.5, 1.0], [-1.0, -0.5, 0.01, 0.06, 0.5, 1.0]]
        @test choose_frozen_margin(E_const, (-0.1, 0.1), 5) == 0.5
        @test choose_frozen_margin(E_var, (-0.2, 0.2), 20; requested_margin=0.15) == 0.15
        # Gapless two-sided varying-nf metal (Cu_4x4x4_Ni regression): automatic margin must be 0.0
        # even when nw is large so N_span is not inflated; explicit requested_margin still overrides.
        E_metal = [collect(range(-1.0, 1.0; length=201)), collect(range(-1.0, 1.0; length=201)) .+ 0.005]
        @test choose_frozen_margin(E_metal, (-0.25, 0.25), 128) == 0.0
        @test choose_frozen_margin(E_metal, (-0.25, 0.25), 128; requested_margin=0.15) == 0.15
    end

    @testset "2. compute_index_consistent_split_pools: metal, VBM-only, CBM-only, and nw < N_span" begin
        # (a) Two-sided metal mimicking Cu_4x4x4_Ni: global b_lo in [101..105], b_hi in [106..110] -> N_span = 10
        E_m = [
            collect(range(-2.0, 2.0; length=24)),
            collect(range(-2.0, 2.0; length=24)),
            collect(range(-2.0, 2.0; length=24)),
        ]
        # Global offsets = [95, 95, 95]; local frz = [6..11], [8..13], [10..15] -> global [101..106], [103..108], [105..110]
        frz_m = [collect(6:11), collect(8:13), collect(10:15)]
        offs_m = [95, 95, 95]
        plan_m = compute_index_consistent_split_pools(E_m, frz_m, offs_m, 14)
        @test !isnothing(plan_m)
        @test plan_m.n_span == 10
        @test plan_m.B_max - plan_m.B_min + 1 == 14
        @test plan_m.policy == "metal_symmetric"
        for k in 1:3
            @test plan_m.nrv[k] + length(frz_m[k]) + plan_m.nrc[k] == 14
            @test offs_m[k] + first(frz_m[k]) - plan_m.nrv[k] == plan_m.B_min
            @test offs_m[k] + last(frz_m[k]) + plan_m.nrc[k] == plan_m.B_max
        end
        # nw = 9 < N_span = 10 -> returns nothing (triggers safe fallback to joint_manifold)
        @test isnothing(compute_index_consistent_split_pools(E_m, frz_m, offs_m, 9))

        # (b) VBM-only band-edge window mimicking GaP_4x4x4: b_hi == 576 constant, gap above, b_lo varies [571..575]
        E_vbm = [
            vcat(collect(range(-2.0, -0.02; length=16)), collect(range(2.20, 3.0; length=8))),
            vcat(collect(range(-2.0, -0.02; length=16)), collect(range(2.20, 3.0; length=8))),
        ]
        frz_v = [collect(11:16), collect(15:16)]
        offs_v = [560, 560] # global b_hi = 576 at both k, b_lo = 571, 575 -> N_span = 6
        plan_v = compute_index_consistent_split_pools(E_vbm, frz_v, offs_v, 10)
        @test !isnothing(plan_v)
        @test plan_v.policy == "vbm_valence_only"
        @test plan_v.B_max == 576
        @test plan_v.nrc == [0, 0] # ZERO cross-gap conduction bands!
        @test plan_v.nrv == [4, 8]
        @test all(k -> plan_v.nrv[k] + length(frz_v[k]) + plan_v.nrc[k] == 10, 1:2)

        # (c) CBM-only band-edge window: gap below, b_lo constant -> nrv == [0, 0]
        E_cbm = [
            vcat(collect(range(-3.0, -2.0; length=8)), collect(range(0.10, 2.0; length=16))),
            vcat(collect(range(-3.0, -2.0; length=8)), collect(range(0.10, 2.0; length=16))),
        ]
        frz_c = [collect(9:14), collect(9:10)]
        offs_c = [100, 100]
        plan_c = compute_index_consistent_split_pools(E_cbm, frz_c, offs_c, 10)
        @test !isnothing(plan_c)
        @test plan_c.policy == "cbm_conduction_only"
        @test plan_c.B_min == 109
        @test plan_c.nrv == [0, 0]
        @test plan_c.nrc == [4, 8]
    end

    @testset "3. resolve_subspace_opt_mode selects index-consistent split vs safe fallback" begin
        E_m = [collect(range(-1.0, 1.0; length=24)), collect(range(-1.4, 1.4; length=24)) .+ 0.35]
        # With global offsets and nw >= N_span -> index-consistent split_joint_manifold!
        m1, r1, p1 = resolve_subspace_opt_mode("split_joint_manifold", E_m, (-0.25, 0.25), [-0.25, 0.25], 0.0;
                                               global_offsets=[100, 100], nw=14)
        @test m1 == "split_joint_manifold"
        @test startswith(r1, "index_consistent_")
        @test !isnothing(p1)

        # With nw < N_span -> graceful fallback to joint_manifold
        m2, r2, p2 = resolve_subspace_opt_mode("split_joint_manifold", E_m, (-0.25, 0.25), [-0.25, 0.25], 0.0;
                                               global_offsets=[100, 100], nw=6)
        @test m2 == "joint_manifold"
        @test r2 == "insufficient_span_for_split"
        @test isnothing(p2)

        # Without global_offsets on varying nf -> safe fallback to joint_manifold
        m3, r3, p3 = resolve_subspace_opt_mode("split_joint_manifold", E_m, (-0.25, 0.25), [-0.25, 0.25], 0.0)
        @test m3 == "joint_manifold"
        @test r3 == "varying_nf_across_k"
        @test isnothing(p3)

        # Isolated magic-angle moire flat bands with 22 meV remote gaps (TBG11164_relaxed regression):
        # stays isolated_constant_nf with zero inertia calls required.
        E_tbg = [
            [-0.10, -0.022, 0.000, 0.001, 0.033, 0.034, 0.057, 0.12],
            [-0.12, -0.097, 0.008, 0.009, 0.017, 0.018, 0.121, 0.18],
        ]
        m4, r4, p4 = resolve_subspace_opt_mode("split_joint_manifold", E_tbg, (-0.01, 0.045), [-0.01, 0.045], 0.0)
        @test m4 == "split_joint_manifold"
        @test r4 == "isolated_constant_nf"
        @test isnothing(p4)
    end

    @testset "4. End-to-end optimize_split_joint_manifold with index-consistent pools & nrc==0" begin
        nk, nb, nw = 4, 16, 8
        K = _make_synthetic_kchain(nk, nb)

        # (a) Synthetic varying-nf metal: global slice [4..11] (width 8) across all 4 k-points
        E_syn = [collect(range(-1.0, 1.0; length=nb)) for _ in 1:nk]
        frz_syn = [collect(5:8), collect(6:9), collect(7:10), collect(6:10)]
        offs_syn = fill(0, nk)
        plan = compute_index_consistent_split_pools(E_syn, frz_syn, offs_syn, nw)
        @test !isnothing(plan)
        U_init = [Matrix{ComplexF64}(I, nb, nb)[:, plan.B_min:plan.B_max] for _ in 1:nk]
        U_out, audit = subspace_opt.optimize_split_joint_manifold(
            K, U_init, frz_syn, frz_syn;
            energies=E_syn, iters=30, seconds=10.0, optimizer="lbfgs",
            split_nrv=plan.nrv, split_nrc=plan.nrc,
        )
        @test audit["mode"] == "split_joint_manifold"
        @test audit["nrv_min"] == minimum(plan.nrv)
        @test audit["nrc_max"] == maximum(plan.nrc)
        for k in 1:nk
            @test norm(U_out[k]' * U_out[k] - I) < 1e-10
            F = Matrix{ComplexF64}(I, nb, nb)[:, frz_syn[k]]
            @test norm((I - U_out[k] * U_out[k]') * F) < 1e-10
        end

        # (b) Synthetic VBM-only with nrc == [0, 0, 0, 0] (pure valence buffer)
        E_vbm = [vcat(collect(range(-2.0, -0.1; length=12)), collect(range(2.0, 3.0; length=4))) for _ in 1:nk]
        frz_v = [collect(10:12), collect(9:12), collect(11:12), collect(10:12)]
        plan_v = compute_index_consistent_split_pools(E_vbm, frz_v, offs_syn, nw)
        @test !isnothing(plan_v)
        @test plan_v.nrc == [0, 0, 0, 0]
        U_init_v = [Matrix{ComplexF64}(I, nb, nb)[:, plan_v.B_min:plan_v.B_max] for _ in 1:nk]
        U_out_v, audit_v = subspace_opt.optimize_split_joint_manifold(
            K, U_init_v, frz_v, frz_v;
            energies=E_vbm, iters=30, seconds=10.0, optimizer="lbfgs",
            split_nrv=plan_v.nrv, split_nrc=plan_v.nrc,
        )
        @test audit_v["nrc_min"] == 0 && audit_v["nrc_max"] == 0
        for k in 1:nk
            # Conduction rows (13..16) MUST be identically zero (zero cross-gap mixing!)
            @test maximum(abs, U_out_v[k][13:16, :]) == 0.0
            F = Matrix{ComplexF64}(I, nb, nb)[:, frz_v[k]]
            @test norm((I - U_out_v[k] * U_out_v[k]') * F) < 1e-10
        end
    end
end
