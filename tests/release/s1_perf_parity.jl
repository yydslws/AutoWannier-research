using Test, LinearAlgebra, SparseArrays, Random

if !isdefined(@__MODULE__, :kmesh)
    include(joinpath(@__DIR__, "..", "..", "kmesh.jl"))
end
if !isdefined(@__MODULE__, :spread_functional)
    include(joinpath(@__DIR__, "..", "..", "spread_functional.jl"))
end
if !isdefined(@__MODULE__, :maximally_localized)
    include(joinpath(@__DIR__, "..", "..", "maximally_localized.jl"))
end
if !isdefined(@__MODULE__, :scdm_entanglement)
    include(joinpath(@__DIR__, "..", "..", "scdm_entanglement.jl"))
end

@testset "Wave 3 S1 perf cleanups exact parity & concurrency" begin
    rng = MersenneTwister(20261214)

    @testset "kmesh.mul_adjoint_csc_sum! & get_overlap real-FMA parity" begin
        n = 320; nb = 16
        # Build Hermitian real S_R dict: S(0) symmetric, S(-R) = S(R)'
        A0 = sprand(rng, Float64, n, n, 0.04)
        S0 = 0.5 * (A0 + A0') + 2.0 * spdiagm(0 => ones(Float64, n))
        A1 = sprand(rng, Float64, n, n, 0.02)
        S_R = Dict{Vector{Int}, SparseMatrixCSC{Float64, Int}}(
            [0, 0, 0] => S0,
            [1, 0, 0] => A1,
            [-1, 0, 0] => SparseMatrixCSC(A1'),
        )
        @test kmesh.is_hermitian_R_dict(S_R)
        C = randn(rng, ComplexF64, n, nb)
        k1, k2, k3 = 0.25, 0.125, 0.0
        Y_ref = zeros(ComplexF64, n, nb)
        for (r, v) in S_R
            mul!(Y_ref, v, C, cis(2π * (k1*r[1] + k2*r[2] + k3*r[3])), one(ComplexF64))
        end
        B_ref = Matrix{ComplexF64}(Y_ref')
        B_fast = kmesh.mul_adjoint_csc_sum!(Matrix{ComplexF64}(C'), S_R, k1, k2, k3, true)
        @test norm(B_fast - B_ref) / norm(B_ref) < 1e-14

        # Check get_overlap parity against naive reference
        C2 = randn(rng, ComplexF64, n, nb)
        eg = [C, C2]
        ks = [0.0 0.5; 0.0 0.0; 0.0 0.0]
        rlat = Matrix{Float64}(I, 3, 3)
        pos = rand(rng, 3, n)
        bvec = [0.5, 0.0]
        M_fast = kmesh.get_overlap(eg, 1, 2, S_R, ks, rlat, pos, bvec; symR=true)
        # Reference via non-sym fallback (explicit adjoint)
        M_ref = kmesh.get_overlap(eg, 1, 2, S_R, ks, rlat, pos, bvec; symR=false)
        @test norm(M_fast - M_ref) / max(norm(M_ref), 1e-12) < 1e-14
    end

    @testset "scdm_entanglement._lowdin_sqrt_mul exact parity" begin
        n = 96; nb = 14
        A = sprand(rng, ComplexF64, n, n, 0.1)
        S = 0.5 * (A + A') + 4.0 * spdiagm(0 => ones(ComplexF64, n))
        Ck = randn(rng, ComplexF64, n, nb)
        Y_ref = sqrt(Hermitian(Matrix((S + S') / 2))) * Ck
        Y_fast = scdm_entanglement._lowdin_sqrt_mul(S, Ck)
        @test norm(Y_fast - Y_ref) / norm(Y_ref) < 1e-13
        # Also dense matrix input
        Y_dense = scdm_entanglement._lowdin_sqrt_mul(Matrix(S), Ck)
        @test norm(Y_dense - Y_ref) / norm(Y_ref) < 1e-13
    end

    @testset "scdm_entanglement._qrcp_mgs_pivots exact pivot parity" begin
        # 1) Well-conditioned wide matrix
        m, n = 20, 400
        A = randn(rng, ComplexF64, m, n)
        for i in 1:m; A[i, :] .*= exp(-0.15 * (i - 1)); end
        p_lap = Vector{Int}(qr!(copy(A), ColumnNorm()).p[1:12])
        p_mgs = scdm_entanglement._qrcp_mgs_pivots(A, 12)
        @test p_mgs == p_lap
        # 2) Localized / near-collinear columns triggering cancellation safeguard
        B = zeros(ComplexF64, 16, 300)
        for j in 1:300
            B[:, j] = randn(rng, ComplexF64, 16) * (j <= 20 ? 1.0 : 1e-3)
        end
        B[:, 21] = B[:, 1] + 1e-7 * randn(rng, ComplexF64, 16)
        p_lap2 = Vector{Int}(qr!(copy(B), ColumnNorm()).p[1:10])
        p_mgs2 = scdm_entanglement._qrcp_mgs_pivots(B, 10)
        s_lap2 = minimum(eigvals(Hermitian(B[:, p_lap2]' * B[:, p_lap2])))
        s_mgs2 = minimum(eigvals(Hermitian(B[:, p_mgs2]' * B[:, p_mgs2])))
        @test abs(s_mgs2 - s_lap2) / max(s_lap2, 1e-12) < 1e-10
    end

    @testset "scdm_entanglement concurrent single-flight cache safety" begin
        scdm_entanglement.clear_cache!()
        n = 48; nb = 10; nk = 4
        E = [collect(range(-2.0, 2.0, length=nb)) for _ in 1:nk]
        C = [Matrix(qr(randn(rng, ComplexF64, n, nb)).Q) for _ in 1:nk]
        S = [Matrix{ComplexF64}(I, n, n) for _ in 1:nk]
        nws = [4, 6, 8]
        results = Vector{Any}(undef, length(nws))
        @sync for (i, nw) in enumerate(nws)
            Threads.@spawn begin
                cfg = Dict{String,Any}(
                    "scdm_basis" => "lowdin", "scdm_entanglement" => "erfc",
                    "scdm_mu" => 0.0, "scdm_sigma" => 1.0, "num_wann" => nw,
                    "scdm_anchor" => "optimal", "kmesh" => [2, 2, 1],
                )
                results[i] = scdm_entanglement.construct(E, C, cfg; overlaps=S)
            end
        end
        for (i, nw) in enumerate(nws)
            U, aud = results[i]
            @test length(U) == nk
            @test size(U[1]) == (nb, nw)
            @test maximum(norm(u' * u - I) for u in U) < 1e-12
        end
        scdm_entanglement.clear_cache!()
    end

    @testset "spread_functional symmetric gradient & mlwf_backend combined eval parity" begin
        nk = 4; nb = 6; nw = 4
        B = Matrix{Float64}(I, 3, 3)
        C = [Matrix(qr(randn(rng, ComplexF64, 8, nb)).Q) for _ in 1:nk]
        S = Dict([0, 0, 0] => spdiagm(0 => ones(Float64, 8)))
        K = kmesh.get_kpoints([2, 2, 1], B, C, S, rand(rng, 3, 8))
        U = [Matrix(qr(randn(rng, ComplexF64, nb, nw)).Q) for _ in 1:nk]
        ws = spread_functional.build_spread_workspace(K, nb, nw)
        @test ws.all_symmetric
        U_arr = cat(U...; dims=3)
        G_fast = zeros(ComplexF64, nb, nw, nk)
        for sform in ("standard", "log")
            om_fast = spread_functional.omega_and_grad!(ws, 1.0, G_fast, U_arr; spread_form=sform)
            om_ref = spread_functional.get_Omega(K, U; spread_form=sform)
            @test abs(om_fast - om_ref) < 1e-12 * max(1.0, abs(om_ref))
            # Check against finite difference on a random direction
            dU = randn(rng, ComplexF64, nb, nw, nk)
            eps = 1e-7
            f_p = spread_functional.omega_and_grad!(ws, 1.0, nothing, U_arr .+ eps .* dU; spread_form=sform)
            f_m = spread_functional.omega_and_grad!(ws, 1.0, nothing, U_arr .- eps .* dU; spread_form=sform)
            fd = (f_p - f_m) / (2 * eps)
            an = real(sum(conj.(G_fast) .* dU))
            @test abs(fd - an) / max(1.0, abs(an)) < 1e-6
            # Check mlwf_backend._omega_and_projected_gradient matches projected_gradient
            om_mb, g_mb = maximally_localized._omega_and_projected_gradient(ws, copy(U_arr), similar(G_fast), K, U; spread_form=sform)
            g_ref = maximally_localized.projected_gradient(K, U; spread_form=sform)
            @test abs(om_mb - om_ref) < 1e-12 * max(1.0, abs(om_ref))
            @test abs(g_mb - g_ref) < 1e-12 * max(1.0, g_ref)
        end
    end
end
