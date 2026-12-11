# Unit tests for QO prototype (qo_init, qo_shells, and job_scdm_entanglement qo branch)
using Test, LinearAlgebra, SparseArrays, Random

const REPO_ROOT = dirname(dirname(@__DIR__))
include(joinpath(REPO_ROOT, "workflow", "fewband.jl"))
include(joinpath(@__DIR__, "qo_shells.jl"))

@testset "QO prototype unit tests" begin
    @testset "qo_init mathematical properties" begin
        rng = MersenneTwister(42)
        n_ao = 12
        nb = 10
        nw = 6
        nk = 4
        # Build SPD overlap S and orthonormalized eigenstates C (C' S C = I)
        E = Vector{Vector{Float64}}(undef, nk)
        C = Vector{Matrix{ComplexF64}}(undef, nk)
        S = Vector{Matrix{ComplexF64}}(undef, nk)
        for k in 1:nk
            R = randn(rng, ComplexF64, n_ao, n_ao)
            Sk = Hermitian(R' * R / n_ao + 1.5 * I)
            Hk = Hermitian(randn(rng, ComplexF64, n_ao, n_ao) |> x -> (x + x') / 2)
            F = eigen(Hk, Sk)
            E[k] = F.values[1:nb]
            C[k] = F.vectors[:, 1:nb]
            S[k] = Matrix(Sk)
        end
        ids = [1, 2, 4, 5, 7, 10]
        # Cover all edge cases across k: nf=0, nf=2, nf=nw (6), nf=3
        frozen_ids = [Int[], [2, 3], [1, 2, 3, 4, 5, 6], [3, 4, 5]]
        cfg = Dict{String,Any}("num_wann" => nw, "qo_projector_ids" => ids)
        U, audit, A_all = job.qo_init(E, C, S, frozen_ids, cfg)
        @test audit["method"] == "qo"
        @test audit["frozen_min"] == 0
        @test audit["frozen_max"] == 6
        for k in 1:nk
            Uk = U[k]
            @test size(Uk) == (nb, nw)
            # Orthonormality
            @test norm(Uk' * Uk - I) < 1e-12
            # Exact frozen preservation
            fr = frozen_ids[k]
            if !isempty(fr)
                Fk = Matrix{ComplexF64}(I, nb, nb)[:, fr]
                @test norm(Fk - Uk * (Uk' * Fk)) < 1e-12
            end
            # Lowdin gauge: U_k' * A_k must be Hermitian positive semidefinite!
            M = Uk' * A_all[k]
            @test norm(M - M') < 1e-11
            @test minimum(eigvals(Hermitian((M + M') / 2))) >= -1e-12
            # Optimality of complement: random complement cannot beat QO total overlap
            if 0 < length(fr) < nw
                free = setdiff(1:nb, fr)
                nr = nw - length(fr)
                qo_ov = sum(abs2, Uk' * A_all[k])
                for _ in 1:5
                    Qrand = zeros(ComplexF64, nb, nw)
                    for (j, b) in enumerate(fr); Qrand[b, j] = 1.0; end
                    Qr = Matrix(qr(randn(rng, ComplexF64, length(free), nr)).Q)
                    Qrand[free, length(fr)+1:nw] = Qr
                    @test qo_ov + 1e-10 >= sum(abs2, Qrand' * A_all[k])
                end
            end
        end
        # Edge case: nw == nb
        cfg_full = Dict{String,Any}("num_wann" => nb, "qo_projector_ids" => collect(1:nb))
        U_full, _, _ = job.qo_init(E, C, S, frozen_ids, cfg_full)
        for k in 1:nk
            @test norm(U_full[k]' * U_full[k] - I) < 1e-12
            @test norm(U_full[k] * U_full[k]' - I) < 1e-12
        end
    end

    @testset "qo_shells spinless and spinful" begin
        @test species_to_Z("Fe") == 26
        @test species_to_Z("83") == 83
        @test valence_ls_for_Z(1) == [0]
        @test valence_ls_for_Z(20) == [0]
        @test valence_ls_for_Z(6) == [0, 1]
        @test valence_ls_for_Z(26) == [0, 2]
        @test valence_ls_for_Z(83) == [0, 1]

        mote2_soc = joinpath(REPO_ROOT, "tests", "MoTe2_soc", "preprocessed")
        if isdir(mote2_soc)
            d = solver_inputs(mote2_soc)
            sh = parse_qo_shells(mote2_soc, d.counts; spinful=true)
            @test !isempty(sh)
            @test sum(length(s.orbs) for s in sh) == d.n
            @test all(s -> iseven(length(s.orbs)), sh)
        end
    end
end
println("ALL QO UNIT TESTS PASSED")
