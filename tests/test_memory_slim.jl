using Test, LinearAlgebra, SparseArrays, Random, Pardiso

module _MemTestHost
    using LinearAlgebra, SparseArrays, Random, Pardiso, Arpack, LinearMaps, JSON, HDF5
    include(joinpath(@__DIR__, "..", "scdm_utils.jl"))
    include(joinpath(@__DIR__, "..", "workflow", "solver_backend.jl"))
    module _Job
        using LinearAlgebra, SparseArrays, Random, Pardiso, Arpack, LinearMaps, JSON, HDF5
        include(joinpath(@__DIR__, "..", "jobs", "near_fermi.jl"))
        include(joinpath(@__DIR__, "..", "workflow", "mixed_precision_solver.jl"))
    end
end

const M = _MemTestHost._Job
const SB = _MemTestHost

@testset "WP4 Memory Slimming & FP32 Direct Backend Tests" begin
    @testset "1. Two-pass bloch_sparse & bloch_sparse_real parity (asymmetric R patterns)" begin
        rng = MersenneTwister(20261217)
        n = 48
        # Build blocks with deliberately asymmetric patterns across R and -R
        B0 = sprand(rng, ComplexF64, n, n, 0.12)
        B1 = sprand(rng, ComplexF64, n, n, 0.08)
        B2 = sprand(rng, ComplexF64, n, n, 0.07)
        blocks_c = Dict([0, 0, 0] => B0, [1, 0, 0] => B1, [0, -1, 1] => B2)
        k = [0.17, -0.31, 0.43]
        a_ref = sum(cis(2π * dot(k, r)) * v for (r, v) in blocks_c)
        ref_c = SparseMatrixCSC{ComplexF64,Int}((a_ref + a_ref') / 2)
        got_c = M.bloch_sparse(blocks_c, k)
        @test maximum(abs.(Matrix(got_c) .- Matrix(ref_c))) < 1e-13
        @test maximum(abs.(imag.(diag(Matrix(got_c))))) == 0.0
        @test norm(Matrix(got_c) - Matrix(got_c)') < 1e-13

        # Real TRIM case
        R0 = sprand(rng, Float64, n, n, 0.12)
        R1 = sprand(rng, Float64, n, n, 0.09)
        blocks_r = Dict([0, 0, 0] => R0, [1, 0, 0] => R1, [0, 1, 1] => sprand(rng, Float64, n, n, 0.05))
        kt = [0.5, 0.0, 0.5]
        ar_ref = sum(Float64(round(cos(2π * dot(kt, r)))) * v for (r, v) in blocks_r)
        ref_r = SparseMatrixCSC{Float64,Int}(0.5 .* (ar_ref + transpose(ar_ref)))
        got_r = M.bloch_sparse_real(blocks_r, kt)
        @test maximum(abs.(Matrix(got_r) .- Matrix(ref_r))) < 1e-13
        @test norm(Matrix(got_r) - transpose(Matrix(got_r))) < 1e-13
    end

    @testset "2. fused_shifted_csc parity & structural invariance under cancellation" begin
        rng = MersenneTwister(42)
        n = 40
        H = sprand(rng, ComplexF64, n, n, 0.15)
        H = 0.5 * (H + H')
        S = sprand(rng, ComplexF64, n, n, 0.10)
        S = 0.5 * (S + S') + 5.0 * spdiagm(0 => ones(ComplexF64, n))
        sigma = 1.37
        A_fused = M.fused_shifted_csc(H, S, sigma)
        A_ref = H - ComplexF64(sigma) * S
        @test maximum(abs.(Matrix(A_fused) .- Matrix(A_ref))) < 1e-13

        # Structural invariance when sigma cancels an entry exactly
        H2 = sparse([1, 2, 1, 2], [1, 2, 2, 1], [2.0, 3.0, 1.0, 1.0], 2, 2)
        S2 = sparse([1, 2, 1, 2], [1, 2, 2, 1], [1.0, 1.0, 0.5, 0.5], 2, 2)
        A_cancel = M.fused_shifted_csc(H2, S2, 2.0)
        A_other = M.fused_shifted_csc(H2, S2, 1.0)
        @test A_cancel.colptr == A_other.colptr
        @test A_cancel.rowval == A_other.rowval
    end

    @testset "3. extract_tril_fp32 bit-for-bit parity with Pardiso.get_matrix" begin
        rng = MersenneTwister(7)
        n = 30
        Ac = sprand(rng, ComplexF64, n, n, 0.25)
        Ac = 0.5 * (Ac + Ac') + 3.0 * spdiagm(0 => ones(ComplexF64, n))
        # Ensure genuinely nonzero imaginary off-diagonals
        @test maximum(abs.(imag.(Ac.nzval))) > 0.1
        ps_c = MKLPardisoSolver()
        set_matrixtype!(ps_c, Pardiso.COMPLEX_HERM_INDEF)
        pardisoinit(ps_c); fix_iparm!(ps_c, :N)
        ref_c = get_matrix(ps_c, SparseMatrixCSC{ComplexF32,Int}(Ac.m, Ac.n, copy(Ac.colptr), copy(Ac.rowval), ComplexF32.(Ac.nzval)), :N)
        got_c = M.extract_tril_fp32(Ac)
        @test got_c.colptr == ref_c.colptr
        @test got_c.rowval == ref_c.rowval
        @test got_c.nzval == ref_c.nzval

        Ar = sprand(rng, Float64, n, n, 0.25)
        Ar = 0.5 * (Ar + transpose(Ar)) + 3.0 * spdiagm(0 => ones(Float64, n))
        ps_r = MKLPardisoSolver()
        set_matrixtype!(ps_r, Pardiso.REAL_SYM_INDEF)
        pardisoinit(ps_r); fix_iparm!(ps_r, :N)
        ref_r = get_matrix(ps_r, SparseMatrixCSC{Float32,Int}(Ar.m, Ar.n, copy(Ar.colptr), copy(Ar.rowval), Float32.(Ar.nzval)), :N)
        got_r = M.extract_tril_fp32(Ar)
        @test got_r.colptr == ref_r.colptr
        @test got_r.rowval == ref_r.rowval
        @test got_r.nzval == ref_r.nzval
    end

    @testset "4. near_fermi_mixed_precision complex Hermitian & real symmetric accuracy" begin
        rng = MersenneTwister(123)
        n = 128
        # Complex Hermitian generalized eigenproblem (well-conditioned banded/sparse H, SPD S)
        X = sprandn(rng, ComplexF64, n, n, 0.08)
        H = 0.5 * (X + X') + spdiagm(0 => collect(range(-3.0, 3.0; length=n)))
        Y = sprandn(rng, ComplexF64, n, n, 0.05)
        S = 0.1 * 0.5 * (Y + Y') + 10.0 * spdiagm(0 => ones(ComplexF64, n))
        ef = 0.05
        nb = 8
        e_mp, c_mp, info = M.near_fermi_mixed_precision(H, S, ef, nb; mode=:fp32_ir_gmres, eig_tol=1e-8, allow_fallback=false)
        !isempty(info["fallback_reason"]) && @warn "Complex test4 fallback_reason=$(info["fallback_reason"])" 
        @test !info["fallback_triggered"]
        @test info["eig_residual"] < 1e-8
        @test info["s_orth_err"] < 1e-11
        F = eigen(Hermitian(Matrix(H)), Hermitian(Matrix(S)))
        ids = sort(partialsortperm(abs.(F.values .- ef), 1:nb))
        @test maximum(abs.(e_mp .- F.values[ids])) < 1e-9

        # Real symmetric generalized eigenproblem
        Xr = sprandn(rng, Float64, n, n, 0.08)
        Hr = 0.5 * (Xr + transpose(Xr)) + spdiagm(0 => collect(range(-3.0, 3.0; length=n)))
        Sr = 10.0 * spdiagm(0 => ones(Float64, n)) + 0.05 * (Xr + transpose(Xr))
        Sr = 0.5 * (Sr + transpose(Sr))
        e_r, c_r, info_r = M.near_fermi_mixed_precision(Hr, Sr, ef, nb; mode=:fp32_ir_gmres, eig_tol=1e-8, allow_fallback=false)
        !isempty(info_r["fallback_reason"]) && @warn "Real test4 fallback_reason=$(info_r["fallback_reason"])" 
        @test info_r["is_real"]
        @test !info_r["fallback_triggered"]
        @test info_r["eig_residual"] < 1e-8
        Fr = eigen(Symmetric(Matrix(Hr)), Symmetric(Matrix(Sr)))
        ids_r = sort(partialsortperm(abs.(Fr.values .- ef), 1:nb))
        @test maximum(abs.(e_r .- Fr.values[ids_r])) < 1e-9
    end

    @testset "5. Shift-retry regression: best shift before final trial stays consistent" begin
        # Construct diagonal H with eigenvalues near 0.0 and 0.5, force unhealthy initial probe
        # via ultra-tight probe_res_threshold=1e-16 so ALL shift_candidates run; make candidate #1
        # far from any eigenvalue and candidate #2 directly on an eigenvalue (worse).
        n = 128
        vals = collect(range(-4.0, 4.0; length=n))
        vals[64] = 0.0
        vals[65] = 0.5  # trap on second candidate!
        H = spdiagm(0 => vals)
        S = spdiagm(0 => ones(Float64, n))
        e_sr, c_sr, info_sr = M.near_fermi_mixed_precision(
            H, S, 0.0, 6;
            mode=:fp32_ir_gmres, eig_tol=1e-8, allow_fallback=false,
            shift_offset=:auto, shift_candidates=[0.037, 0.5],
            probe_res_threshold=1e-16,
        )
        @test info_sr["shift_retries"] == 2
        @test info_sr["eig_residual"] < 1e-8
        @test info_sr["s_orth_err"] < 1e-11
    end

    @testset "6. NaN rejection & direct_solver / MumpsBLRFP32 plugin contract" begin
        H = spdiagm(0 => [1.0, 2.0, 3.0])
        S = spdiagm(0 => [1.0, 1.0, 1.0])
        C_nan = Matrix{ComplexF64}(I, 3, 2)
        C_nan[1, 2] = NaN + 0.0im
        res_nan, _ = M.evaluate_eigenpair_quality(H, S, [1.0, 2.0], C_nan)
        @test !isfinite(res_nan)

        @test SB.resolve_direct_solver(Dict()) == :pardiso
        @test SB.resolve_direct_solver(Dict("direct_solver" => "pardiso")) == :pardiso
        @test SB.resolve_direct_solver(Dict("direct_solver" => "mumps_blr")) == :mumps_blr
        @test_throws ErrorException SB.resolve_direct_solver(Dict("direct_solver" => "bogus"))

        mr = M.create_fp32_direct_solver(Float64, :mumps_blr; blr_tol=1e-4)
        mc = M.create_fp32_direct_solver(ComplexF64, :mumps_blr; blr_tol=1e-4)
        @test mr.sym == 2  # SMUMPS real symmetric indefinite
        @test mc.sym == 0  # CMUMPS unsymmetric required for Complex Hermitian!
        @test_throws ErrorException M.factorize_fp32!(mc, sparse(ComplexF64[1.0 0.0; 0.0 2.0]))
    end
end
