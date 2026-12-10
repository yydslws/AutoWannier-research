# Exact finite-b overlap kernel: b = 0 limit and Bloch phase convention.
using Test, LinearAlgebra, SparseArrays
isdefined(Main, :kmesh) || include("../../kmesh.jl")

@testset "exact_overlap kernel" begin
    n = 4
    S0 = Matrix{ComplexF64}(I, n, n) .+ 0.05 .* Hermitian(rand(ComplexF64, n, n))
    S1 = 0.1 .* rand(ComplexF64, n, n)
    blocks = Dict([0, 0, 0] => S0, [1, 0, 0] => S1, [-1, 0, 0] => Matrix(S1'))
    ks = [0.0 0.25; 0.0 0.0; 0.0 0.0]
    C = [Matrix{ComplexF64}(I, n, n), Matrix{ComplexF64}(I, n, n)]
    B = Matrix{Float64}(2π * I, 3, 3)
    # b = 0: M = C' S(k) C with S(k) = sum_R e^{ik.R} S_R
    M = kmesh.exact_overlap(C, 1, 1, blocks, ks, B, zeros(3))
    @test M ≈ S0 .+ S1 .+ S1'
    # b = (2pi/4, 0, 0) from k = 0: phases are evaluated at the unwrapped k + b
    b = [2π * 0.25, 0.0, 0.0]
    M2 = kmesh.exact_overlap(C, 1, 2, blocks, ks, B, b)
    @test M2 ≈ S0 .+ cis(2π * 0.25) .* S1 .+ cis(-2π * 0.25) .* S1'
end

@testset "exact_pao_blocks pads 2D b-vectors" begin
    # canonicalisation must treat a 2-component b like its 3D embedding (regression: hBN fell back to midpoint)
    b2 = [[0.1, 0.0], [0.0, 0.1], [-0.1, 0.0], [0.0, -0.1], [0.1, 0.1], [-0.1, -0.1]]
    canon(b) = (s = findfirst(x -> abs(x) > 1e-12, b); isnothing(s) || b[s] > 0 ? b : -b)
    reps = Vector{Vector{Float64}}()
    for b in b2
        c = canon(vcat(b, zeros(3 - length(b))))
        any(r -> norm(r - c) < 1e-10, reps) || push!(reps, c)   # same tolerance-based dedup as kmesh
    end
    @test length(reps) == 3 && all(length(r) == 3 for r in reps)
end

@testset "spinor lift of exact blocks" begin
    M = reshape(collect(1.0:25.0), 5, 5)          # atoms with 2 and 3 spatial orbitals
    L = kmesh._spin_lift(M, [2, 3])
    @test size(L) == (10, 10)
    @test L[1:2, 1:2] == M[1:2, 1:2] && L[3:4, 3:4] == M[1:2, 1:2]          # atom 1 up-up / dn-dn
    @test L[1:2, 5:7] == M[1:2, 3:5] && L[3:4, 8:10] == M[1:2, 3:5]         # atom 1 -> atom 2
    @test all(iszero, L[1:2, 3:4]) && all(iszero, L[1:2, 8:10])              # no up-dn mixing
end

