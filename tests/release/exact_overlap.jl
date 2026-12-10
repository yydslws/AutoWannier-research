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
