using Test, LinearAlgebra, Random
include(joinpath(@__DIR__, "..", "workflow", "side_ghost.jl"))
using .SideGhost

@testset "SideGhost" begin
    rng = MersenneTwister(7)
    e = [-0.6, -0.5, -0.1, 0.0, 0.05, 0.4, 0.55, 0.7]          # window [-0.2, 0.2]
    wlo, whi = -0.2, 0.2
    # clean assignment: one level below, one above -> zero penalty and zero gradient
    Q = zeros(ComplexF64, 8, 2); Q[1, 1] = 1; Q[7, 2] = 1
    G = zeros(ComplexF64, 8, 2)
    @test side_ghost_penalty_and_grad!(G, Q, e, wlo, whi, 1, 1.0) == 0.0
    @test all(iszero, G)
    # a lower-side level at the window centre is penalised (the symmetric ghost has zero slope there)
    Q2 = zeros(ComplexF64, 8, 2); Q2[4, 1] = 1; Q2[7, 2] = 1
    @test side_ghost_penalty_and_grad!(nothing, Q2, e, wlo, whi, 1, 1.0) ≈ (0.0 + 0.2)^2 / (2 * 0.4^2)
    # the same level is fine if assigned... nowhere: q=0 means both belong above -> penalised as upper
    @test side_ghost_penalty_and_grad!(nothing, Q2, e, wlo, whi, 0, 1.0) > 0
    # finite-difference gradient on a random orthonormal Q (real inner product convention)
    Qr = Matrix(qr(randn(rng, ComplexF64, 8, 3)).Q)[:, 1:3]
    Gr = zeros(ComplexF64, 8, 3)
    f0 = side_ghost_penalty_and_grad!(Gr, Qr, e, wlo, whi, 2, 0.7)
    dQ = randn(rng, ComplexF64, 8, 3)
    h = 1e-6
    fp = side_ghost_penalty_and_grad!(nothing, Qr .+ h .* dQ, e, wlo, whi, 2, 0.7)
    fm = side_ghost_penalty_and_grad!(nothing, Qr .- h .* dQ, e, wlo, whi, 2, 0.7)
    @test isapprox((fp - fm) / (2h), real(dot(Gr, dQ)); rtol=1e-5, atol=1e-10)
    @test f0 > 0
end
