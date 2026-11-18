# Arpack-style Ritz vectors (unit Euclidean norm, unsorted) must stay paired
# with their energies after S-orthonormalization (job_diag_all_k / job_anchor).
include("../../scdm_utils.jl")
using .scdm_utils: s_orthonormal_eigenpairs
@testset "eigenpair pairing after S-orthonormalization" begin
    rng = MersenneTwister(20261116)
    n, nb, sigma = 30, 8, 0.2
    A = randn(rng, ComplexF64, n, n); H = Hermitian((A + A') / 2)
    B = randn(rng, ComplexF64, n, n); S = Hermitian(B * B' / n + 0.3I)
    F = eigen(H, S)
    pick = sortperm(abs.(F.values .- sigma))[1:nb]          # closest to the shift first
    X = F.vectors[:, pick]; X ./= sqrt.(sum(abs2, X; dims=1))  # unit Euclidean norm
    E, C = s_orthonormal_eigenpairs(F.values[pick], X, Matrix(S))
    @test issorted(E)
    @test norm(C' * S * C - I) < 1e-10
    @test maximum(abs.(real(diag(C' * H * C)) .- E)) < 1e-10
    # The previous X*V*D^-1/2 construction mislabels the columns.
    M = X' * S * X; G = eigen(Hermitian((M + M') / 2)); Y = X * G.vectors * Diagonal(1 ./ sqrt.(G.values))
    @test maximum(abs.(real(diag(Y' * H * Y)) .- F.values[pick])) > 1e-3
    @test_throws ErrorException s_orthonormal_eigenpairs(F.values[pick], hcat(X[:, 1:end-1], X[:, 1]), Matrix(S))
end
