using Test, LinearAlgebra, SparseArrays

include(joinpath(@__DIR__, "..", "workflow", "physical_predicates.jl"))
include(joinpath(@__DIR__, "..", "workflow", "fewband_lib.jl"))
using .PhysicalPredicates, .FewbandLib

@testset "Continuous Nyquist recommend_kmesh & localization radius xi" begin
    @testset "estimate_localization_radius tracks real-space H(R) decay" begin
        lat = Matrix{Float64}(Diagonal([5.0, 5.0, 5.0]))
        H_short = Dict{NTuple{3,Int},SparseMatrixCSC{ComplexF64,Int}}(
            (0, 0, 0) => sparse(ComplexF64[1.0 0.0; 0.0 1.0]),
            (1, 0, 0) => sparse(ComplexF64[0.05 0.0; 0.0 0.05]),
        )
        H_long = Dict{NTuple{3,Int},SparseMatrixCSC{ComplexF64,Int}}(
            (0, 0, 0) => sparse(ComplexF64[1.0 0.0; 0.0 1.0]),
            (1, 0, 0) => sparse(ComplexF64[0.4 0.0; 0.0 0.4]),
            (2, 0, 0) => sparse(ComplexF64[0.2 0.0; 0.0 0.2]),
            (3, 0, 0) => sparse(ComplexF64[0.08 0.0; 0.0 0.08]),
        )
        xi_s = PhysicalPredicates.estimate_localization_radius(H_short, lat)
        xi_l = PhysicalPredicates.estimate_localization_radius(H_long, lat)
        @test 0.5 <= xi_s < xi_l <= 25.0
    end

    @testset "recommend_kmesh obeys Nyquist scaling across 180 A defect, 14.5 A 3D metal, and 3.6 A primitive" begin
        # 1. 180 A 2D supercell (hBN_72x72): single Gamma point [1,1,1] (no wasted [6,6,1]!)
        lat_180 = Matrix{Float64}(Diagonal([180.0, 180.0, 20.0]))
        B_180 = 2π * inv(lat_180)'
        km_180 = FewbandLib.recommend_kmesh([true, true, false], B_180, 100_000; xi_angstrom=4.0, lattice=lat_180)
        @test km_180 == [1, 1, 1]

        # 2. 14.5 A 3D metal supercell (Cu_4x4x4): Nyquist gives >= [4,4,4] (no undersampled [2,2,2]!)
        lat_cu = Matrix{Float64}(Diagonal([14.5, 14.5, 14.5]))
        B_cu = 2π * inv(lat_cu)'
        km_cu = FewbandLib.recommend_kmesh([true, true, true], B_cu, 1500; xi_angstrom=5.0, lattice=lat_cu)
        @test all(>=(4), km_cu)

        # 3. 3.6 A primitive crystal: dense primitive k-mesh
        lat_prim = Matrix{Float64}(Diagonal([3.6, 3.6, 3.6]))
        B_prim = 2π * inv(lat_prim)'
        km_prim = FewbandLib.recommend_kmesh([true, true, true], B_prim, 26; xi_angstrom=4.0, lattice=lat_prim)
        @test all(>=(8), km_prim)

        # 4. Hexagonal 2D lattice (120 deg) with medium L=15 A aligns >= 3 to multiple of 3 (preserves K point)
        a = 15.0
        lat_hex = [a (-a/2) 0.0; 0.0 (a*sqrt(3)/2) 0.0; 0.0 0.0 20.0]
        B_hex = 2π * inv(lat_hex)'
        km_hex = FewbandLib.recommend_kmesh([true, true, false], B_hex, 500; xi_angstrom=6.0, lattice=lat_hex)
        @test km_hex[3] == 1
        @test km_hex[1] % 3 == 0 && km_hex[2] % 3 == 0
    end
end
