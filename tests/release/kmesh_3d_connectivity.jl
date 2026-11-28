using Test, LinearAlgebra
using .kmesh

@testset "3D stencil shortest-shell completeness and connectivity" begin
    # FCC primitive reciprocal lattice (BCC)
    a = 5.43
    lat_fcc = [0.0 a/2 a/2; a/2 0.0 a/2; a/2 a/2 0.0]
    rlat_bcc = 2pi * inv(lat_fcc)'
    b_fcc, w_fcc = kmesh.get_w_b([12, 12, 12], rlat_bcc, "non_orthogonal")
    @test length(b_fcc) == 8
    @test all(w -> w > 0, w_fcc)
    @test norm(sum(w_fcc[i] * b_fcc[i] * b_fcc[i]' for i in eachindex(b_fcc)) - I) < 1e-12
    steps_fcc = [round.(Int, (rlat_bcc \ v) .* [12, 12, 12]) for v in b_fcc]
    @test kmesh.kmesh_connected([12, 12, 12], steps_fcc)

    # Hexagonal bulk 2H-MoS2 reciprocal lattice
    a_h, c_h = 3.16, 12.29
    lat_hex = [a_h -a_h/2 0.0; 0.0 a_h*sqrt(3)/2 0.0; 0.0 0.0 c_h]
    rlat_hex = 2pi * inv(lat_hex)'
    b_hex, w_hex = kmesh.get_w_b([16, 16, 4], rlat_hex, "non_orthogonal")
    @test length(b_hex) == 8
    @test all(w -> w > 0, w_hex)
    @test norm(sum(w_hex[i] * b_hex[i] * b_hex[i]' for i in eachindex(b_hex)) - I) < 1e-12
    steps_hex = [round.(Int, (rlat_hex \ v) .* [16, 16, 4]) for v in b_hex]
    @test kmesh.kmesh_connected([16, 16, 4], steps_hex)

    # Anisotropic skewed monoclinic cell
    B_mono = [1.1 0.35 0.0; 0.0 1.0 0.0; 0.25 0.0 0.95]
    b_m, w_m = kmesh.get_w_b([4, 6, 2], B_mono, "non_orthogonal")
    @test all(w -> w > 0, w_m)
    @test norm(sum(w_m[i] * b_m[i] * b_m[i]' for i in eachindex(b_m)) - I) < 1e-12
    steps_m = [round.(Int, (B_mono \ v) .* [4, 6, 2]) for v in b_m]
    @test kmesh.kmesh_connected([4, 6, 2], steps_m)
end

@testset "3D stencil Pass-2 low-symmetry triclinic fallback and exhausted-candidates error" begin
    # General triclinic cell with all distinct axis lengths & skew angles -> exercises Pass-2 pair solve
    B_tri = [1.05 0.18 0.09; 0.0 0.93 0.14; 0.0 0.0 1.21]
    b_t, w_t = kmesh.get_w_b([6, 8, 4], B_tri, "non_orthogonal")
    @test all(w -> w > 0, w_t)
    @test norm(sum(w_t[i] * b_t[i] * b_t[i]' for i in eachindex(b_t)) - I) < 1e-12
    steps_t = [round.(Int, (B_tri \ v) .* [6, 8, 4]) for v in b_t]
    @test kmesh.kmesh_connected([6, 8, 4], steps_t)

    # Extremely skewed reciprocal cell exceeding {-1,0,1}^3 stencil -> explicit clear error
    B_bad = [1.0 0.99 0.99; 0.0 0.05 0.04; 0.0 0.0 0.05]
    @test_throws ErrorException kmesh.get_w_b([4, 4, 4], B_bad, "non_orthogonal")
end
