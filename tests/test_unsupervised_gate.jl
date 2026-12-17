using Test, LinearAlgebra

include(joinpath(@__DIR__, "..", "kmesh.jl"))
include(joinpath(@__DIR__, "..", "spread_functional.jl"))
include(joinpath(@__DIR__, "..", "workflow", "unsupervised_gate.jl"))
using .kmesh, .spread_functional, .UnsupervisedGate

function _make_clean_tb_system(; t1::Float64=-0.4, t2::Float64=0.0, add_ghost::Bool=false)
    lat = Matrix{Float64}(Diagonal([5.0, 20.0, 20.0]))
    B = 2π * inv(lat)'
    mesh = [4, 1, 1]
    nk = 4
    ks = zeros(Float64, 3, nk)
    for i in 1:nk
        ks[1, i] = (i - 1) / nk
    end
    nb = 4; nw = 2
    b_vec_p = B[:, 1] / nk
    b_vec_m = -b_vec_p
    w_b = 1.0 / (2.0 * dot(b_vec_p, b_vec_p))
    K = kmesh.KPoints(undef, nk)
    for i in 1:nk
        ip = mod1(i + 1, nk); im = mod1(i - 1, nk)
        ov_p = Matrix{ComplexF64}(I, nb, nb)
        ov_m = Matrix{ComplexF64}(I, nb, nb)
        K[i] = kmesh.KPoint(i, 2, [
            kmesh.Neighbor(ip, b_vec_p, w_b, ov_p),
            kmesh.Neighbor(im, b_vec_m, w_b, ov_m),
        ])
    end

    E = Vector{Vector{Float64}}(undef, nk)
    U = Vector{Matrix{ComplexF64}}(undef, nk)
    for i in 1:nk
        kx = 2π * ks[1, i]
        e1 = 2t1 * cos(kx) + 2t2 * cos(2kx)
        e2 = 1.0 + 0.5 * t1 * cos(kx)
        E[i] = sort([-3.0, e1, e2, 4.0])
        Uk = zeros(ComplexF64, nb, nw)
        if !add_ghost
            Uk[2, 1] = 1.0; Uk[3, 2] = 1.0
        else
            Uk[2, 1] = 1.0; Uk[1, 2] = 1.0 / sqrt(2.0); Uk[4, 2] = 1.0 / sqrt(2.0)
        end
        U[i] = Uk
    end
    return (; E, U, ks, K, mesh, lat, win=(-1.0, 1.5), ef=0.0)
end

@testset "UnsupervisedGate" begin
    @testset "Marzari-Vanderbilt spread decomposition identity Omega == Omega_I + Omega_D + Omega_OD" begin
        sys = _make_clean_tb_system(; t1=-0.2)
        sp = compute_spread_decomposition(sys.K, sys.U, sys.lat; periodic_axes=[true, false, false])
        om_ref = spread_functional.get_Omega(sys.K, sys.U; spread_form="standard")
        @test abs(sp["Omega_total"] - om_ref) < 1e-11
        @test abs((sp["Omega_I"] + sp["Omega_D"] + sp["Omega_OD"]) - sp["Omega_total"]) < 1e-12
        @test sp["m_min_sv"] > 0.999
        @test sp["L_eff_angstrom"] == 5.0
    end

    @testset "In-memory H(R) decay gate distinguishes clean (<1 meV) vs poorly-decayed edge hopping" begin
        sys_clean = _make_clean_tb_system(; t1=-0.4, t2=0.0)
        hr_clean = compute_hr_decay_inmemory(sys_clean.U, sys_clean.E, sys_clean.ks, sys_clean.mesh, sys_clean.lat)
        @test hr_clean["max_H_edge_eV"] < 1e-12

        sys_dirty = _make_clean_tb_system(; t1=-0.4, t2=0.05)
        hr_dirty = compute_hr_decay_inmemory(sys_dirty.U, sys_dirty.E, sys_dirty.ks, sys_dirty.mesh, sys_dirty.lat)
        @test hr_dirty["max_H_edge_eV"] > 0.04
    end

    @testset "On-grid window audit & full 3-criterion gate catches ghosts & missing bands" begin
        sys_ok = _make_clean_tb_system(; t1=-0.4, t2=0.0, add_ghost=false)
        g_ok = evaluate_gate(sys_ok.U, sys_ok, sys_ok.mesh, sys_ok.lat, sys_ok.win, sys_ok.ef;
                             periodic_axes=[true, false, false])
        @test g_ok["passed"] == true
        @test isempty(g_ok["reasons"])
        @test g_ok["ongrid"]["ongrid_spurious"] == 0
        @test g_ok["ongrid"]["ongrid_missing"] == 0
        @test g_ok["ongrid"]["ongrid_max_meV"] < 1e-9

        sys_gh = _make_clean_tb_system(; t1=-0.4, t2=0.0, add_ghost=true)
        g_gh = evaluate_gate(sys_gh.U, sys_gh, sys_gh.mesh, sys_gh.lat, sys_gh.win, sys_gh.ef;
                             periodic_axes=[true, false, false])
        @test g_gh["passed"] == false
        @test g_gh["ongrid"]["ongrid_spurious"] > 0
        @test g_gh["ongrid"]["ongrid_missing"] > 0
        @test is_better_gate(g_ok, g_gh) == true
        @test is_better_gate(g_gh, g_ok) == false
    end

    @testset "Buffered nb recommendation & default (pmax, pmin) grid" begin
        @test recommend_buffered_nb(24, 5000, 300; is_metal=false) >= ceil(Int, 1.5 * 24)
        @test recommend_buffered_nb(64, 3584, 256; is_metal=true) >= 192
        grid = default_p_grid()
        @test length(grid) >= 5
        @test all(x -> 0.0 <= x[2] < x[1] <= 1.0, grid)
    end
end
