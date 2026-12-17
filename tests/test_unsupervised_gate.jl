using Test, LinearAlgebra

include(joinpath(@__DIR__, "..", "kmesh.jl"))
include(joinpath(@__DIR__, "..", "spread_functional.jl"))
include(joinpath(@__DIR__, "..", "workflow", "unsupervised_gate.jl"))
using .kmesh, .spread_functional, .UnsupervisedGate

function _make_clean_tb_system(; t1::Float64=-0.4, t2::Float64=0.0, add_ghost::Bool=false, band2_offset::Float64=1.0)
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
        e2 = band2_offset + 0.5 * t1 * cos(kx)
        pad = max(4.0, 2.5 * abs(t1) + abs(band2_offset) + 2.0); E[i] = sort([-pad, e1, e2, pad])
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

    @testset "Exact energy-shift invariance (E -> E +/- 100 eV) & bandwidth-scaled fine-mesh decay tol" begin
        sys0 = _make_clean_tb_system(; t1=-0.4, t2=0.002)
        hr0 = compute_hr_decay_inmemory(sys0.U, sys0.E, sys0.ks, sys0.mesh, sys0.lat)
        for shift in (100.0, -100.0)
            E_sh = [e .+ shift for e in sys0.E]
            hr_sh = compute_hr_decay_inmemory(sys0.U, E_sh, sys0.ks, sys0.mesh, sys0.lat)
            @test abs(hr_sh["max_H_edge_eV"] - hr0["max_H_edge_eV"]) < 1e-11
            @test abs(hr_sh["h_scale_eV"] - hr0["h_scale_eV"]) < 1e-11
            @test abs(hr_sh["edge_to_origin_ratio"] - hr0["edge_to_origin_ratio"]) < 1e-11
            sys_sh = merge(sys0, (; E=E_sh, win=(sys0.win[1] + shift, sys0.win[2] + shift), ef=sys0.ef + shift))
            g0 = evaluate_gate(sys0.U, sys0, sys0.mesh, sys0.lat, sys0.win, sys0.ef; periodic_axes=[true, false, false])
            g_sh = evaluate_gate(sys_sh.U, sys_sh, sys_sh.mesh, sys_sh.lat, sys_sh.win, sys_sh.ef; periodic_axes=[true, false, false])
            @test g_sh["passed"] == g0["passed"]
            @test abs(g_sh["hr_decay"]["effective_tol_eV"] - g0["hr_decay"]["effective_tol_eV"]) < 1e-10
        end

        # Wide-band (4 eV bandwidth) fine mesh: 2.0 meV edge hopping passes under tol_eV=5 meV (fine_tol = 2.5 meV)
        sys_wide = _make_clean_tb_system(; t1=-3.0, t2=0.001, band2_offset=10.0)
        g_wide = evaluate_gate(sys_wide.U, merge(sys_wide, (; win=(-8.0, 14.0))), sys_wide.mesh, sys_wide.lat, (-8.0, 14.0), 0.0;
                               periodic_axes=[true, false, false], tol_eV=0.005)
        @test g_wide["hr_decay"]["max_H_edge_meV"] > 1.5
        @test g_wide["hr_decay"]["effective_tol_eV"] * 1000.0 ≈ 2.5 atol=1e-6
        @test g_wide["passed"] == true
    end

    @testset "RAM-budget buffered nb recommendation & default (pmax, pmin) grid" begin
        @test recommend_buffered_nb(24, 5000, 300; is_metal=false, ram_budget_gb=64.0, lu_gb=0.5) >= ceil(Int, 1.5 * 24)
        @test recommend_buffered_nb(64, 3584, 256; is_metal=true, ram_budget_gb=64.0, lu_gb=0.5) >= ceil(Int, 1.65 * 64)
        @test 200 <= recommend_buffered_nb(200, 120_000, 8000; ram_budget_gb=64.0, lu_gb=55.0, nk=16) < ceil(Int, 1.65 * 200)
        grid = default_p_grid()
        @test length(grid) >= 5
        @test all(x -> 0.0 <= x[2] < x[1] <= 1.0, grid)
    end

    @testset "Universal phase-space invariants (eta_BvK <= 0.25, eta_pack <= 3.5) & 2D vacuum exclusion" begin
        # 1. 2D slab with huge 40 A vacuum along z (mesh=[4,1,1]): L_eff & active volume MUST exclude L_z
        sys_2d = _make_clean_tb_system(; t1=-0.4, t2=0.0)
        lat_vac = Matrix{Float64}(Diagonal([5.0, 5.0, 40.0]))
        sp_vac = compute_spread_decomposition(sys_2d.K, sys_2d.U, lat_vac; periodic_axes=nothing, mesh=[4, 1, 1])
        @test sp_vac["L_eff_angstrom"] == 5.0
        @test sp_vac["periodic_dim"] == 1

        # 2. 150 A supercell with mild overlap drop -> Omega/nw ~ 90 A^2 (sqrt ~ 9.5 A):
        #    - Localized defect (ipr_fraction=1e-4) -> eta_pack >> 3.5 -> FAILS (no 50 A^2 cap needed!)
        #    - Delocalized moire flat band (ipr_fraction=1.0) -> eta_bvk << 0.25 AND eta_pack < 3.5 -> PASSES (no is_moire flag!)
        lat_big = Matrix{Float64}(Diagonal([150.0, 150.0, 20.0]))
        sys_def = _make_clean_tb_system(; t1=-0.4, t2=0.0)
        B_big = 2π * inv(lat_big)'
        b_p = B_big[:, 1] / 4; w_b = 1.0 / (2.0 * dot(b_p, b_p))
        K_big = kmesh.KPoints(undef, 4)
        for i in 1:4
            ov = 0.99 * Matrix{ComplexF64}(I, 4, 4)
            K_big[i] = kmesh.KPoint(i, 2, [
                kmesh.Neighbor(mod1(i + 1, 4), b_p, w_b, ov),
                kmesh.Neighbor(mod1(i - 1, 4), -b_p, w_b, ov),
            ])
        end
        sys_big = merge(sys_def, (; K=K_big, lat=lat_big))
        g_loc = evaluate_gate(sys_big.U, sys_big, [4, 1, 1], lat_big, sys_big.win, sys_big.ef;
                              periodic_axes=[true, false, false], ipr_fraction=1e-3)
        @test g_loc["spread"]["eta_bvk"] <= 0.25
        @test g_loc["spread"]["eta_pack"] > 3.5
        @test g_loc["passed"] == false
        @test any(r -> startswith(r, "eta_pack="), g_loc["reasons"])

        g_deloc = evaluate_gate(sys_big.U, sys_big, [4, 1, 1], lat_big, sys_big.win, sys_big.ef;
                                periodic_axes=[true, false, false], ipr_fraction=1.0)
        @test g_deloc["spread"]["eta_bvk"] <= 0.25
        @test g_deloc["spread"]["eta_pack"] <= 3.5
        @test g_deloc["passed"] == true

        # 3. Coarse mesh (N_k = 3 <= 3): real physical NN hopping 4 meV (> 1 meV) with ratio < 0.05 MUST pass Criterion 2
        lat_c = Matrix{Float64}(Diagonal([15.0, 15.0, 30.0]))
        B_c = 2π * inv(lat_c)'
        mesh_c = [3, 1, 1]; nk_c = 3
        ks_c = zeros(Float64, 3, nk_c)
        for i in 1:nk_c; ks_c[1, i] = (i - 1) / nk_c; end
        b_c = B_c[:, 1] / nk_c; w_c = 1.0 / (2.0 * dot(b_c, b_c))
        K_c = kmesh.KPoints(undef, nk_c)
        for i in 1:nk_c
            K_c[i] = kmesh.KPoint(i, 2, [
                kmesh.Neighbor(mod1(i + 1, nk_c), b_c, w_c, Matrix{ComplexF64}(I, 4, 4)),
                kmesh.Neighbor(mod1(i - 1, nk_c), -b_c, w_c, Matrix{ComplexF64}(I, 4, 4)),
            ])
        end
        E_c = [sort([-3.0, 0.5 + 0.008 * cos(2π * ks_c[1, i]), 1.0 + 0.004 * cos(2π * ks_c[1, i]), 4.0]) for i in 1:nk_c]
        U_c = [let u = zeros(ComplexF64, 4, 2); u[2, 1] = 1.0; u[3, 2] = 1.0; u; end for _ in 1:nk_c]
        sys_c = (; E=E_c, U=U_c, ks=ks_c, K=K_c, mesh=mesh_c, lat=lat_c, win=(0.0, 1.5), ef=0.5)
        g_coarse = evaluate_gate(U_c, sys_c, mesh_c, lat_c, sys_c.win, sys_c.ef;
                                 periodic_axes=[true, false, false], ipr_fraction=1.0)
        @test g_coarse["hr_decay"]["gate_mode"] == "relative_ratio_coarse_mesh"
        @test g_coarse["hr_decay"]["max_H_edge_meV"] > 1.0
        @test g_coarse["passed"] == true
    end
end
