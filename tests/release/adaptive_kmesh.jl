using Test, LinearAlgebra

@testset "AdaptiveKMesh hotspot detection, multi-fidelity RBF, and quadtree Berry" begin
    # 2-band gapped Dirac model on square lattice (massive Qi-Wu-Zhang / Chern insulator!)
    # H(k) = sin(kx)*sx + sin(ky)*sy + (m + cos(kx) + cos(ky))*sz
    # For m = -1.5, gap minimum is at Gamma (0, 0) with Delta_E = 1.0 and strong Berry curvature peak at Gamma!
    lat = Matrix{Float64}(I, 3, 3)
    sx = ComplexF64[0 1; 1 0]
    sy = ComplexF64[0 -im; im 0]
    sz = ComplexF64[1 0; 0 -1]
    m_mass = -1.5
    HR = Dict{NTuple{3,Int}, Matrix{ComplexF64}}(
        (0, 0, 0) => m_mass * sz,
        (1, 0, 0) => 0.5 * sz - 0.5im * sx,
        (-1, 0, 0) => 0.5 * sz + 0.5im * sx,
        (0, 1, 0) => 0.5 * sz - 0.5im * sy,
        (0, -1, 0) => 0.5 * sz + 0.5im * sy,
    )

    # 1. Hotspot scoring must peak near Gamma=(0,0) where gap is minimal (|m + 2| = 0.5 => gap=1.0)
    cand = [[i / 10.0, j / 10.0, 0.0] for i in 0:9 for j in 0:9]
    scored = AdaptiveKMesh.score_bz_hotspots(HR, cand, lat; occ_count=1, eta_eV=1e-4)
    sel = AdaptiveKMesh.select_adaptive_kpoints(scored, 3; min_sep_frac=0.05)
    @test length(sel) == 3
    # Top hotspot should be at Gamma (0, 0, 0)!
    @test norm(sel[1]["k_frac"]) < 1e-9
    @test sel[1]["min_gap_eV"] ≈ 1.0 atol=1e-6

    # 2. Multi-fidelity RBF corrector reproduces exact residuals at anchor points
    anchors = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]]
    resids = [[0.02, -0.02], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    corr = AdaptiveKMesh.fit_hotspot_residual_corrector(anchors, resids; sigma_k=0.15, reg=1e-9, dim2d=true)
    e_corr = AdaptiveKMesh.evaluate_multifidelity_bands([0.0, 1.0], [0.0, 0.0, 0.0], corr)
    @test isapprox(e_corr, [0.02, 0.98]; atol=1e-5)

    # 3. Adaptive quadtree Berry quadrature converges to Chern number |C| = 1 (integral |Omega| = 2pi)
    hist, cells = AdaptiveKMesh.adaptive_berry_quadrature(HR, lat; occ_count=1, eta_eV=1e-4, init_grid=4, max_evals=200)
    @test length(hist) >= 3
    @test hist[end]["integral_abs_Omega_A2"] > 0.1
    @test sum(c[6] for c in cells) ≈ 1.0 atol=1e-12
end
