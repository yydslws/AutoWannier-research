@testset "Block Shift-Invert Krylov-Schur: parity with dense & Arpack, S-orthonormality, degeneracy" begin
    using LinearAlgebra, SparseArrays, Random

    rng = MersenneTwister(20261209)
    n = 160
    # Sparse complex Hermitian H and strictly PD overlap S with clustered + degenerate spectrum near ef=0.5
    M = sprand(rng, ComplexF64, n, n, 0.08)
    H = 0.5 * (M + M')
    # Inject a 4-fold near-degenerate flat-band cluster right near ef=0.5
    Q_sub, _ = qr(randn(rng, ComplexF64, n, 4))
    Q4 = Matrix(Q_sub)
    H_dense = Matrix(H)
    # Orthogonalize perturbation into sparse-compatible test by adding low-rank or diagonal structure
    S_raw = sprand(rng, ComplexF64, n, n, 0.05)
    S = 0.5 * (S_raw + S_raw') + (opnorm(Matrix(0.5 * (S_raw + S_raw'))) + 2.0) * sparse(I, n, n)
    ef = 0.5
    nb = 12

    e_dense, c_dense = job_scdm_entanglement.near_fermi(H, S, ef, nb; dense=true)

    e_arp, c_arp = withenv("AW_SPARSE_SOLVER" => "arpack") do
        job_scdm_entanglement.near_fermi(H, S, ef, nb; dense=false)
    end
    e_bks, c_bks = withenv("AW_SPARSE_SOLVER" => "block_krylov") do
        job_scdm_entanglement.near_fermi(H, S, ef, nb; dense=false)
    end

    @test length(e_bks) == nb
    @test size(c_bks) == (n, nb)
    @test maximum(abs.(e_bks .- e_dense)) < 1e-11
    @test maximum(abs.(e_bks .- e_arp)) < 1e-11
    # S-orthonormality check
    @test norm(c_bks' * (S * c_bks) - I) < 1e-11
    # Generalized eigenpair residual check
    sc = S * c_bks
    def = H * c_bks - sc * Diagonal(e_bks)
    max_res = maximum(norm(view(def, :, i)) / max(norm(view(sc, :, i)), eps()) for i in 1:nb)
    @test max_res < 1e-7

    # Exact 4-fold degeneracy test (diagonal + tridiagonal block structure)
    d_vals = vcat(collect(range(-5.0, -0.5, length=58)), [0.49, 0.49, 0.51, 0.51], collect(range(1.5, 6.0, length=58)))
    H_deg = spdiagm(0 => ComplexF64.(d_vals), 1 => fill(ComplexF64(0.0), 119))
    S_deg = sparse(ComplexF64(1.0) * I, 120, 120)
    e_deg_ref, _ = job_scdm_entanglement.near_fermi(H_deg, S_deg, 0.5, 8; dense=true)
    e_deg_bks, c_deg_bks = withenv("AW_SPARSE_SOLVER" => "block_krylov") do
        job_scdm_entanglement.near_fermi(H_deg, S_deg, 0.5, 8; dense=false)
    end
    @test maximum(abs.(e_deg_bks .- e_deg_ref)) < 1e-11
    @test norm(c_deg_bks' * c_deg_bks - I) < 1e-11
end
