using Test, LinearAlgebra, StaticArrays, Wannier, WannierIO

@testset "ChkExport native WannierIO.write_chk roundtrip" begin
    # Simple 2x2x1 hexagonal lattice synthetic Wannier model
    lat = [2.5 -1.25 0.0; 0.0 2.165063509461097 0.0; 0.0 0.0 15.0]
    recip = 2π * inv(lat')
    mesh = [2, 2, 1]
    ks = kmesh.constructmeshkpts(mesh)
    nk = size(ks, 2)
    nb = 4; nw = 2

    bvecs = redirect_stdout(devnull) do
        Wannier.get_bvectors(ks, SMatrix{3,3,Float64}(recip))
    end
    nbv = size(bvecs.kpb_k, 1)
    M_bloch = zeros(ComplexF64, nb, nb, nbv, nk)
    for ik in 1:nk, ib in 1:nbv
        M_bloch[:, :, ib, ik] = 0.95 * Matrix{ComplexF64}(I, nb, nb)
    end
    U_tot = [Matrix{ComplexF64}(I, nb, nw) for _ in 1:nk]

    chk, info = ChkExport.build_w90_chk(;
        lattice=lat, recip_lattice=recip, kgrid=mesh, kpoints=ks,
        M_bloch=M_bloch, bvecs=bvecs, U_total=U_tot
    )
    @test chk.n_bands == nb
    @test chk.n_wann == nw
    @test chk.n_kpts == nk
    @test chk.have_disentangled == true
    @test chk.checkpoint == "postwann"
    @test size(chk.M) == (nw, nw, nbv, nk)
    @test size(chk.r) == (3, nw)
    @test length(chk.ω) == nw
    @test info.Omega_I >= 0.0

    mktempdir() do tmp
        p = joinpath(tmp, "test_native.chk")
        redirect_stdout(devnull) do
            WannierIO.write_chk(p, chk; binary=true)
        end
        @test isfile(p) && filesize(p) > 0
        rb = redirect_stdout(devnull) do
            WannierIO.read_chk(p)
        end
        @test rb.n_wann == nw && rb.n_bands == nb && rb.n_kpts == nk
        @test maximum(abs.(WannierIO.get_U(rb) .- cat(U_tot...; dims=3))) < 1e-14
        @test maximum(abs.(rb.M .- chk.M)) < 1e-14
        @test maximum(abs.(rb.r .- chk.r)) < 1e-14
        @test maximum(abs.(rb.ω .- chk.ω)) < 1e-14
        @test abs(rb.ΩI - chk.ΩI) < 1e-14
    end
end
