@testset "Stage 3 generality: 3D WS hr folding, empty-frozen fallback, rank-deficient SCDM init" begin
    using LinearAlgebra, SparseArrays, Wannier

    # 1. 3D Wigner-Seitz write_wannier_hr on an oblique FCC lattice
    include(joinpath(@__DIR__, "..", "..", "jobs", "wannier_hr.jl"))
    include(joinpath(@__DIR__, "..", "..", "kmesh.jl"))
    mesh = [4, 4, 4]
    ks = kmesh.constructmeshkpts(mesh)
    nk = size(ks, 2)
    a = 5.4
    lat_fcc = [0.0 a/2 a/2; a/2 0.0 a/2; a/2 a/2 0.0]
    nw = 2
    H_k = zeros(ComplexF64, nw, nw, nk)
    for ik in 1:nk
        k = ks[:, ik]
        t = 0.25 * (cos(2π*k[1]) + cos(2π*k[2]) + cos(2π*k[3]))
        c = 0.1 * cis(2π * (k[1] - k[2]))
        H_k[:, :, ik] = [t c; conj(c) -t]
    end
    mktempdir() do tmp
        hr = joinpath(tmp, "fcc_ws_hr.dat")
        write_wannier_hr(hr, H_k, ks, mesh; lattice=lat_fcc)
        lines = readlines(hr)
        @test occursin("Wigner-Seitz", lines[1])
        nr = parse(Int, strip(lines[3]))
        Rws = redirect_stdout(devnull) do
            Wannier.get_Rvectors_ws(Wannier.Mat3(lat_fcc), mesh)
        end
        @test nr == size(Rws.R, 2)
        nw_r = parse(Int, strip(lines[2]))
        n_w = cld(nr, 15)
        w = parse.(Float64, split(join(lines[4:3+n_w], " ")))
        R = zeros(Int, 3, nr); HR = zeros(ComplexF64, nw_r, nw_r, nr)
        idx = 4 + n_w
        for r in 1:nr, _ in 1:(nw_r*nw_r)
            p = split(lines[idx]); idx += 1
            R[1,r] = parse(Int,p[1]); R[2,r] = parse(Int,p[2]); R[3,r] = parse(Int,p[3])
            HR[parse(Int,p[4]), parse(Int,p[5]), r] = ComplexF64(parse(Float64,p[6]), parse(Float64,p[7]))
        end
        max_diff = 0.0
        for ik in 1:nk
            k = ks[:, ik]
            Hk_r = zeros(ComplexF64, nw_r, nw_r)
            for r in 1:nr
                Hk_r .+= (cis(2π * dot(R[:, r], k)) / w[r]) .* @view(HR[:, :, r])
            end
            max_diff = max(max_diff, maximum(abs.(eigvals(Hermitian(Hk_r)) .- eigvals(Hermitian(H_k[:, :, ik])))))
        end
        @test max_diff < 1e-12
    end

    # 1b. 2D Wigner-Seitz write_wannier_hr on an oblique hexagonal slab (mesh[3] == 1)
    mesh2d = [6, 6, 1]
    ks2d = kmesh.constructmeshkpts(mesh2d)
    nk2d = size(ks2d, 2)
    a2 = 2.5
    lat_hex = [a2 -a2/2 0.0; 0.0 a2*sqrt(3)/2 0.0; 0.0 0.0 20.0]
    H_2d = zeros(ComplexF64, nw, nw, nk2d)
    for ik in 1:nk2d
        k = ks2d[:, ik]
        t = 0.25 * (cos(2π*k[1]) + cos(2π*k[2]) + cos(2π*(k[1] + k[2])))
        c = 0.1 * cis(2π * (k[1] - k[2]))
        H_2d[:, :, ik] = [t c; conj(c) -t]
    end
    mktempdir() do tmp
        hr = joinpath(tmp, "hex2d_ws_hr.dat")
        write_wannier_hr(hr, H_2d, ks2d, mesh2d; lattice=lat_hex)
        lines = readlines(hr)
        @test occursin("Wigner-Seitz", lines[1])
        nr = parse(Int, strip(lines[3]))
        Rws = redirect_stdout(devnull) do
            Wannier.get_Rvectors_ws(Wannier.Mat3(lat_hex), mesh2d)
        end
        @test nr == size(Rws.R, 2)
        @test all(Rws.R[3, :] .== 0)
        n_w = cld(nr, 15)
        w = parse.(Float64, split(join(lines[4:3+n_w], " ")))
        R = zeros(Int, 3, nr); HR = zeros(ComplexF64, nw, nw, nr)
        idx = 4 + n_w
        for r in 1:nr, _ in 1:(nw*nw)
            p = split(lines[idx]); idx += 1
            R[1,r] = parse(Int,p[1]); R[2,r] = parse(Int,p[2]); R[3,r] = parse(Int,p[3])
            HR[parse(Int,p[4]), parse(Int,p[5]), r] = ComplexF64(parse(Float64,p[6]), parse(Float64,p[7]))
        end
        max_diff = 0.0
        for ik in 1:nk2d
            k = ks2d[:, ik]
            Hk_r = zeros(ComplexF64, nw, nw)
            for r in 1:nr
                Hk_r .+= (cis(2π * dot(R[:, r], k)) / w[r]) .* @view(HR[:, :, r])
            end
            max_diff = max(max_diff, maximum(abs.(eigvals(Hermitian(Hk_r)) .- eigvals(Hermitian(H_2d[:, :, ik])))))
        end
        @test max_diff < 1e-12
    end

    # 2. _partition_split_pools returns nothing when any k-point has 0 frozen states,
    #    preventing discontinuous valence/conduction pool dimension jumps across the BZ
    #    (wide-gap semiconductors fall back cleanly to joint_manifold).
    E_mock = [[-5.0, -3.0, -0.1, 0.1, 3.0, 5.0], [-5.0, -3.0, -2.0, 2.0, 3.0, 5.0]]
    frz_mock = [[3, 4], Int[]]
    @test isnothing(subspace_opt._partition_split_pools(frz_mock, E_mock, 4))
    # Contiguous non-empty frozen states at all k-points still partition cleanly
    frz_nonempty = [[3, 4], [3, 4]]
    part = subspace_opt._partition_split_pools(frz_nonempty, E_mock, 4)
    @test !isnothing(part)
    v_ids, c_ids, nrv, nrc = part
    @test v_ids[1] == [1, 2] && c_ids[1] == [5, 6]
    @test nrv == [1, 1] && nrc == [1, 1]

    # 3. 1D kmesh stencil along an arbitrary periodic axis (x-axis [8, 1, 1])
    B1d = Diagonal([2.5, 0.3, 0.3])
    b1d, w1d = kmesh.get_w_b([8, 1, 1], Matrix(B1d), "1d")
    @test length(b1d) == 2 && length(b1d[1]) == 3
    @test isapprox(sum(w1d[i] * b1d[i][1]^2 for i in 1:2), 1.0; atol=1e-12)
    @test isapprox(b1d[1] + b1d[2], zeros(3); atol=1e-12)
end
