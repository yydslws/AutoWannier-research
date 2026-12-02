# Large-system performance: near-adjoint overlap pairing and relative-stall stopping.
@testset "Near-adjoint overlaps (~1e-10) still use the symmetric fast path" begin
    rng = MersenneTwister(20261202)
    nk, nn, nb, nw = 6, 4, 8, 8
    bvecs = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]]
    function build(noise)
        ov = Dict{Tuple{Int,Int},Matrix{ComplexF64}}()
        for ik in 1:nk, j in 1:2:nn
            k2 = mod1(ik + j, nk)
            A = Matrix(qr(randn(rng, ComplexF64, nb, nb)).Q) .* 0.9
            ov[(ik, j)] = A
            ov[(k2, j + 1)] = Matrix(A') .+ noise .* randn(rng, ComplexF64, nb, nb)
        end
        K = kmesh.KPoints(undef, nk)
        for ik in 1:nk
            nbs = kmesh.Neighbor[]
            for j in 1:nn
                k2 = isodd(j) ? mod1(ik + j, nk) : mod1(ik - (j - 1), nk)
                push!(nbs, kmesh.Neighbor(k2, bvecs[j], 0.5, ov[(ik, j)]))
            end
            K[ik] = kmesh.KPoint(ik, nn, nbs)
        end
        K
    end
    K = build(1e-10)
    ws = spread_functional.build_spread_workspace(K, nb, nw)
    @test ws.all_symmetric
    @test all(!=(0), ws.rev_edge)
    for ik in 1:nk, j in 1:nn
        jr = ws.rev_edge[j, ik]; ki = ws.k_idx[j, ik]
        @test ws.overlaps[:, :, jr, ki] == ws.overlaps[:, :, j, ik]'
    end
    U = cat([Matrix(qr(randn(rng, ComplexF64, nb, nw)).Q) for _ in 1:nk]...; dims=3)
    Uv = [U[:, :, k] for k in 1:nk]
    for form in ("standard", "log")
        fast = spread_functional.omega_and_grad!(ws, 1.0, nothing, U; spread_form=form)
        G = similar(U)
        full = spread_functional.omega_and_grad!(ws, 1.0, G, U; spread_form=form)
        ref = spread_functional.get_Omega(K, Uv; spread_form=form)
        @test isapprox(fast, ref; rtol=1e-8)
        @test isapprox(full, ref; rtol=1e-8)
    end
    # Genuinely non-adjoint pairs (noise far above SYM_RTOL) must stay on the fallback path.
    @test !spread_functional.build_spread_workspace(build(1e-3), nb, nw).all_symmetric
end

@testset "Relative-stall stopping callback" begin
    st(i, v) = (iteration=i, value=v)
    @test spread_functional.stall_callback(0, 1e-4) === nothing
    m = spread_functional.StallMonitor(100, 1e-4)
    @test !m(st(0, 100.0)) && !m(st(100, 50.0)) && !m(st(200, 49.0))
    @test m(st(300, 48.999)) && m.fired           # 1e-3 drop over 100 iterations <= 1e-4 * 49
    m2 = spread_functional.StallMonitor(100, 1e-4)
    @test !m2(st(0, 10.0)) && !m2(st(50, 9.0)) && !m2(st(100, 8.0))   # window not yet full at it=50
    @test !m2.fired
end
