@testset "Even Nyquist endpoints split without double counting" begin
    function _nyq_rlist(mesh)
        ranges = [m > 1 ? collect(-(m ÷ 2):(m ÷ 2)) : [0] for m in mesh]
        return [Int[x, y, z] for x in ranges[1] for y in ranges[2] for z in ranges[3]]
    end
    function _nyq_ft(H_k, kpts, R_list, mesh)
        nk = size(kpts, 2)
        hr = Dict{Vector{Int}, Matrix{ComplexF64}}()
        for r in R_list
            w = 1.0 / (2.0 ^ count(a -> mesh[a] > 1 && 2 * abs(r[a]) == mesh[a], 1:3))
            acc = zeros(ComplexF64, size(H_k, 1), size(H_k, 2))
            for i in 1:nk
                acc .+= H_k[:, :, i] .* cis(-2π * dot(kpts[:, i], r))
            end
            hr[r] = (w / nk) .* acc
        end
        return hr
    end
    for mesh in ([4, 4, 1], [3, 3, 1])
        k = kmesh.constructmeshkpts(mesh); N = size(k, 2)
        h = reshape(ComplexF64.(1 .+ cos.(2π .* k[1, :]) .+ 0.2 .* cos.(4π .* k[2, :])), 1, 1, N)
        hr = _nyq_ft(h, k, _nyq_rlist(mesh), mesh)
        for i in 1:N
            @test sum(v * cis(2π * dot(k[:, i], r)) for (r, v) in hr) ≈ h[:, :, i] atol=1e-13
        end
        @test all(norm(v - hr[-r]') < 1e-13 for (r, v) in hr)
    end
end
