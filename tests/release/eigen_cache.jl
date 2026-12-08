# Solve cache: memoised input fingerprint, self-healing entries, neighbour overlaps.
using Test, HDF5, JSON, SHA, LinearAlgebra, SparseArrays
isdefined(Main,:kmesh) || (include("../../kmesh.jl"); using .kmesh)
include("../../jobs/eigen_cache.jl")

@testset "solve cache" begin
    mktempdir() do root
        input = mkpath(joinpath(root,"in"))
        for f in ("hamiltonians.h5","overlaps.h5","orbital_types.dat")
            write(joinpath(input,f),f)
        end
        cache = joinpath(root,"cache")
        d1 = eigen_cache_directory(cache,input)
        memo = JSON.parsefile(joinpath(cache,"fingerprints.json"))
        @test length(memo) == 3
        # Same content, same directory (compatible with the 5d202d0 layout).
        expected = bytes2hex(sha256(join([f*"="*bytes2hex(sha256(f)) for f in ("hamiltonians.h5","overlaps.h5","orbital_types.dat")],"\n")))
        @test basename(d1) == expected
        @test eigen_cache_directory(cache,input) == d1
        calls = Ref(0)
        solve() = (calls[] += 1; ([1.0,2.0], ComplexF64[1 0; 0 1; 0 0]))
        k = [0.25,0.0,0.0]
        cached_eigenpairs(solve,d1,k,0.0,2,false)
        e,c = cached_eigenpairs(solve,d1,k,0.0,2,false)
        @test calls[] == 1 && e == [1.0,2.0]
        # A truncated entry is recomputed instead of crashing the run.
        path = joinpath(d1,bytes2hex(sha256(eigen_key(k,0.0,2,false)))*".h5")
        write(path,"garbage")
        cached_eigenpairs(solve,d1,k,0.0,2,false)
        @test calls[] == 2 && CACHE_STATS["discarded"] >= 1
        # Neighbour overlaps round-trip and depend on the eigenvector gauge.
        C = [ComplexF64[1 0; 0 1; 0 0], ComplexF64[0 1; 1 0; 0 0]]
        K = [kmesh.KPoint(1,1,[kmesh.Neighbor(2,[0.5,0.0],1.5,ComplexF64[1 2; 3 4])]),
             kmesh.KPoint(2,1,[kmesh.Neighbor(1,[-0.5,0.0],1.5,ComplexF64[5 6; 7 8])])]
        builds = Ref(0)
        build() = (builds[] += 1; K)
        cached_neighbors(build,d1,[2,1,1],0.0,2,false,"midpoint",C)
        K2 = cached_neighbors(build,d1,[2,1,1],0.0,2,false,"midpoint",C)
        @test builds[] == 1 && K2[2].neighbors[1].overlap == K[2].neighbors[1].overlap
        @test K2[1].neighbors[1].b_vector == [0.5,0.0] && K2[1].neighbors[1].k_index == 2
        cached_neighbors(build,d1,[2,1,1],0.0,2,false,"midpoint",[-c for c in C])
        @test builds[] == 2
    end
end
