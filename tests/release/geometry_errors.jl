@testset "Unsupported geometry fails explicitly instead of truncating Cartesian b" begin
 B=Matrix{Float64}(I,3,3);B[3,1]=.2
 @test_throws ArgumentError kmesh.get_w_b([4,4,1],B,"non_orthogonal")
 @test_throws ArgumentError kmesh.constructmeshkpts([0,4,1])
 @test_throws ArgumentError kmesh.constructmeshkpts([4,-1,1])
 # A near-collinear reciprocal basis has no positive stencil in these six directions.
 skew=[1. .9 0.;0. .1 0.;0. 0. 1.]
 @test_throws ArgumentError kmesh.get_w_b([4,4,1],skew,"non_orthogonal")
end
