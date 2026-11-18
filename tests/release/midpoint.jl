@testset "Unwrapped midpoint overlap reciprocity" begin
 B=[2pi 0. 0.;0. 2pi 0.;0. 0. 1.];ks=[.75 0.;0. 0.;0. 0.]
 S=Dict([0,0,0]=>sparse(ComplexF64[1 .1;.1 1]),[1,0,0]=>sparse(ComplexF64[.02 .01im;.03 .04]),[-1,0,0]=>sparse(ComplexF64[.02 .03;-.01im .04]))
 V=[Matrix{ComplexF64}(I,2,2) for _ in 1:2];pos=[.1 .3; .2 .4;0. 0.];b=[pi/2,0.]
 forward=kmesh.get_overlap(V,1,2,S,ks,B,pos,b)
 reverse=kmesh.get_overlap(V,2,1,S,ks,B,pos,-b)
 @test forward ≈ reverse' atol=1e-13
 @test forward ≈ kmesh.phase_b_matrix(b/2,pos)*sum(Matrix(v)*exp(2pi*im*dot([.875,0.,0.],r)) for (r,v) in S)*kmesh.phase_b_matrix(b/2,pos)
end
