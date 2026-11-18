@testset "Spin doubling respects atom-local spin blocks" begin
 s=disentangle.spinor_rules
 w=reshape(ComplexF64.(1:12),3,2,2)
 lifted=s.spin_double(w,[1,2])
 @test lifted[[1,3,4],1:2,:]==w
 @test lifted[[2,5,6],3:4,:]==w
 @test all(iszero,lifted[[2,5,6],1:2,:])
 @test_throws DimensionMismatch s.spin_double(w,[2])
 w=reshape(ComplexF64[1,0],2,1,1);C=[Matrix{ComplexF64}(I,4,4)[:,[1,3]]];S=[Matrix{ComplexF64}(I,4,4)]
 q=s.lifted_gauge(C,S,w,[2]);@test q[1]≈I
 @test C[1]*q[1]≈s.spin_double(w,[2])[:,:,1]
end
