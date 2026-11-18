@testset "Invalid semicore bounds and masks fail before eigensolver indexing" begin
 E=repeat([-3.,-1.,1.],1,2);P=ones(3,2)
 @test_throws ArgumentError disentangle.automatic_windows(E,P,0.,2;semicore_min_bands=3)
 @test_throws ArgumentError disentangle.automatic_windows(E,P,0.,2;semicore_min_bands=-1)
 @test_throws ArgumentError disentangle.automatic_windows(E,P,0.,4)
 @test_throws ArgumentError disentangle.automatic_windows(E[[2,1,3],:],P,0.,2)
 @test_throws ArgumentError disentangle.automatic_windows(E,P,NaN,2)
 @test_throws ArgumentError disentangle.constrained_guess(ones(ComplexF64,3,2),[true,false,true],[false,true,false],2)
end
