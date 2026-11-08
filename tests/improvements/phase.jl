@testset "Cartesian b already contains 2pi" begin
 b=[2pi/3,pi/4];pos=[.2 .7; .4 .1; 0 0]
 @test kmesh.phase_b_matrix(b,pos) ≈ Diagonal(exp.(-im.*(pos[1:2,:]'*b)))
 @test kmesh.phase_b_matrix(-b,pos) ≈ kmesh.phase_b_matrix(b,pos)'
end
