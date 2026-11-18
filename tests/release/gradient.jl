@testset "Spread Euclidean gradient finite differences" begin
 U=[Matrix(qr(randn(ComplexF64,3,2)).Q)[:,1:2] for _ in 1:2]
 M=.8Matrix{ComplexF64}(I,3,3)+.03randn(ComplexF64,3,3)
 K=[kmesh.KPoint(1,1,[kmesh.Neighbor(2,[.4,.1],1.,M)]),kmesh.KPoint(2,1,[kmesh.Neighbor(1,[-.4,-.1],1.,M')])]
 D=[randn(ComplexF64,3,2) for _ in U];G=spread_functional.get_d_Omega_matrix(K,U)
 h=1e-6;fd=(spread_functional.get_Omega(K,U.+h.*D)-spread_functional.get_Omega(K,U.-h.*D))/(2h)
 analytic=sum(real(dot(g,d)) for (g,d) in zip(G,D))
 @test fd ≈ analytic rtol=2e-5 atol=2e-7
end
