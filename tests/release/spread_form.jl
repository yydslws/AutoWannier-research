@testset "Spread forms: gradients, legacy default, near-unit equivalence" begin
 rng=MersenneTwister(2026112101)
 for (nb,nw) in [(3,2),(3,3)]
  U=[Matrix(qr(randn(rng,ComplexF64,nb,nw)).Q)[:,1:nw] for _ in 1:2]
  M=.8Matrix{ComplexF64}(I,nb,nb)+.03randn(rng,ComplexF64,nb,nb)
  K=[kmesh.KPoint(1,1,[kmesh.Neighbor(2,[.4,.1],1.,M)]),kmesh.KPoint(2,1,[kmesh.Neighbor(1,[-.4,-.1],1.,M')])]
  D=[randn(rng,ComplexF64,size(u)) for u in U];h=1e-6
  f(V)=spread_functional.get_Omega(K,V;spread_form="log")
  G=spread_functional.get_d_Omega_matrix(K,U;spread_form="log")
  @test (f(U.+h.*D)-f(U.-h.*D))/(2h) ≈ sum(real(dot(g,d)) for (g,d) in zip(G,D)) rtol=2e-5 atol=2e-7
  @test spread_functional.get_Omega(K,U) === spread_functional.get_Omega(K,U;spread_form="standard")
  @test spread_functional.get_d_Omega_matrix(K,U) == spread_functional.get_d_Omega_matrix(K,U;spread_form="standard")
  @test_throws ArgumentError spread_functional.get_Omega(K,U;spread_form="bad")
  @test_throws ArgumentError spread_functional.get_d_Omega_matrix(K,U;spread_form="bad")
 end
 U=[Matrix{ComplexF64}(I,2,2)]
 differences=Float64[]
 for delta in [1e-2,1e-3,1e-4]
  M=sqrt(1-delta)*Matrix{ComplexF64}(I,2,2)
  K=[kmesh.KPoint(1,2,[kmesh.Neighbor(1,[1.,0.],.5,M),kmesh.Neighbor(1,[-1.,0.],.5,M')])]
  standard=spread_functional.get_Omega(K,U);logform=spread_functional.get_Omega(K,U;spread_form="log")
  @test logform-standard ≈ 2*(-log1p(-delta)-delta) atol=1e-15
  @test abs(logform-standard)<=2delta^2
  push!(differences,logform-standard)
 end
 @test differences[1]/differences[2] ≈ 100 rtol=.01
 @test differences[2]/differences[3] ≈ 100 rtol=.01
end
