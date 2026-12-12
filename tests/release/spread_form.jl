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

@testset "SpreadWorkspace omega_and_grad! matches reference on symmetric and asymmetric KPoints" begin
 rng=MersenneTwister(2026112602)
 for (nb,nw,asym) in [(4,3,false),(4,4,false),(4,3,true)]
  U=[Matrix(qr(randn(rng,ComplexF64,nb,nw)).Q)[:,1:nw] for _ in 1:2]
  M1=.82Matrix{ComplexF64}(I,nb,nb)+.04randn(rng,ComplexF64,nb,nb)
  M2=asym ? (M1' + 1e-4*randn(rng,ComplexF64,nb,nb)) : Matrix(M1')
  K=[kmesh.KPoint(1,1,[kmesh.Neighbor(2,[.4,.1],1.,M1)]),kmesh.KPoint(2,1,[kmesh.Neighbor(1,[-.4,-.1],1.,M2)])]
  ws=spread_functional.build_spread_workspace(K,nb,nw)
  @test ws.all_symmetric == !asym
  U_arr=cat(U...;dims=3);G_arr=similar(U_arr)
  for form in ("standard","log")
   ref_f=spread_functional.get_Omega(K,U;spread_form=form)
   ref_g=spread_functional.get_d_Omega_matrix(K,U;spread_form=form)
   f_only=spread_functional.omega_and_grad!(ws,1.0,nothing,U_arr;spread_form=form)
   f_both=spread_functional.omega_and_grad!(ws,1.0,G_arr,U_arr;spread_form=form)
   @test abs(f_only-ref_f)<1e-12
   @test abs(f_both-ref_f)<1e-12
   @test maximum(norm(G_arr[:,:,k]-ref_g[k]) for k in 1:2)<1e-12
  end
 end
end

@testset "Per-orbital standard spreads retain unequal widths" begin
    frames = [Matrix{ComplexF64}(I, 2, 2)]
    M = Matrix{ComplexF64}(Diagonal([1.0, 0.5]))
    K = [kmesh.KPoint(1, 2, [kmesh.Neighbor(1, [b, 0.], 0.5, M) for b in (-1., 1.)])]
    values = spread_functional.get_Omega(K, frames; per_orbital=true)
    @test values ≈ [0., 0.75]
    @test sum(values) ≈ spread_functional.get_Omega(K, frames)
    @test maximum(values) > sum(values)/length(values)
end
