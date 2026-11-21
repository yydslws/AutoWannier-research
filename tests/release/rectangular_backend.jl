@testset "Wannier backend supports rectangular band-to-Wannier gauges" begin
 mesh=[3,3,1];B=Matrix{Float64}(I,3,3);rng=MersenneTwister(88)
 S=Dict([0,0,0]=>sparse(Matrix{ComplexF64}(I,3,3)));V=[Matrix{ComplexF64}(I,3,3) for _ in 1:9]
 K=kmesh.get_kpoints(mesh,B,V,S,zeros(3,3))
 U=[Matrix(qr(Matrix{ComplexF64}(I,3,2)+.03randn(rng,ComplexF64,3,2)).Q)[:,1:2] for _ in 1:9]
 initial=spread_functional.get_Omega(K,U)
 u,result=maximally_localized.optimize_U_on_stiefel_manifold(K,U;backend="wannierjl",iterations=30,g_tol=1e-6,f_tol=0.,seconds=30.,reciprocal_lattice=B,kpoints=kmesh.constructmeshkpts(mesh))
 @test all(size(x)==(3,2) for x in u)
 @test maximum(norm(x'*x-I) for x in u)<1e-12
 @test spread_functional.get_Omega(K,u)<=initial+1e-10
 @test isfinite(maximally_localized.projected_gradient(K,u))
end

@testset "Both backends optimize the selected log objective" begin
 mesh=[3,3,1];B=Matrix{Float64}(I,3,3);rng=MersenneTwister(89)
 S=Dict([0,0,0]=>sparse(Matrix{ComplexF64}(I,3,3)));V=[Matrix{ComplexF64}(I,3,3) for _ in 1:9]
 K=kmesh.get_kpoints(mesh,B,V,S,zeros(3,3))
 U=[Matrix(qr(Matrix{ComplexF64}(I,3,2)+.03randn(rng,ComplexF64,3,2)).Q)[:,1:2] for _ in 1:9]
 initial=spread_functional.get_Omega(K,U;spread_form="log")
 for backend in ["native","wannierjl"]
  audit=Any[]
  u,res=maximally_localized.optimize_U_on_stiefel_manifold(K,U;backend,spread_form="log",iterations=30,g_tol=1e-6,f_tol=0.,seconds=30.,audit,reciprocal_lattice=B,kpoints=kmesh.constructmeshkpts(mesh))
  @test spread_functional.get_Omega(K,u;spread_form="log")<=initial+1e-10
  @test maximum(norm(x'*x-I) for x in u)<1e-10
  @test audit[1]["Omega"]≈spread_functional.get_Omega(K,u;spread_form="log")
  @test audit[1]["projected_gradient_inf"]≈maximally_localized.projected_gradient(K,u;spread_form="log")
 end
end
