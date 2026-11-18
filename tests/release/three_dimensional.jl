@testset "3D stencils are complete, positive, paired and reciprocal" begin
 for B in [Matrix(Diagonal([1.7,2.1,1.3])),[1.7 .3 .1;0. 2.1 .2;0. 0. 1.3]], mesh in [[2,3,2],[3,2,3]]
  ks=kmesh.constructmeshkpts(mesh);S=Dict([0,0,0]=>sparse(Matrix{ComplexF64}(I,2,2)))
  V=[Matrix{ComplexF64}(I,2,2) for _ in 1:prod(mesh)]
  K=kmesh.get_kpoints(mesh,B,V,S,[.1 .3;.2 .1;.3 .2])
  @test all(n.weight>0 for n in K[1].neighbors)
  @test sum(n.weight*n.b_vector*n.b_vector' for n in K[1].neighbors)≈I atol=1e-9
  @test all(any(norm(n.b_vector+m.b_vector)<1e-12 && n.weight==m.weight for m in K[1].neighbors) for n in K[1].neighbors)
  @test maximum(norm(n.overlap-first(filter(m->m.k_index==i && norm(m.b_vector+n.b_vector)<1e-10,K[n.k_index].neighbors)).overlap') for i in eachindex(K) for n in K[i].neighbors)<1e-12
 end
 @test_throws ArgumentError kmesh.get_w_b([0,3,2],Matrix{Float64}(I,3,3),"orthogonal")
end
