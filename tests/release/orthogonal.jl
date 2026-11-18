@testset "Rectangular 2D stencil" begin
 B=Matrix(Diagonal([1.7,2.1,1.]));b,w=kmesh.get_w_b([12,18,1],B,"orthogonal")
 @test length(b)==4
 @test sum(w[i]*b[i]*b[i]' for i in eachindex(b)) ≈ Matrix{Float64}(I,2,2) atol=1e-13
 @test b[1]==-b[3] && b[2]==-b[4]
 S=Dict([0,0,0]=>sparse(ones(ComplexF64,1,1)));V=[ones(ComplexF64,1,1) for _ in 1:4]
 K=kmesh.get_kpoints([2,2,1],B,V,S,zeros(3,1));@test length(K)==4
 @test all(k.n_neighbors==4 for k in K)
end
