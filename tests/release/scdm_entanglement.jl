include("../../scdm_entanglement.jl")
using .scdm_entanglement,SpecialFunctions
@testset "SCDM entanglement: kernels, anchors and exact isolated reduction" begin
 @test weights([-1.,0.,1.],"erfc",0.,1.)≈.5 .* SpecialFunctions.erfc.([-1.,0.,1.])
 @test weights([-1.,0.,1.],"gaussian",0.,1.)==exp.(-[-1.,0.,1.].^2)
 @test_throws ArgumentError weights([0.],"erfc",0.,0.)
 @test_throws ArgumentError weights([0.],"bad",0.,1.)
 rng=MersenneTwister(624);C=[randn(rng,ComplexF64,7,4) for _ in 1:4];E=[zeros(4) for _ in C]
 cfg=Dict{String,Any}("num_band"=>4,"num_wann"=>3,"fermi_level"=>0.,"smearing_mode"=>"Gaussian","smearing"=>1.,
  "scdm_mu"=>0.,"scdm_sigma"=>1.,"scdm_entanglement"=>"gaussian")
 U,a=construct(E,C,cfg)
 # All weights exactly one: same pivots and bit-for-bit U as old isolated pipeline.
 X=[c' for c in C];selected,rows=select_columns(X,3)
 @test selected==a["selected"]
 old=spread_functional.gen_initial_guess_U(E,C,cfg,reshape(selected["columns"],:,1))
 @test U==old
 @test all(weighted_adjoint(c,ones(4))==c' for c in C)
 @test all(norm(u'*u-I)<1e-12 for u in U)
 @test selected["min_eigenvalue"]==maximum(r["min_eigenvalue"] for r in rows)
 gamma,_=construct(E,C,merge(cfg,Dict("scdm_anchor"=>"gamma")))
 @test length(gamma)==4
 @test select_columns(X,3;anchor="gamma")[1]["anchor_index"]==1
 @test construct(E,C,merge(cfg,Dict("scdm_basis"=>"lowdin"));overlaps=[Matrix{ComplexF64}(I,7,7) for _ in C])[1]≈U
 @test_throws ArgumentError construct(E,C,merge(cfg,Dict("scdm_basis"=>"lowdin")))
 @test_throws ErrorException construct(E,[zeros(ComplexF64,7,4) for _ in C],cfg)
 # Eigenvector phase changes leave AO Wannier functions invariant.
 phases=exp.(im*randn(rng,4));Cp=[c*Diagonal(phases) for c in C]
 Up,ap=construct(E,Cp,cfg)
 @test ap["selected"]["columns"]==selected["columns"]
 @test all(norm(Cp[k]*Up[k]-C[k]*U[k])<1e-12 for k in eachindex(C))
end
