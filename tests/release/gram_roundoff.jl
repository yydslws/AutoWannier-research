@testset "Gram roundoff tolerance and polar initialization" begin
 @test isnothing(spread_functional.check_gram_spectrum([-2.8e-16, 1.]))
 @test isnothing(spread_functional.check_gram_spectrum([-2.8e-26, 1e-10]))
 @test_throws ErrorException spread_functional.check_gram_spectrum([-2e-12, 1.])
 @test_throws ErrorException spread_functional.check_gram_spectrum([NaN, 1.])
 cfg=Dict("fermi_level"=>0.,"num_band"=>3,"num_wann"=>2,"smearing_mode"=>"Gaussian","smearing"=>1.)
 v=ComplexF64[1 0 0;1 0 0;0 0 1]
 u=spread_functional.gen_initial_guess_U([zeros(3)],[v],cfg,reshape([1,2],2,1))[1]
 @test all(isfinite,u)
 @test u'*u≈I atol=1e-12
end
