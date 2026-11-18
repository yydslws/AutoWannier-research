using SpecialFunctions
@testset "Asymmetric double_erfc window retains original endpoints" begin
 @test spread_functional.centered_window(0.,-5.,2.)==(-1.5,-3.5,3.5)
 @test spread_functional.centered_window(4.,-3.,3.)==(4.,-3.,3.)
 @test_throws ArgumentError spread_functional.centered_window(0.,2.,-5.)
 config=Dict("fermi_level"=>0.,"num_band"=>2,"num_wann"=>1,"smearing_mode"=>"double_erfc","smearing"=>1.,"Emin"=>-5.,"Emax"=>2.)
 v=ComplexF64[1 1;1 -1]/sqrt(2)
 u=spread_functional.gen_initial_guess_U([[-5.5,0.]],[v],config,reshape([1],1,1))[1]
 expected=ComplexF64[SpecialFunctions.erfc(.5),1.];expected/=norm(expected)
 @test u[:,1]≈expected atol=1e-14
end
