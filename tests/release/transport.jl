include("../../reference_transport.jl")
@testset "Common reference polar alignment, unchanged P1 formulas, Ef transfer" begin
 rt=reference_transport;rng=MersenneTwister(14)
 ref=[Matrix(qr(randn(rng,ComplexF64,4,2)).Q)[:,1:2] for _ in 1:4]
 q=[rt.polar(randn(rng,ComplexF64,2,2)) for _ in 1:4];target=[ref[k]*q[k] for k in 1:4];cross=[Matrix{ComplexF64}(I,4,4) for _ in 1:4]
 @test maximum(norm(a-b) for (a,b) in zip(rt.align(ref,cross,target),ref))<1e-12
 @test rt.align(ref,cross,target)==rt.align(ref,cross,target)
 w=Dict("outer"=>[-9.,4.],"frozen_upper_eV"=>0.)
 relative=rt.relative_window(w,-2.);@test rt.transfer_window(relative,1.)==Dict("outer"=>[-6.,7.],"frozen_upper_eV"=>3.)

end
