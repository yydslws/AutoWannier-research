include("../../reference_transport.jl")
@testset "Common reference polar alignment, unchanged P1 formulas, Ef transfer" begin
 rt=reference_transport;rng=MersenneTwister(14)
 ref=[Matrix(qr(randn(rng,ComplexF64,4,2)).Q)[:,1:2] for _ in 1:4]
 q=[rt.polar(randn(rng,ComplexF64,2,2)) for _ in 1:4];target=[ref[k]*q[k] for k in 1:4];cross=[Matrix{ComplexF64}(I,4,4) for _ in 1:4]
 @test maximum(norm(a-b) for (a,b) in zip(rt.align(ref,cross,target),ref))<1e-12
 @test rt.align(ref,cross,target)==rt.align(ref,cross,target)
 w=Dict("outer"=>[-9.,4.],"frozen_upper_eV"=>0.)
 relative=rt.relative_window(w,-2.);@test rt.transfer_window(relative,1.)==Dict("outer"=>[-6.,7.],"frozen_upper_eV"=>3.)
 E=repeat([-5.,-1.,1.,4.],1,4);P=ones(4,4);a,f,_=rt.fixed_masks(E,P,2,Dict("outer"=>[-6.,5.],"frozen_upper_eV"=>0.))
 V=[Matrix{ComplexF64}(I,4,4) for _ in 1:4];ref=[v[:,1:2] for v in V]
 K=kmesh.get_kpoints([2,2,1],Matrix{Float64}(I,3,3),V,Dict([0,0,0]=>sparse(V[1])),zeros(3,4))
 u,d=rt.p1(K,V,ref,cross,a,f,2)
 a0=[V[k]'*cross[k]'*ref[k] for k in 1:4];u0=[disentangle.constrained_guess(a0[k],a[:,k],f[:,k],2) for k in 1:4]
 old,od=disentangle.smv(K,u0,a,f,2;iterations=50,tol=1e-7,seconds=60.)
 old=[old[k]*rt.polar(ref[k]'*cross[k]*V[k]*old[k])' for k in 1:4]
 @test u≈old
 @test d["projector_residual"]==od["projector_residual"]
 @test maximum(norm(z-ref[k]) for (k,z) in enumerate(u))<1e-12
 @test_throws ErrorException rt.fixed_masks(E,P,4,Dict("outer"=>[-6.,0.],"frozen_upper_eV"=>0.))
end
