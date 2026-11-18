@testset "Window DE: exact budget, B2 retention, frozen cap and Fourier phases" begin
 baseline=[2.,80.,.01];seen=Any[]
 evaluator(theta,default)=(push!(seen,(copy(theta),default)); (default ? 1. : sum(abs2,theta),theta))
 best,theta,history=window_search.optimize(evaluator,baseline;evaluations=9,population=4,seed=7)
 @test length(history)==length(seen)==9
 @test seen[1][2] && seen[1][1]≈baseline
 @test history[end]["best_train_eta2_meV"]<=history[1]["train_eta2_meV"]
 @test all(diff([h["best_train_eta2_meV"] for h in history]).<=0)
 @test_throws ArgumentError window_search.optimize(evaluator,baseline;evaluations=0)
 mesh=[4,2,1];ks=kmesh.constructmeshkpts(mesh)
 @test window_search.interpolation_weights(mesh,ks,ks)≈Matrix{ComplexF64}(I,8,8) atol=1e-12
 h=reshape(ComplexF64.(1:8),1,1,8)
 @test window_search.predict(h,window_search.interpolation_weights(mesh,ks,ks))≈reshape(1.:8.,1,8)
 q=reshape([.13,.27,0.],3,1)
 analytic(k)=2+cos(2pi*k[1])+.2cos(4pi*k[1])
 samples=reshape(ComplexF64[analytic(k) for k in eachcol(ks)],1,1,8)
 @test window_search.predict(samples,window_search.interpolation_weights(mesh,ks,q))[1,1]≈analytic(q[:,1]) atol=1e-12
 @test window_search.eta2(fill(-1.,2,3),fill(-.999,2,3),2.)≈1. atol=1e-10
 E=repeat([-10.,-1.,1.,3.],1,2);P=ones(4,2);info=Dict("energy_reference_eV"=>-1.,"semicore_boundary_eV"=>-20.)
 @test window_search.candidate_windows(E,P,3,info,[0.,.5,.01])===nothing
 active,frozen,w=window_search.candidate_windows(E,P,2,info,[4.,5.,.01])
 @test all(sum(frozen;dims=1).==2)
end
