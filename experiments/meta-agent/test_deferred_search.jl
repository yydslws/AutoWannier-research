using Test, LinearAlgebra, Random, JSON
include("../../window_search.jl")
include("../../jobs/window_search_driver.jl")
@testset "Adaptive search defers all blind-reference work" begin
 mktempdir() do out
  mesh=[2,2,1]
  ks=[0. 0. .5 .5;0. .5 0. .5;0. 0. 0. 0.]
  E=repeat([-2.,-1.,3.],1,4);P=ones(3,4)
  active=trues(3,4);frozen=falses(3,4)
  windows=Dict("semicore_bands"=>0,"semicore_boundary_eV"=>-10.,"energy_reference_eV"=>-1.,"outer"=>[-10.,5.])
  calls=Ref(0)
  solve=(a,f,w)->begin
   calls[]+=1
   (H=repeat(reshape(ComplexF64.(Diagonal([-2.,-1.])),2,2,1),1,1,4),
    diagnostics=Dict("projector_residual"=>1e-8),gradient=1e-8)
  end
  c=Dict{String,Any}("window_search"=>"de","window_search_evaluations"=>1,
      "window_search_population"=>4,"window_search_seed"=>7,
      "window_search_defer_test"=>true,"fermi_level"=>-1.,
      "window_search_train_kpoints"=>[[.13,.27,0.]],
      "window_search_test_kpoints"=>"deliberately unreadable blind input")
  H_R=Dict([0,0,0]=>ComplexF64.(Diagonal([-2.,-1.,3.])))
  S_R=Dict([0,0,0]=>Matrix{ComplexF64}(I,3,3))
  chosen,report=search_windows(c,solve,active,frozen,windows,E,P,2,mesh,ks,H_R,S_R,out)
  @test calls[]==1
  @test report["test_deferred"]
  @test isempty(report["test_kpoints"])
  @test report["best_test_eta2_meV"]===nothing
  @test report["default_test_eta2_meV"]===nothing
  @test report["best_train_eta2_meV"]<1e-10
  @test JSON.parsefile(joinpath(out,"window-search.json"))["test_deferred"]
  c["window_search_objective"]="common_target_rms"
  c["registered_model_offset"]=0;c["common_target_offset"]=0;c["common_target_count"]=2
  c["near_guard_meV"]=1.
  _,guarded=search_windows(c,solve,active,frozen,windows,E,P,2,mesh,ks,H_R,S_R,out)
  @test guarded["numerical_diagnostics"][1]["near_guard_satisfied"]
  @test guarded["numerical_diagnostics"][1]["common_target_RMS_meV"]<1e-10
  c["use_MLWF"]=false
  unlocalized=(a,f,w)->(H=repeat(reshape(ComplexF64.(Diagonal([-2.,-1.])),2,2,1),1,1,4),
      diagnostics=Dict("projector_residual"=>1e-8),gradient=1e5)
  _,smv_only=search_windows(c,unlocalized,active,frozen,windows,E,P,2,mesh,ks,H_R,S_R,out)
  diagnostic=smv_only["numerical_diagnostics"][1]
  @test !diagnostic["MLWF_performed"]
  @test diagnostic["gradient_inf"]===nothing
  @test diagnostic["converged_within_10x"]
  c["registered_model_offset"]=1
  @test_throws ArgumentError search_windows(c,solve,active,frozen,windows,E,P,2,mesh,ks,H_R,S_R,out)
  c["registered_model_offset"]=0;c["near_guard_meV"]=-1.
  @test_throws ErrorException search_windows(c,solve,active,frozen,windows,E,P,2,mesh,ks,H_R,S_R,out)
 end
end

@testset "Common target mapping and near-Ef guard diagnostics" begin
 reference=[-8. -7.;-.5 -.4;.5 .6;8. 7.;10. 11.]
 prediction=reference.+[.1,.001,.001,.1,9.]
 m=window_search.common_target_errors(reference,prediction,0,0,4,0.)
 @test m.near_rms≈1.
 @test 70<m.all_rms<71
 # A larger model's extra badly represented bands cannot change the common score.
 small=window_search.common_target_errors(reference[1:4,:],prediction[1:4,:],0,0,4,0.)
 @test small==m
 @test_throws ArgumentError window_search.common_target_errors(reference,prediction,1,0,4,0.)
 @test_throws ArgumentError window_search.common_target_errors(reference,prediction,0,2,4,0.)
end

@testset "Exhausted time budget starts no candidates" begin
 calls=Ref(0)
 evaluate=(theta,default)->begin calls[]+=1;(1.,:model) end
 for optimizer in (window_search.optimize,window_search.random_optimize)
  chosen,theta,history=optimizer(evaluate,[2.,10.,.01];evaluations=4,max_seconds=0.)
  @test chosen===nothing
  @test isempty(history)
 end
 @test calls[]==0
end
