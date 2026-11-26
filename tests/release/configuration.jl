@testset "Shared public configuration preserves scoped historical defaults" begin
 a=maximally_localized.configuration(Dict());b=maximally_localized.configuration(Dict();disentangled=true)
 @test (a.init_gauge,a.backend,a.iterations,a.g_tol,a.f_tol)==("single","native",500,1e-5,1e-5)
 @test (b.init_gauge,b.backend,b.iterations,b.g_tol,b.f_tol)==("single","native",12000,1e-6,0.)
 @test a.wannier_iterations==a.iterations && a.wannier_seconds==a.seconds==Inf
 c=maximally_localized.configuration(Dict("init_gauge"=>"multistart","mlwf_iterations"=>17,"mlwf_seconds"=>3.))
 @test c.backend=="native" && c.wannier_iterations==17 && c.wannier_seconds==3.
 @test maximally_localized.configuration(Dict("init_gauge"=>"multistart","mlwf_backend"=>"native")).backend=="native"
end

@testset "Explicit MLWF budgets and stopping fields override defaults" begin
 for disentangled in (false,true)
  default=maximally_localized.configuration(Dict();disentangled)
  @test default.seconds==Inf
  explicit=maximally_localized.configuration(Dict("mlwf_seconds"=>2.5,
   "mlwf_wannier_seconds"=>1.25,"mlwf_iterations"=>37,
   "mlwf_wannier_iterations"=>19,"mlwf_g_tol"=>3e-7);disentangled)
  @test explicit.seconds==2.5 && explicit.wannier_seconds==1.25
  @test explicit.iterations==37 && explicit.wannier_iterations==19
  @test explicit.g_tol==3e-7
 end
end

@testset "Public spread_form configuration" begin
 @test maximally_localized.configuration(Dict()).spread_form=="log"
 @test maximally_localized.configuration(Dict("spread_form"=>"log")).spread_form=="log"
 @test_throws ArgumentError maximally_localized.configuration(Dict("spread_form"=>"LOG"))
end

@testset "MLWF optimizer configuration and FastPowerStiefel manifold" begin
 @test maximally_localized.configuration(Dict()).optimizer=="cg"
 @test maximally_localized.configuration(Dict()).lbfgs_m==10
 @test maximally_localized.configuration(Dict("mlwf_optimizer"=>"lbfgs","mlwf_lbfgs_m"=>7)).optimizer=="lbfgs"
 @test maximally_localized.configuration(Dict("mlwf_optimizer"=>"lbfgs","mlwf_lbfgs_m"=>7)).lbfgs_m==7
 @test maximally_localized.configuration(Dict("mlwf_optimizer"=>"lbfgs_hz")).optimizer=="lbfgs_hz"
 @test_throws ArgumentError maximally_localized.configuration(Dict("mlwf_optimizer"=>"bfgs"))
 @test_throws ArgumentError maximally_localized.configuration(Dict("mlwf_lbfgs_m"=>0))

 rng=MersenneTwister(2026112603);nb=5;nw=3;nk=3
 M=maximally_localized.FastPowerStiefel(nb,nw,nk)
 X=Array{ComplexF64,3}(undef,nb,nw,nk)
 for k in 1:nk; X[:,:,k]=randn(rng,ComplexF64,nb,nw); end
 # Make slice 3 severely ill-conditioned to exercise the polar SVD fallback branch
 X[:,:,3]=X[:,1:1,3]*ones(ComplexF64,1,nw) + 1e-6*randn(rng,ComplexF64,nb,nw)
 maximally_localized.Optim.retract!(M,X)
 @test maximum(norm(X[:,:,k]'*X[:,:,k]-I) for k in 1:nk)<1e-12
 G=randn(rng,ComplexF64,nb,nw,nk)
 maximally_localized.Optim.project_tangent!(M,G,X)
 @test maximum(norm(X[:,:,k]'*G[:,:,k]+G[:,:,k]'*X[:,:,k]) for k in 1:nk)<1e-12
end
