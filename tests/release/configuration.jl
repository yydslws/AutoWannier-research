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

@testset "SMV and P1 missing budgets use their defaults; explicit budgets win" begin
 smv=maximally_localized.disentangle_configuration(Dict())
 p1=maximally_localized.disentangle_configuration(Dict();reference=true)
 @test (smv.seconds,smv.iterations,smv.tol)==(Inf,3000,1e-7)
 @test (p1.seconds,p1.iterations,p1.tol)==(Inf,3000,1e-7)
 for reference in (false,true)
  explicit=maximally_localized.disentangle_configuration(Dict(
   "disentangle_seconds"=>123.,"disentangle_iterations"=>29,
   "disentangle_tol"=>2e-8);reference)
  @test (explicit.seconds,explicit.iterations,explicit.tol)==(123.,29,2e-8)
 end
end

@testset "Public spread_form configuration" begin
 @test maximally_localized.configuration(Dict()).spread_form=="standard"
 @test maximally_localized.configuration(Dict("spread_form"=>"log")).spread_form=="log"
 @test_throws ArgumentError maximally_localized.configuration(Dict("spread_form"=>"LOG"))
end
