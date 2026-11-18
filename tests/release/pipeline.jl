include("../../maximally_localized.jl")
include("../../jobs/job_disentangle.jl")
@testset "B2 SMV + MLWF + model export end to end" begin
 mktempdir() do d
  write(joinpath(d,"element.dat"),"42\n")
  config=Dict("kmesh"=>[2,2,1],"num_wann"=>4,"target_orbitals"=>[5,6,7,8],"fermi_level"=>-.5,"semicore_min_bands"=>4,"mlwf_iterations"=>4,"disentangle_iterations"=>4)
  args=Dict("deeph_dir"=>d,"scdm_dir"=>joinpath(d,"output"))
  energies=[-60.,-40.,-39.,-38.,-15.,-10.,-5.,-1.,3.]
  H=Dict([0,0,0]=>sparse(ComplexF64.(Diagonal(energies))));S=Dict([0,0,0]=>sparse(Matrix{ComplexF64}(I,9,9)))
  job_disentangle.run(config,args,H,S,Matrix{Float64}(I,3,3),zeros(3,9),[9],9,false)
  report=JSON.parsefile(joinpath(d,"output","disentangle-report.json"))
  @test report["windows"]["semicore_bands"]==4
  h=h5open(f->read(f["H_k_wann"]),joinpath(d,"output","H_k_wann.h5"))
  @test size(h)==(4,4,4)
  @test eigvals(Hermitian(h[:,:,1]))≈energies[5:8] atol=1e-10
 end
end
@testset "Formal-grid DE search; coarse-grid option rejected" begin
 mktempdir() do d
  write(joinpath(d,"element.dat"),"42\n")
  cfg=Dict("kmesh"=>[3,3,1],"window_search"=>"de","window_search_evaluations"=>4,"window_search_population"=>4,
   "window_search_initial_parameters"=>[[1.,8.,.01]],"window_search_train_points"=>2,"window_search_test_points"=>2,
   "num_wann"=>4,"target_orbitals"=>[5,6,7,8],"fermi_level"=>-.5,"semicore_min_bands"=>4,"mlwf_iterations"=>2,"disentangle_iterations"=>2)
  energies=[-60.,-40.,-39.,-38.,-15.,-10.,-5.,-1.,3.]
  H=Dict([0,0,0]=>sparse(ComplexF64.(Diagonal(energies))));S=Dict([0,0,0]=>sparse(Matrix{ComplexF64}(I,9,9)))
  out=joinpath(d,"out");job_disentangle.run(cfg,Dict("deeph_dir"=>d,"scdm_dir"=>out),H,S,Matrix{Float64}(I,3,3),zeros(3,9),[9],9,false)
  h=h5read(joinpath(out,"H_k_wann.h5"),"H_k_wann");@test size(h,3)==9
  search=JSON.parsefile(joinpath(out,"window-search.json"));@test search["evaluations"]==4
  @test search["history"][2]["theta"]≈[1.,8.,.01]
  coarse=merge(cfg,Dict("window_search_mesh"=>[2,2,1]))
  @test_throws ArgumentError job_disentangle.run(coarse,Dict("deeph_dir"=>d,"scdm_dir"=>joinpath(d,"coarse")),H,S,Matrix{Float64}(I,3,3),zeros(3,9),[9],9,false)
 end
end
@testset "MLWF backend identity, native compatibility, and auto transitions" begin
 mktempdir() do d
  write(joinpath(d,"element.dat"),"42\n")
  energies=[-60.,-40.,-39.,-38.,-15.,-10.,-5.,-1.,3.]
  H=Dict([0,0,0]=>sparse(ComplexF64.(Diagonal(energies))));S=Dict([0,0,0]=>sparse(Matrix{ComplexF64}(I,9,9)))
  cfg=Dict("kmesh"=>[2,2,1],"num_wann"=>4,"target_orbitals"=>[5,6,7,8],"fermi_level"=>-.5,"semicore_min_bands"=>4,"mlwf_iterations"=>1,"disentangle_iterations"=>2,"mlwf_backend"=>"auto")
  out=joinpath(d,"auto");job_disentangle.run(cfg,Dict("deeph_dir"=>d,"scdm_dir"=>out),H,S,Matrix{Float64}(I,3,3),zeros(3,9),[9],9,false)
  r=JSON.parsefile(joinpath(out,"phase-timings.json"))["evaluations"][1]["backend_attempts"]
  @test length(r)==1 && r[1]["backend"]=="native"
  rng=MersenneTwister(772);q=Matrix(qr(randn(rng,ComplexF64,9,9)).Q);H=Dict([0,0,0]=>sparse(q*Diagonal(energies)*q'))
  cfg["mlwf_g_tol"]=1e-20;cfg["mlwf_f_tol"]=0.
  out=joinpath(d,"fallback");job_disentangle.run(cfg,Dict("deeph_dir"=>d,"scdm_dir"=>out),H,S,Matrix{Float64}(I,3,3),.2randn(rng,3,9),[9],9,false)
  r=JSON.parsefile(joinpath(out,"phase-timings.json"))["evaluations"][1]["backend_attempts"]
  @test [x["backend"] for x in r]==["native","wannierjl","wannierjl"]
  @test r[2]["initialization"]=="native endpoint" && r[3]["initialization"]=="original SMV/SCDM input"
  cfg["mlwf_backend"]="wannierjl";out=joinpath(d,"wannier");job_disentangle.run(cfg,Dict("deeph_dir"=>d,"scdm_dir"=>out),H,S,Matrix{Float64}(I,3,3),zeros(3,9),[9],9,false)
  r=JSON.parsefile(joinpath(out,"phase-timings.json"))["evaluations"][1]["backend_attempts"]
  @test length(r)==1 && r[1]["backend"]=="wannierjl"
  @test JSON.parsefile(joinpath(out,"disentangle-report.json"))["freeze_projector_error"]<1e-10
 end
end

@testset "DE continues after a failed default solve" begin
 mktempdir() do d
  cfg=Dict("fermi_level"=>-5.,"window_search"=>"de","window_search_evaluations"=>4,"window_search_population"=>4,"window_search_continue_on_failure"=>true,"window_search_train_kpoints"=>[[.13,.2,0.]],"window_search_test_kpoints"=>[[.31,.4,0.]],"window_search_initial_parameters"=>[[1.,8.,.01]])
  E=reshape([-5.,-1.,3.],:,1);P=ones(3,1);baseline=Dict("semicore_bands"=>0,"semicore_boundary_eV"=>-10.,"energy_reference_eV"=>0.,"outer"=>[-10.,10.])
  calls=Ref(0)
  function solve(a,f,w)
   calls[]+=1;calls[]==1 && error("synthetic failed default")
   return (;H=reshape([-5.],1,1,1),diagnostics=Dict("projector_residual"=>0.),gradient=0.)
  end
  H=Dict([0,0,0]=>reshape([-5.],1,1));S=Dict([0,0,0]=>ones(1,1))
  chosen,report=job_disentangle.search_windows(cfg,solve,trues(3,1),falses(3,1),baseline,E,P,1,[1,1,1],zeros(3,1),H,S,d)
  @test chosen!==nothing
  @test report["default_test_eta2_meV"]===nothing
  @test report["best_test_eta2_meV"]<1e-9
  @test length(report["history"])==4
 end
end
