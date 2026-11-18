@testset "SOC B2 targets and spin-summed projections" begin
 mktempdir() do d
  write(joinpath(d,"element.dat"),"74\n34\n34\n")
  write(joinpath(d,"orbital_types.dat"),"0 0 0 1 1 2 2\n0 0 0 1 1 2 2\n0 0 0 1 1 2 2\n")
  ids=job_disentangle.targets(Dict(),d;spinful=true)
  @test length(ids)==28
  @test ids[1:6]==[1,10,11,12,13,14]
  @test ids[7:12]==ids[1:6].+19
  @test ids[13:16]==[39,42,43,44]
  # One normalized spinor whose two spin components each carry half the weight.
  c=zeros(ComplexF64,114);c[ids[1]]=sqrt(.5);c[ids[7]]=im*sqrt(.5)
  @test sum(abs2,c[ids])≈1
  write(joinpath(d,"element.dat"),"42\n52\n52\n")
  mo=job_disentangle.targets(Dict(),d;spinful=true)
  @test length(mo)==28 && mo[1]==2
  @test job_disentangle.targets(Dict("target_orbitals"=>[1,3]),d;spinful=true)==[1,3]
 end
end

@testset "Kramers boundaries and capacity in B2 and DE" begin
 e=reshape([-5.,-4.9995,-1.,-.9995,2.,2.0005,5.,5.0005],:,1);p=reshape([.1,.1,.9,.9,.2,.2,.8,.8],:,1)
 f=BitMatrix(reshape([true,true,true,true,true,false,false,false],:,1))
 removed=disentangle.spinor_rules.protect_frozen!(f,e,p,2)
 @test findall(f[:,1])==[3,4]
 @test sort(removed[1])==[1,2,5]
 @test disentangle.spinor_rules.degeneracy_groups([0.,.001,1.,1.00099])==[[1],[2],[3,4]]
 baseline=Dict("energy_reference_eV"=>0.,"semicore_boundary_eV"=>-10.,"spinful"=>true)
 a,f,info=window_search.candidate_windows(e,p,4,baseline,[2.00025,6.,.01])
 @test findall(f[:,1])==[1,2,3,4]
 a,f,pp,info=disentangle.automatic_windows(e,p,0.,2;spinful=true)
 @test count(f[:,1])<=2
 @test all(all(f[ids,1]) || !any(f[ids,1]) for ids in disentangle.spinor_rules.degeneracy_groups(vec(e)))
 # Higher degeneracy is protected as a connected group; no forced odd/even pairing.
 f=trues(4,1);ee=reshape([0.,.0004,.0008,2.],:,1)
 disentangle.spinor_rules.protect_frozen!(f,ee,ones(4,1),2)
 @test findall(f[:,1])==[4]
end
@testset "SOC public B2 spinor model export" begin
 mktempdir() do d
  write(joinpath(d,"element.dat"),"74\n34\n34\n");write(joinpath(d,"orbital_types.dat"),"0 1 2\n0 1\n0 1\n")
  target=job_disentangle.targets(Dict(),d;spinful=true);outside=setdiff(1:34,target)
  e=zeros(34);e[outside].=range(-60.,-50.;length=6);e[target].=repeat(collect(range(-12.,2.;length=14));inner=2)
  cfg=Dict("kmesh"=>[2,2,1],"num_wann"=>28,"fermi_level"=>-1.,"use_MLWF"=>false,"disentangle_iterations"=>4)
  H=Dict([0,0,0]=>sparse(ComplexF64.(Diagonal(e))));S=Dict([0,0,0]=>sparse(Matrix{ComplexF64}(I,34,34)))
  out=joinpath(d,"out");job_disentangle.run(cfg,Dict("deeph_dir"=>d,"scdm_dir"=>out),H,S,Matrix{Float64}(I,3,3),zeros(3,34),[18,8,8],34,true)
  rep=JSON.parsefile(joinpath(out,"disentangle-report.json"));h=h5read(joinpath(out,"H_k_wann.h5"),"H_k_wann")
  @test rep["windows"]["spinful"]
  @test rep["windows"]["semicore_bands"]==6
  @test size(h)==(28,28,4)
  @test eigvals(Hermitian(h[:,:,1]))≈sort(e[target]) atol=1e-10
 end
end
