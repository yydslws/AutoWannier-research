include("../../scdm_entanglement.jl")
using .scdm_entanglement,SpecialFunctions
@testset "SCDM entanglement: kernels, anchors and exact isolated reduction" begin
 @test weights([-1.,0.,1.],"erfc",0.,1.)≈.5 .* SpecialFunctions.erfc.([-1.,0.,1.])
 @test weights([-1.,0.,1.],"gaussian",0.,1.)==exp.(-[-1.,0.,1.].^2)
 for mix in (0.,.35,1.)
  @test weights([-1.,0.,1.],"mixture",0.,1.;mix)≈mix*weights([-1.,0.,1.],"erfc",0.,1.)+(1-mix)*weights([-1.,0.,1.],"gaussian",0.,1.)
 end
 @test_throws ArgumentError weights([0.],"mixture",0.,1.;mix=1.1)
 @test_throws ArgumentError weights([0.],"erfc",0.,0.)
 @test_throws ArgumentError weights([0.],"bad",0.,1.)
 rng=MersenneTwister(624);C=[randn(rng,ComplexF64,7,4) for _ in 1:4];E=[zeros(4) for _ in C]
 cfg=Dict{String,Any}("num_band"=>4,"num_wann"=>3,"fermi_level"=>0.,"smearing_mode"=>"Gaussian","smearing"=>1.,
  "scdm_mu"=>0.,"scdm_sigma"=>1.,"scdm_entanglement"=>"gaussian")
 U,a=construct(E,C,cfg)
 # All weights exactly one: same pivots and bit-for-bit U as old isolated pipeline.
 X=[c' for c in C];selected,rows=select_columns(X,3)
 @test selected==a["selected"]
 old=spread_functional.gen_initial_guess_U(E,C,cfg,reshape(selected["columns"],:,1))
 @test U==old
 @test all(weighted_adjoint(c,ones(4))==c' for c in C)
 @test all(norm(u'*u-I)<1e-12 for u in U)
 @test selected["min_eigenvalue"]==maximum(r["min_eigenvalue"] for r in rows)
 gamma,_=construct(E,C,merge(cfg,Dict("scdm_anchor"=>"gamma")))
 @test length(gamma)==4
 @test select_columns(X,3;anchor="gamma")[1]["anchor_index"]==1
 @test construct(E,C,merge(cfg,Dict("scdm_basis"=>"lowdin"));overlaps=[Matrix{ComplexF64}(I,7,7) for _ in C])[1]≈U
 @test_throws ArgumentError construct(E,C,merge(cfg,Dict("scdm_basis"=>"lowdin")))
 @test_throws ErrorException construct(E,[zeros(ComplexF64,7,4) for _ in C],cfg)
 # Eigenvector phase changes leave AO Wannier functions invariant.
 phases=exp.(im*randn(rng,4));Cp=[c*Diagonal(phases) for c in C]
 Up,ap=construct(E,Cp,cfg)
 @test ap["selected"]["columns"]==selected["columns"]
 @test all(norm(Cp[k]*Up[k]-C[k]*U[k])<1e-12 for k in eachindex(C))
end

include("../../jobs/job_scdm_entanglement.jl")
@testset "SCDM public export and MLWF preserves subspace" begin
 for backend in ["native","wannierjl"]
 mktempdir() do out
  mesh=[2,2,1];ks=kmesh.constructmeshkpts(mesh);nk=4;n=3;nw=2
  C=[Matrix{ComplexF64}(I,n,n) for _ in 1:nk];E=[[-1.,0.,2.] for _ in 1:nk]
  S=copy(C);B=2pi*Matrix{Float64}(I,3,3)
  K=kmesh.get_kpoints(mesh,B,C,Dict([0,0,0]=>sparse(Matrix{ComplexF64}(I,n,n))),zeros(3,n);config=Dict("overlap_mode"=>"midpoint"))
  cfg=Dict{String,Any}("methods"=>Dict("scdm_entanglement"=>true),"num_wann"=>nw,"kmesh"=>mesh,
   "scdm_mu"=>.5,"scdm_sigma"=>1.,"fermi_level"=>0.,"use_MLWF"=>true,
   "mlwf_seconds"=>1.,"mlwf_iterations"=>2,"mlwf_backend"=>backend,"mlwf_f_tol"=>0.,"spread_form"=>"log",
   "scdm_entanglement"=>"mixture","scdm_weight_mix"=>.35)
  report=job_scdm_entanglement.run(cfg,Dict("scdm_dir"=>out,"deeph_dir"=>out),nothing,nothing,B,zeros(3,n),[3],3,false;
    prepared=(;E,C,S,K,ks,offset=0,full_E=E))
  @test report["mlwf_backend"]==backend
  @test report["backend_attempts"][1]["backend"]==backend
  @test isfinite(report["backend_attempts"][1]["Omega"])
  @test report["MLWF_performed"]
  @test report["subspace_change_after_MLWF"]<1e-12
  @test report["orthonormality_error"]<1e-12
  @test report["has_frozen_window"]===false
  @test isfile(joinpath(out,"H_k_wann.h5"))
 end
 end
end

@testset "Noniterative frozen SCDM completion" begin
 rng=MersenneTwister(777);nb=6;nw=3
 u=Matrix(qr(randn(rng,ComplexF64,nb,nw)).Q)[:,1:nw];X=copy(u);w=[.99,.9,.8,.7,.6,.5]
 e=[-4.,-3.,0.,3.,4.,5.]
 uf,a=scdm_entanglement.frozen_complete(u,X,e,0.,1.,w)
 @test a["frozen_count"]==1
 @test norm((I-uf*uf')[:,3])<1e-12
 @test norm(uf'*uf-I)<1e-12
 # Non-frozen part stays in the original SCDM projected range.
 B=copy(u);B[3,:].=0;R=svd(B).U[:,1:3];v=copy(uf);v[3,:].=0
 @test norm(v-R*(R'*v))<1e-12
 same,_=scdm_entanglement.frozen_complete(u,X,fill(4.,nb),0.,1.,w)
 @test same==u
 @test_throws ErrorException scdm_entanglement.frozen_complete(u,X,zeros(nb),0.,1.,w)
 # When exactly nw states are frozen, the output is that exact eigenspace.
 ef=[0.,0.,0.,5.,5.,5.];full,a=scdm_entanglement.frozen_complete(u,X,ef,0.,1.,w)
 @test full*full'≈Diagonal([1.,1.,1.,0.,0.,0.])
 @test a["frozen_count"]==nw
 disjoint=Matrix{ComplexF64}(I,4,4)[:,1:2]
 @test_throws ErrorException scdm_entanglement.frozen_complete(disjoint,disjoint,[4.,4.,0.,4.],0.,1.,ones(4))
 phases=Diagonal(exp.(im*randn(rng,nw)));rot,_=scdm_entanglement.frozen_complete(u*phases,X*phases,e,0.,1.,w)
 @test rot*rot'≈uf*uf'
end

@testset "Completed-subspace common AO gauge is independent of input gauge" begin
 rng=MersenneTwister(918);nb=6;nw=3;nk=4
 C=[Matrix{ComplexF64}(I,nb,nb) for _ in 1:nk];S=copy(C)
 U=[Matrix(qr(randn(rng,ComplexF64,nb,nw)).Q)[:,1:nw] for _ in 1:nk]
 V,a=scdm_entanglement.reselect_frozen_gauge(U,C;overlaps=S)
 rotated=[u*Matrix(qr(randn(rng,ComplexF64,nw,nw)).Q) for u in U]
 W,b=scdm_entanglement.reselect_frozen_gauge(rotated,C;overlaps=S)
 @test a["selected"]["columns"]==b["selected"]["columns"]
 @test maximum(norm(V[k]-W[k]) for k in 1:nk)<1e-12
 @test maximum(norm(V[k]*V[k]'-U[k]*U[k]') for k in 1:nk)<1e-12
 @test minimum(a["min_singular_values"])>1e-4
 # Finite-difference stability, same fixed common columns.
 Z=[u' for u in U];J=a["selected"]["columns"]
 for k in 1:nk
  noise=1e-12*randn(rng,ComplexF64,size(Z[k]));f=svd((Z[k]+noise)[:,J])
  @test norm(U[k]*f.U*f.Vt-V[k])<1e-9
 end
end

@testset "Gauge remedy handles a rank-deficient legacy reference without changing completion" begin
 u=Matrix{ComplexF64}(I,4,4)[:,1:2];e=[4.,4.,0.,4.]
 q,a=scdm_entanglement.frozen_complete(u,u,e,0.,1.,[.9,.8,.7,.6];align=false)
 @test a["gauge_min_singular"]==0.
 v,a=scdm_entanglement.reselect_frozen_gauge([q],[Matrix{ComplexF64}(I,4,4)];overlaps=[Matrix{ComplexF64}(I,4,4)])
 @test norm(v[1]*v[1]'-q*q')<1e-12
 @test norm((I-v[1]*v[1]')[:,3])<1e-12
end

@testset "Explicit AO column pool and asymmetric frozen bounds" begin
 rng=MersenneTwister(934);C=[Matrix{ComplexF64}(I,6,6) for _ in 1:2];E=[collect(-3.:2.) for _ in C]
 cfg=Dict{String,Any}("num_wann"=>3,"scdm_mu"=>3.,"scdm_sigma"=>1.,"scdm_column_pool"=>[2,3,4,5])
 U,a=construct(E,C,cfg)
 @test all(in(cfg["scdm_column_pool"]),a["selected"]["columns"])
 @test all(all(in(cfg["scdm_column_pool"]),r["columns"]) for r in a["candidates"])
 cfg2=merge(cfg,Dict("scdm_column_pool"=>[1,2,3]))
 @test construct(E,C,cfg2)[2]["selected"]["columns"]!=a["selected"]["columns"]
 @test scdm_entanglement.frozen_bounds(Dict())==[-2.,2.]
 @test scdm_entanglement.frozen_indices(E[1],0.,[-1.1,.1])==[3,4]
 u=Matrix(qr(randn(rng,ComplexF64,6,3)).Q)[:,1:3]
 v,d=scdm_entanglement.frozen_complete(u,u,E[1],0.,2.,[.99,.9,.8,.7,.6,.5];bounds=[-1.1,.1])
 @test d["frozen_count"]==2
 @test norm((I-v*v')[:,3:4])<1e-12
 @test_throws ArgumentError construct(E,C,merge(cfg,Dict("scdm_column_pool"=>[2,2,3])))
 @test_throws ArgumentError scdm_entanglement.frozen_bounds(Dict("scdm_frozen_bounds"=>[1.,-1.]))
end
@testset "Mixture weights and mandatory semicore retention" begin
 e=[-8.,-5.,-1.,1.,3.,6.]
 @test weights(e,"mixture",0.,2.;mix=.3)≈.3*weights(e,"erfc",0.,2.)+.7*weights(e,"gaussian",0.,2.)
 @test_throws ArgumentError weights(e,"mixture",0.,2.;mix=-.1)
 rng=MersenneTwister(51);u=Matrix(qr(randn(rng,ComplexF64,6,4)).Q)[:,1:4]
 v,a=scdm_entanglement.frozen_complete(u,u,e,0.,2.,ones(6);align=false,prefix=2)
 @test a["frozen_count"]==4
 @test norm((I-v*v')[:,1:4])<1e-10
 @test_throws ErrorException scdm_entanglement.frozen_complete(u,u,e,0.,2.,ones(6);align=false,prefix=5)
end

@testset "Opt-in unitary completion of singular frozen alignment" begin
 # Projected completion keeps e2 while the selected column lives in e3.
 U0=ComplexF64[1 0;0 1;0 0];X=ComplexF64[1 0;0 0;0 1]
 E=[0.,3.,4.];w=[1.,.8,.2]
 @test_throws ErrorException scdm_entanglement.frozen_complete(U0,X,E,0.,1.,w)
 U,a=scdm_entanglement.frozen_complete(U0,X,E,0.,1.,w;allow_rank_deficient_alignment=true)
 @test U'*U≈Matrix{ComplexF64}(I,2,2)
 @test U*U'≈U0*U0'
 @test a["alignment_rank"]==1
 @test a["alignment_unitary_completion_used"]
 @test a["freeze_projector_error"]<1e-12
 # Full-rank polar alignment must be bit-for-bit unchanged.
 A=copy(U0)
 off,_=scdm_entanglement.frozen_complete(U0,A,E,0.,1.,w)
 on,b=scdm_entanglement.frozen_complete(U0,A,E,0.,1.,w;allow_rank_deficient_alignment=true)
 @test off==on
 @test !b["alignment_unitary_completion_used"]
 @test_throws ErrorException scdm_entanglement.frozen_complete(U0,A,E,0.,10.,w;allow_rank_deficient_alignment=true)
 @test_throws ArgumentError scdm_entanglement.frozen_complete(U0,A,E,0.,1.,w;allow_rank_deficient_alignment="yes")
end

@testset "Final-method default frozen window and explicit historical overrides" begin
 E=[[-20.,-4.,-1.,3.],[-19.,-5.,-.8,2.]]
 c=Dict{String,Any}("scdm_frozen"=>true,"num_wann"=>2,"common_target_offset"=>1,"common_target_count"=>2,"fermi_level"=>0.)
 job_scdm_entanglement.resolve_frozen_bounds!(c,E)
 @test c["scdm_frozen_bounds"]==[-5.1,2.]
 old=merge(c,Dict("scdm_frozen_bounds"=>[-2.,2.]))
 job_scdm_entanglement.resolve_frozen_bounds!(old,E)
 @test old["scdm_frozen_bounds"]==[-2.,2.]
 half=Dict{String,Any}("scdm_frozen"=>true,"num_wann"=>2,"scdm_frozen_halfwidth"=>1.)
 job_scdm_entanglement.resolve_frozen_bounds!(half,E)
 @test scdm_entanglement.frozen_bounds(half)==[-1.,1.]
end

@testset "Per-k target policies" begin
 c=Dict("fermi_level"=>0.,"scdm_frozen_bounds"=>[-2.,2.],"scdm_exclude_bands"=>1,
        "common_target_offset"=>1,"common_target_count"=>2,"scdm_mu"=>4.)
 @test scdm_entanglement.frozen_indices([-1.,1.,3.],c)==[1,2]
 c["scdm_frozen_policy"]="target_gap";c["scdm_frozen_gap_delta"]=.3
 @test scdm_entanglement.frozen_indices([-1.,1.,1.2],c)==[1]
 @test scdm_entanglement.frozen_indices([-5.,-1.,1.,1.2],c;offset=0)==[2]
 c["scdm_frozen_gap_delta"]=.1
 @test scdm_entanglement.frozen_indices([-1.,1.,1.2],c)==[1,2]
 c["scdm_mu_policy"]="target_top"
 @test scdm_entanglement.weight_centers([[-1.,1.,3.],[-2.,2.,4.]],c)==[1.,2.]
 @test_throws ArgumentError scdm_entanglement.frozen_indices([-1.,1.],c)
end

@testset "AO Bloch seed uses overlap metric and preserves subspace" begin
 S=ComplexF64[2 .2im 0;-.2im 1.5 .1;0 .1 1.]
 C=inv(sqrt(Hermitian(S)));U=Matrix{ComplexF64}(I,3,3)[:,1:2]
 T=ComplexF64[0 im;1 0];W=C*U*T
 V,s,res=job_scdm_entanglement.ao_seed_gauge(U,C,S,W)
 @test C*V ≈ W atol=1e-13
 @test V*V' ≈ U*U' atol=1e-13
 @test res<1e-13
 @test s≈1
 @test_throws ErrorException job_scdm_entanglement.ao_seed_gauge(U,C,S,zeros(ComplexF64,3,2))
 @test_throws DimensionMismatch job_scdm_entanglement.ao_seed_gauge(U,C,S,zeros(ComplexF64,2,2))
end

@testset "Frozen completion avoids LAPACK leakage on near-singular unfrozen blocks" begin
 # Reproduces the BP coarse16 failure mode where zeroing frozen rows in full-size B
 # caused zgesdd to leak O(eps/sigma_min) into frozen rows and violate orthonormality.
 nb=10;nw=5;nf=3;rng=MersenneTwister(2026112601)
 Q_un=Matrix(qr(randn(rng,ComplexF64,nb-nf,nw)).Q)[:,1:nw]
 V_r=Matrix(qr(randn(rng,ComplexF64,nw,nw)).Q)
 sigs=[1.0, 1.0, 1e-9, 1e-15, 0.0]
 B_un=Q_un*Diagonal(sigs)*V_r'
 # Complete columns of U0 into a valid orthonormal frame using frozen rows
 U0=zeros(ComplexF64,nb,nw)
 U0[nf+1:end,:]=B_un
 G_rem=Hermitian(I - B_un'*B_un)
 ef_rem=eigen(G_rem)
 top=sortperm(ef_rem.values;rev=true)[1:nf]
 U0[1:nf,:]=Diagonal(sqrt.(max.(ef_rem.values[top],0.0)))*ef_rem.vectors[:,top]'
 @test norm(U0'*U0-I)<1e-12
 E=[collect(-1.0:0.5:0.0); collect(3.0:1.0:9.0)]
 w=[ones(nf); fill(0.6,nb-nf)]
 U,a=scdm_entanglement.frozen_complete(U0,copy(U0),E,0.,2.,w;allow_rank_deficient_alignment=true)
 @test a["frozen_count"]==nf
 @test a["freeze_projector_error"]<1e-12
 @test norm(U'*U-I)<1e-12
end

struct _TestNoAssembleLazyS <: AbstractVector{SparseMatrixCSC{ComplexF64,Int}}
 S_R::Dict{Vector{Int}, SparseMatrixCSC{ComplexF64,Int}}
 ks::Matrix{Float64}
end
Base.size(L::_TestNoAssembleLazyS) = (size(L.ks, 2),)
Base.getindex(L::_TestNoAssembleLazyS, i::Int) = error("Must not assemble sparse S(k)!")

@testset "SCDM Mulliken streaming overlap avoids sparse S(k) assembly" begin
 rng = MersenneTwister(2026121401)
 n, nb, nk = 24, 6, 4
 S0 = sprand(rng, ComplexF64, n, n, 0.25); S0 = (S0 + S0') / 2 + 2I
 S1 = sprand(rng, ComplexF64, n, n, 0.2) * 0.2
 S_R = Dict([0,0,0] => S0, [1,0,0] => S1, [-1,0,0] => sparse(S1'))
 ks = [0.0 0.25 0.5 0.33; 0.0 0.5 0.25 0.67; 0.0 0.0 0.0 0.0]
 C = [randn(rng, ComplexF64, n, nb) for _ in 1:nk]
 E = [sort(randn(rng, nb)) for _ in 1:nk]
 S_dense = [let a = sum(cis(2π * dot(ks[:, k], r)) * v for (r, v) in S_R); (a + a') / 2; end for k in 1:nk]
 lazy = _TestNoAssembleLazyS(S_R, ks)
 for k in 1:nk
  op = scdm_entanglement._LazySMul(lazy, k)
  @test maximum(abs, op * C[k] - S_dense[k] * C[k]) < 1e-13
 end
 cfg = Dict{String,Any}("scdm_basis"=>"mulliken","scdm_entanglement"=>"gaussian","scdm_mu"=>0.0,"scdm_sigma"=>1.0,"num_wann"=>4)
 U_ref, _ = scdm_entanglement.construct(E, C, cfg; overlaps=S_dense)
 U_str, _ = scdm_entanglement.construct(E, C, cfg; overlaps=lazy)
 @test maximum(k -> maximum(abs, U_ref[k] - U_str[k]), 1:nk) < 1e-13
end
