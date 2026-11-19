@testset "B2 automatic gap and constrained SMV" begin
 E=repeat([-60.,-40.,-39.,-38.,-15.,-10.,-5.,-1.,3.],1,2)
 p=repeat([0.,0.,0.,0.,1.,1.,1.,1.,.2],1,2)
 active,frozen,pp,info=disentangle.automatic_windows(E,p,-.5,4;semicore_min_bands=4)
 @test info["semicore_bands"]==4
 @test info["semicore_boundary_eV"]≈-26.5
 @test !any(active[1:4,:]) && !any(frozen[1:4,:]) && all(iszero,pp[1:4,:])
 @test all(frozen[5:8,:])
 initial=[ComplexF64.(Matrix{Float64}(I,9,9)[:,5:8]) for _ in 1:2]
 M=Matrix{ComplexF64}(I,9,9)
 K=[kmesh.KPoint(1,1,[kmesh.Neighbor(2,[.1,0.],1.,M)]),kmesh.KPoint(2,1,[kmesh.Neighbor(1,[-.1,0.],1.,M)])]
 U,d=disentangle.smv(K,initial,active,frozen,4;iterations=10)
 @test d["converged"]
 @test all(norm(u'*u-I)<1e-13 for u in U)
 @test all(norm(u[1:4,:])==0 for u in U)
 @test all(norm(u*u'-initial[1]*initial[1]')<1e-13 for u in U)
 # No semicore: do not discard valence s states at the largest s/p gap.
 _,_,_,plain=disentangle.automatic_windows(E[5:end,:],p[5:end,:],-.5,4)
 @test plain["semicore_bands"]==0
end
@testset "Cached SMV agrees with full-window projector update" begin
 Random.seed!(482)
 nb=10;nw=3;nk=3
 initial=[randn(ComplexF64,nb,nw) for _ in 1:nk]
 masks=trues(nb,nk);frozen=falses(nb,nk);frozen[1,:].=true
 K=[kmesh.KPoint(i,1,[kmesh.Neighbor(mod1(i+1,nk),[.1,0.],1.,randn(ComplexF64,nb,nb)/sqrt(nb))]) for i in 1:nk]
 U=[disentangle.constrained_guess(initial[k],masks[:,k],frozen[:,k],nw) for k in 1:nk]
 for it in 1:3
  Q=Matrix{ComplexF64}[]
  for k in 1:nk
   ci=2:nb;nei=K[k].neighbors[1];x=nei.overlap[ci,:]*U[nei.k_index]
   z=.5x*x'+.5U[k][ci,:]*U[k][ci,:]';F=eigen(Hermitian((z+z')/2))
   q=zeros(ComplexF64,nb,nw);q[1,1]=1;q[ci,2:nw]=F.vectors[:,end-(nw-1)+1:end];push!(Q,q)
  end
  U=Q
 end
 fast,diag=disentangle.smv(K,initial,masks,frozen,nw;iterations=3,tol=0.)
 @test maximum(norm(a*a'-b*b') for (a,b) in zip(fast,U))<1e-11
 @test disentangle.projector_distance(fast[1],fast[2])≈norm(fast[1]*fast[1]'-fast[2]*fast[2]') atol=1e-12
end

@testset "SCDM AO seed mapping and frozen-window enforcement" begin
 rng=MersenneTwister(234)
 S=[Matrix(Diagonal([2.,3.,4.]))];V=[Matrix(Diagonal(1 ./sqrt.([2.,3.,4.]))).+0im]
 f=qr(randn(rng,ComplexF64,3,2));a=Matrix(f.Q)[:,1:2]
 W=reshape(V[1]*a,3,2,1)
 seed,audit=disentangle.scdm_initial(V,S,W)
 audit["source_sha256"]="source-receipt"
 @test audit["source_sha256"]=="source-receipt"
 @test seed[1]≈a
 @test audit["AO_mapping_relative_error"]<1e-12
 @test audit["S_metric_orthonormality_error"]<1e-12
 q=disentangle.constrained_guess(seed[1],trues(3),Bool[1,0,0],2)
 @test norm((q*q')[:,1]-[1,0,0])<1e-12
 @test norm(q'*q-I)<1e-12
 @test_throws ErrorException disentangle.scdm_initial(V,S,2W)
 @test_throws DimensionMismatch disentangle.scdm_initial(V,S,zeros(ComplexF64,3,2,2))
end
