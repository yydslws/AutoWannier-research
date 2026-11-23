@testset "Common random gauges, safety filter, and convergence selection" begin
 U=[Matrix{ComplexF64}(I,2,2) for _ in 1:2]
 K=[kmesh.KPoint(i,1,[kmesh.Neighbor(3-i,[1.,0.],1.,Matrix{ComplexF64}(I,2,2))]) for i in 1:2]
 starts=maximally_localized.gauge_starts(U)
 @test length(starts)==4
 @test starts[2][2][1]≈starts[2][2][2]
 @test starts[2][2][1]'*starts[2][2][1]≈I
 @test starts[2][2][1]==maximally_localized.gauge_starts(U)[2][2][1]
 @test maximally_localized.minimum_diagonal(K,starts[2][2])≈1.
 bad=[ComplexF64[0 1;1 0],Matrix{ComplexF64}(I,2,2)]
 audit=Any[];calls=Ref(0)
 optimizer=(u,a)->begin calls[]+=1;(u,:converged) end
 u,res=maximally_localized.select_gauge_start(K,[("unsafe",bad),("safe",U)];g_tol=1e-6,audit=audit,optimizer=optimizer)
 @test calls[]==1 && res==:converged
 @test audit[1]["state"]=="skipped_small_diagonal"
 @test audit[2]["selected"]
 @test_throws ErrorException maximally_localized.select_gauge_start(K,[("bad",bad)];g_tol=1e-6,audit=Any[],optimizer=optimizer)
 @test_throws ErrorException maximally_localized.select_gauge_start(K,[("error",U)];g_tol=1e-6,audit=Any[],optimizer=(u,a)->error("failed trial"))
 @test_throws ArgumentError maximally_localized.optimize_U_on_stiefel_manifold(K,U;init_gauge="typo")
 # Valid safe initial overlap does not imply a converged final gauge.
 nonstationary=[Matrix{ComplexF64}(I,2,2),ComplexF64[cos(.2) -sin(.2);sin(.2) cos(.2)]]
 @test maximally_localized.projected_gradient(K,nonstationary)>1e-10
 # A finite endpoint within the former 10x tolerance cannot qualify as converged.
 g=maximally_localized.projected_gradient(K,nonstationary)
 # No converged start: the lowest-Omega finite endpoint is returned and flagged, a converged one still wins.
 audit=Any[];u,res=maximally_localized.select_gauge_start(K,[("unconverged",U)];g_tol=g/2,audit=audit,optimizer=(u,a)->(nonstationary,:stopped))
 @test u==nonstationary && res==:stopped
 @test audit[1]["state"]=="unconverged" && audit[1]["selected"] && audit[1]["selected_unconverged"]
 n=Ref(0);audit=Any[]
 u,res=maximally_localized.select_gauge_start(K,[("stopped",U),("safe",U)];g_tol=g/2,audit=audit,
  optimizer=(u0,a)->begin n[]+=1;n[]==1 ? (nonstationary,:stopped) : (U,:converged) end)
 @test res==:converged && audit[2]["selected"] && !audit[2]["selected_unconverged"] && !audit[1]["selected"]

end
