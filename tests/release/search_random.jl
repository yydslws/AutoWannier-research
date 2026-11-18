@testset "Benchmark random40 sequence, exact budget, failures and no test selection" begin
 calls=Any[]
 evaluate=(x,d)->begin push!(calls,(copy(x),d));(length(calls)==1 ? Inf : sum(abs2,x),copy(x)) end
 best,theta,h=window_search.random_optimize(evaluate,[2.,10.,.01];evaluations=40)
 @test length(h)==40 && length(calls)==40
 @test !h[1]["valid"] && all(!x[2] for x in calls)
 rng=MersenneTwister(202611083);x=[lo+rand(rng)*(hi-lo) for (lo,hi) in [(-1.,6.),(0.,25.),(-3.,-1.)]]
 @test calls[1][1]==[x[1],x[2],10.0^x[3]]
 @test best==theta
 @test h[end]["best_train_eta2_meV"]==minimum(r["train_eta2_meV"] for r in h if r["valid"])
end
