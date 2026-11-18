@testset "Configurable C2 column selection" begin
 rows=[Dict("anchor_index"=>i,"columns"=>c,"min_eigenvalue"=>1/i) for (i,c) in enumerate([[1,2],[2,1],[2,3],[3,4],[4,5],[5,6],[6,7]])]
 old,_=selection_rules.select_candidate(rows);@test old["anchor_index"]==1
 selected,top=selection_rules.select_candidate(rows,"c2";scorer=r->(10-r["anchor_index"],r["anchor_index"]==6 ? .09 : .8))
 @test length(top)==5
 @test selected["anchor_index"]==5
 @test all(r["anchor_index"]!=7 for r in top)
 @test_throws ErrorException selection_rules.select_candidate(rows,"c2";scorer=r->(1.,.01))
 @test_throws ArgumentError selection_rules.select_candidate(rows,"bad")
end
