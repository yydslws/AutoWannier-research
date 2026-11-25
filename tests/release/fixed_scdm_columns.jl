using Test,LinearAlgebra
include("../../scdm_entanglement.jl")
using .scdm_entanglement
@testset "Fixed anchor and ordered SCDM columns" begin
 X=[ComplexF64[1 0 2;0 1 1],ComplexF64[2 0 1;0 2 1]]
 a,rows=select_columns(X,2;fixed_anchor_index=2,fixed_columns=[3,1])
 @test a["columns"]==[3,1]
 @test a["anchor_index"]==2
 @test a["fixed"]
 @test length(rows)==1
 @test_throws ArgumentError select_columns(X,2;fixed_anchor_index=3,fixed_columns=[1,2])
 @test_throws ArgumentError select_columns(X,2;fixed_anchor_index=1,fixed_columns=[1,1])
 @test_throws ArgumentError select_columns(X,2;fixed_anchor_index=1,fixed_columns=[1,4])
 @test_throws ArgumentError select_columns(X,2;fixed_columns=[1,2])
 b,_=select_columns(X,2)
 c,_=select_columns(X,2;fixed_anchor_index=nothing,fixed_columns=nothing)
 @test b==c
end
