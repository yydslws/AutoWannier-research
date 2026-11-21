using LinearAlgebra,Random,Test,JSON
const D=@__DIR__;include(joinpath(D,"code/kmesh.jl"));include(joinpath(D,"code/spread_functional.jl"));include(joinpath(D,"legacy-spread-check-source.jl"))
rng=MersenneTwister(2026112141);checks=Any[]
for nw in [2,3],trial in 1:20
 U=[Matrix(qr(randn(rng,ComplexF64,3,nw)).Q)[:,1:nw] for k in 1:2]
 M=.8Matrix{ComplexF64}(I,3,3)+.01randn(rng,ComplexF64,3,3)
 K=[kmesh.KPoint(1,1,[kmesh.Neighbor(2,[.3,.1],1.,M)]),kmesh.KPoint(2,1,[kmesh.Neighbor(1,[-.3,-.1],1.,M')])]
 old=legacy_spread_functional.get_Omega(K,U);new=spread_functional.get_Omega(K,U)
 oldg=legacy_spread_functional.get_d_Omega_matrix(K,U);newg=spread_functional.get_d_Omega_matrix(K,U)
 @assert isequal(old,new) && isequal(oldg,newg)
 push!(checks,Dict("nw"=>nw,"trial"=>trial,"Omega_identical"=>true,"gradient_identical"=>true))
end
open(f->JSON.print(f,checks,2),joinpath(D,"standard-unchanged.json"),"w");println("PASS 40 standard objective/gradient comparisons are bitwise identical")
