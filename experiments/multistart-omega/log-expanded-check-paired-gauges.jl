using LinearAlgebra,Random,HDF5,JSON
const D=@__DIR__;reg=JSON.parsefile(joinpath(D,"registration.json"));checks=Dict{String,Any}()
for (key,j) in reg["jobs"]
 out=joinpath(D,"runs",key);r=JSON.parsefile(joinpath(out,"report.json"))
 r["failed"] && continue
 n=j["config"]["num_wann"];seed=j["seed"];expected=Matrix{ComplexF64}(I,n,n)
 if seed!=0;f=svd(randn(MersenneTwister(seed),ComplexF64,n,n));expected=f.U*f.Vt;end
 Q=h5read(joinpath(out,"initial-gauge.h5"),"Q");delta=maximum(abs.(Q-expected));delta<1e-12 || error("Gauge mismatch: "*key)
 checks[key]=Dict("max_abs_difference"=>delta,"seed"=>seed,"num_wann"=>n)
end
open(f->JSON.print(f,checks,2),joinpath(D,"paired-gauge-check.json"),"w")
println("PASS ",length(checks)," paired initial gauges")
