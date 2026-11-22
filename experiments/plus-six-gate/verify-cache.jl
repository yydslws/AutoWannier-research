using LinearAlgebra,SparseArrays,JLD,JSON
reg=JSON.parsefile(ARGS[1]);out=Dict{String,Any}()
for (m,r) in reg
    H=load(joinpath(r["pre"],"sparse_matrix.jld"),"H_R")
    S=load(joinpath(r["pre"],"sparse_matrix.jld"),"S_R")
    err=0.
    for (k,expected) in zip(r["k"],r["E"])
        h=sum(Matrix(v)*exp(2pi*im*dot(k,a)) for (a,v) in H)
        s=sum(Matrix(v)*exp(2pi*im*dot(k,a)) for (a,v) in S)
        actual=eigvals(Hermitian((h+h')/2),Hermitian((s+s')/2))
        err=max(err,maximum(abs.(actual.-expected)))
    end
    err<1e-8 || error("Cache/source mismatch $m: $err")
    out[m]=err
end
open(f->JSON.print(f,out,2),ARGS[2],"w")
println("All cache/source spectra agree: ",out)
