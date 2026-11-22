using HDF5,JLD,SparseArrays,LinearAlgebra
p=ARGS[1]
isfile(joinpath(p,"sparse_matrix.jld")) && error("Refuse replacing cache")
H,S,R=h5open(joinpath(p,"cache-source.h5"),"r") do f
    read(f["H"]),read(f["S"]),read(f["R"])
end
# h5py's final matrix axes are reversed on loading into Julia.
HR=Dict{Vector{Int64},SparseMatrixCSC{ComplexF64,Int64}}()
SR=Dict{Vector{Int64},SparseMatrixCSC{ComplexF64,Int64}}()
for i in axes(R,2)
    r=Int.(R[:,i]);HR[r]=sparse(permutedims(H[:,:,i]));SR[r]=sparse(permutedims(S[:,:,i]))
end
save(joinpath(p,"sparse_matrix.jld"),"H_R",HR,"S_R",SR)
