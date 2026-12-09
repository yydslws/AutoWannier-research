include("deeph_v1.jl")
function solver_inputs(pre)
 isfile(joinpath(pre,"POSCAR")) && any(name->isfile(joinpath(pre,name)), ("hamiltonian.h5","hamiltonian_pred.h5")) && return deeph_v1_inputs(pre)
 spinful=isfile(joinpath(pre,"info.json")) ? Bool(get(JSON.parsefile(joinpath(pre,"info.json")),"isspinful",false)) : false
 types=[parse.(Int,split(l)) for l in readlines(joinpath(pre,"orbital_types.dat"))]
 counts=[sum(2l+1 for l in t)*(1+Int(spinful)) for t in types];n=sum(counts);starts=cumsum(vcat(1,counts[1:end-1]))
 H=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}();S=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
 hfile=isfile(joinpath(pre,"hamiltonians_pred.h5")) ? "hamiltonians_pred.h5" : "hamiltonians.h5"
 for (filename,dest,expand_spin) in ((hfile,H,false),("overlaps.h5",S,spinful))
  for (key,block) in scdm_utils._create_dict_h5(joinpath(pre,filename))
   a=key[1:3];i,j=key[4:5]
   b=expand_spin ? vcat(hcat(block,zeros(eltype(block),size(block))),hcat(zeros(eltype(block),size(block)),block)) : block
   matrix=get!(dest,a) do;spzeros(ComplexF64,n,n);end
   matrix[starts[i]:starts[i]+counts[i]-1,starts[j]:starts[j]+counts[j]-1]=b
  end
 end
 B=Matrix{Float64}(readdlm(joinpath(pre,"rlat.dat")))
 pos=scdm_utils.build_orbital_positions(Matrix{Float64}(readdlm(joinpath(pre,"site_positions.dat"))),counts)
 info=isfile(joinpath(pre,"info.json")) ? JSON.parsefile(joinpath(pre,"info.json")) : Dict()
 return (;fermi_energy_eV=get(info,"fermi_level",nothing),orthogonal_basis=get(info,"isorthogonal",false),spinful,counts,n,H,S,B,pos,R_pos=nothing)
end
