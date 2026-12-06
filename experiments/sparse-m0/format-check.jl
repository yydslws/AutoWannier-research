using LinearAlgebra, SparseArrays, HDF5, JSON, DelimitedFiles
const ROOT=normpath(joinpath(@__DIR__,"../.."))
include(joinpath(ROOT,"scdm_utils.jl"))
include(joinpath(ROOT,"workflow/solver_inputs.jl"))
include(joinpath(ROOT,"jobs/near_fermi.jl"))
root=joinpath(ENV["AW_DATA"],"tbg-13p17-20261201")
old=solver_inputs(joinpath(root,"preprocessed"))
new=solver_inputs(joinpath(root,"deeph-new"))
old.counts==new.counts && old.B≈new.B || error("DeepH geometry mismatch")
ef=JSON.parsefile(joinpath(root,"deeph-new","info.json"))["fermi_energy_eV"]
points=[[0.,0.,0.],[.13,.27,0.],[.43,.39,0.]]
errors=map(points) do k
    energies=[first(near_fermi(bloch_sparse(d.H,k),bloch_sparse(d.S,k),ef,32)) for d in (old,new)]
    maximum(abs.(energies[1]-energies[2]))
end
open(f->JSON.print(f,(;points,max_eV=errors)), "v1-alignment.json","w")
maximum(errors)<1e-8 || error("DeepH v1 band difference exceeds 1e-8 eV")
