using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,JLD
source,pre,out,root=ARGS
include(joinpath(source,"kmesh.jl"))
include(joinpath(source,"spread_functional.jl"))
include(joinpath(root,"tests/release/physical_helpers.jl"))
BLAS.set_num_threads(1)
cfg=JSON.parsefile(joinpath(out,"scdm_config.json"))
H,S,B,pos=read_geometry(pre)
V=load(joinpath(out,"all_k_egval_egvec.jld"),"egvec_vec")
K=kmesh.get_kpoints(Int.(cfg["kmesh"]),B,V,S,pos)
u=h5read(joinpath(out,"U_optimized.h5"),"U_optimized");U=[Matrix(u[:,:,i]) for i in axes(u,3)]
g=maximum(maximum(abs.(d-q*((q'*d+d'*q)/2))) for (d,q) in zip(spread_functional.get_d_Omega_matrix(K,U),U))
r=Dict("gradient_inf"=>g,"Omega"=>spread_functional.get_Omega(K,U),"anchor_point"=>cfg["anchor_point"],"columns"=>vec(Int.(readdlm(joinpath(out,"chosen_orbitals.dat")))))
open(f->JSON.print(f,r,2),joinpath(out,"audit.json"),"w")
