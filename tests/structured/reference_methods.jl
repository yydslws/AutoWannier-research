using Test,LinearAlgebra,SparseArrays,JSON,HDF5,Random
include("../../kmesh.jl");include("../../spread_functional.jl");include("../../maximally_localized.jl");include("../../disentangle.jl");include("../../window_search.jl");include("../../jobs/job_disentangle.jl")
@testset "Explicit reference-subspace and gauge-transport job switches" begin
 mktempdir() do d
  write(joinpath(d,"element.dat"),"42\n")
  E=[-60.,-40.,-39.,-38.,-15.,-10.,-5.,-1.,3.];H=Dict([0,0,0]=>sparse(ComplexF64.(Diagonal(E))));S=Dict([0,0,0]=>sparse(Matrix{ComplexF64}(I,9,9)))
  W=repeat(reshape(Matrix{ComplexF64}(I,9,9)[:,5:8],9,4,1),1,1,4);cross=repeat(reshape(Matrix{ComplexF64}(I,9,9),9,9,1),1,1,4)
  h5open(joinpath(d,"ref.h5"),"w") do f;f["W_AO"]=W;end
  h5open(joinpath(d,"cross.h5"),"w") do f;f["cross_overlap"]=cross;end
  for flag in ["project_to_reference","align_to_reference_gauge"]
   c=Dict("kmesh"=>[2,2,1],"num_wann"=>4,"target_orbitals"=>[5,6,7,8],"fermi_level"=>-.5,"semicore_min_bands"=>4,"mlwf_iterations"=>2,"disentangle_iterations"=>2,"use_MLWF"=>false,"methods"=>Dict(flag=>true),"reference_ao_path"=>joinpath(d,"ref.h5"),"cross_overlap_path"=>joinpath(d,"cross.h5"))
   out=joinpath(d,flag);job_disentangle.run(c,Dict("deeph_dir"=>d,"scdm_dir"=>out),H,S,Matrix{Float64}(I,3,3),zeros(3,9),[9],9,false)
   h=h5read(joinpath(out,"H_k_wann.h5"),"H_k_wann");w=h5read(joinpath(out,"W_AO.h5"),"W_AO")
   @test eigvals(Hermitian(h[:,:,1]))≈E[5:8]
   @test maximum(norm(w[:,:,k]-W[:,:,k]) for k in 1:4)<1e-10
  end
 end
end
