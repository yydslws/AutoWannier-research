@testset "Even Nyquist endpoints split without double counting" begin
 for mesh in [[4,4,1],[3,3,1]]
  k=FTTransform.construct_mesh_kpts(mesh);N=size(k,2)
  h=reshape(ComplexF64.(1 .+ cos.(2pi.*k[1,:]) .+ .2cos.(4pi.*k[2,:])),1,1,N)
  s=ones(ComplexF64,1,1,N);hr,sr=FTTransform.fourier_transform_k_to_R(h,s,k,FTTransform.generate_R_list(mesh))
  for i in 1:N
   @test sum(v*exp(2pi*im*dot(k[:,i],r)) for (r,v) in hr) ≈ h[:,:,i] atol=1e-13
  end
  @test all(norm(v-hr[-r]')<1e-13 for (r,v) in hr)
 end
end
