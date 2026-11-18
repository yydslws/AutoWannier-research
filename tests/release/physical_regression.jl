using Test,LinearAlgebra,SparseArrays,HDF5,JSON,DelimitedFiles,Statistics
include("../../kmesh.jl")
include("../../spread_functional.jl")
include("../../scdm2hoptb/ft_transform.jl")
include("physical_helpers.jl")
BLAS.set_num_threads(1)
expected=JSON.parsefile(joinpath(@__DIR__,"expected.json"));reports=[]
@testset "MoTe2 archived stationary-solution regressions" begin
 for item in expected["cases"]
  id=item["id"];meta=JSON.parsefile(joinpath(@__DIR__,"fixtures",id*".json"));mesh=Int.(meta["kmesh"]);nb=meta["num_band"];columns=Int.(meta["columns"])
  pre=joinpath(@__DIR__,"..",id=="nosoc12" ? "MoTe2" : "MoTe2_soc","preprocessed")
  H,S,B,pos=read_geometry(pre);ks=kmesh.constructmeshkpts(mesh);V=Matrix{ComplexF64}[];HE=Matrix{ComplexF64}[];SE=Matrix{ComplexF64}[]
  for k in eachcol(ks)
   h=bloch(H,k);s=bloch(S,k);v=canonical_vectors(h,s,nb,columns);push!(V,v);push!(HE,v'*h*v);push!(SE,v'*s*v)
  end
  K=kmesh.get_kpoints(mesh,B,V,S,pos);uu=h5open(f->read(f["U"]),joinpath(@__DIR__,"fixtures",id*".h5"));U=[Matrix(uu[:,:,i]) for i in axes(uu,3)]
  @test maximum(norm(u'*u-I) for u in U)<1e-6
  G=spread_functional.get_d_Omega_matrix(K,U);gradient=sqrt(sum(norm(g-u*((u'*g+g'*u)/2))^2 for (g,u) in zip(G,U)))
  @test gradient<2e-5
  reverse=maximum(norm(nb.overlap-first(filter(nn->nn.k_index==i && norm(nn.b_vector+nb.b_vector)<1e-10,K[nb.k_index].neighbors)).overlap') for i in eachindex(K) for nb in K[i].neighbors)
  @test reverse<1e-8
  hk=cat([u'*h*u for (u,h) in zip(U,HE)]...;dims=3);sk=cat([u'*s*u for (u,s) in zip(U,SE)]...;dims=3)
  hr,sr=FTTransform.fourier_transform_k_to_R(hk,sk,ks,FTTransform.generate_R_list(mesh));path,ref=path_reference(pre,nb)
  predicted=hcat([eigvals(Hermitian(bloch(hr,k)),Hermitian(bloch(sr,k))) for k in eachcol(path)]...)
  rms=sqrt(mean(abs2,predicted-ref))*1000
  @test abs(rms-item["RMS_meV"])<item["tolerance_meV"]
  push!(reports,Dict("id"=>id,"RMS_meV"=>rms,"expected_meV"=>item["RMS_meV"],"gradient_norm"=>gradient,"overlap_reverse_norm"=>reverse,"Omega"=>spread_functional.get_Omega(K,U),"overlap_mode"=>"midpoint","mode"=>"archived canonical gauge, recomputed geometry/gradient/interpolation"))
  println(JSON.json(reports[end]))
 end
end
if !isempty(ARGS)
 open(f->JSON.print(f,reports,2),ARGS[1],"w")
end
