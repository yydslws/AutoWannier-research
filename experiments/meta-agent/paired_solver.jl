# Isolated paired diagnostic: existing SMV/MLWF numerics, two fixed overlap inputs.
using LinearAlgebra,SparseArrays,DelimitedFiles,JSON,HDF5,Random,SHA
const ROOT=normpath(joinpath(@__DIR__,"../.."))
include(joinpath(ROOT,"scdm_utils.jl"))
include(joinpath(ROOT,"kmesh.jl"))
include(joinpath(ROOT,"spread_functional.jl"))
include(joinpath(ROOT,"maximally_localized.jl"))
include(joinpath(ROOT,"disentangle.jl"))
cfg=JSON.parsefile(ARGS[1]);seed=parse(Int,ARGS[2]);out=ARGS[3]
ispath(out) && error("Preserve existing pair outputs")
mkpath(out)
include(cfg["exact_adapter"])
pre=cfg["deeph_dir"];old=JSON.parsefile(cfg["old_report"]);windows=old["windows"]
mesh=[12,12,1];ks=kmesh.constructmeshkpts(mesh);nk=size(ks,2);nw=14
atomtypes=[parse.(Int,split(line)) for line in readlines(joinpath(pre,"orbital_types.dat"))]
counts=[sum(2l+1 for l in tt) for tt in atomtypes];n=sum(counts);starts=cumsum(vcat(1,counts[1:end-1]))
H_R=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}();S_R=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
for (filename,dest) in (("hamiltonians_pred.h5",H_R),("overlaps.h5",S_R))
 blocks=scdm_utils._create_dict_h5(joinpath(pre,filename))
 for (key,block) in blocks
  r=key[1:3];i,j=key[4:5];matrix=get!(dest,r) do;spzeros(ComplexF64,n,n);end
  matrix[starts[i]:starts[i]+counts[i]-1,starts[j]:starts[j]+counts[j]-1]=block
 end
end
B=Matrix{Float64}(readdlm(joinpath(pre,"rlat.dat")))
pos=scdm_utils.build_orbital_positions(Matrix{Float64}(readdlm(joinpath(pre,"site_positions.dat"))),counts)
target=Int.(cfg["target_orbitals"]);V=Matrix{ComplexF64}[];initial=Matrix{ComplexF64}[];E=zeros(n,nk)
for k in 1:nk
 h=sum(Matrix(v)*exp(2pi*im*dot(ks[:,k],r)) for (r,v) in H_R)
 s=sum(Matrix(v)*exp(2pi*im*dot(ks[:,k],r)) for (r,v) in S_R)
 f=eigen(Hermitian((h+h')/2),Hermitian((s+s')/2));push!(V,f.vectors);E[:,k]=f.values
 lowdin=sqrt(Hermitian((s+s')/2))*f.vectors;push!(initial,Matrix(lowdin[target,:]'))
end
active=(E.>windows["outer"][1]).&(E.<=windows["outer"][2]+1e-10)
frozen=active.&(E.<=windows["frozen_upper_eV"])
for k in 1:nk;frozen[Int.(windows["capacity_removed_1based"][k]),k].=false;end
rng=MersenneTwister(seed)
for a in initial
 a .+= .05*norm(a)/sqrt(length(a))*randn(rng,ComplexF64,size(a))
end
for k in 1:nk;initial[k][E[:,k].<=windows["semicore_boundary_eV"],:].=0;end
u0=[disentangle.constrained_guess(initial[k],active[:,k],frozen[:,k],nw) for k in 1:nk]
hash_matrices(x)=bytes2hex(sha256(reinterpret(UInt8,vec(cat(x...;dims=3)))))
subspace_hash=hash_matrices(u0);mask_hash=bytes2hex(sha256(vcat(vec(UInt8.(active)),vec(UInt8.(frozen)))))
rng=MersenneTwister(seed);f=svd(randn(rng,ComplexF64,nw,nw));q=f.U*f.Vt
gauge0=[Matrix{ComplexF64}(q) for k in 1:nk];gauge_hash=hash_matrices(gauge0)
Kmid=kmesh.get_kpoints(mesh,B,V,S_R,pos;config=Dict("overlap_mode"=>"midpoint"))
Kexact=deepcopy(Kmid);exact_overlap.apply_exact!(Kexact,ks,B,V,cfg,pre)
order=seed==2026111912 ? ["exact","midpoint"] : ["midpoint","exact"]
open(f->JSON.print(f,Dict("seed"=>seed,"subspace_sha256"=>subspace_hash,"gauge_sha256"=>gauge_hash,"mask_sha256"=>mask_hash,"order"=>order),2),joinpath(out,"initialization.json"),"w")
for mode in order
 dest=joinpath(out,mode);mkpath(dest)
 try
  K=mode=="exact" ? Kexact : Kmid;t=time()
  U,diagnostics=disentangle.smv(K,initial,active,frozen,nw;iterations=10^7,tol=1e-7,seconds=300.)
  smv_seconds=time()-t
  KK=[kmesh.KPoint(i,K[i].n_neighbors,[kmesh.Neighbor(nb.k_index,nb.b_vector,nb.weight,U[i]'*nb.overlap*U[nb.k_index]) for nb in K[i].neighbors]) for i in 1:nk]
  gauge_start=deepcopy(gauge0);audit=Any[];t=time()
  gauge,res=maximally_localized.optimize_U_on_stiefel_manifold(KK,gauge_start;
    iterations=10^7,g_tol=1e-6,f_tol=0.,seconds=300.,backend="native",audit=audit)
  mlwf_seconds=time()-t
  final=[U[k]*gauge[k] for k in 1:nk]
  H=cat([final[k]'*Diagonal(E[:,k])*final[k] for k in 1:nk]...;dims=3)
  G=spread_functional.get_d_Omega_matrix(KK,gauge)
  gradient=maximum(maximum(abs.(g-u*((u'*g+g'*u)/2))) for (g,u) in zip(G,gauge))
  frozen_error=maximum(norm((I-final[k]*final[k]')[:,findall(frozen[:,k])]) for k in 1:nk)
  h5open(joinpath(dest,"H_k_wann.h5"),"w") do f;f["H_k_wann"]=H;end
  h5open(joinpath(dest,"W_AO.h5"),"w") do f;f["W_AO"]=cat([V[k]*final[k] for k in 1:nk]...;dims=3);end
  report=Dict("seed"=>seed,"overlap_mode"=>mode,"windows"=>windows,"target_orbitals"=>target,
   "subspace_initialization_sha256"=>subspace_hash,"initialization_sha256"=>gauge_hash,"mask_sha256"=>mask_hash,
   "MLWF_projected_gradient_inf"=>gradient,"disentangle"=>diagnostics,"Omega"=>spread_functional.get_Omega(KK,gauge),
   "freeze_projector_error"=>frozen_error,"SMV_seconds"=>smv_seconds,"MLWF_seconds"=>mlwf_seconds,"backend_attempts"=>audit,
   "active_1based"=>[findall(active[:,k]) for k in 1:nk],"frozen_1based"=>[findall(frozen[:,k]) for k in 1:nk])
  open(f->JSON.print(f,report,2),joinpath(dest,"disentangle-report.json"),"w")
  open(f->JSON.print(f,Dict("success"=>true),2),joinpath(dest,"receipt.json"),"w")
 catch ex
  open(f->JSON.print(f,Dict("success"=>false,"error"=>sprint(showerror,ex)),2),joinpath(dest,"receipt.json"),"w")
  showerror(stderr,ex,catch_backtrace());println(stderr)
 end
end
