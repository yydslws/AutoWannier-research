module exact_overlap
using LinearAlgebra,HDF5,JSON,SHA
export apply_exact!
rd(f,s)=let x=read(f[s]);ndims(x)>1 ? permutedims(x,reverse(1:ndims(x))) : x;end
function cache_metadata(config,deeph_dir)
 deeph_dir===nothing && error("deeph_dir required to validate exact cache provenance")
 haskey(config,"species") || error("exact cache validation requires species in atom order")
 info=joinpath(deeph_dir,"info.json")
 physical=isfile(info) ? get(JSON.parsefile(info),"isspinful",false) : get(config,"spinful",false)
 get(config,"spinful",physical)==physical || error("spinful conflicts with info.json isspinful")
 digest(p)=bytes2hex(sha256(read(p)))
 Dict("version"=>1,"spinful"=>physical,"kmesh"=>config["kmesh"],"species"=>config["species"],
  "quadrature"=>get(config,"quadrature",[240,140,48]),
  "files"=>Dict(n=>digest(joinpath(deeph_dir,n)) for n in ["lat.dat","rlat.dat","site_positions.dat","orbital_types.dat","overlaps.h5"]),
  "pao_sha256"=>Dict(n=>digest(String(p)) for (n,p) in config["pao_files"]))
end
function apply_exact!(K,ks,B,V,config,deeph_dir)
 paos=get(config,"pao_files",nothing)
 paos isa AbstractDict && !isempty(paos) || error("exact overlap requires pao_files mapping species to PAO paths")
 all(isfile(String(p)) for p in values(paos)) || error("PAO file not found")
 metadata=cache_metadata(config,deeph_dir)
 cache=String(get(config,"exact_cache",joinpath(get(config,"output_dir",pwd()),"exact-overlap.h5")))
 if !isfile(cache)
  deeph_dir===nothing && error("deeph_dir required to generate exact overlap")
  haskey(config,"species") || error("exact overlap requires species in atom order")
  request=merge(config,Dict("deeph_dir"=>abspath(deeph_dir),"exact_cache"=>abspath(cache)))
  mkpath(dirname(abspath(cache)));requestfile=cache*".request.json"
  open(f->JSON.print(f,request,2),requestfile,"w")
  python=get(config,"python","python3");script=joinpath(@__DIR__,"overlap","exact_pao.py")
  run(`$python $script --config $requestfile`)
 end
 h5open(cache,"r") do f
  haskey(f,"metadata_json") || error("Unversioned exact cache: choose a new exact_cache path; legacy file preserved")
  JSON.parse(read(f["metadata_json"]))==metadata || error("Exact cache provenance mismatch: choose a new exact_cache path; existing file preserved")
  rr=rd(f,"R");bb=rd(f,"b");ii=rd(f,"I_re")+im*rd(f,"I_im")
  size(ii,3)==size(V[1],1) || error("Exact cache AO dimension mismatch")
  for i in eachindex(K),nb in K[i].neighbors
   b=nb.b_vector;q=argmin([norm(bb[j,1:length(b)]-b) for j in axes(bb,1)])
   norm(bb[q,1:length(b)]-b)<1e-10 || error("Exact cache mesh/b mismatch")
   delta=B[1:length(b),1:length(b)]\b;kp=copy(ks[:,i]);kp[1:length(b)].+=delta
   X=sum(ii[q,r,:,:]*exp(2pi*im*dot(kp,rr[r,:])) for r in axes(rr,1))
   nb.overlap=V[i]'*X*V[nb.k_index]
  end
 end
 return K
end
end
