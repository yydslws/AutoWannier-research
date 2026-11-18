# Read the repository's existing small OpenMX/DeepH test blocks, without writing caches.
function read_geometry(pre)
 spin=JSON.parsefile(joinpath(pre,"info.json"))["isspinful"]
 tt=[parse.(Int,split(l)) for l in readlines(joinpath(pre,"orbital_types.dat"))]
 counts=[sum(2l+1 for l in t)*(1+spin) for t in tt];off=cumsum([0;counts]);n=off[end]
 H=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}();S=Dict{Vector{Int},SparseMatrixCSC{ComplexF64,Int}}()
 h5open(joinpath(pre,"hamiltonians_pred.h5"),"r") do hf
  h5open(joinpath(pre,"overlaps.h5"),"r") do sf
   for key in keys(hf)
    parts=parse.(Int,split(strip(key,['[',']']),','));r=parts[1:3];i,j=parts[4:5]
    h=permutedims(read(hf[key]));s=permutedims(read(sf[key]));spin && (s=[s zero(s);zero(s) s])
    if !haskey(H,r);H[r]=spzeros(ComplexF64,n,n);S[r]=spzeros(ComplexF64,n,n);end
    H[r][off[i]+1:off[i+1],off[j]+1:off[j+1]]=h
    S[r][off[i]+1:off[i+1],off[j]+1:off[j+1]]=s
   end
  end
 end
 positions=readdlm(joinpath(pre,"site_positions.dat"));pos=hcat([repeat(positions[:,i:i],1,counts[i]) for i in eachindex(counts)]...)
 return H,S,readdlm(joinpath(pre,"rlat.dat")),pos
end
bloch(H,k)=sum(Matrix(v)*exp(2pi*im*dot(k,r)) for (r,v) in H)
function canonical_vectors(h,s,nb,columns)
 F=eigen(Hermitian((h+h')/2),Hermitian((s+s')/2))
 indices=nb==7 ? (17:23) : (33:46);v=F.vectors[:,indices]
 # Polar projection of fixed AO columns removes arbitrary eigenvector phases and degenerate rotations.
 a=(sqrt(Hermitian((s+s')/2))*v)[columns,:]';z=svd(a)
 minimum(z.S)>1e-8 || error("Canonical AO columns rank deficient")
 return v*z.U*z.Vt
end
function path_reference(pre,nb)
 lines=readlines(joinpath(pre,"openmx.Band"));segments=parse(Int,strip(lines[3]));i=4+segments;k=Vector{Float64}[];e=Vector{Float64}[]
 while i<=length(lines)
  isempty(strip(lines[i])) && (i+=1;continue)
  push!(k,parse.(Float64,split(lines[i])[2:4]));push!(e,parse.(Float64,split(lines[i+1])).*27.21138602);i+=2
 end
 idx=nb==7 ? (17:23) : (33:46)
 return hcat(k...),hcat(e...)[idx,:]
end
