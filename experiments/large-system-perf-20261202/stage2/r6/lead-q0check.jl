using Serialization, LinearAlgebra
a="input-base"; b="input-before"
Qa=deserialize("$a/Q0.bin"); Qb=deserialize("$b/Q0.bin")
Ua=deserialize("$a/U_c.bin"); fa=deserialize("$a/frz_c.bin")
nk=length(Qa); pmax=0.0; nflip=0; gapmin=Inf; gapk=0; nrs=Int[]
for k in 1:nk
  global pmax=max(pmax, norm(Qa[k]*Qa[k]'-Qb[k]*Qb[k]'))
  norm(Qa[k]-Qb[k])>1e-6 && (global nflip+=1)
  nr=size(Qa[k],2); push!(nrs,nr); nr==0 && continue
  unf=setdiff(1:size(Ua[k],1), sort(unique(fa[k])))
  S=svdvals(Ua[k][unf,:])
  g=minimum(abs.(diff(S[1:nr])); init=Inf)
  g<gapmin && (global gapmin=g; global gapk=k)
end
println("nk=",nk," nr range=",extrema(nrs)," subspace projector maxdiff=",pmax," kpoints with different Q0 basis=",nflip)
println("min gap among top-nr singular values = ",gapmin," at k=",gapk)
S=svdvals(Ua[gapk][setdiff(1:size(Ua[gapk],1),sort(unique(fa[gapk]))),:]); println("S at that k (first 12): ",S[1:min(12,end)])
