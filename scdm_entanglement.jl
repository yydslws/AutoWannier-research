"""Weighted SCDM-k in the PAO coefficient convention (Damle & Lin, Sec. 4.4).
The optional Lowdin-AO representation changes column selection, not the eigenproblem.
"""
module scdm_entanglement
using LinearAlgebra,SpecialFunctions
export weights, weighted_adjoint, construct, select_columns

function weights(energies,kind,mu,sigma)
 kind in ("isolated","erfc","gaussian") || throw(ArgumentError("Unknown SCDM kernel: $kind"))
 isfinite(mu) && isfinite(sigma) && sigma>0 || throw(ArgumentError("SCDM mu must be finite and sigma positive (eV)"))
 all(isfinite,energies) || throw(ArgumentError("Nonfinite energies"))
 kind=="isolated" && return ones(length(energies))
 kind=="erfc" && return .5 .* erfc.((energies.-mu)./sigma)
 return exp.(-((energies.-mu)./sigma).^2)
end

function weighted_adjoint(C,w;overlap=nothing,basis="pao")
 size(C,2)==length(w) || throw(DimensionMismatch("Weights and eigenstates differ"))
 basis in ("pao","lowdin") || throw(ArgumentError("scdm_basis must be pao or lowdin"))
 all(isfinite,w) && all(w.>=0) || throw(ArgumentError("Invalid SCDM weights"))
 # Preserve legacy column multiplication and adjoint order, including unit weights.
 V=basis=="pao" ? copy(C) : sqrt(Hermitian((overlap+overlap')/2))*C
 for i in eachindex(w);V[:,i]*=w[i];end
 return V'
end

function select_columns(X,nw;anchor="optimal")
 anchor in ("optimal","gamma") || throw(ArgumentError("scdm_anchor must be optimal or gamma"))
 !isempty(X) && 0<nw<=minimum(min(size(x)...) for x in X) || throw(ArgumentError("Invalid Wannier dimension"))
 rows=Any[];best=nothing;cache=Dict{Tuple,Float64}()
 for a in (anchor=="gamma" ? (1:1) : eachindex(X))
  columns=Vector(qr(X[a],Val(true)).p[1:nw]);key=Tuple(columns)
  score=get!(cache,key) do
   minimum(minimum(eigvals(Hermitian(x[:,columns]'*x[:,columns]))) for x in X)
  end
  row=Dict("anchor_index"=>a,"columns"=>columns,"min_eigenvalue"=>score)
  push!(rows,row)
  (best===nothing || score>best["min_eigenvalue"]) && (best=row)
 end
 return best,rows
end

function construct(E,C,config;overlaps=nothing)
 length(E)==length(C) || throw(DimensionMismatch("k point count differs"))
 kind=get(config,"scdm_entanglement","erfc");basis=get(config,"scdm_basis","pao")
 mu=config["scdm_mu"];sigma=config["scdm_sigma"];nw=config["num_wann"]
 basis=="lowdin" && (overlaps===nothing || length(overlaps)!=length(C)) && throw(ArgumentError("Lowdin-AO needs S(k)"))
 X=[weighted_adjoint(C[k],weights(E[k],kind,mu,sigma);basis=basis,
      overlap=overlaps===nothing ? nothing : overlaps[k]) for k in eachindex(C)]
 selected,audit=select_columns(X,nw;anchor=get(config,"scdm_anchor","optimal"))
 U=Matrix{ComplexF64}[];spectra=Any[]
 for x in X
  A=x[:,selected["columns"]];f=svd(A)
  # Reject rank loss rather than inventing null-space columns in a polar factor.
  minimum(f.S)>1e-12*max(1.,maximum(f.S)) || error("SCDM selected columns are numerically rank deficient")
  push!(U,f.U*f.Vt);push!(spectra,collect(f.S).^2)
 end
 return U,Dict("selected"=>selected,"candidates"=>audit,"gram_eigenvalues"=>spectra,
  "basis"=>basis,"kernel"=>kind,"mu_eV"=>mu,"sigma_eV"=>sigma,
  "has_frozen_window"=>false,"anchor_rule"=>get(config,"scdm_anchor","optimal"))
end
end
