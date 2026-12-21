module job_scdm_entanglement
using LinearAlgebra,SparseArrays,JSON,HDF5,Random
import Optim
using ..scdm_entanglement
using ..kmesh
using ..spread_functional
using ..maximally_localized
using ..subspace_opt
include("near_fermi.jl")
include("wannier_hr.jl")

"""Orient a fixed target subspace with AO Bloch sums in the nonorthogonal S metric."""
function ao_seed_gauge(U,C,S,W)
 size(W)==(size(C,1),size(U,2)) || throw(DimensionMismatch("AO seed dimensions differ"))
 all(isfinite,W) || error("Nonfinite AO seed")
 A=U'*(C'*S*W);f=svd(A)
 minimum(f.S)>1e-10*max(1.,maximum(f.S)) || error("AO seed projection is rank deficient")
 V=U*(f.U*f.Vt)
 return V,minimum(f.S),norm(C*V-W)/max(norm(W),eps())
end

"""PDWF initial subspace (Qiao, Pizzi & Marzari, npj Comput. Mater. 9, 208 (2023)) in the nonorthogonal AO basis.
Projectors are the Lowdin-orthonormalised PAO Bloch sums g = phi_I S_II^{-1/2}, so A[n,j] = <psi_n|g_j> and
p_n = sum_j |A[n,j]|^2 = (SC)_I^dagger S_II^{-1} (SC)_I. States with p < pmin leave the outer manifold; states with
p >= pmax or E <= froz_max are frozen. The other nw - nf directions span the frozen-complement projection of A
onto the kept free states (Wannier90 dis_proj_froz initial subspace). Returns A for the projection gauge."""
function pdwf_init(E,C,S,config)
 ids=Int.(config["pdwf_projector_ids"]);nw=config["num_wann"]
 length(ids)==nw || throw(ArgumentError("PDWF needs one projector per Wannier function"))
 pmax=Float64(config["pdwf_pmax"]);pmin=Float64(config["pdwf_pmin"]);emax=Float64(config["pdwf_froz_max_eV"])
 0<=pmin<pmax<=1 || throw(ArgumentError("Invalid PDWF thresholds"))
 must_all=get(config,"pdwf_mandatory_frozen_ids",nothing)
 nk=length(E);U=Matrix{ComplexF64}[];A_all=Matrix{ComplexF64}[];frozen=Vector{Int}[];outer=Vector{Int}[]
 capped=0;relaxed_outer=0;nf_max=0;nf_min=typemax(Int);no_min=typemax(Int);smin=Inf;pmin_seen=1.;pmax_seen=0.
 for k in 1:nk
  nb_k=size(C[k],2)
  X=(S[k]*C[k])[ids,:]
  SII=Hermitian((S[k][ids,ids]+S[k][ids,ids]')/2)
  f=eigen(Hermitian(Matrix(SII)));minimum(f.values)>1e-10 || error("PDWF projector overlap is singular at k=$k")
  isq=f.vectors*Diagonal(1 ./ sqrt.(f.values))*f.vectors'
  A=Matrix((isq*X)')
  p=vec(sum(abs2,A;dims=2))
  pmin_seen=min(pmin_seen,minimum(p));pmax_seen=max(pmax_seen,maximum(p))
  maximum(p)<=1+1e-8 && minimum(p)>=-1e-12 || error("PDWF projectability outside [0,1] at k=$k")
  must_k = isnothing(must_all) ? Int[] : sort!(unique(Int.(must_all[k])))
  length(must_k)<=nw || error("PDWF mandatory frozen states ($(length(must_k))) exceed num_wann=$nw at k=$k")
  extra_fr=setdiff(union(findall(p.>=pmax),findall(E[k].<=emax)),must_k)
  if length(must_k)+length(extra_fr)>nw
   # Always keep 100% of mandatory target states; fill remaining slots by highest projectability.
   keep_extra=nw-length(must_k)
   ord=sortperm(p[extra_fr];rev=true)
   fr=sort!(vcat(must_k,extra_fr[ord[1:keep_extra]]));capped+=1
  else
   fr=sort!(vcat(must_k,extra_fr))
  end
  ou=sort!(union(findall(p.>=pmin),fr))
  free=setdiff(ou,fr);nr=nw-length(fr)
  # Adaptively relax pmin if outer manifold has too few free states (never hard-crash)
  min_free=min(nb_k-length(fr), nr>0 ? nr+2 : 0)
  if length(free)<min_free
   rem=setdiff(1:nb_k,ou)
   ord_r=sortperm(p[rem];rev=true)
   need=min(length(rem), min_free-length(free))
   ou=sort!(vcat(ou,rem[ord_r[1:need]]))
   free=setdiff(ou,fr)
   relaxed_outer+=1
  end
  length(free)>=nr || error("PDWF outer manifold has fewer free states than needed at k=$k")
  Uk=zeros(ComplexF64,nb_k,nw)
  for (j,b) in enumerate(fr);Uk[b,j]=1;end
  if nr>0
   g=svd(A[free,:]; full=true)
   s_nr = nr <= length(g.S) ? g.S[nr] : 0.0
   smin=min(smin,s_nr)
   Uk[free,length(fr)+1:nw]=g.U[:,1:nr]
  end
  push!(U,Uk);push!(A_all,A);push!(frozen,fr);push!(outer,ou)
  nf_max=max(nf_max,length(fr));nf_min=min(nf_min,length(fr));no_min=min(no_min,length(ou))
 end
 audit=Dict("method"=>"pdwf","projector_ids"=>ids,"pmax"=>pmax,"pmin"=>pmin,"froz_max_eV"=>emax,
  "frozen_min"=>nf_min,"frozen_max"=>nf_max,"outer_min"=>no_min,"kpoints_frozen_capped"=>capped,
  "kpoints_outer_relaxed"=>relaxed_outer,"min_free_singular"=>isfinite(smin) ? smin : nothing,
  "projectability_min"=>pmin_seen,"projectability_max"=>pmax_seen)
 return U,audit,frozen,outer,A_all
end

"""Rotate each U[k] to the polar factor of U[k]'A[k] (projection gauge after disentanglement)."""
function projection_gauge(U,A)
 out=similar(U);smin=Inf
 for k in eachindex(U)
  f=svd(U[k]'*A[k]);smin=min(smin,minimum(f.S));out[k]=U[k]*(f.U*f.Vt)
 end
 return out,smin
end

function resolve_frozen_bounds!(config, full_E)
 if get(config,"scdm_frozen",false) && !haskey(config,"scdm_frozen_bounds") && !haskey(config,"scdm_frozen_halfwidth")
  o=get(config,"common_target_offset",get(config,"scdm_exclude_bands",0))
  n=get(config,"common_target_count",config["num_wann"])
  L=minimum(minimum(e[o+1:o+n]) for e in full_E)
  config["scdm_frozen_bounds"]=[L-.1-config["fermi_level"],2.]
 end
end

function prepare(config,H_R,S_R,B,pos,deeph; build_neighbors=true)
 mesh=Int.(config["kmesh"]);ks=kmesh.constructmeshkpts(mesh)
 if get(config,"eigensolver","dense") in ("sparse_interior","dense_interior")
  return prepare_interior(config,H_R,S_R,B,pos,deeph,ks,mesh,build_neighbors)
 end
 offset=get(config,"scdm_exclude_bands",0);n=size(first(values(H_R)),1)
 lastband=get(config,"scdm_last_band",n)
 0<=offset<lastband<=n || throw(ArgumentError("Invalid SCDM input band manifold"))
 nk=size(ks,2)
 full_E=Vector{Vector{Float64}}(undef,nk);E=Vector{Vector{Float64}}(undef,nk)
 C=Vector{Matrix{ComplexF64}}(undef,nk);S=Vector{Matrix{ComplexF64}}(undef,nk)
 kmesh.foreach_k(nk) do k,_
  h=zeros(ComplexF64,n,n); s=zeros(ComplexF64,n,n)
  @inbounds for (r,v) in H_R
   ph=exp(2pi*im*dot(ks[:,k],r)); rows=rowvals(v); vals=nonzeros(v)
   for col in 1:n, idx in nzrange(v,col); h[rows[idx],col]+=vals[idx]*ph; end
  end
  @inbounds for (r,v) in S_R
   ph=exp(2pi*im*dot(ks[:,k],r)); rows=rowvals(v); vals=nonzeros(v)
   for col in 1:n, idx in nzrange(v,col); s[rows[idx],col]+=vals[idx]*ph; end
  end
  f=eigen(Hermitian((h+h')/2),Hermitian((s+s')/2))
  full_E[k]=f.values
  E[k]=f.values[offset+1:lastband];C[k]=f.vectors[:,offset+1:lastband];S[k]=s
 end
 K=build_neighbors ? kmesh.get_kpoints(mesh,B,C,S_R,pos;config=config,deeph_dir=deeph) : nothing
 return (;E,C,S,K,ks,offset,full_E)
end

"""Split spinful per-atom [up; dn] AO indices."""
function _spin_up_dn(site_norbits)
 up = Int[]; dn = Int[]; off = 0
 for c in site_norbits
  h = Int(c) ÷ 2
  append!(up, (off + 1):(off + h))
  append!(dn, (off + h + 1):(off + 2h))
  off += Int(c)
 end
 return up, dn
end

"""Apply fermionic time-reversal Theta = (-i sigma_y) K to spinor AO columns X."""
function _apply_trs_ao(X::AbstractMatrix{ComplexF64}, up::Vector{Int}, dn::Vector{Int})
 Y = Matrix{ComplexF64}(undef, size(X))
 @inbounds for j in 1:size(X, 2), i in eachindex(up)
  Y[up[i], j] = -conj(X[dn[i], j])
  Y[dn[i], j] =  conj(X[up[i], j])
 end
 return Y
end

"""Build exact (k, -k) partner table on a regular Monkhorst-Pack mesh."""
function _k_partner_map(ks::Matrix{Float64}, mesh::Vector{Int})
 nk = size(ks, 2)
 k_map = Dict{NTuple{3,Int}, Int}()
 for k in 1:nk
  key = (mod(round(Int, ks[1, k] * mesh[1]), mesh[1]),
         mod(round(Int, ks[2, k] * mesh[2]), mesh[2]),
         mod(round(Int, ks[3, k] * mesh[3]), mesh[3]))
  k_map[key] = k
 end
 partners = Vector{Int}(undef, nk)
 for k in 1:nk
  i1 = mod(round(Int, ks[1, k] * mesh[1]), mesh[1])
  i2 = mod(round(Int, ks[2, k] * mesh[2]), mesh[2])
  i3 = mod(round(Int, ks[3, k] * mesh[3]), mesh[3])
  p = get(k_map, (mod(-i1, mesh[1]), mod(-i2, mesh[2]), mod(-i3, mesh[3])), 0)
  p == 0 && return nothing
  partners[k] = p
 end
 return partners
end

"""Symmetrize a non-magnetic SOC subspace U across (k, -k) pairs (preserving frozen states)
and construct the exact Kramers TRS-constrained symplectic manifold for MLWF."""
function _build_trs_mlwf_manifold!(U::Vector{Matrix{ComplexF64}}, C, S, ks::Matrix{Float64},
                                   mesh::Vector{Int}, site_norbits, frozen_ids_vec;
                                   has_frozen::Bool=false)
 nk = length(U); nw = size(U[1], 2)
 (iseven(nw) && !isnothing(site_norbits)) || return nothing, nothing
 partners = _k_partner_map(ks, mesh)
 isnothing(partners) && return nothing, nothing
 up, dn = _spin_up_dn(site_norbits)
 length(up) + length(dn) == size(C[1], 1) || return nothing, nothing
 JT = Matrix{ComplexF64}(-maximally_localized.kramers_J(nw))

 # Step 1: Symmetrize U across (k, -k) pairs via the exact Bloch sewing matrix B_bloch(k) = C(-k)' S(-k) Theta C(k)
 # whenever B_bloch is unitary on the outer manifold and keeps frozen states exact.
 SC = [S[k] * C[k] for k in 1:nk]
 for ik in 1:nk
  ip = partners[ik]
  if ik < ip
   TC = _apply_trs_ao(C[ik], up, dn)
   B_bl = SC[ip]' * TC
   if norm(B_bl' * B_bl - I) < 1e-4
    U_pair = maximally_localized._polar_unitary(B_bl * conj(U[ik]) * JT)
    ok_froz = true
    if has_frozen && !isempty(frozen_ids_vec[ip])
     ids = frozen_ids_vec[ip]
     nb_p = size(U_pair, 1)
     F = Matrix{ComplexF64}(I, nb_p, nb_p)[:, ids]
     ferr = norm(F - U_pair * (U_pair' * F))
     ok_froz = ferr < 1e-5
     if ok_froz && ferr > 1e-12
      # Re-lock exact frozen states to machine precision (<1e-14) while preserving TRS partner subspace
      rem = nw - length(ids)
      if rem == 0
       U_cand = F
      else
       unfrz = setdiff(1:nb_p, ids)
       fu = svd(U_pair[unfrz, :])
       V_k = zeros(ComplexF64, nb_p, nw)
       for (j, r) in enumerate(ids); V_k[r, j] = 1.0; end
       V_k[unfrz, (length(ids)+1):nw] .= fu.U[:, 1:rem]
       U_cand = V_k
      end
      fa = svd(U_cand' * U_pair)
      U_pair = U_cand * (fa.U * fa.Vt)
     end
    end
    ok_froz && (U[ip] = U_pair)
   end
  elseif ik == ip
   # At a TRIM (k == -k), symmetrize the projector P = U U' if slightly asymmetric while preserving frozen states
   TC = _apply_trs_ao(C[ik], up, dn)
   B_bl = SC[ik]' * TC
   if norm(B_bl' * B_bl - I) < 1e-4
    W0 = C[ik] * U[ik]
    B_sub = (S[ik] * W0)' * _apply_trs_ao(W0, up, dn)
    if norm(B_sub' * B_sub - I) > 1e-5
     P = U[ik] * U[ik]'
     P_sym = 0.5 .* (P .+ B_bl * conj(P) * B_bl')
     P_sym = 0.5 .* (P_sym .+ P_sym')
     if has_frozen && !isempty(frozen_ids_vec[ik])
      ids = frozen_ids_vec[ik]
      nf_k = length(ids)
      rem = nw - nf_k
      F = Matrix{ComplexF64}(I, size(U[ik], 1), size(U[ik], 1))[:, ids]
      if rem == 0
       U[ik] = F
      else
       Q_perp = Matrix{ComplexF64}(I, size(U[ik], 1), size(U[ik], 1))[:, setdiff(1:size(U[ik], 1), ids)]
       Fp = eigen(Hermitian(Q_perp' * P_sym * Q_perp))
       V_extra = Q_perp * Fp.vectors[:, (end - rem + 1):end]
       U_cand = hcat(F, V_extra)
       # Re-align close to incoming U[ik]
       f_al = svd(U_cand' * U[ik])
       U[ik] = U_cand * (f_al.U * f_al.Vt)
      end
     else
      Fp = eigen(Hermitian(P_sym))
      U_cand = Fp.vectors[:, (end - nw + 1):end]
      f_al = svd(U_cand' * U[ik])
      U[ik] = U_cand * (f_al.U * f_al.Vt)
     end
    end
   end
  end
 end

 # Step 2: Compute exact subspace sewing matrices B_trs[k] = W0(-k)' S(-k) Theta W0(k)
 W0 = [C[k] * U[k] for k in 1:nk]
 SW0 = [S[k] * W0[k] for k in 1:nk]
 B_raw = [SW0[partners[k]]' * _apply_trs_ao(W0[k], up, dn) for k in 1:nk]
 defect = maximum(norm(b' * b - I) for b in B_raw)
 defect < 1e-2 || return nothing, defect

 # Enforce exact skew-symmetry B(-k) = -B(k)^T and exact unitarity
 B_trs = Vector{Matrix{ComplexF64}}(undef, nk)
 for ik in 1:nk
  ip = partners[ik]
  if ik < ip
   Bk = maximally_localized._polar_unitary(0.5 .* (B_raw[ik] .- transpose(B_raw[ip])))
   B_trs[ik] = Bk
   B_trs[ip] = -Matrix(transpose(Bk))
  elseif ik == ip
   # Skew-symmetric part + polar factor preserves skew-symmetry B^T = -B exactly!
   Bs = 0.5 .* (B_raw[ik] .- transpose(B_raw[ik]))
   Bk = maximally_localized._polar_unitary(Bs)
   Bk = 0.5 .* (Bk .- transpose(Bk))
   B_trs[ik] = maximally_localized._polar_unitary(Bk)
  end
 end
 return maximally_localized.FastTRSSymplecticPowerManifold(nw, partners, B_trs), defect
end

"""Compute occupied spin expectation vector <sigma_x, sigma_y, sigma_z> (muB/cell) from spinor Wannier H(k) and W_AO(k)."""
function _spin_moment_audit(C, S, E, Uf, site_norbits, ef::Float64)
 isnothing(site_norbits) && return nothing
 up, dn = _spin_up_dn(site_norbits)
 length(up) + length(dn) == size(C[1], 1) || return nothing
 nk = length(Uf)
 mx = 0.0; my = 0.0; mz = 0.0; n_occ = 0.0
 for k in 1:nk
  Hk = Uf[k]' * Diagonal(E[k]) * Uf[k]
  F = eigen(Hermitian(0.5 .* (Hk .+ Hk')))
  occ = findall(x -> x <= ef, F.values)
  isempty(occ) && continue
  n_occ += length(occ)
  Psi = C[k] * (Uf[k] * F.vectors[:, occ])
  SPsi = S[k] * Psi
  # <psi|sigma_a|psi> using symmetric S-metric: Re(Tr(Psi_u' SPsi_d + Psi_d' SPsi_u)), etc.
  # More strictly: sigma_a acts on spin blocks, S is spin-diagonal (I_2 ⊗ S_orb), so S commutes with sigma_a!
  Pu = @view Psi[up, :]; Pd = @view Psi[dn, :]
  SPu = @view SPsi[up, :]; SPd = @view SPsi[dn, :]
  mx += real(sum(conj.(Pu) .* SPd) + sum(conj.(Pd) .* SPu))
  my += real(-im * sum(conj.(Pu) .* SPd) + im * sum(conj.(Pd) .* SPu))
  mz += real(sum(conj.(Pu) .* SPu) - sum(conj.(Pd) .* SPd))
 end
 mx /= nk; my /= nk; mz /= nk; n_occ /= nk
 mag = sqrt(mx^2 + my^2 + mz^2)
 return Dict{String,Any}(
  "mx_muB_per_cell" => round(mx; digits=4),
  "my_muB_per_cell" => round(my; digits=4),
  "mz_muB_per_cell" => round(mz; digits=4),
  "magnitude_muB_per_cell" => round(mag; digits=4),
  "n_occ_in_model" => round(n_occ; digits=4),
 )
end

function _soc_trs_audit(H::Array{ComplexF64,3}, ks::Matrix{Float64}, mesh::Vector{Int}, target_count::Int; n_offgrid::Int=64, seed::Int=2026112901)
 nk = size(H, 3); nw = size(H, 1)
 nt = min(target_count, nw)
 trim_split = 0.0
 for k in 1:nk
  kv = ks[:, k]
  if all(x -> abs(2x - round(2x)) < 1e-8, kv)
   ev = eigvals(Hermitian(0.5 .* (H[:, :, k] .+ H[:, :, k]')))
   for m in 1:2:(nt - 1)
    trim_split = max(trim_split, 1000.0 * abs(ev[m+1] - ev[m]))
   end
  end
 end
 k_map = Dict{NTuple{3,Int}, Int}()
 for k in 1:nk
  key = (mod(round(Int, ks[1, k] * mesh[1]), mesh[1]),
         mod(round(Int, ks[2, k] * mesh[2]), mesh[2]),
         mod(round(Int, ks[3, k] * mesh[3]), mesh[3]))
  k_map[key] = k
 end
 ongrid_trs = 0.0
 ev_cache = [eigvals(Hermitian(0.5 .* (H[:, :, k] .+ H[:, :, k]')))[1:nt] for k in 1:nk]
 for k in 1:nk
  i1 = mod(round(Int, ks[1, k] * mesh[1]), mesh[1])
  i2 = mod(round(Int, ks[2, k] * mesh[2]), mesh[2])
  i3 = mod(round(Int, ks[3, k] * mesh[3]), mesh[3])
  mk = get(k_map, (mod(-i1, mesh[1]), mod(-i2, mesh[2]), mod(-i3, mesh[3])), 0)
  if mk > 0
   ongrid_trs = max(ongrid_trs, 1000.0 * maximum(abs.(ev_cache[k] .- ev_cache[mk])))
  end
 end
 nx, ny, nz = mesh[1], mesh[2], mesh[3]
 r_list = Vector{NTuple{3,Int}}()
 h_list = Vector{Matrix{ComplexF64}}()
 for rx in (-nx÷2):(nx - nx÷2 - 1), ry in (-ny÷2):(ny - ny÷2 - 1), rz in (-nz÷2):(nz - nz÷2 - 1)
  hr = zeros(ComplexF64, nw, nw)
  for k in 1:nk
   ph = exp(-2pi * im * (rx * ks[1, k] + ry * ks[2, k] + rz * ks[3, k])) / nk
   @inbounds hr .+= ph .* H[:, :, k]
  end
  imgs_x = (nx > 1 && iseven(nx) && rx == -nx÷2) ? (-rx, rx) : (rx,)
  imgs_y = (ny > 1 && iseven(ny) && ry == -ny÷2) ? (-ry, ry) : (ry,)
  imgs_z = (nz > 1 && iseven(nz) && rz == -nz÷2) ? (-rz, rz) : (rz,)
  w_img = 1.0 / (length(imgs_x) * length(imgs_y) * length(imgs_z))
  for ix in imgs_x, iy in imgs_y, iz in imgs_z
   push!(r_list, (ix, iy, iz))
   push!(h_list, w_img .* hr)
  end
 end
 function eval_interp(kv::NTuple{3,Float64})
  hk = zeros(ComplexF64, nw, nw)
  for idx in eachindex(r_list)
   rv = r_list[idx]
   ph = exp(2pi * im * (rv[1]*kv[1] + rv[2]*kv[2] + rv[3]*kv[3]))
   @inbounds hk .+= ph .* h_list[idx]
  end
  return eigvals(Hermitian(0.5 .* (hk .+ hk')))[1:nt]
 end
 rng = MersenneTwister(seed)
 offgrid_trs = 0.0
 checked = 0
 while checked < n_offgrid
  k1 = rand(rng); k2 = rand(rng); k3 = nz > 1 ? rand(rng) : 0.0
  d1 = abs(mod(k1 * nx + 0.5, 1.0) - 0.5)
  d2 = abs(mod(k2 * ny + 0.5, 1.0) - 0.5)
  d3 = nz > 1 ? abs(mod(k3 * nz + 0.5, 1.0) - 0.5) : 1.0
  if min(d1, d2, d3) <= 1e-3
   continue
  end
  ev_p = eval_interp((k1, k2, k3))
  ev_m = eval_interp((-k1, -k2, -k3))
  offgrid_trs = max(offgrid_trs, 1000.0 * maximum(abs.(ev_p .- ev_m)))
  checked += 1
 end
 trim_z = nz > 1 ? (0.0, 0.5) : (0.0,)
 for tx in (0.0, 0.5), ty in (0.0, 0.5), tz in trim_z
  ev_t = eval_interp((tx, ty, tz))
  for m in 1:2:(nt - 1)
   trim_split = max(trim_split, 1000.0 * abs(ev_t[m+1] - ev_t[m]))
  end
 end
 return Dict(
  "kramers_trim_max_splitting_meV" => trim_split,
  "trs_k_minus_k_ongrid_max_diff_meV" => ongrid_trs,
  "trs_k_minus_k_offgrid_max_diff_meV" => offgrid_trs,
  "trs_k_minus_k_max_diff_meV" => max(ongrid_trs, offgrid_trs),
  "trs_offgrid_points" => checked,
 )
end

function run(config,args,H_R,S_R,B,pos,site_norbits,norbits,spinful;prepared=nothing,lcao_init=nothing,in_memory::Bool=false)
 get(get(config,"methods",Dict()),"scdm_entanglement",false) || error("Explicit SCDM method switch required")
 data=prepared===nothing ? prepare(config,H_R,S_R,B,pos,args["deeph_dir"]) : prepared
 (;E,C,S,K,ks,offset)=data
 resolve_frozen_bounds!(config,data.full_E)
 kramers_trs = spinful && Bool(get(config, "soc_kramers_trs", true))
 if get(config,"scdm_frozen",false) && !get(config,"scdm_frozen_clip_to_manifold",false)
  lastband=get(config,"scdm_last_band",length(data.full_E[1]))
  for k in eachindex(E)
   ids=kramers_trs ? first(scdm_entanglement.frozen_indices_soc(data.full_E[k],config;k=k,offset=0)) : scdm_entanglement.frozen_indices(data.full_E[k],config;offset=0,k=k)
   all(offset .< ids .<=lastband) || error("Frozen states excluded from input manifold at k=$k")
  end
 end
 isdefined(Main,:RunTiming) && Main.RunTiming.phase!("scdm_construction")
 method=get(config,"init_method","scdm")
 method in ("scdm","pdwf","pdwf_seed","lcao_pdwf","atomic_projection") || error("Unknown init_method: $method")
 pdwf=(method=="pdwf");is_lcao_pdwf=(method=="lcao_pdwf");pd_frozen=nothing;pd_outer=nothing;pd_A=nothing;lcao_soft_tgt=nothing
 scdm_start=time()
 if is_lcao_pdwf
  isnothing(lcao_init) && error("init_method=lcao_pdwf requires lcao_init keyword bundle")
  U=[Matrix{ComplexF64}(u) for u in lcao_init.U]
  pd_frozen=[Int.(v) for v in lcao_init.frozen]
  pd_outer=[Int.(v) for v in lcao_init.outer]
  pd_A=hasproperty(lcao_init,:A_proj) ? lcao_init.A_proj : nothing
  lcao_soft_tgt=hasproperty(lcao_init,:soft_targets) ? [Int.(v) for v in lcao_init.soft_targets] : [Int[] for _ in 1:length(E)]
  audit=Dict{String,Any}("method"=>"lcao_pdwf","lcao_mode"=>String(hasproperty(lcao_init,:mode) ? lcao_init.mode : "pw_scdm"),"pmax"=>Float64(get(config,"pdwf_pmax",0.95)),"pmin"=>Float64(get(config,"pdwf_pmin",0.01)))
 elseif method in ("pdwf","pdwf_seed")
  kramers_trs && error("PDWF baseline supports non-Kramers-TRS inputs only")
  pdwf && get(config,"scdm_frozen",false) && error("PDWF uses its own frozen states; scdm_frozen must be off")
  U,audit,pd_frozen,pd_outer,pd_A=pdwf_init(E,C,S,config)
  if method=="pdwf_seed"
   U,gs=projection_gauge(U,pd_A)
   audit["projection_gauge_min_singular"]=gs
   pd_outer=nothing
  end
 elseif method=="atomic_projection"
  spinful && error("Atomic projector seed expects nonmagnetic inputs")
  ids=Int.(config["atomic_projector_ids"])
  length(unique(ids))==length(ids)==config["num_wann"] || error("Expected one distinct AO per Wannier function")
  U=map(eachindex(C)) do k
   A=Matrix(((S[k]*C[k])[ids,:])')
   f=svd(A)
   length(f.S)==length(ids) && minimum(f.S)>1e-8 || error("Atomic projection loses rank at k=$k")
   f.U*f.Vt
  end
  audit=Dict{String,Any}("method"=>method,"projector_ids"=>ids)
 else
  U,audit=scdm_entanglement.construct(E,C,config;overlaps=S,spinful=spinful,site_norbits=site_norbits)
 end
 scdm_seconds=time()-scdm_start
 nw=config["num_wann"];nk=length(U);out=args["scdm_dir"];!in_memory && mkpath(out)
 method=="scdm" && (audit["anchor_point"]=ks[:,audit["selected"]["anchor_index"]])
 seed_audit=nothing
 if haskey(config,"mlwf_initial_ao_file")
  !haskey(config,"mlwf_initial_global_seed") || error("AO seed and random rotation are mutually exclusive")
  W=h5read(config["mlwf_initial_ao_file"],"W_AO_initial")
  size(W)==(size(C[1],1),nw,nk) || throw(DimensionMismatch("AO seed mesh/shape differs"))
  sig=Float64[];res=Float64[];change=0.
  for k in 1:nk
   V,v,r=ao_seed_gauge(U[k],C[k],S[k],W[:,:,k])
   change=max(change,norm(V*V'-U[k]*U[k]'));U[k]=V;push!(sig,v);push!(res,r)
  end
  change<1e-8 || error("AO seed changed target subspace")
  seed_audit=Dict("file"=>config["mlwf_initial_ao_file"],"minimum_projected_singular"=>minimum(sig),"max_relative_AO_residual"=>maximum(res),"subspace_change"=>change,"random_rotation"=>false)
 end
 sub_mode_run=String(get(config,"subspace_opt_mode","none"))
 sub_mode_run in ("none","damped_smv","joint_manifold","split_joint_manifold","tail_joint_manifold") || throw(ArgumentError("Invalid subspace_opt_mode: $sub_mode_run"))
 sub_lambda=Float64(get(config,"subspace_opt_lambda",10.0))
 sub_prox=Float64(get(config,"subspace_opt_prox",0.5))
 sub_alpha=Float64(get(config,"subspace_opt_alpha",0.2))
 sub_optimizer=String(get(config,"subspace_opt_optimizer","cg"))
 sub_optimizer in ("cg","lbfgs") || throw(ArgumentError("Invalid subspace_opt_optimizer: $sub_optimizer"))
 sub_iters=Int(get(config,"subspace_opt_iters",sub_mode_run=="damped_smv" ? 50 : 6000))
 sub_seconds=Float64(get(config,"subspace_opt_seconds",5400.0))
 cal_no_early_stop=Bool(get(config,"calibration_disable_early_stop",false))
 sub_outer_pad=Float64(get(config,"subspace_opt_outer_pad_eV",25.0))
 sub_min_oi_per_w=Float64(get(config,"subspace_opt_min_omega_i_per_wann",0.0))
 sub_require_extra=Bool(get(config,"subspace_opt_require_extra_capacity",false))
 sub_freeze_targets_extra=Bool(get(config,"subspace_opt_freeze_targets_when_extra",true))
 sform=get(config,"spread_form","log")
 first_target_idx=get(config,"common_target_offset",offset)-offset+1
 target_cnt=get(config,"common_target_count",nw)
 frozen_ids_vec=(pdwf || is_lcao_pdwf) ? pd_frozen : (get(config,"scdm_frozen",false) ? [sort!(union(collect(1:get(config,"scdm_frozen_prefix",0)),kramers_trs ? first(scdm_entanglement.frozen_indices_soc(E[k],config;k=k)) : scdm_entanglement.frozen_indices(E[k],config;k=k))) for k in 1:nk] : [Int[] for _ in 1:nk])
 if method in ("pdwf_seed","atomic_projection")
  for k in eachindex(U)
   ids=frozen_ids_vec[k]
   isempty(ids) && continue
   U[k],_=scdm_entanglement.frozen_complete(U[k],U[k],E[k],config["fermi_level"],0.,
      ones(length(E[k]));indices=ids,allow_rank_deficient_alignment=true)
  end
 end
 warm_u_path = get(config, "warm_start_U_path", nothing)
 if !isnothing(warm_u_path) && isfile(String(warm_u_path))
  try
   U_ws = h5open(String(warm_u_path), "r") do f
    read(f, "U_optimized")
   end
   if ndims(U_ws) == 3 && size(U_ws) == (size(U[1], 1), nw, nk)
    for k in 1:nk
     U[k] = Matrix{ComplexF64}(@view(U_ws[:, :, k]))
    end
    audit["warm_started_U"] = true
   elseif ndims(U_ws) == 3 && size(U_ws, 1) == size(U[1], 1) && size(U_ws, 2) < nw && size(U_ws, 3) == nk
    # Task 44: warm start from a smaller NW on the same outer bands: keep the old columns, add the
    # strongest directions of the fresh initial guess orthogonal to them (Split re-assigns sides).
    nadd = nw - size(U_ws, 2)
    for k in 1:nk
     Q = Matrix{ComplexF64}(@view(U_ws[:, :, k]))
     F = svd(U[k] - Q * (Q' * U[k]))
     U[k] = hcat(Q, F.U[:, 1:nadd])
    end
    audit["warm_started_U"] = "extended_$(size(U_ws, 2))_to_$(nw)"
   end
  catch err
   @warn "warm_start_U_path skipped" path=warm_u_path exception=(err, catch_backtrace())
  end
 end
 # PDWF disentangles without any knowledge of our target bands.
 target_ids_vec=is_lcao_pdwf ? lcao_soft_tgt : (pdwf ? [Int[] for _ in 1:nk] : [get(config,"target_policy","fixed")=="nearest_fermi" ? nearest_fermi_ids(E[k],config) : collect(first_target_idx:first_target_idx+target_cnt-1) for k in 1:nk])
 if !is_lcao_pdwf && get(config,"target_policy","fixed") in ("frozen_window","global_band_indices")
  target_ids_vec = get(config,"scdm_frozen",false) ? deepcopy(frozen_ids_vec) :
   [sort!(union(collect(1:get(config,"scdm_frozen_prefix",0)),
    kramers_trs ? first(scdm_entanglement.frozen_indices_soc(E[k],config;k=k)) :
                  scdm_entanglement.frozen_indices(E[k],config;k=k))) for k in 1:nk]
  target_cnt=maximum(length,target_ids_vec)
 end
 sub_frozen_ids_vec=is_lcao_pdwf ? deepcopy(frozen_ids_vec) : [begin
  u=sort!(union(frozen_ids_vec[k],target_ids_vec[k]))
  (sub_freeze_targets_extra && length(u)<nw) ? u : frozen_ids_vec[k]
 end for k in 1:nk]
 trs_partners_sub = nothing
 trs_B_bloch_sub = nothing
 if kramers_trs && Bool(get(config, "soc_trs_enforce", true)) && !isnothing(site_norbits) && iseven(nw)
  _pmap = _k_partner_map(ks, Int.(config["kmesh"]))
  if !isnothing(_pmap)
   _up, _dn = _spin_up_dn(site_norbits)
   if length(_up) + length(_dn) == size(C[1], 1)
    _SC = [S[k] * C[k] for k in 1:nk]
    trs_partners_sub = _pmap
    trs_B_bloch_sub = [_SC[_pmap[k]]' * _apply_trs_ao(C[k], _up, _dn) for k in 1:nk]
   end
  end
 end
 smooth_freeze_audit = nothing
 if Bool(get(config, "k_selective_smooth_freeze", false)) && any(!isempty, sub_frozen_ids_vec)
  sf_gap = Float64(get(config, "smooth_freeze_gap_eV", 0.015))
  sf_leak = Float64(get(config, "smooth_freeze_leak_thr", 0.08))
  sf_core = Float64(get(config, "smooth_freeze_protect_core_gap_eV", 0.050))
  sf_peel = Int(get(config, "smooth_freeze_max_peel_per_side", 2))
  sub_frozen_ids_vec, smooth_freeze_audit = subspace_opt.select_k_selective_frozen_ids(
   K, E, sub_frozen_ids_vec, target_ids_vec;
   gap_pinch_eV=sf_gap, leak_thr=sf_leak, protect_core_gap_eV=sf_core,
   max_peel_per_side=sf_peel, kramers_trs=kramers_trs, trs_partners=trs_partners_sub,
   soc_deg_tol_eV=Float64(get(config, "soc_degeneracy_tol_eV", 0.005)))
  audit["smooth_freeze_audit"] = smooth_freeze_audit
 end
 # Kramers-pair-aware outer-subspace boundary continuity smoothing:
 # Automatically rescues SCDM outer-window discontinuities (e.g. Bi2Se3_SOC nw=32 m_min_sv=0.0933 -> >=0.25)
 # strictly on the unfrozen complement while preserving every frozen state & exact TRS symmetry!
 if Bool(get(config, "outer_continuity_smoothing", true)) && !haskey(config, "mlwf_initial_ao_file") && any(k -> length(sub_frozen_ids_vec[k]) < nw, 1:nk)
  _cont_trig = Float64(get(config, "outer_continuity_trigger_sv", 0.20))
  _cont_targ = Float64(get(config, "outer_continuity_target_sv", 0.35))
  _cont_gam = Float64(get(config, "outer_continuity_gamma", 80.0))
  _cont_prox = Float64(get(config, "outer_continuity_prox", 1.0))
  _cont_oi = Float64(get(config, "outer_continuity_oi_weight", 0.05))
  _cont_iters = Int(get(config, "outer_continuity_iters", 180))
  _cont_secs = Float64(get(config, "outer_continuity_seconds", 45.0))
  _cont_audit = subspace_opt.smooth_outer_subspace_continuity!(
   K, U, sub_frozen_ids_vec;
   energies=E, outer_pad_eV=sub_outer_pad,
   trigger_sv=_cont_trig, target_sv=_cont_targ, gamma_cont=_cont_gam,
   prox_weight=_cont_prox, oi_weight=_cont_oi,
   iters=_cont_iters, seconds=_cont_secs,
   trs_partners=trs_partners_sub, trs_B_bloch=trs_B_bloch_sub)
  audit["outer_continuity_smoothing"] = _cont_audit
 end

 pre_smv_audit_run=nothing
 if get(config,"pre_joint_smv",false)
  pre_smv_iters=Int(get(config,"pre_joint_smv_iters",sub_iters))
  pre_smv_seconds=Float64(get(config,"pre_joint_smv_seconds",sub_seconds))
  U,pre_smv_audit_run=subspace_opt.optimize_damped_smv(K,U,frozen_ids_vec,target_ids_vec;energies=E,outer_pad_eV=sub_outer_pad,lambda=0.,prox=0.,alpha=0.5,iters=pre_smv_iters,seconds=pre_smv_seconds,disable_early_stop=cal_no_early_stop)
  audit["pre_joint_smv"]=pre_smv_audit_run
 end
 U_pre_sub=deepcopy(U)
 omega_I_initial=spread_functional.get_Omega_I(K,U)
 sub_requested_run=(sub_mode_run!="none")
 sub_skip_no_extra=(sub_requested_run && sub_require_extra && nw<=target_cnt)
 sub_skip_oi=(sub_requested_run && !sub_skip_no_extra && sub_min_oi_per_w>0.0 && (omega_I_initial/nw)<sub_min_oi_per_w)
 sub_skipped_run=(sub_skip_no_extra || sub_skip_oi)
 sub_skip_reason=sub_skip_no_extra ? "no_extra_capacity_dof" : (sub_skip_oi ? "omega_I_per_wann_below_threshold" : nothing)
 sub_performed_run=(sub_requested_run && !sub_skipped_run)
 omega_before_sub_run=nothing; omega_after_sub_run=nothing; sub_audit_run=nothing
 if sub_skipped_run
  sub_audit_run=Dict("mode"=>sub_mode_run,"performed"=>false,"skipped"=>true,"reason"=>sub_skip_reason,"nw"=>nw,"target_count"=>target_cnt,"omega_I_per_wann"=>omega_I_initial/nw,"threshold"=>sub_min_oi_per_w,"require_extra_capacity"=>sub_require_extra,"iterations"=>0,"seconds"=>0.0,"converged"=>nothing,"stop_reason"=>"skipped_by_gate","target_fidelity_loss_final"=>0.0)
 end
 if sub_mode_run=="damped_smv" && sub_performed_run
  omega_before_sub_run=spread_functional.get_Omega(K,U;spread_form=sform)
  U,sub_audit_run=subspace_opt.optimize_damped_smv(K,U,sub_frozen_ids_vec,target_ids_vec;energies=E,outer_pad_eV=sub_outer_pad,lambda=sub_lambda,prox=sub_prox,alpha=sub_alpha,iters=sub_iters,seconds=sub_seconds,outer_ids=pd_outer,disable_early_stop=cal_no_early_stop)
  sub_audit_run["performed"]=true; sub_audit_run["skipped"]=false
  omega_after_sub_run=spread_functional.get_Omega(K,U;spread_form=sform)
 end
 if pdwf
  sub_mode_run in ("none","damped_smv") || error("PDWF baseline uses SMV disentanglement only")
  U,gs=projection_gauge(U,pd_A);audit["projection_gauge_min_singular"]=gs
 elseif is_lcao_pdwf && sub_mode_run in ("none","damped_smv") && !isnothing(pd_A) && size(pd_A[1],2) == nw
  try
   U,gs=projection_gauge(U,pd_A);audit["projection_gauge_min_singular"]=gs
  catch
  end
 end

 g_tol=Float64(get(config,"mlwf_g_tol",1e-6))
 trs_manifold = nothing
 trs_subspace_defect = nothing
 if kramers_trs && Bool(get(config, "soc_trs_enforce", true)) && get(config, "use_MLWF", false)
  trs_manifold, trs_subspace_defect = _build_trs_mlwf_manifold!(U, C, S, ks, Int.(config["kmesh"]), site_norbits, frozen_ids_vec;
                                                                has_frozen=(get(config,"scdm_frozen",false) || pdwf))
 end
 trs_enforced = !isnothing(trs_manifold)
 initial=deepcopy(U);pre_mlwf_gradient=nothing;omega_initial=spread_functional.get_Omega(K,U;spread_form=sform)
 backend_audit=Any[]
 mlwf=get(config,"use_MLWF",false);mlwf_seconds=0.;mlwf_iterations_actual=nothing;mlwf_stop_reason=nothing
 mlwf_f_calls=nothing;mlwf_g_calls=nothing;mlwf_n_f_g_calls=nothing
 mlwf_optimizer_used=mlwf ? String(get(config,"mlwf_optimizer","cg")) : nothing
 if mlwf
  isdefined(Main,:RunTiming) && Main.RunTiming.phase!("mlwf_setup")
  # Square rotations preserve the SCDM subspace; rectangular MLWF would change it.
  KK=kmesh.KPoints(undef,nk); kmesh.foreach_k(nk) do i,_; KK[i]=kmesh.KPoint(i,K[i].n_neighbors,[kmesh.Neighbor(nb.k_index,nb.b_vector,nb.weight,U[i]'*nb.overlap*U[nb.k_index]) for nb in K[i].neighbors]); end
  gauge=[Matrix{ComplexF64}(I,nw,nw) for _ in 1:nk]
  if haskey(config,"mlwf_initial_global_seed")
   rng_s = MersenneTwister(config["mlwf_initial_global_seed"])
   if kramers_trs
    np = nw ÷ 2
    A_s = randn(rng_s, ComplexF64, np, np); B_s = randn(rng_s, ComplexF64, np, np)
    M_sp = vcat(hcat(A_s, -conj(B_s)), hcat(B_s, conj(A_s)))
    perm = reduce(vcat, [[i, np + i] for i in 1:np])
    f = svd(M_sp[perm, perm]); gauge = [copy(f.U * f.Vt) for _ in 1:nk]
   else
    f=svd(randn(rng_s,ComplexF64,nw,nw));gauge=[copy(f.U*f.Vt) for _ in 1:nk]
   end
  end
  if trs_enforced
   gauge = maximally_localized.trs_project_initial_gauge(trs_manifold, gauge)
  end
  isdefined(Main,:RunTiming) && Main.RunTiming.phase!("mlwf")
  t=time();gauge,mlwf_result=maximally_localized.optimize_U_on_stiefel_manifold(KK,gauge;maximally_localized.configuration(config;disentangled=true)...,audit=backend_audit,reciprocal_lattice=B,kpoints=ks,custom_manifold=trs_manifold)
  mlwf_seconds=time()-t
  isdefined(Main,:RunTiming) && Main.RunTiming.phase!("postprocessing")
  mlwf_iterations_actual=Optim.iterations(mlwf_result)
  if mlwf_result isa Optim.OptimizationResults
   mlwf_f_calls=Optim.f_calls(mlwf_result)
   mlwf_g_calls=Optim.g_calls(mlwf_result)
   mlwf_n_f_g_calls=mlwf_f_calls+mlwf_g_calls
  end
  mlwf_stop_reason=Optim.converged(mlwf_result) ? "optimizer_criterion" : (mlwf_seconds>=get(config,"mlwf_seconds",Inf) ? "time_limit" : (mlwf_iterations_actual>=get(config,"mlwf_iterations",12000) ? "iteration_limit" : "early_stop"))
  pre_mlwf_gradient=maximally_localized.projected_gradient(KK,gauge;spread_form=sform,custom_manifold=trs_manifold)
  U=[initial[k]*gauge[k] for k in 1:nk]
 end
 pre_mlwf_converged=mlwf ? (pre_mlwf_gradient<=g_tol) : nothing
 post_mlwf_performed_run=false; post_mlwf_gradient_run=nothing; post_mlwf_converged_run=nothing
 post_mlwf_iterations_run=nothing; post_mlwf_seconds_run=nothing; post_mlwf_stop_reason_run=nothing
 post_mlwf_f_calls_run=nothing; post_mlwf_g_calls_run=nothing; post_mlwf_n_f_g_calls_run=nothing; post_mlwf_optimizer_run=nothing
 # Endpoint writer shared by the final endpoint and the optional pre-joint (L6) snapshot.
 # as_l6=true reports the state exactly as a run without subspace optimisation would (same checks,
 # same files); it is called before joint optimisation starts, so it sees the pre-joint U.
 function _emit_endpoint(Uf,dir,as_l6)
  local sub_opt_converged,sub_opt_gradient,sub_opt_iterations,sub_opt_seconds,sub_opt_stop_reason,gradient,overall_converged,omega_I_final,sub_drift_max,final_frozen_error,H,ef,coverage,first_target,target_count,near,soc_trs,convergence_stages,report
  local sub_performed=as_l6 ? false : sub_performed_run
  local sub_mode=as_l6 ? "none" : sub_mode_run
  local sub_requested=as_l6 ? false : sub_requested_run
  local sub_skipped=as_l6 ? false : sub_skipped_run
  local sub_audit=as_l6 ? nothing : sub_audit_run
  local post_mlwf_performed=as_l6 ? false : post_mlwf_performed_run
  local post_mlwf_gradient=as_l6 ? nothing : post_mlwf_gradient_run
  local post_mlwf_converged=as_l6 ? nothing : post_mlwf_converged_run
  local post_mlwf_iterations=as_l6 ? nothing : post_mlwf_iterations_run
  local post_mlwf_seconds=as_l6 ? nothing : post_mlwf_seconds_run
  local post_mlwf_stop_reason=as_l6 ? nothing : post_mlwf_stop_reason_run
  local post_mlwf_f_calls=as_l6 ? nothing : post_mlwf_f_calls_run
  local post_mlwf_g_calls=as_l6 ? nothing : post_mlwf_g_calls_run
  local post_mlwf_n_f_g_calls=as_l6 ? nothing : post_mlwf_n_f_g_calls_run
  local post_mlwf_optimizer=as_l6 ? nothing : post_mlwf_optimizer_run
  local pre_smv_audit=pre_smv_audit_run
  local pre_smv_performed=(pre_smv_audit !== nothing)
  local omega_before_sub=as_l6 ? nothing : omega_before_sub_run
  local omega_after_sub=as_l6 ? nothing : omega_after_sub_run
  !in_memory && mkpath(dir)
  sub_opt_converged=sub_performed ? Bool(sub_audit["converged"]) : nothing
  sub_opt_gradient=(sub_performed && haskey(sub_audit,"projected_gradient_inf")) ? Float64(sub_audit["projected_gradient_inf"]) : nothing
  sub_opt_iterations=sub_performed ? Int(sub_audit["iterations"]) : 0
  sub_opt_seconds=sub_performed ? Float64(sub_audit["seconds"]) : 0.0
  sub_opt_stop_reason=sub_performed ? String(sub_audit["stop_reason"]) : (sub_skipped ? "skipped_by_gate" : nothing)
  local sub_opt_warmstart_iterations=(sub_performed && haskey(sub_audit,"warmstart_iterations")) ? Int(sub_audit["warmstart_iterations"]) : 0
  local sub_opt_warmstart_seconds=(sub_performed && haskey(sub_audit,"warmstart_seconds")) ? Float64(sub_audit["warmstart_seconds"]) : 0.0
  local sub_opt_warmstart_stop_reason=(sub_performed && haskey(sub_audit,"warmstart_stop_reason") && !isnothing(sub_audit["warmstart_stop_reason"])) ? String(sub_audit["warmstart_stop_reason"]) : nothing
  local sub_opt_f_calls=(sub_performed && haskey(sub_audit,"f_calls")) ? Int(sub_audit["f_calls"]) : nothing
  local sub_opt_g_calls=(sub_performed && haskey(sub_audit,"g_calls")) ? Int(sub_audit["g_calls"]) : nothing
  local sub_opt_n_f_g_calls=(sub_performed && haskey(sub_audit,"n_f_g_calls")) ? Int(sub_audit["n_f_g_calls"]) : nothing
  local sub_opt_actual_mode=(sub_performed && haskey(sub_audit,"mode")) ? String(sub_audit["mode"]) : sub_mode
  local sub_opt_optimizer_used=(sub_performed && haskey(sub_audit,"optimizer")) ? String(sub_audit["optimizer"]) : nothing
  if sub_performed && sub_mode in ("joint_manifold","split_joint_manifold")
   gradient=post_mlwf_performed ? max(sub_opt_gradient,post_mlwf_gradient) : sub_opt_gradient
   overall_converged=post_mlwf_performed ? (sub_opt_converged && post_mlwf_converged) : sub_opt_converged
  elseif sub_performed && sub_mode=="damped_smv"
   gradient=pre_mlwf_gradient
   overall_converged=(mlwf ? pre_mlwf_converged : true) && sub_opt_converged
  else
   gradient=pre_mlwf_gradient
   overall_converged=pre_mlwf_converged
  end
  omega_I_final=spread_functional.get_Omega_I(K,Uf)
  sub_drift_max=maximum(norm(Uf[k]*Uf[k]'-U_pre_sub[k]*U_pre_sub[k]') for k in 1:nk)
  final_frozen_error=0.
  if get(config,"scdm_frozen",false) || pdwf || is_lcao_pdwf
   check_froz = (!isnothing(smooth_freeze_audit) && Bool(get(smooth_freeze_audit, "modified", false))) ? sub_frozen_ids_vec : frozen_ids_vec
   for k in 1:nk
    ids=check_froz[k]
    isempty(ids) && continue
    F=Matrix{ComplexF64}(I,length(E[k]),length(E[k]))[:,ids]
    final_frozen_error=max(final_frozen_error,norm(F-Uf[k]*(Uf[k]'*F)))
   end
   final_frozen_error<=1e-8 || error("MLWF/subspace_opt lost exact frozen states")
  end
  if !(sub_mode in ("joint_manifold","split_joint_manifold","tail_joint_manifold") && sub_performed)
   maximum(norm(Uf[k]*Uf[k]'-initial[k]*initial[k]') for k in 1:nk)<=1e-8 || error("MLWF changed fixed subspace")
  end
  H=cat([Uf[k]'*Diagonal(E[k])*Uf[k] for k in 1:nk]...;dims=3)
  isdefined(Main,:RunTiming) && Main.RunTiming.phase!("output_io")
  if !in_memory
   if get(config,"write_hr",get(config,"eigensolver","")=="sparse_interior")
    write_wannier_hr(joinpath(dir,"wannier_hr.dat"),H,ks,config["kmesh"]; lattice=2π*inv(B)')
   end
   if !get(config,"screening_mode",false)
    h5open(joinpath(dir,"H_k_wann.h5"),"w") do f;f["H_k_wann"]=H;end
    h5open(joinpath(dir,"W_AO.h5"),"w") do f;f["W_AO"]=cat([C[k]*Uf[k] for k in 1:nk]...;dims=3);end
   end
   h5open(joinpath(dir,"U_optimized.h5"),"w") do f
    f["U_optimized"]=cat(Uf...;dims=3)
    a_init = !isnothing(pd_A) ? pd_A : U_pre_sub
    f["A_initial"]=cat(a_init...;dims=3)
    f["A_initial_source"]=!isnothing(pd_A) ? "pdwf_ao_projection" : (method == "atomic_projection" ? "atomic_projection" : "scdm_initial_gauge")
   end
  end
  isdefined(Main,:RunTiming) && Main.RunTiming.phase!("endpoint_diagnostics")
  # Near-Ef coverage measures lack of exact retention, separate from interpolated error.
  ef=config["fermi_level"];coverage=[sum(abs2,Uf[k];dims=2)[:] for k in 1:nk]
  first_target=get(config,"common_target_offset",offset)-offset+1
  target_count=get(config,"common_target_count",nw)
  1<=first_target && first_target+target_count-1<=length(E[1]) || error("Common target outside input bands")
  near=[coverage[k][i] for k in 1:nk for i in (pdwf ? (first_target:first_target+target_count-1) : (is_lcao_pdwf ? union(frozen_ids_vec[k], target_ids_vec[k]) : target_ids_vec[k])) if 1 <= i <= length(E[k]) && abs(E[k][i]-ef)<=2]
  soc_trs = spinful ? _soc_trs_audit(H, ks, Int.(config["kmesh"]), target_count) : nothing
  spin_moment = (spinful && !kramers_trs && size(C[1], 1) <= 1024) ? _spin_moment_audit(C, S, E, Uf, site_norbits, Float64(ef)) : nothing
  convergence_stages = Dict(
   "pre_joint_smv" => Dict("performed"=>pre_smv_performed,"converged"=>pre_smv_performed ? Bool(pre_smv_audit["converged"]) : nothing,"iterations"=>pre_smv_performed ? Int(pre_smv_audit["iterations"]) : 0,"seconds"=>pre_smv_performed ? Float64(pre_smv_audit["seconds"]) : 0.0,"stop_reason"=>pre_smv_performed ? String(pre_smv_audit["stop_reason"]) : nothing,"n_f_g_calls"=>nothing),
   "pre_mlwf" => Dict("performed"=>mlwf,"optimizer"=>mlwf_optimizer_used,"converged"=>pre_mlwf_converged,"projected_gradient_inf"=>pre_mlwf_gradient,"iterations"=>mlwf_iterations_actual,"seconds"=>mlwf_seconds,"stop_reason"=>mlwf_stop_reason,"f_calls"=>mlwf_f_calls,"g_calls"=>mlwf_g_calls,"n_f_g_calls"=>mlwf_n_f_g_calls),
   "subspace_opt" => Dict("mode"=>sub_mode,"actual_mode"=>sub_opt_actual_mode,"optimizer"=>sub_opt_optimizer_used,"requested"=>sub_requested,"performed"=>sub_performed,"skipped"=>sub_skipped,"converged"=>sub_opt_converged,"projected_gradient_inf"=>sub_opt_gradient,"iterations"=>sub_opt_iterations,"warmstart_iterations"=>sub_opt_warmstart_iterations,"warmstart_seconds"=>sub_opt_warmstart_seconds,"warmstart_stop_reason"=>sub_opt_warmstart_stop_reason,"seconds"=>sub_opt_seconds,"stop_reason"=>sub_opt_stop_reason,"f_calls"=>sub_opt_f_calls,"g_calls"=>sub_opt_g_calls,"n_f_g_calls"=>sub_opt_n_f_g_calls),
   "post_mlwf" => Dict("performed"=>post_mlwf_performed,"optimizer"=>post_mlwf_optimizer,"converged"=>post_mlwf_converged,"projected_gradient_inf"=>post_mlwf_gradient,"iterations"=>post_mlwf_iterations,"seconds"=>post_mlwf_seconds,"stop_reason"=>post_mlwf_stop_reason,"f_calls"=>post_mlwf_f_calls,"g_calls"=>post_mlwf_g_calls,"n_f_g_calls"=>post_mlwf_n_f_g_calls),
  )
  report=Dict("scdm_seconds"=>scdm_seconds,"AO_seed"=>seed_audit,"method"=>"scdm_entanglement","spread_form"=>get(config,"spread_form","log"),"scdm"=>audit,"has_frozen_window"=>get(config,"scdm_frozen",false) || pdwf,"init_method"=>method,
   "nk"=>nk,"nb"=>length(E[1]),"nw"=>nw,"nbvec"=>K[1].n_neighbors,
   "windows"=>Dict("semicore_bands"=>offset),"MLWF_performed"=>mlwf,"mlwf_backend"=>get(config,"mlwf_backend","native"),"backend_attempts"=>backend_audit,
   "MLWF_projected_gradient_inf"=>gradient,"MLWF_converged"=>overall_converged,
   "MLWF_seconds"=>mlwf_seconds,"MLWF_iterations_actual"=>mlwf_iterations_actual,"MLWF_stop_reason"=>mlwf_stop_reason,
   "convergence_stages"=>convergence_stages,
   "final_frozen_projector_error"=>final_frozen_error,"Omega_initial"=>omega_initial,"Omega"=>spread_functional.get_Omega(K,Uf;spread_form=get(config,"spread_form","log")),
   "subspace_change_after_MLWF"=>maximum(norm(Uf[k]*Uf[k]'-initial[k]*initial[k]') for k in 1:nk),
   "near_Ef_training_projection_min"=>isempty(near) ? nothing : minimum(near),
   "near_Ef_training_not_exact_fraction"=>isempty(near) ? nothing : count(x->1-x>1e-8,near)/length(near),
   "near_Ef_training_projection_mean"=>isempty(near) ? nothing : sum(near)/length(near),
   "orthonormality_error"=>maximum(norm(u'*u-I) for u in Uf),
   "spinful"=>spinful,
   "soc_scdm_mode"=>kramers_trs ? get(config,"soc_scdm_mode","paired_qr") : (spinful ? "general_spinor_qr" : nothing),
   "trs_optimization_constrained"=>kramers_trs ? trs_enforced : (spinful ? false : nothing),
   "trs_subspace_defect"=>trs_subspace_defect,
   "spin_moment_vector_muB"=>spin_moment,
   "frozen_counts_all_even"=>get(audit,"frozen_counts_all_even",true),
   "frozen_multiplet_protected_count"=>get(audit,"frozen_multiplet_protected_count",0),
   "kramers_trim_max_splitting_meV"=>soc_trs===nothing ? nothing : soc_trs["kramers_trim_max_splitting_meV"],
   "trs_k_minus_k_ongrid_max_diff_meV"=>soc_trs===nothing ? nothing : soc_trs["trs_k_minus_k_ongrid_max_diff_meV"],
   "trs_k_minus_k_offgrid_max_diff_meV"=>soc_trs===nothing ? nothing : soc_trs["trs_k_minus_k_offgrid_max_diff_meV"],
   "trs_k_minus_k_max_diff_meV"=>soc_trs===nothing ? nothing : soc_trs["trs_k_minus_k_max_diff_meV"],
   "trs_offgrid_points"=>soc_trs===nothing ? nothing : soc_trs["trs_offgrid_points"],
   "subspace_opt_mode"=>sub_mode,"subspace_opt_requested"=>sub_requested,"subspace_opt_skipped"=>sub_skipped,"subspace_opt_performed"=>sub_performed,
   "subspace_opt_converged"=>sub_opt_converged,"subspace_opt_projected_gradient_inf"=>sub_opt_gradient,
   "subspace_opt_iterations"=>sub_opt_iterations,"subspace_opt_seconds"=>sub_opt_seconds,"subspace_opt_stop_reason"=>sub_opt_stop_reason,
   "post_mlwf_performed"=>post_mlwf_performed,"post_mlwf_converged"=>post_mlwf_converged,"post_mlwf_projected_gradient_inf"=>post_mlwf_gradient,
   "post_mlwf_iterations"=>post_mlwf_iterations,"post_mlwf_seconds"=>post_mlwf_seconds,"post_mlwf_stop_reason"=>post_mlwf_stop_reason,
   "subspace_opt"=>sub_audit,"Omega_I_basis"=>"raw_K","Omega_I_initial"=>omega_I_initial,"Omega_I_final"=>omega_I_final,
   "Omega_before_subspace_opt"=>omega_before_sub,"Omega_after_subspace_opt"=>omega_after_sub,
   "subspace_projector_drift_max"=>sub_drift_max,
   "target_fidelity_loss_final"=>sub_audit===nothing ? 0.0 : Float64(get(sub_audit, "target_fidelity_loss_final", 0.0)))
  if in_memory
   report["U_final"]=cat(Uf...;dims=3)
  else
   isdefined(Main,:RunTiming) && Main.RunTiming.phase!("output_report_io")
   open(f->JSON.print(f,report,2),joinpath(dir,"disentangle-report.json"),"w")
   open(f->JSON.print(f,config,2),joinpath(dir,"scdm_config.json"),"w")
   if as_l6
    report["endpoint_role"]="pre_joint_L6"
    open(f->JSON.print(f,report,2),joinpath(dir,"disentangle-report.json"),"w")
   end
  end
  return report
 end
 if sub_mode_run in ("joint_manifold","split_joint_manifold","tail_joint_manifold") && sub_performed_run && get(config,"subspace_opt_keep_pre_joint",false)
  haskey(config,"pre_joint_out") || error("subspace_opt_keep_pre_joint requires pre_joint_out")
  _emit_endpoint(U,String(config["pre_joint_out"]),true)
 end
 if sub_mode_run in ("joint_manifold","split_joint_manifold","tail_joint_manifold") && sub_performed_run
  function write_checkpoint(label, elapsed, gradient, frames)
   dir=joinpath(out,"checkpoints",label)
   mkpath(dir)
   H=cat([frames[k]'*Diagonal(E[k])*frames[k] for k in 1:nk]...;dims=3)
   if get(config,"write_hr",get(config,"eigensolver","")=="sparse_interior")
   write_wannier_hr(joinpath(dir,"wannier_hr.dat"),H,ks,config["kmesh"]; lattice=2π*inv(B)')
  end
  h5open(joinpath(dir,"H_k_wann.h5"),"w") do f
    f["H_k_wann"]=H
   end
   stats=Dict("seconds"=>elapsed,"projected_gradient_inf"=>gradient,
              "spread"=>spread_functional.get_Omega(K,frames;spread_form=sform))
   open(f->JSON.print(f,stats),joinpath(dir,"stats.json"),"w")
  end
  save_checkpoints=get(config,"subspace_opt_checkpoints",false)
  omega_before_sub_run=spread_functional.get_Omega(K,U;spread_form=sform)
  hw = get(config,"hamiltonian_smoothness_weight",0.0)
  pw = get(config,"probe_mse_weight",0.0)
  hw >= 0 && pw >= 0 && hw*pw == 0 || error("Choose one nonnegative Hamiltonian objective weight")
  probe = if pw > 0
   kernel = subspace_opt.probe_kernel(Int.(config["kmesh"]),ks,config["probe_points"])
   targets = reduce(hcat,Float64.(v) for v in config["probe_target_energies"])
   (kernel,targets)
  else
   nothing
  end
  sub_lam_scale = String(get(config, "subspace_opt_lambda_scale", "auto"))
  if sub_mode_run=="tail_joint_manifold"
   lat_tail = Matrix{Float64}(2π * inv(Matrix{Float64}(B))')
   w_tail = Float64(get(config, "subspace_opt_tail_weight", 1.0))
   w_omega = Float64(get(config, "subspace_opt_omega_weight", 1.0))
   use_split_tail = Bool(get(config, "subspace_opt_tail_split", false))
   U,sub_audit_run=subspace_opt.optimize_tail_joint_manifold(K,U,E,lat_tail,Int.(config["kmesh"]),ks,sub_frozen_ids_vec;w_tail=w_tail,w_omega=w_omega,spread_form=sform,try_split=use_split_tail,iters=sub_iters,seconds=sub_seconds,g_tol=g_tol,optimizer=sub_optimizer)
   if !isnothing(trs_partners_sub) && !isnothing(trs_B_bloch_sub)
    subspace_opt.trs_symmetrize_subspace!(U, trs_partners_sub, trs_B_bloch_sub, sub_frozen_ids_vec; has_frozen=any(!isempty, sub_frozen_ids_vec))
    sub_audit_run["trs_subspace_symmetrized"] = true
   end
  elseif sub_mode_run=="split_joint_manifold"
   sub_warmstart_iters=Int(get(config,"subspace_opt_warmstart_iters",50))
   sub_warmstart_seconds=Float64(get(config,"subspace_opt_warmstart_seconds",min(sub_seconds*0.25,30.0)))
   sub_dos_w = Float64(get(config, "subspace_opt_dos_weight", 0.0))
   sub_dos_n = Int(get(config, "subspace_opt_dos_n_samples", 7))
   sub_dos_tau = Float64(get(config, "subspace_opt_dos_tau_eV", 0.03))
   sub_pmiss_w = Float64(get(config, "subspace_opt_proj_miss_weight", 0.0))
   sub_ef_s_raw = get(config, "subspace_opt_fermi_level_eV", nothing)
   sub_ef_s = isnothing(sub_ef_s_raw) ? nothing : Float64(sub_ef_s_raw)
   sub_tw_s_raw = get(config, "subspace_opt_target_window_eV", nothing)
   sub_tw_s = (!isnothing(sub_tw_s_raw) && length(sub_tw_s_raw) == 2) ? (Float64(sub_tw_s_raw[1]), Float64(sub_tw_s_raw[2])) : nothing
   U,sub_audit_run=subspace_opt.optimize_split_joint_manifold(K,U,sub_frozen_ids_vec,target_ids_vec;extra_weight=hw+pw,probe=probe,check_extra=get(config,"check_extra_gradient",false),energies=E,outer_pad_eV=sub_outer_pad,spread_form=sform,lambda=sub_lambda,prox=sub_prox,iters=sub_iters,seconds=sub_seconds,g_tol=g_tol,optimizer=sub_optimizer,warmstart_iters=sub_warmstart_iters,warmstart_seconds=sub_warmstart_seconds,disable_early_stop=cal_no_early_stop,allow_freeze_fallback=get(config,"allow_freeze_fallback",true),fallback_frozen_ids=frozen_ids_vec,lambda_scale=sub_lam_scale,trs_partners=trs_partners_sub,trs_B_bloch=trs_B_bloch_sub,split_nrv=get(config,"subspace_opt_split_nrv",nothing),split_nrc=get(config,"subspace_opt_split_nrc",nothing),dos_weight=sub_dos_w,dos_n_samples=sub_dos_n,dos_tau_eV=sub_dos_tau,proj_miss_weight=sub_pmiss_w,fermi_level_eV=sub_ef_s,target_window_eV=sub_tw_s)
   if !isnothing(trs_partners_sub) && !isnothing(trs_B_bloch_sub)
    subspace_opt.trs_symmetrize_subspace!(U, trs_partners_sub, trs_B_bloch_sub, sub_frozen_ids_vec; has_frozen=any(!isempty, sub_frozen_ids_vec))
    sub_audit_run["trs_subspace_symmetrized"] = true
   end
  else
   sub_ghost_w = Float64(get(config, "subspace_opt_ghost_weight", 0.0))
   sub_ghost_g = Float64(get(config, "subspace_opt_ghost_guard_eV", 0.02))
   sub_eng_w = Float64(get(config, "subspace_opt_energy_weight", 0.0))
   sub_eng_tau = Float64(get(config, "subspace_opt_energy_tau_eV", 0.5))
   sub_cov_miss_w = Float64(get(config, "subspace_opt_coverage_miss_weight", 0.0))
   sub_cov_spur_w = Float64(get(config, "subspace_opt_coverage_spur_weight", 0.0))
   sub_cov_tau = Float64(get(config, "subspace_opt_coverage_tau_eV", 0.025))
   sub_dos_w = Float64(get(config, "subspace_opt_dos_weight", 0.0))
   sub_dos_n = Int(get(config, "subspace_opt_dos_n_samples", 7))
   sub_dos_tau = Float64(get(config, "subspace_opt_dos_tau_eV", 0.03))
   sub_pmiss_w = Float64(get(config, "subspace_opt_proj_miss_weight", 0.0))
   sub_ef_raw = get(config, "subspace_opt_fermi_level_eV", nothing)
   sub_ef = isnothing(sub_ef_raw) ? nothing : Float64(sub_ef_raw)
   sub_tw_raw = get(config, "subspace_opt_target_window_eV", nothing)
   sub_tw = (!isnothing(sub_tw_raw) && length(sub_tw_raw) == 2) ? (Float64(sub_tw_raw[1]), Float64(sub_tw_raw[2])) : nothing
   U,sub_audit_run=subspace_opt.optimize_joint_manifold(K,U,sub_frozen_ids_vec,target_ids_vec;extra_weight=hw+pw,probe=probe,check_extra=get(config,"check_extra_gradient",false),energies=E,outer_pad_eV=sub_outer_pad,spread_form=sform,lambda=sub_lambda,prox=sub_prox,iters=sub_iters,seconds=sub_seconds,g_tol=g_tol,optimizer=sub_optimizer,checkpoint=save_checkpoints ? write_checkpoint : nothing,checkpoint_iters=Int.(get(config,"subspace_opt_checkpoint_iters",Int[])),disable_early_stop=cal_no_early_stop,allow_freeze_fallback=get(config,"allow_freeze_fallback",true),fallback_frozen_ids=frozen_ids_vec,lambda_scale=sub_lam_scale,trs_partners=trs_partners_sub,trs_B_bloch=trs_B_bloch_sub,ghost_weight=sub_ghost_w,ghost_guard_eV=sub_ghost_g,energy_weight=sub_eng_w,energy_tau_eV=sub_eng_tau,coverage_miss_weight=sub_cov_miss_w,coverage_spur_weight=sub_cov_spur_w,coverage_tau_eV=sub_cov_tau,dos_weight=sub_dos_w,dos_n_samples=sub_dos_n,dos_tau_eV=sub_dos_tau,proj_miss_weight=sub_pmiss_w,fermi_level_eV=sub_ef,target_window_eV=sub_tw,side_weight=Float64(get(config,"subspace_opt_side_weight",0.0)),side_nlo=(isnothing(get(config,"subspace_opt_side_nlo",nothing)) ? nothing : Int.(config["subspace_opt_side_nlo"])),side_q_mode=String(get(config,"subspace_opt_side_q","given")))
  end
  sub_audit_run["performed"]=true; sub_audit_run["skipped"]=false
  save_checkpoints && write_checkpoint("joint",sub_audit_run["seconds"],sub_audit_run["projected_gradient_inf"],U)
  if get(config,"subspace_opt_post_mlwf",true)
   post_mlwf_performed_run=true
   U_sub_fixed=deepcopy(U)
   post_trs_manifold = nothing
   if kramers_trs && Bool(get(config, "soc_trs_enforce", true))
    post_trs_manifold, _post_trs_def = _build_trs_mlwf_manifold!(U_sub_fixed, C, S, ks, Int.(config["kmesh"]), site_norbits, sub_frozen_ids_vec;
                                                                 has_frozen=any(!isempty, sub_frozen_ids_vec))
    !isnothing(post_trs_manifold) && (trs_enforced = true; trs_subspace_defect = _post_trs_def)
   end
   KK_post=kmesh.KPoints(undef,nk); kmesh.foreach_k(nk) do i,_; KK_post[i]=kmesh.KPoint(i,K[i].n_neighbors,[kmesh.Neighbor(nb.k_index,nb.b_vector,nb.weight,U_sub_fixed[i]'*nb.overlap*U_sub_fixed[nb.k_index]) for nb in K[i].neighbors]); end
   g0_post=[Matrix{ComplexF64}(I,nw,nw) for _ in 1:nk]
   post_cfg=copy(config)
   post_cfg["mlwf_iterations"]=Int(get(config,"subspace_opt_post_mlwf_iters",5000))
   post_cfg["mlwf_seconds"]=Float64(get(config,"subspace_opt_post_mlwf_seconds",1800.0))
   t_post=time()
   !isnothing(post_trs_manifold) && (g0_post = maximally_localized.trs_project_initial_gauge(post_trs_manifold, g0_post))
   gauge_post,post_res=maximally_localized.optimize_U_on_stiefel_manifold(KK_post,g0_post;maximally_localized.configuration(post_cfg;disentangled=true)...,audit=backend_audit,reciprocal_lattice=B,kpoints=ks,custom_manifold=post_trs_manifold)
   post_mlwf_seconds_run=time()-t_post
   U=[U_sub_fixed[k]*gauge_post[k] for k in 1:nk]
   G_post=spread_functional.get_d_Omega_matrix(KK_post,gauge_post;spread_form=sform)
   post_mlwf_gradient_run=maximum(maximum(abs.(g-u*((u'*g+g'*u)/2))) for (g,u) in zip(G_post,gauge_post))
   post_mlwf_iterations_run=Optim.iterations(post_res)
   post_mlwf_optimizer_run=String(get(post_cfg,"mlwf_optimizer","cg"))
   if post_res isa Optim.OptimizationResults
    post_mlwf_f_calls_run=Optim.f_calls(post_res)
    post_mlwf_g_calls_run=Optim.g_calls(post_res)
    post_mlwf_n_f_g_calls_run=post_mlwf_f_calls_run+post_mlwf_g_calls_run
   end
   post_mlwf_converged_run=(!cal_no_early_stop && post_mlwf_gradient_run<=g_tol)
   post_mlwf_stop_reason_run=post_mlwf_converged_run ? "optimizer_criterion" : (post_mlwf_seconds_run>=post_cfg["mlwf_seconds"] ? "time_limit" : (post_mlwf_iterations_run>=post_cfg["mlwf_iterations"] ? "iteration_limit" : "early_stop"))
   sub_audit_run["post_mlwf_performed"]=true
   sub_audit_run["post_mlwf_iterations"]=post_mlwf_iterations_run
   sub_audit_run["post_mlwf_seconds"]=post_mlwf_seconds_run
   sub_audit_run["post_mlwf_converged"]=post_mlwf_converged_run
   sub_audit_run["post_mlwf_stop_reason"]=post_mlwf_stop_reason_run
   sub_audit_run["post_mlwf_gradient"]=post_mlwf_gradient_run
   sub_audit_run["post_mlwf_subspace_drift_max"]=maximum(norm(U[k]*U[k]'-U_sub_fixed[k]*U_sub_fixed[k]') for k in 1:nk)
   sub_audit_run["post_mlwf_subspace_drift_max"]<=1e-10 || error("Post-MLWF polish altered optimized subspace")
  else
   sub_audit_run["post_mlwf_performed"]=false
  end
  omega_after_sub_run=spread_functional.get_Omega(K,U;spread_form=sform)
 end
 return _emit_endpoint(U,out,false)
end
end
