# Included inside maximally_localized. Wannier.jl supplies the independent spread,
# derivative, and LBFGS/Stiefel-SVD algorithm used by its max_localize routine.
using StaticArrays
using Random
import Wannier

"""Public JSON configuration defaults shared by both job entry points.
Historical isolated and disentangled stopping defaults remain explicit.
"""
function configuration(config;disentangled=false)
 form=spread_functional.validate_spread_form(get(config,"spread_form","log"))
 init=get(config,"init_gauge","single")
 optimizer=get(config,"mlwf_optimizer","cg")
 optimizer in ("cg","lbfgs","lbfgs_hz") || throw(ArgumentError("mlwf_optimizer must be cg, lbfgs, or lbfgs_hz"))
 lbfgs_m=Int(get(config,"mlwf_lbfgs_m",10))
 lbfgs_m>=1 || throw(ArgumentError("mlwf_lbfgs_m must be >= 1"))
 iterations=get(config,"mlwf_iterations",disentangled ? 12000 : 500)
 seconds=get(config,"mlwf_seconds",Inf)
 (;spread_form=form,init_gauge=init,gauge_seeds=get(config,"init_gauge_seeds",[202611091,202611092,202611093]),
   backend=get(config,"mlwf_backend","native"),
   optimizer,lbfgs_m,
   iterations,g_tol=get(config,"mlwf_g_tol",disentangled ? 1e-6 : 1e-5),
   f_tol=disentangled ? 0. : get(config,"mlwf_f_tol",1e-5),seconds,
   wannier_iterations=get(config,"mlwf_wannier_iterations",iterations),
   wannier_seconds=get(config,"mlwf_wannier_seconds",seconds),
   disable_early_stop=Bool(get(config,"calibration_disable_early_stop",false)))
end

function _omega_and_projected_gradient(ws, U_arr, G_arr, K, U; spread_form="standard", custom_manifold=nothing)
 nk = length(U)
 @inbounds for k in 1:nk
  U_arr[:, :, k] = U[k]
 end
 om = omega_and_grad!(ws, 1.0, G_arr, U_arr; spread_form=spread_form)
 if !isnothing(custom_manifold)
  Optim.project_tangent!(custom_manifold, G_arr, U_arr)
  return om, maximum(abs, G_arr)
 end
 nw = size(U_arr, 2)
 gmax = 0.0
 A = Matrix{ComplexF64}(undef, nw, nw)
 B = Matrix{ComplexF64}(undef, nw, nw)
 @inbounds for k in 1:nk
  Uk = @view U_arr[:, :, k]
  Gk = @view G_arr[:, :, k]
  mul!(A, Uk', Gk)
  for j in 1:nw, i in 1:nw
   B[i, j] = 0.5 * (A[i, j] + conj(A[j, i]))
  end
  mul!(Gk, Uk, B, -1.0, 1.0)
  v = maximum(abs, Gk)
  v > gmax && (gmax = v)
 end
 return om, gmax
end

function projected_gradient(K,U;spread_form="standard",custom_manifold=nothing)
 n, nw = size(U[1]); nk = length(U)
 ws = build_spread_workspace(K, n, nw)
 U_arr = Array{ComplexF64, 3}(undef, n, nw, nk)
 G_arr = Array{ComplexF64, 3}(undef, n, nw, nk)
 _, g = _omega_and_projected_gradient(ws, U_arr, G_arr, K, U; spread_form=spread_form, custom_manifold=custom_manifold)
 return g
end

function wannierjl_optimize(K,U0;iterations,g_tol,f_tol,seconds,reciprocal_lattice,kpoints,spread_form="standard")
 nk=length(K);n=size(U0[1],1);nw=size(U0[1],2);nb=K[1].n_neighbors
 n>=nw || throw(ArgumentError("num_band must be >= num_wann"))
 b3(b)=length(b)==2 ? [b;0.] : collect(b)
 bs=hcat([b3(nei.b_vector) for nei in K[1].neighbors]...)
 weights=[nei.weight for nei in K[1].neighbors]
 M=zeros(ComplexF64,n,n,nb,nk);links=zeros(Int,nb,nk)
 for i in 1:nk,j in 1:nb
  nei=K[i].neighbors[j]
  isapprox(b3(nei.b_vector),bs[:,j];atol=1e-10) && isapprox(nei.weight,weights[j];atol=1e-12) || error("Inconsistent neighbor ordering")
  M[:,:,j,i]=nei.overlap;links[j,i]=nei.k_index
 end
 reciprocal_lattice===nothing && throw(ArgumentError("Wannier backend requires reciprocal_lattice and fractional kpoints"))
 kpoints===nothing && throw(ArgumentError("Wannier backend requires fractional kpoints"))
 B=Matrix{Float64}(reciprocal_lattice);ks=Matrix{Float64}(kpoints);shifts=zeros(Int,3,nb,nk)
 for i in 1:nk,j in 1:nb
  jj=links[j,i];shift=B\bs[:,j]+ks[:,i]-ks[:,jj]
  shifts[:,j,i]=round.(Int,shift)
  norm(B*(ks[:,jj]+shifts[:,j,i]-ks[:,i])-bs[:,j])<1e-9 || error("Inconsistent k mesh / neighbor displacement")
 end
 bv=Wannier.BVectors(SMatrix{3,3}(B),ks,bs,weights,links,shifts)
 x=cat(U0...;dims=3)
 isapprox(Wannier.omega(bv,M,x).Ω,get_Omega(K,U0);atol=1e-8,rtol=1e-10) || error("Wannier/native spread mismatch at common input")
 manifold=Optim.PowerManifold(Optim.Stiefel_SVD(),(n,nw),(nk,))
 opts=Optim.Options(iterations=iterations,time_limit=seconds,g_tol=g_tol,f_tol=f_tol,allow_f_increases=true,show_trace=false)
 if spread_form=="standard"
  f(x)=Wannier.omega(bv,M,x).Ω
  function g!(g,x)
   g.=Wannier.omega_grad(bv,M,x)
   nothing
  end
  result=Optim.optimize(f,g!,x,Optim.LBFGS(manifold=manifold,linesearch=Optim.HagerZhang(),m=3),opts)
 else
  ws=build_spread_workspace(K,n,nw)
  fg!(F,G,x)=omega_and_grad!(ws,F,G,x;spread_form=spread_form)
  result=Optim.optimize(Optim.only_fg!(fg!),x,Optim.LBFGS(manifold=manifold,linesearch=Optim.HagerZhang(),m=3),opts)
 end
 v=Optim.minimizer(result)
 [Matrix(v[:,:,k]) for k in 1:nk],result
end

"""Optional native/Wannier.jl backend; auto continues, then retries from SMV.
All acceptance checks use the native projected gradient, including the 10x rule.
`seconds` is per attempt; caller budgets must allow up to three attempts.
"""
function single_gauge_optimize(K::KPoints,U0::Vector{Matrix{ComplexF64}};
 iterations=500,g_tol=1e-5,f_tol=1e-5,seconds=Inf,backend="native",optimizer="cg",lbfgs_m=10,
 wannier_iterations=iterations,wannier_seconds=seconds,audit=Any[],reciprocal_lattice=nothing,kpoints=nothing,spread_form="standard",
 disable_early_stop::Bool=false,custom_manifold=nothing)
 spread_functional.validate_spread_form(spread_form)
 backend in ("native","wannierjl","auto") || throw(ArgumentError("mlwf_backend must be native, wannierjl, or auto"))
 !isnothing(custom_manifold) && (backend = "native")
 n0, nw0 = size(U0[1]); nk0 = length(U0)
 ws_eval = build_spread_workspace(K, n0, nw0)
 U_eval = Array{ComplexF64, 3}(undef, n0, nw0, nk0)
 G_eval = Array{ComplexF64, 3}(undef, n0, nw0, nk0)
 function attempt(which,start,label)
  ts=time()
  u,res=which=="native" ? native_optimize(K,start;iterations=iterations,g_tol=g_tol,f_tol=f_tol,seconds=seconds,spread_form=spread_form,optimizer=optimizer,lbfgs_m=lbfgs_m,disable_early_stop=disable_early_stop,custom_manifold=custom_manifold) :
   wannierjl_optimize(K,start;iterations=wannier_iterations,g_tol=g_tol,f_tol=f_tol,seconds=wannier_seconds,reciprocal_lattice=reciprocal_lattice,kpoints=kpoints,spread_form=spread_form)
  om, grad = _omega_and_projected_gradient(ws_eval, U_eval, G_eval, K, u; spread_form=spread_form, custom_manifold=custom_manifold)
  om_rep = abs(om) < 1e-8 ? get_Omega(K, u; spread_form=spread_form) : om
  push!(audit,Dict("backend"=>which,"optimizer"=>which=="native" ? optimizer : "wannierjl_lbfgs","initialization"=>label,"seconds"=>time()-ts,"iterations"=>Optim.iterations(res),"Omega"=>om_rep,"projected_gradient_inf"=>grad,"within_10x"=>grad<=10g_tol,"optimizer_converged"=>Optim.converged(res)))
  u, res, grad
 end
 if backend=="native"
  u, res, _ = attempt("native",U0,"input"); return u, res
 end
 if backend=="wannierjl"
  u, res, _ = attempt("wannierjl",U0,"input"); return u, res
 end
 u, res, grad_u = attempt("native",U0,"input")
 grad_u<=10g_tol && return u,res
 # Budget exhaustion and early optimizer termination are both recorded. An early
 # line-search stop is not evidence of projected-gradient convergence.
 candidates=Tuple{Vector{Matrix{ComplexF64}},Any,Float64}[(u,res,grad_u)]
 for (start,label) in [(u,"native endpoint"),(U0,"original SMV/SCDM input")]
  try
   v,vr,grad_v=attempt("wannierjl",start,label)
   grad_v<=10g_tol && return v,vr
   push!(candidates,(v,vr,grad_v))
  catch ex
   ex isa InterruptException && rethrow()
   push!(audit,Dict("backend"=>"wannierjl","initialization"=>label,"error"=>sprint(showerror,ex),"within_10x"=>false))
  end
 end
 # Preserve the lowest residual when all attempts fail, without using band errors.
 best_c = candidates[argmin([x[3] for x in candidates])]
 best_c[1], best_c[2]
end

"""One common unitary per seed preserves smoothness of the supplied subspace."""
function gauge_starts(U0; seeds=[202611091,202611092,202611093])
 starts=Any[("input",U0)]
 nw=size(U0[1],2)
 for seed in seeds
  rng=MersenneTwister(seed);f=svd(randn(rng,ComplexF64,nw,nw));q=f.U*f.Vt
  push!(starts,("random_global_"*string(seed),[u*q for u in U0]))
 end
 starts
end

minimum_diagonal(K,U)=minimum(minimum(abs.(diag(U[i]'*nb.overlap*U[nb.k_index]))) for i in eachindex(K) for nb in K[i].neighbors)

# The injected optimizer also permits deterministic failure/selection tests.
function select_gauge_start(K,starts;g_tol,audit,optimizer,spread_form="standard")
 best=nothing;bestomega=Inf;selected=nothing
 approximate=nothing;approxomega=Inf;approxrecord=nothing
 for (label,u0) in starts
  dmin=minimum_diagonal(K,u0)
  record=Dict{String,Any}("initialization"=>label,"initial_min_abs_diagonal"=>dmin)
  push!(audit,record)
  if !isfinite(dmin) || dmin<.05
   record["state"]="skipped_small_diagonal";continue
  end
  attempts=Any[];record["backend_attempts"]=attempts
  try
   u,res=optimizer(u0,attempts)
   if !isempty(attempts) && haskey(attempts[end], "Omega") && haskey(attempts[end], "projected_gradient_inf")
    omega = Float64(attempts[end]["Omega"]); g = Float64(attempts[end]["projected_gradient_inf"])
   else
    n_u, nw_u = size(u[1]); nk_u = length(u)
    ws_s = build_spread_workspace(K, n_u, nw_u)
    omega, g = _omega_and_projected_gradient(ws_s, Array{ComplexF64,3}(undef, n_u, nw_u, nk_u), Array{ComplexF64,3}(undef, n_u, nw_u, nk_u), K, u; spread_form=spread_form)
   end
   good=isfinite(g)&&isfinite(omega)&&g<=g_tol
   record["gradient_inf"]=g;record["Omega"]=omega
   record["state"]=good ? "converged" : "unconverged"
   if isfinite(g) && isfinite(omega) && omega<approxomega
    approximate=(u,res);approxomega=omega;approxrecord=record
   end
   if good && omega<bestomega
    best=(u,res);bestomega=omega;selected=record
   end
  catch ex
   ex isa InterruptException && rethrow()
   record["state"]="error";record["error"]=sprint(showerror,ex)
  end
 end
 if best===nothing
  # Same contract as single start: return the best finite endpoint, flagged
  # unconverged, instead of failing the run. Only fail if no start produced one.
  approximate===nothing && error("multistart: no starting gauge produced a finite endpoint; inspect initialization audit")
  @warn "multistart: no starting gauge reached g_tol=$g_tol; returning the lowest-Omega unconverged endpoint ($(approxrecord["initialization"]))"
  best=approximate;selected=approxrecord
 end
 for record in audit
  record["selected"]=record===selected
  record["selected_unconverged"]=record===selected && record["state"]!="converged"
 end
 best
end

"""Default single preserves historical behavior. Multistart filters unsafe
 overlaps and selects the lowest-spread gauge among strictly converged starts.
 If none converged it returns the lowest-spread finite endpoint, flagged
 `selected_unconverged` in the audit (as single start returns an unconverged
 endpoint); band errors never participate in selection.
Time limits apply to each backend attempt for each starting gauge.
"""
function optimize_U_on_stiefel_manifold(K::KPoints,U0::Vector{Matrix{ComplexF64}};
 init_gauge="single",gauge_seeds=[202611091,202611092,202611093],g_tol=1e-5,audit=Any[],backend="native",spread_form="standard",kwargs...)
 spread_functional.validate_spread_form(spread_form)
 init_gauge in ("single","multistart") || throw(ArgumentError("init_gauge must be single or multistart"))
 backend in ("native","wannierjl","auto") || throw(ArgumentError("mlwf_backend must be native, wannierjl, or auto"))
 init_gauge=="single" && return single_gauge_optimize(K,U0;g_tol=g_tol,audit=audit,backend=backend,spread_form=spread_form,kwargs...)
 select_gauge_start(K,gauge_starts(U0;seeds=gauge_seeds);g_tol=g_tol,audit=audit,spread_form=spread_form,
  optimizer=(u,a)->single_gauge_optimize(K,u;g_tol=g_tol,audit=a,backend=backend,spread_form=spread_form,kwargs...))
end
