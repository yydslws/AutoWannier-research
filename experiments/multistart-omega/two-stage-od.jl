# Experiment-only off-diagonal spread; no solver method overrides.
function omega_od(K,U)
 nk=length(K);value=0.
 for i in eachindex(K),nb in K[i].neighbors
  N=U[i]'*nb.overlap*U[nb.k_index]
  for m in axes(N,1),n in axes(N,2)
   m==n || (value+=nb.weight*abs2(N[m,n])/nk)
  end
 end
 value
end
function gradient_od(K,U)
 nk=length(K);G=[zeros(ComplexF64,size(u)) for u in U]
 for i in eachindex(K),nb in K[i].neighbors
  j=nb.k_index;N=U[i]'*nb.overlap*U[j];off=copy(N)
  for n in axes(N,1);off[n,n]=0;end
  G[i].+=(2nb.weight/nk)*(nb.overlap*U[j]*off')
  G[j].+=(2nb.weight/nk)*(nb.overlap'*U[i]*off)
 end
 G
end
function project_norm(G,U)
 maximum(maximum(abs.(g-u*((u'*g+g'*u)/2))) for (g,u) in zip(G,U))
end
function optimize_od(K,U0,cfg)
 nk=length(U0);n,nw=size(U0[1]);unpack(x)=[Matrix(x[:,:,k]) for k in 1:nk]
 f(x)=omega_od(K,unpack(x))
 function g!(storage,x)
  G=gradient_od(K,unpack(x))
  for k in 1:nk;storage[:,:,k]=G[k];end
  storage
 end
 manifold=Optim.PowerManifold(Optim.Stiefel(),(n,nw),(nk,))
 options=Optim.Options(iterations=cfg["mlwf_iterations"],time_limit=200.,g_tol=cfg["mlwf_g_tol"],f_tol=0.,show_trace=true,show_every=100)
 result=Optim.optimize(f,g!,cat(U0...;dims=3),Optim.ConjugateGradient(manifold=manifold),options)
 unpack(Optim.minimizer(result)),result
end
function validate_od(K,U)
 rng=MersenneTwister(202611210);D=[randn(rng,ComplexF64,size(u)) for u in U];scale=sqrt(sum(sum(abs2,d) for d in D));D=[d/scale for d in D]
 G=gradient_od(K,U);analytic=real(sum(dot(g,d) for (g,d) in zip(G,D)))
 finite=Any[]
 for h in [1e-4,1e-5,1e-6]
  value=(omega_od(K,[u+h*d for (u,d) in zip(U,D)])-omega_od(K,[u-h*d for (u,d) in zip(U,D)]))/(2h)
  push!(finite,Dict("h"=>h,"derivative"=>value,"absolute_error"=>abs(value-analytic)))
 end
 minimum(x["absolute_error"] for x in finite)<1e-7 || error("OD gradient finite-difference failure")
 # Ω = Ω_I + Ω_OD + Ω_D for orthonormal square gauges in fixed subspace.
 nw=size(U[1],2);nk=length(K);means=[zeros(length(K[1].neighbors[1].b_vector)) for _ in 1:nw];phase2=0.
 for i in eachindex(K),nb in K[i].neighbors
  N=U[i]'*nb.overlap*U[nb.k_index]
  for n in 1:nw
   p=angle(N[n,n]);phase2+=nb.weight*p^2/nk;means[n].-=nb.weight*p*nb.b_vector/nk
  end
 end
 diagonal=phase2-sum(sum(abs2,r) for r in means)
 residual=spread_functional.get_Omega(K,U)-spread_functional.get_Omega_I(K,U)-omega_od(K,U)-diagonal
 abs(residual)<1e-8 || error("Spread decomposition failure")
 Dict("analytic_directional_derivative"=>analytic,"finite_differences"=>finite,"spread_decomposition_residual"=>residual,"Omega_I"=>spread_functional.get_Omega_I(K,U),"Omega_OD"=>omega_od(K,U),"Omega_D"=>diagonal)
end
