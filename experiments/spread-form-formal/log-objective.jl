# Experiment-only alternative discretization; no solver functions are replaced.
function omega_log(K,U)
 nk=length(K);nw=size(U[1],2);total=0.;means=[zeros(length(K[1].neighbors[1].b_vector)) for _ in 1:nw]
 for i in eachindex(K),nb in K[i].neighbors
  N=U[i]'*nb.overlap*U[nb.k_index]
  for n in 1:nw
   d=N[n,n];p=angle(d);total+=nb.weight*(-log(abs2(d))+p^2)/nk
   means[n].-=nb.weight*p*nb.b_vector/nk
  end
 end
 total-sum(sum(abs2,r) for r in means)
end
function gradient_log(K,U)
 nk=length(K);nw=size(U[1],2);G=[zeros(ComplexF64,size(u)) for u in U];means=[zeros(length(K[1].neighbors[1].b_vector)) for _ in 1:nw]
 for i in eachindex(K),nb in K[i].neighbors
  N=U[i]'*nb.overlap*U[nb.k_index]
  for n in 1:nw;means[n].-=nb.weight*angle(N[n,n])*nb.b_vector/nk;end
 end
 for i in eachindex(K),nb in K[i].neighbors
  j=nb.k_index;N=U[i]'*nb.overlap*U[j];MU=nb.overlap*U[j];MdU=nb.overlap'*U[i]
  for n in 1:nw
   d=N[n,n];coeff=-nb.weight*(1+im*(angle(d)+dot(means[n],nb.b_vector)))/d
   G[i][:,n].+=coeff*MU[:,n]*(2/nk);G[j][:,n].+=conj(coeff)*MdU[:,n]*(2/nk)
  end
 end
 G
end
project_norm(G,U)=maximum(maximum(abs.(g-u*((u'*g+g'*u)/2))) for (g,u) in zip(G,U))
function optimize_log(K,U0,cfg)
 nk=length(U0);n,nw=size(U0[1]);unpack(x)=[Matrix(x[:,:,k]) for k in 1:nk]
 f(x)=omega_log(K,unpack(x))
 function g!(storage,x)
  G=gradient_log(K,unpack(x))
  for k in 1:nk;storage[:,:,k]=G[k];end
  storage
 end
 manifold=Optim.PowerManifold(Optim.Stiefel(),(n,nw),(nk,))
 options=Optim.Options(iterations=cfg["mlwf_iterations"],time_limit=Float64(cfg["mlwf_seconds"]),g_tol=cfg["mlwf_g_tol"],f_tol=0.,show_trace=true,show_every=100)
 result=Optim.optimize(f,g!,cat(U0...;dims=3),Optim.ConjugateGradient(manifold=manifold),options)
 unpack(Optim.minimizer(result)),result
end
function validate_log(K,U)
 rng=MersenneTwister(202611211);D=[randn(rng,ComplexF64,size(u)) for u in U];scale=sqrt(sum(sum(abs2,d) for d in D));D=[d/scale for d in D]
 G=gradient_log(K,U);analytic=real(sum(dot(g,d) for (g,d) in zip(G,D)));finite=Any[]
 for h in [1e-4,1e-5,1e-6]
  value=(omega_log(K,[u+h*d for (u,d) in zip(U,D)])-omega_log(K,[u-h*d for (u,d) in zip(U,D)]))/(2h)
  push!(finite,Dict("h"=>h,"derivative"=>value,"absolute_error"=>abs(value-analytic)))
 end
 minimum(x["absolute_error"] for x in finite)<1e-7 || error("Log gradient finite-difference failure")
 # Verify objective replacement against original expression link by link.
 correction=sum(nb.weight*sum(-log(abs2(d))-(1-abs2(d)) for d in diag(U[i]'*nb.overlap*U[nb.k_index]))/length(K) for i in eachindex(K) for nb in K[i].neighbors)
 residual=omega_log(K,U)-spread_functional.get_Omega(K,U)-correction
 abs(residual)<1e-8 || error("Log objective replacement failure")
 Dict("analytic_directional_derivative"=>analytic,"finite_differences"=>finite,"objective_replacement_residual"=>residual)
end
