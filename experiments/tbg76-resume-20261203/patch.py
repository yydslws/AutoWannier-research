from pathlib import Path
p=Path("code/subspace_opt.jl")
s=p.read_text().replace('copyto!(M.retract_buffer, x)','copy(x)')
a=s.index('            F = try',s.index('function Optim.retract!(M::FrozenJointManifold'))
b=s.index('            Q .= F.U * F.Vt',a)+len('            Q .= F.U * F.Vt')
# Grassmann frames represent only the column space. Thin QR yields an orthonormal basis.
s=s[:a]+'''            factor = qr(Matrix(Q))
            polar = svd(Matrix(factor.R); alg=LinearAlgebra.QRIteration())
            thin = factor.Q * Matrix{ComplexF64}(I, size(Q,1), size(Q,2))
            Q .= thin * (polar.U * polar.Vt)
            norm(Q'*Q-I)<1e-8 || error("Invalid Grassmann retraction")'''+s[b:]
p.write_text(s)
p=Path("code/jobs/job_scdm_entanglement.jl")
s=p.read_text().replace(' if mlwf\n  isdefined(Main,:RunTiming)', ''' if haskey(config,"resume_pre_joint")
  chk=config["resume_pre_joint"]
  arr=h5read(joinpath(chk,"U_optimized.h5"),"U_optimized")
  U=[arr[:,:,k] for k in 1:nk]
  maximum(norm(u'*u-I) for u in U)<1e-8 || error("Invalid checkpoint")
  prev=JSON.parsefile(joinpath(chk,"disentangle-report.json"))
  st=prev["convergence_stages"]["pre_mlwf"]
  pre_mlwf_gradient=st["projected_gradient_inf"]; mlwf_seconds=st["seconds"]
  mlwf_iterations_actual=st["iterations"]; mlwf_stop_reason=st["stop_reason"]
 elseif mlwf
  isdefined(Main,:RunTiming)''')
p.write_text(s)
