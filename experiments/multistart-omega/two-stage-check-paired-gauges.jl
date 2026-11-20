using LinearAlgebra,Random,HDF5,JSON
D=@__DIR__;source=joinpath(dirname(D),"multistart-omega-dev-20261120");reg=JSON.parsefile(joinpath(source,"registration.json"));rows=Any[]
for material in ["ZrS2","GaS"],seed in [0;reg["seeds"]]
 nw=reg["materials"][material]["grids"]["16"]["B"]["num_wann"]
 if seed==0;Q=Matrix{ComplexF64}(I,nw,nw)
 else
  # Exact expression from the unchanged original job_scdm_entanglement.run.
  f=svd(randn(MersenneTwister(seed),ComplexF64,nw,nw));Q=f.U*f.Vt
 end
 name=seed==0 ? "direct" : "global-"*string(seed);stored=h5read(joinpath(D,"runs",material,name,"initial-gauge.h5"),"Q");err=norm(Q-stored);err<1e-14 || error("Paired gauge mismatch")
 push!(rows,Dict("material"=>material,"seed"=>seed,"gauge_fro_error"=>err))
end
open(f->JSON.print(f,rows,2),joinpath(D,"paired-gauge-check.json"),"w")
