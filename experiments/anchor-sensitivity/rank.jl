using LinearAlgebra,SparseArrays,JSON,HDF5,JLD,DelimitedFiles
const D=get(ENV,"AW_ANCHOR_WORKDIR","/home/public/dftcourse3/liwensheng/autowannier-data/anchor-sensitivity-dev-20261120");const ROOT=joinpath(D,"code")
for f in ["scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl","scdm_entanglement.jl","jobs/job_scdm_entanglement.jl"];include(joinpath(ROOT,f));end
reg=JSON.parsefile(joinpath(D,"registration.json"))
meta=reg["materials"]["ZrS2"];pre=meta["inputs"];cfg=meta["grids"]["16"]["B"]
H=load(joinpath(pre,"sparse_matrix.jld"),"H_R");S=load(joinpath(pre,"sparse_matrix.jld"),"S_R")
types=[parse.(Int,split(line)) for line in readlines(joinpath(pre,"orbital_types.dat"))];counts=[sum(2 .*t.+1) for t in types]
pos=scdm_utils.build_orbital_positions(readdlm(joinpath(pre,"site_positions.dat")),counts);B=readdlm(joinpath(pre,"rlat.dat"))
data=job_scdm_entanglement.prepare(cfg,H,S,B,pos,pre)
X=[scdm_entanglement.weighted_adjoint(data.C[k],scdm_entanglement.weights(data.E[k],cfg["scdm_entanglement"],cfg["scdm_mu"],cfg["scdm_sigma"]);basis="lowdin",overlap=data.S[k]) for k in eachindex(data.E)]
pool=cfg["scdm_column_pool"];best,rows=scdm_entanglement.select_columns([x[:,pool] for x in X],cfg["num_wann"];anchor="optimal")
sort!(rows,by=r->(-r["min_eigenvalue"],r["anchor_index"]))
for (i,r) in enumerate(rows)
 r["rank"]=i;r["columns"]=pool[r["columns"]];r["k"]=collect(data.ks[:,r["anchor_index"]])
end
open(joinpath(D,"ranking.json"),"w") do f;JSON.print(f,rows,2);end
println("Ranked ",length(rows)," anchors; best ",rows[1]);flush(stdout)
