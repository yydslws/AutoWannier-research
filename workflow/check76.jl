using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, TOML
const ROOT = dirname(@__DIR__)
for file in ("scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl",
             "scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl",
             "workflow/solver_inputs.jl")
    include(joinpath(ROOT,file))
end
const job = job_scdm_entanglement

include("inertia.jl")

d=solver_inputs(abspath(ARGS[1]))
ef=d.fermi_energy_eV
gaps=fill(Inf,8)
for i in 0:3,j in 0:3
    k=[i/4,j/4,0.]
    h,s=job.bloch_sparse(d.H,k),job.bloch_sparse(d.S,k)
    e=eigvals(Hermitian(Matrix(h)),Hermitian(Matrix(s)))
    n=occupied_below(h,s,ef)
    println("k=",k," inertia=",n," dense=",count(<(ef),e))
    @assert n==count(<(ef),e)
    for m in 1:8
        gaps[m]=min(gaps[m],e[153-m]-e[152-m],e[153+m]-e[152+m])
    end
end
println("gaps=",gaps," selected m=",argmax(gaps))
if argmax(gaps)==2
    @assert JSON.parsefile(joinpath(ARGS[1],"info.json"))["occupation"]/2==152
    # Auto-target must be requested explicitly; a model that fails acceptance exits 3.
    proc=run(ignorestatus(`$(joinpath(ROOT,"autowannier")) $(ARGS[1]) -o retry76/index-model --auto-target`))
    report=JSON.parsefile("retry76/index-model/report.json")
    @assert proc.exitcode==report["exit_code"] && proc.exitcode in (0,3)
    println("status=",report["status"]," quality=",report["quality"])
    @assert report["n_occ"]==152 && report["bands"]==[151,152,153,154]
    @assert maximum(abs.(report["min_gap_eV_m1_to_8"] .- gaps))<1e-6
end
