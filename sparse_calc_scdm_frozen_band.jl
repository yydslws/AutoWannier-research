include("baselines/dispatch.jl")
include("scdm_utils.jl")
include("kmesh.jl")
include("spread_functional.jl")
include("maximally_localized.jl")
include("selection_rules.jl")
include("jobs/job_anchor.jl")
include("jobs/job_find_valid_anchors.jl")
include("jobs/job_anchor_k.jl")
include("jobs/job_diag_all_k.jl")
include("jobs/job_mlwf.jl")
include("scdm_entanglement.jl")
include("subspace_opt.jl")
include("jobs/job_scdm_entanglement.jl")

using DelimitedFiles, LinearAlgebra, JSON
using HDF5
using SparseArrays
using JLD

using .scdm_utils
using .kmesh
using .spread_functional
using .maximally_localized
using .job_anchor
using .job_find_valid_anchors
using .job_anchor_k
using .job_diag_all_k
using .job_mlwf

isdefined(Main,:RunTiming) && Main.RunTiming.phase!("input_io_and_assembly")
parsed_args = scdm_utils.parse_commandline()

config = JSON.parsefile(parsed_args["config"])
calc_job = config["calc_job"]

if isfile(joinpath(parsed_args["deeph_dir"], "POSCAR")) && isfile(joinpath(parsed_args["deeph_dir"], "overlap.h5"))
    include("workflow/deeph_v1.jl")
    spinful, site_norbits, norbits, H_R, S_R, rlat, orbital_positions = deeph_v1_inputs(parsed_args["deeph_dir"])
else
if isfile(joinpath(parsed_args["deeph_dir"], "info.json"))
    spinful = JSON.parsefile(joinpath(parsed_args["deeph_dir"], "info.json"))["isspinful"]
else
    spinful = false
end

site_positions = readdlm(joinpath(parsed_args["deeph_dir"], "site_positions.dat"))
nsites = size(site_positions, 2)

orbital_types_f = open(joinpath(parsed_args["deeph_dir"], "orbital_types.dat"), "r")
site_norbits = zeros(nsites)
orbital_types = Vector{Vector{Int64}}()
for index_site in 1:nsites
    orbital_type = parse.(Int64, split(readline(orbital_types_f)))
    push!(orbital_types, orbital_type)
end
site_norbits = (x -> sum(x .* 2 .+ 1)).(orbital_types) * (1 + spinful)
norbits = sum(site_norbits)
site_norbits_cumsum = cumsum(site_norbits)

rlat = readdlm(joinpath(parsed_args["deeph_dir"], "rlat.dat"))

orbital_positions = scdm_utils.build_orbital_positions(site_positions, site_norbits)

if isfile(joinpath(parsed_args["deeph_dir"], "sparse_matrix.jld"))
    @info "Reading sparse matrix from $(parsed_args["deeph_dir"])/sparse_matrix.jld"
    H_R = load(joinpath(parsed_args["deeph_dir"], "sparse_matrix.jld"), "H_R")
    S_R = load(joinpath(parsed_args["deeph_dir"], "sparse_matrix.jld"), "S_R")
else
    @info "Reading H and S from h5 files and constructing sparse matrix"
    begin_time = time()
    hamiltonians_pred = scdm_utils._create_dict_h5(joinpath(parsed_args["deeph_dir"], "hamiltonians_pred.h5"))
    overlaps = scdm_utils._create_dict_h5(joinpath(parsed_args["deeph_dir"], "overlaps.h5"))
    println("Time for reading h5: ", time() - begin_time, "s")

    I_R = Dict{Vector{Int64}, Vector{Int64}}()
    J_R = Dict{Vector{Int64}, Vector{Int64}}()
    H_V_R = Dict{Vector{Int64}, Vector{scdm_utils.default_dtype}}()
    S_V_R = Dict{Vector{Int64}, Vector{scdm_utils.default_dtype}}()

    @info "Constructing sparse matrix in COO format"
    begin_time = time()
    for key in collect(keys(hamiltonians_pred))
        hamiltonian_pred = hamiltonians_pred[key]
        if key in keys(overlaps)
            overlap = overlaps[key]
        else
            overlap = zero(hamiltonian_pred)
        end
        if spinful
            overlap = vcat(hcat(overlap, zeros(size(overlap))), hcat(zeros(size(overlap)), overlap))
        end
        R = key[1:3]
        atom_i = key[4]
        atom_j = key[5]

        @assert (site_norbits[atom_i], site_norbits[atom_j]) == size(hamiltonian_pred)
        @assert (site_norbits[atom_i], site_norbits[atom_j]) == size(overlap)
        if !(R in keys(I_R))
            I_R[R] = Vector{Int64}()
            J_R[R] = Vector{Int64}()
            H_V_R[R] = Vector{scdm_utils.default_dtype}()
            S_V_R[R] = Vector{scdm_utils.default_dtype}()
        end
        for block_matrix_i in 1:site_norbits[atom_i]
            for block_matrix_j in 1:site_norbits[atom_j]
                coo_i = site_norbits_cumsum[atom_i] - site_norbits[atom_i] + block_matrix_i
                coo_j = site_norbits_cumsum[atom_j] - site_norbits[atom_j] + block_matrix_j
                push!(I_R[R], coo_i)
                push!(J_R[R], coo_j)
                push!(H_V_R[R], hamiltonian_pred[block_matrix_i, block_matrix_j])
                push!(S_V_R[R], overlap[block_matrix_i, block_matrix_j])
            end
        end
    end
    println("Time for constructing COO: ", time() - begin_time, "s")

    @info "Converting sparse matrix to CSC format"
    begin_time = time()
    H_R = Dict{Vector{Int64}, SparseMatrixCSC{scdm_utils.default_dtype, Int64}}()
    S_R = Dict{Vector{Int64}, SparseMatrixCSC{scdm_utils.default_dtype, Int64}}()

    for R in keys(I_R)
        H_R[R] = sparse(I_R[R], J_R[R], H_V_R[R], norbits, norbits)
        S_R[R] = sparse(I_R[R], J_R[R], S_V_R[R], norbits, norbits)
    end
    println("Time for converting to CSC: ", time() - begin_time, "s")

    save(joinpath(parsed_args["deeph_dir"], "sparse_matrix.jld"), "H_R", H_R, "S_R", S_R)
end

end

@info "Running calc_job: $calc_job"

if calc_job == "scdm_entanglement"
    isdefined(Main,:RunTiming) && Main.RunTiming.phase!("preparation")
    job_scdm_entanglement.run(config, parsed_args, H_R, S_R, rlat, orbital_positions,site_norbits,norbits,spinful)
elseif calc_job == "anchor"
    job_anchor.run(config, parsed_args, H_R, S_R, rlat, orbital_positions,
                   site_norbits, norbits, spinful)
elseif calc_job == "find_valid_anchors"
    job_find_valid_anchors.run(config, parsed_args, H_R, S_R, rlat, orbital_positions,
                               site_norbits, norbits, spinful)
elseif calc_job == "anchor-k"
    job_anchor_k.run(config, parsed_args, H_R, S_R, rlat, orbital_positions,
                     site_norbits, norbits, spinful)
elseif calc_job == "diag_all_k"
    job_diag_all_k.run(config, parsed_args, H_R, S_R, rlat, orbital_positions,
                       site_norbits, norbits, spinful)
elseif calc_job == "mlwf"
    job_mlwf.run(config, parsed_args, H_R, S_R, rlat, orbital_positions,
                 site_norbits, norbits, spinful)
else
    error("Unknown calc_job: $calc_job")
end

@info "Job $calc_job completed successfully"
