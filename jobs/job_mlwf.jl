module job_mlwf

using LinearAlgebra
using SparseArrays
using DelimitedFiles
using HDF5
using JLD
using JSON
using Optim

using ..scdm_utils: default_dtype, check_matrix_identity, summarize_mlwf_constraints
using ..kmesh: constructmeshkpts, get_kpoints, precompute_S_k
using ..spread_functional: gen_initial_guess_U, get_Omega
using ..maximally_localized: optimize_U_on_stiefel_manifold, projected_gradient
import ..maximally_localized
include("../spinor_rules.jl")
using ..disentangle
include("../reference_transport.jl")
include("../methods/reference_io.jl")

function run(config, parsed_args, H_R, S_R, rlat, orbital_positions,
             site_norbits, norbits, spinful)
    init_gauge = get(config,"init_gauge","single")
    init_gauge in ("single","multistart") || throw(ArgumentError("init_gauge must be single or multistart"))
    eig_folder = parsed_args["scdm_dir"]
    num_band = config["num_band"]
    num_wann = config["num_wann"]
    use_MLWF = get(config, "use_MLWF", true)
    
    if isfile(joinpath(eig_folder, "all_k_egval_egvec.jld"))
        @info "Loading egvec from existing file"
        egval_vec = load(joinpath(eig_folder, "all_k_egval_egvec.jld"), "egval_vec")
        egvec_vec = load(joinpath(eig_folder, "all_k_egval_egvec.jld"), "egvec_vec")
        
        if size(egvec_vec[1], 2) > num_band
            @info "Truncating eigenspaces to num_band: $num_band"
            for ik in 1:length(egvec_vec)
                egval_vec[ik] = egval_vec[ik][1:num_band]
                egvec_vec[ik] = egvec_vec[ik][:, 1:num_band]
            end
        end
    else
        error("Eigenvectors not found, please diagonalize first")
    end
    
    nkmesh = convert(Array{Int64,1}, config["kmesh"])
    ks = constructmeshkpts(nkmesh)
    num_k = size(ks, 2)
    
    @time kpoints = get_kpoints(nkmesh, rlat, egvec_vec, S_R, orbital_positions;config=config,deeph_dir=parsed_args["deeph_dir"])
    rep_orbitals = readdlm(joinpath(parsed_args["scdm_dir"], "chosen_orbitals.dat"), Int64)
    
    @info "Generating initial U..."
    @time U_vec = gen_initial_guess_U(egval_vec, egvec_vec, config, rep_orbitals)
    if haskey(config,"mlwf_initial_ao_path")
        spinful || error("Spin lift requires SOC")
        w=h5read(config["mlwf_initial_ao_path"],"W_AO")
        ss=precompute_S_k(S_R,ks)
        U_vec=spinor_rules.lifted_gauge(egvec_vec,[Matrix(ss[k]) for k in 1:num_k],w,Int.(site_norbits).÷2)
    end
    Omega_init = get_Omega(kpoints,U_vec;spread_form=get(config,"spread_form","standard"))
    @info "Initial Omega: $Omega_init"
    
    backend_audit=Any[]
    if use_MLWF
        @info "Running MLWF optimization..."
        try
        U_vec, result = optimize_U_on_stiefel_manifold(kpoints, U_vec;maximally_localized.configuration(config)...,audit=backend_audit,reciprocal_lattice=rlat,kpoints=ks)
        finally
            open(f->JSON.print(f,backend_audit,2),joinpath(eig_folder,"mlwf-initialization-audit.json"),"w")
        end
        Omega_final = get_Omega(kpoints,U_vec;spread_form=get(config,"spread_form","standard"))
        @info "Final Omega: $Omega_final (reduced by $(Omega_init - Omega_final))"
    else
        @info "Skipping MLWF optimization (use_MLWF=false)"
    end
    
    if get(get(config,"methods",Dict()),"align_to_reference_gauge",false)
        reference,cross=reference_inputs(config,num_k)
        target=[egvec_vec[k]*U_vec[k] for k in 1:num_k]
        # align changes only the gauge within the computed subspace.
        for k in 1:num_k
            f=svd(reference[k]'*cross[k]*target[k]);U_vec[k]=U_vec[k]*(f.U*f.Vt)'
        end
    end
    mlwf_report=Dict("spread_form"=>get(config,"spread_form","standard"),"init_gauge"=>init_gauge,"mlwf_backend"=>maximally_localized.configuration(config).backend,"Omega"=>get_Omega(kpoints,U_vec;spread_form=get(config,"spread_form","standard")),"Omega_initial"=>Omega_init,"projected_gradient_inf"=>projected_gradient(kpoints,U_vec;spread_form=get(config,"spread_form","standard")),"within_10x"=>projected_gradient(kpoints,U_vec;spread_form=get(config,"spread_form","standard"))<=10get(config,"mlwf_g_tol",1e-5),"backend_attempts"=>backend_audit)
    open(f->JSON.print(f,mlwf_report,2),joinpath(eig_folder,"mlwf-report.json"),"w")

    S_k_dict = precompute_S_k(S_R, ks)
    check_k = unique(filter(k -> 1 <= k <= num_k, [1, div(num_k,2), num_k]))  # div(1,2)==0 on a Gamma-only mesh
    for ik in check_k
        S_k_dense = Matrix(S_k_dict[ik])
        C_k = egvec_vec[ik]
        U_k = U_vec[ik]
        W_k = C_k * U_k
        
        check_matrix_identity(C_k' * S_k_dense * C_k; name="C'SC k=$ik")
        check_matrix_identity(U_k' * U_k; name="U'U k=$ik")
        check_matrix_identity(W_k' * S_k_dense * W_k; name="W'SW k=$ik")
    end
    
    summarize_mlwf_constraints(egvec_vec, U_vec, ks, S_R, H_R; label="Final U")
    
    U_array = zeros(ComplexF64, num_band, num_wann, num_k)
    for ik in 1:num_k
        U_array[:, :, ik] = U_vec[ik]
    end
    h5open(joinpath(parsed_args["scdm_dir"], "U_optimized.h5"), "w") do file
        write(file, "U_optimized", U_array)
    end
    h5open(joinpath(parsed_args["scdm_dir"],"W_AO.h5"),"w") do file
        write(file,"W_AO",cat([egvec_vec[k]*U_vec[k] for k in 1:num_k]...;dims=3))
    end
    @info "U matrix saved"

    H_k_wann = Array{ComplexF64}(undef, num_wann, num_wann, num_k)
    S_k_wann = Array{ComplexF64}(undef, num_wann, num_wann, num_k)

    for ik in 1:num_k
        k_vec = ks[:, ik]
        H_k = spzeros(default_dtype, norbits, norbits)
        S_k = spzeros(default_dtype, norbits, norbits)
        for R in keys(H_R)
            H_k += H_R[R] * exp(im * 2π * dot(k_vec, R))
            S_k += S_R[R] * exp(im * 2π * dot(k_vec, R))
        end
        Wann = egvec_vec[ik] * U_vec[ik]
        H_k_wann[:, :, ik] = Wann' * H_k * Wann
        S_k_wann[:, :, ik] = Wann' * S_k * Wann
    end
    
    for ik in check_k
        Sk_wann = S_k_wann[:, :, ik]
        identity_err = norm(Sk_wann - I)
        eigvals_S = eigvals(Hermitian((Sk_wann + Sk_wann') / 2))
        min_eig, max_eig = minimum(eigvals_S), maximum(eigvals_S)
        hermitian_err = norm(Sk_wann - Sk_wann')
        
        @info "S_k_wann k=$ik: ||S-I||=$identity_err, eig=[$min_eig, $max_eig], Hermitian_err=$hermitian_err"
        if min_eig > 0
            @info "  ✓ 正定"
        else
            @warn "  ✗ 不正定！min_eig=$min_eig"
        end
        if identity_err < 0.1
            @info "  ✓ 接近单位矩阵"
        else
            @warn "  ✗ 偏离单位矩阵过大"
        end
    end
    
    h5open(joinpath(parsed_args["scdm_dir"], "H_k_wann.h5"), "w") do file
        write(file, "H_k_wann", H_k_wann)
    end
    h5open(joinpath(parsed_args["scdm_dir"], "S_k_wann.h5"), "w") do file
        write(file, "S_k_wann", S_k_wann)
    end
    @info "H_k_wann and S_k_wann saved"
end

end
