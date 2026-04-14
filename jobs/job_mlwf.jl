module job_mlwf

using LinearAlgebra
using SparseArrays
using DelimitedFiles
using HDF5
using JLD

using ..scdm_utils: default_dtype, check_matrix_identity, summarize_mlwf_constraints
using ..kmesh: constructmeshkpts, get_kpoints, precompute_S_k
using ..spread_functional: gen_initial_guess_U, get_Omega
using ..maximally_localized: optimize_U_on_stiefel_manifold

function run(config, parsed_args, H_R, S_R, rlat, orbital_positions,
             site_norbits, norbits, spinful)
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
    
    @time kpoints = get_kpoints(nkmesh, rlat, egvec_vec, S_R, orbital_positions)
    rep_orbitals = readdlm(joinpath(parsed_args["scdm_dir"], "chosen_orbitals.dat"), Int64)
    
    @info "Generating initial U..."
    @time U_vec = gen_initial_guess_U(egval_vec, egvec_vec, config, rep_orbitals)
    Omega_init = get_Omega(kpoints, U_vec)
    @info "Initial Omega: $Omega_init"
    
    if use_MLWF
        @info "Running MLWF optimization..."
        U_vec, result = optimize_U_on_stiefel_manifold(kpoints, U_vec)
        Omega_final = get_Omega(kpoints, U_vec)
        @info "Final Omega: $Omega_final (reduced by $(Omega_init - Omega_final))"
    else
        @info "Skipping MLWF optimization (use_MLWF=false)"
    end
    
    S_k_dict = precompute_S_k(S_R, ks)
    for ik in filter(k -> k <= num_k, [1, div(num_k,2), num_k])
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
    
    for ik in [1, div(num_k,2), num_k]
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
