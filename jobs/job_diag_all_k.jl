module job_diag_all_k

using LinearAlgebra
using SparseArrays
using Pardiso
using Arpack
using DelimitedFiles
using LinearMaps
using JLD
using Base.Threads

using ..scdm_utils: construct_linear_map, default_dtype
using ..kmesh: constructmeshkpts

function run(config, parsed_args, H_R, S_R, rlat, orbital_positions,
             site_norbits, norbits, spinful)
    fermi_level = config["fermi_level"]
    max_iter = config["max_iter"]
    num_band = config["num_band"]
    num_wann = config["num_wann"]
    Emin = config["Emin"]
    Emax = config["Emax"]
    
    energy_center = fermi_level + (Emax + Emin) / 2
    @info "Diagonalizing $num_band bands closest to energy center: $energy_center eV"
    
    mkpath(parsed_args["scdm_dir"])
    
    nkmesh = convert(Array{Int64,1}, config["kmesh"])
    ks = constructmeshkpts(nkmesh)
    nks = size(ks, 2)
    
    @info "Using thread-parallel mode with thread lock for thread safety"
    @info "Total k-points: $nks"
    
    egval_vec = Vector{Vector{Float64}}(undef, nks)
    egvec_vec = Vector{Matrix{ComplexF64}}(undef, nks)
    
    progress_counter = Threads.Atomic{Int}(0)
    progress_lock = ReentrantLock()
    diag_lock = ReentrantLock()
    
    Threads.@threads for ik = 1:nks
        kx, ky, kz = ks[:, ik]
        
        H_k = spzeros(default_dtype, norbits, norbits)
        S_k = spzeros(default_dtype, norbits, norbits)
        for R in keys(H_R)
            H_k += H_R[R] * exp(im * 2π * dot([kx, ky, kz], R))
            S_k += S_R[R] * exp(im * 2π * dot([kx, ky, kz], R))
        end
        
        local egval, egvec_ortho
        lock(diag_lock) do
            lm, ps = construct_linear_map(H_k - energy_center * S_k, S_k)
            egval_inv, X = eigs(lm, nev=num_band, which=:LM, ritzvec=true, maxiter=max_iter)
            set_phase!(ps, Pardiso.RELEASE_ALL)
            pardiso(ps)
            egval = real(1 ./ egval_inv) .+ energy_center
            egvec = X
            # sort by energy so that egval[i] labels column i
            order = sortperm(egval); egval = egval[order]; egvec = egvec[:, order]
            
            S_k_dense = Matrix(S_k)
            
            M = egvec' * S_k_dense * egvec
            M_herm = Hermitian((M + M') / 2)
            F = eigen(M_herm)
            
            valid_idx = findall(x -> x > 1e-10, F.values)
            V_valid = F.vectors[:, valid_idx]
            D_inv_sqrt = Diagonal(1.0 ./ sqrt.(F.values[valid_idx]))
            egvec_ortho = egvec * V_valid * D_inv_sqrt * V_valid'  # symmetric factor keeps column order
            
            for ivec in 1:size(egvec_ortho, 2)
                if abs(egvec_ortho[1, ivec]) > 1e-10
                    phase_factor = egvec_ortho[1, ivec] / abs(egvec_ortho[1, ivec])
                    egvec_ortho[:, ivec] /= phase_factor
                end
            end
        end
        
        egval_vec[ik] = egval
        egvec_vec[ik] = egvec_ortho
        
        current_progress = Threads.atomic_add!(progress_counter, 1)
        
        if current_progress % max(1, nks ÷ 20) == 0 || current_progress == nks
            lock(progress_lock) do
                @info "Progress: $current_progress/$nks ($(round(current_progress/nks*100, digits=1))%)"
            end
        end
    end
    
    save(joinpath(parsed_args["scdm_dir"], "all_k_egval_egvec.jld"), "egval_vec", egval_vec, "egvec_vec", egvec_vec)
    @info "Results saved to $(joinpath(parsed_args["scdm_dir"], "all_k_egval_egvec.jld"))"
end

end
