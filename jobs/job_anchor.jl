module job_anchor
using ..spread_functional: centered_window

using LinearAlgebra
using SparseArrays
using Pardiso
using Arpack
using DelimitedFiles
using SpecialFunctions
using JLD

using ..scdm_utils: construct_linear_map, default_dtype
using ..kmesh: constructmeshkpts

function run(config, parsed_args, H_R, S_R, rlat, orbital_positions,
             site_norbits, norbits, spinful)
    fermi_level = config["fermi_level"]
    max_iter = config["max_iter"]
    num_band = config["num_band"]
    num_wann = config["num_wann"]
    
    smearing_mode = get(config, "smearing_mode", "Gaussian")
    @info "Using smearing: $smearing_mode"
    
    if smearing_mode == "Gaussian"
        smearing = config["smearing"]
    elseif smearing_mode == "double_erfc"
        smearing = config["smearing"]
        Emax = config["Emax"]
        Emin = config["Emin"]
        fermi_level, Emin, Emax = centered_window(fermi_level, Emin, Emax)
    end
    @info "Using fermi_level: $fermi_level"
    
    if "anchor_point" in keys(config)
        anchor_point = config["anchor_point"]
        kx, ky, kz = anchor_point[1], anchor_point[2], anchor_point[3]
    else
        kx, ky, kz = 0.0, 0.0, 0.0
    end
    @info "Anchor point: $kx $ky $kz"
    
    nkmesh = convert(Array{Int64,1}, config["kmesh"])
    ks = constructmeshkpts(nkmesh)
    nks = size(ks, 2)
    
    H_k = spzeros(default_dtype, norbits, norbits)
    S_k = spzeros(default_dtype, norbits, norbits)
    for R in keys(H_R)
        H_k += H_R[R] * exp(im * 2π * ([kx, ky, kz] ⋅ R))
        S_k += S_R[R] * exp(im * 2π * ([kx, ky, kz] ⋅ R))
    end

    lm, ps = construct_linear_map(H_k - fermi_level * S_k, S_k)
    egval_inv, X = eigs(lm, nev=num_band, which=:LM, ritzvec=true, maxiter=max_iter)
    set_phase!(ps, Pardiso.RELEASE_ALL)
    pardiso(ps)
    egval = real(1 ./ egval_inv) .+ fermi_level
    egvec = X
    # sort by energy so that egval[i] labels column i
    order = sortperm(egval); egval = egval[order]; egvec = egvec[:, order]
    
    S_k_dense = Matrix(S_k)
    M = egvec' * S_k_dense * egvec
    M_herm = Hermitian((M + M') / 2)
    F = eigen(M_herm)
    
    valid_idx = findall(x -> x > 1e-10, F.values)
    if length(valid_idx) < num_band
        @warn "Only $(length(valid_idx)) eigenvectors have stable S-overlap at anchor point"
    end
    
    V_valid = F.vectors[:, valid_idx]
    D_inv_sqrt = Diagonal(1.0 ./ sqrt.(F.values[valid_idx]))
    egvec_ortho = egvec * V_valid * D_inv_sqrt * V_valid'  # symmetric factor keeps column order
    
    for ivec in 1:size(egvec_ortho, 2)
        if abs(egvec_ortho[1, ivec]) > 1e-10
            phase_factor = egvec_ortho[1, ivec] / abs(egvec_ortho[1, ivec])
            egvec_ortho[:, ivec] /= phase_factor
        end
    end
    
    M_check = egvec_ortho' * S_k_dense * egvec_ortho
    ortho_err = norm(M_check - I(size(M_check, 1)))
    if ortho_err > 1e-8
        @warn "S-orthogonality check failed: ||C'SC - I|| = $ortho_err"
    end
    
    egval_valid = egval  # columns are no longer permuted
    
    for ivec in 1:size(egvec_ortho, 2)
        if smearing_mode == "Gaussian"
            weight_factor = exp(-((egval_valid[ivec] - fermi_level) / smearing)^2)
        elseif smearing_mode == "double_erfc"
            weight_factor = 1
            if egval_valid[ivec] - fermi_level < Emin
                weight_factor = 1 - erf((Emin - egval_valid[ivec] + fermi_level) / smearing)
            end
            if egval_valid[ivec] - fermi_level > Emax
                weight_factor = 1 - erf((egval_valid[ivec] - fermi_level - Emax) / smearing)
            end
        end
        egvec_ortho[:, ivec] *= weight_factor
    end

    piv_qr = qr(egvec_ortho', Val(true))
    
    open(joinpath(parsed_args["scdm_dir"], "q.dat"), "w") do f
        writedlm(f, Matrix(piv_qr.Q))
    end
    open(joinpath(parsed_args["scdm_dir"], "r_diag.dat"), "w") do f
        writedlm(f, diag(piv_qr.R))
    end
    open(joinpath(parsed_args["scdm_dir"], "p.dat"), "w") do f
        writedlm(f, piv_qr.p)
    end
    
    rep_orbitals = piv_qr.jpvt[1:num_wann]
    open(joinpath(parsed_args["scdm_dir"], "chosen_orbitals.dat"), "w") do f
        writedlm(f, rep_orbitals)
    end
    open(joinpath(parsed_args["scdm_dir"], "egval.dat"), "w") do f
        writedlm(f, egval_valid)
    end
    
    @info "Anchor calculation completed"
end

end
