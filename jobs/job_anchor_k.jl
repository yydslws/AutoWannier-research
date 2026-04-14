module job_anchor_k

using LinearAlgebra
using SparseArrays
using Pardiso
using Arpack
using DelimitedFiles
using SpecialFunctions
using LinearMaps

using ..scdm_utils: construct_linear_map, default_dtype, lowdin_half, build_coarse_k_indices
using ..scdm_utils: build_Psi_local, choose_reference_cell_anchors

function run(config, parsed_args, H_R, S_R, rlat, orbital_positions,
             site_norbits, norbits, spinful)
    fermi_level = config["fermi_level"]
    max_iter = config["max_iter"]
    num_band = config["num_band"]
    num_wann = config["num_wann"]
    
    if !("local_supercell" in keys(config))
        error("anchor-k mode requires 'local_supercell' in config")
    end
    local_supercell = convert(Vector{Int}, config["local_supercell"])
    
    smearing_mode = get(config, "smearing_mode", "Gaussian")
    @info "Using smearing: $smearing_mode"
    
    if smearing_mode == "Gaussian"
        smearing = config["smearing"]
    elseif smearing_mode == "double_erfc"
        smearing = config["smearing"]
        Emax = config["Emax"]
        Emin = config["Emin"]
        fermi_level = fermi_level + (Emax + Emin) / 2
        Emax = (Emax - Emin) / 2
        Emin = -(Emax - Emin) / 2
    end
    @info "Using fermi_level: $fermi_level"
    
    nkmesh = convert(Vector{Int}, config["kmesh"])
    
    if !all(nkmesh .% local_supercell .== 0)
        error("local_supercell $local_supercell must divide kmesh $nkmesh evenly")
    end
    
    coarse_indices, coarse_kfrac, stride, Nl = build_coarse_k_indices(nkmesh, local_supercell)
    @info "local_supercell: $local_supercell, Nl = $Nl"
    @info "stride: $stride"
    @info "Number of coarse k points: $(length(coarse_kfrac))"
    
    Ct_list = Vector{Matrix{ComplexF64}}()
    S_k_list = Vector{AbstractMatrix{ComplexF64}}()
    
    for (ik, kfrac) in enumerate(coarse_kfrac)
        kx, ky, kz = kfrac
        @info "Processing coarse k point $ik/$Nl: k = [$kx, $ky, $kz]"
        
        H_k = spzeros(default_dtype, norbits, norbits)
        S_k = spzeros(default_dtype, norbits, norbits)
        for R in keys(H_R)
            H_k += H_R[R] * exp(im * 2π * dot([kx, ky, kz], R))
            S_k += S_R[R] * exp(im * 2π * dot([kx, ky, kz], R))
        end
        
        lm, ps = construct_linear_map(H_k - fermi_level * S_k, S_k)
        egval_inv, X = eigs(lm, nev=num_band, which=:LM, ritzvec=true, maxiter=max_iter)
        set_phase!(ps, Pardiso.RELEASE_ALL)
        pardiso(ps)
        egval = real(1 ./ egval_inv) .+ fermi_level
        egvec = X
        
        for ivec in 1:num_band
            normalization_factor = egvec[:, ivec]' * S_k * egvec[:, ivec]
            egvec[:, ivec] /= sqrt(real(normalization_factor))
            phase_factor = egvec[1, ivec] / abs(egvec[1, ivec])
            egvec[:, ivec] /= phase_factor
        end
        
        S_k_dense = Matrix(S_k)
        overlap = egvec' * S_k_dense * egvec
        overlap_herm = Hermitian((overlap + overlap') / 2)
        overlap_sqrt_inv = inv(sqrt(overlap_herm))
        egvec = egvec * overlap_sqrt_inv
        
        for ivec in 1:num_band
            if smearing_mode == "Gaussian"
                weight_factor = exp(-((egval[ivec] - fermi_level) / smearing)^2)
            elseif smearing_mode == "double_erfc"
                weight_factor = 1.0
                if egval[ivec] - fermi_level < Emin
                    weight_factor = 1 - erf((Emin - egval[ivec] + fermi_level) / smearing)
                end
                if egval[ivec] - fermi_level > Emax
                    weight_factor = 1 - erf((egval[ivec] - fermi_level - Emax) / smearing)
                end
            end
            egvec[:, ivec] *= weight_factor
        end
        
        Ck = egvec[:, 1:num_wann]
        
        S_half = lowdin_half(S_k)
        Ct_k = S_half * Ck
        push!(Ct_list, Ct_k)
        push!(S_k_list, S_k)
    end
    
    @info "Building Psi_local matrix..."
    Psi_l = build_Psi_local(Ct_list, coarse_kfrac, local_supercell, norbits, num_wann)
    @info "Psi_l size: $(size(Psi_l))"
    
    @info "Performing pivoted QR on Psi_l'..."
    piv_qr = qr(Psi_l', Val(true))
    
    anchor_orbs, anchors_local, ref_cell = choose_reference_cell_anchors(
        piv_qr.jpvt, norbits, num_wann, local_supercell; ref_mode="center"
    )
    
    @info "Reference cell: $ref_cell"
    @info "Anchor orbitals (in reference cell): $anchor_orbs"
    
    open(joinpath(parsed_args["scdm_dir"], "chosen_orbitals.dat"), "w") do f
        writedlm(f, anchor_orbs)
    end
    
    open(joinpath(parsed_args["scdm_dir"], "local_supercell_info.dat"), "w") do f
        println(f, "# local_supercell anchor-k results")
        println(f, "# local_supercell: ", local_supercell)
        println(f, "# kmesh: ", nkmesh)
        println(f, "# Nl: ", Nl)
        println(f, "# stride: ", stride)
        println(f, "# reference_cell: ", ref_cell)
        println(f, "# anchor_orbitals: ", anchor_orbs)
    end
    
    open(joinpath(parsed_args["scdm_dir"], "local_supercell_pivots.dat"), "w") do f
        writedlm(f, piv_qr.jpvt)
    end
    
    open(joinpath(parsed_args["scdm_dir"], "local_supercell_ref_cell.dat"), "w") do f
        writedlm(f, [ref_cell])
    end
    
    @info "anchor-k completed. Results saved to $(parsed_args["scdm_dir"])"
end

end
