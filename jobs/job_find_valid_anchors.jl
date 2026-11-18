module job_find_valid_anchors
using ..spread_functional: centered_window

using LinearAlgebra
using DelimitedFiles
using SpecialFunctions
using JLD
using JSON
using ..selection_rules: select_candidate
using ..spread_functional: gen_initial_guess_U,get_Omega
using ..kmesh: get_kpoints

using ..kmesh: constructmeshkpts

function run(config, parsed_args, H_R, S_R, rlat, orbital_positions,
             site_norbits, norbits, spinful)
    fermi_level = config["fermi_level"]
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
    
    nkmesh_full = convert(Vector{Int}, config["kmesh"])
    ks_full = constructmeshkpts(nkmesh_full)
    nks_full = size(ks_full, 2)
    
    @info "Searching all $nks_full k-points as anchor candidates..."
    
    egval_vec = load(joinpath(parsed_args["scdm_dir"], "all_k_egval_egvec.jld"), "egval_vec")
    egvec_vec_orig = load(joinpath(parsed_args["scdm_dir"], "all_k_egval_egvec.jld"), "egvec_vec")
    
    if size(egvec_vec_orig[1], 2) > num_band
        @info "Truncating eigenspaces to num_band: $num_band"
        for ik in 1:length(egvec_vec_orig)
            egval_vec[ik] = egval_vec[ik][1:num_band]
            egvec_vec_orig[ik] = egvec_vec_orig[ik][:, 1:num_band]
        end
    end
    
    valid_anchors = Int[]
    valid_orbitals_dict = Dict{Int, Vector{Int}}()
    valid_min_eigs = Float64[]
    
    all_min_eigs = Float64[]
    all_orbitals_dict = Dict{Int, Vector{Int}}()
    
    for (i_anchor, ik_anchor) in enumerate(1:nks_full)
        k_frac_anchor = ks_full[:, ik_anchor]
        
        egvec_anchor = copy(egvec_vec_orig[ik_anchor])
        egval_anchor = egval_vec[ik_anchor]
        
        for i_band in 1:num_band
            if smearing_mode == "Gaussian"
                weight_factor = exp(-((egval_anchor[i_band] - fermi_level) / smearing)^2)
            elseif smearing_mode == "double_erfc"
                weight_factor = 1.0
                if egval_anchor[i_band] - fermi_level < Emin
                    weight_factor = erfc((Emin - egval_anchor[i_band] + fermi_level) / smearing)
                end
                if egval_anchor[i_band] - fermi_level > Emax
                    weight_factor = erfc((egval_anchor[i_band] - fermi_level - Emax) / smearing)
                end
            end
            egvec_anchor[:, i_band] *= weight_factor
        end
        
        piv_qr = qr(egvec_anchor', Val(true))
        rep_orbitals = piv_qr.jpvt[1:num_wann]
        
        all_valid = true
        min_eig_global = Inf
        
        for ik in 1:nks_full
            egvec_k = copy(egvec_vec_orig[ik])
            egval_k = egval_vec[ik]
            
            for i_band in 1:num_band
                if smearing_mode == "Gaussian"
                    weight_factor = exp(-((egval_k[i_band] - fermi_level) / smearing)^2)
                elseif smearing_mode == "double_erfc"
                    weight_factor = 1.0
                    if egval_k[i_band] - fermi_level < Emin
                        weight_factor = erfc((Emin - egval_k[i_band] + fermi_level) / smearing)
                    end
                    if egval_k[i_band] - fermi_level > Emax
                        weight_factor = erfc((egval_k[i_band] - fermi_level - Emax) / smearing)
                    end
                end
                egvec_k[:, i_band] *= weight_factor
            end
            
            Ksi = zeros(ComplexF64, num_band, num_wann)
            Ksi[:, 1:num_wann] = egvec_k'[:, rep_orbitals]
            KsiKsi = Hermitian(Ksi' * Ksi)
            min_eig = minimum(eigvals(KsiKsi))
            
            min_eig_global = min(min_eig_global, min_eig)
            
            if min_eig <= 1e-10
                all_valid = false
            end
        end
        
        push!(all_min_eigs, min_eig_global)
        all_orbitals_dict[ik_anchor] = rep_orbitals
        
        if all_valid
            push!(valid_anchors, ik_anchor)
            valid_orbitals_dict[ik_anchor] = rep_orbitals
            push!(valid_min_eigs, min_eig_global)
            @info "VALID: k=$ik_anchor, k_frac=$(round.(k_frac_anchor, digits=4)), min_eig=$min_eig_global"
        end
    end
    
    rule=get(config,"selection_rule","min_eig")
    candidates=[Dict("anchor_index"=>i,"columns"=>all_orbitals_dict[i],"min_eigenvalue"=>all_min_eigs[i]) for i in 1:nks_full]
    scorer=nothing
    if rule=="c2"
        K=get_kpoints(nkmesh_full,rlat,egvec_vec_orig,S_R,orbital_positions;config=config,deeph_dir=parsed_args["deeph_dir"])
        scorer=r->begin
            U=gen_initial_guess_U(egval_vec,egvec_vec_orig,config,reshape(r["columns"],:,1))
            diagonal=minimum(minimum(abs.(diag(U[i]'*nb.overlap*U[nb.k_index]))) for i in eachindex(K) for nb in K[i].neighbors)
            (get_Omega(K,U),diagonal)
        end
    end
    chosen,candidate_audit=select_candidate(candidates,rule;scorer=scorer)
    best_k_index=chosen["anchor_index"];best_k_frac=ks_full[:,best_k_index]
    best_min_eig=chosen["min_eigenvalue"];best_orbitals=chosen["columns"]
    open(f->JSON.print(f,Dict("selection_rule"=>rule,"selected"=>chosen,"candidates"=>candidate_audit,"anchor_point"=>best_k_frac),2),joinpath(parsed_args["scdm_dir"],"selection.json"),"w")
    @info "Best anchor ($rule): k=$best_k_index, k_frac=$(round.(best_k_frac, digits=4)), min_eig=$best_min_eig"
    
    open(joinpath(parsed_args["scdm_dir"], "best_anchor.dat"), "w") do f
        println(f, "# best anchor: selection_rule=$rule; details in selection.json")
        println(f, "# k_index  kx  ky  kz  min_eigenvalue")
        println(f, best_k_index, "  ", best_k_frac[1], "  ", best_k_frac[2], "  ", best_k_frac[3], "  ", best_min_eig)
    end
    
    open(joinpath(parsed_args["scdm_dir"], "valid_anchors_summary.dat"), "w") do f
        println(f, "# valid_k_index  kx  ky  kz  min_eigenvalue")
        for i in 1:length(valid_anchors)
            ik = valid_anchors[i]
            k_frac = ks_full[:, ik]
            println(f, ik, "  ", k_frac[1], "  ", k_frac[2], "  ", k_frac[3], "  ", valid_min_eigs[i])
        end
    end
    
    @info "Found $(length(valid_anchors)) valid anchors out of $nks_full candidates"
    @info "Best anchor saved to $(joinpath(parsed_args["scdm_dir"], "best_anchor.dat"))"
end

end
