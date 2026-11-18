module spread_functional

using LinearAlgebra
using SparseArrays
using SpecialFunctions

using ..kmesh:KPoints

export gen_initial_guess_U, get_Omega, get_d_Omega_matrix

function get_Omega(kpoints::KPoints, U_vec::Vector{Matrix{ComplexF64}})
    num_k = length(kpoints)
    num_wann = size(U_vec[1], 2)

    r_square_mean = 0.0
    dim = length(kpoints[1].neighbors[1].b_vector)
    r_mean = [zeros(Float64, dim) for _ in 1:num_wann]

    for ik in 1:num_k
        for j in 1:kpoints[ik].n_neighbors
            k_i = kpoints[ik].neighbors[j].k_index
            b_vector = kpoints[ik].neighbors[j].b_vector
            weight = kpoints[ik].neighbors[j].weight
            M = kpoints[ik].neighbors[j].overlap

            N = U_vec[ik]' * M * U_vec[k_i]

            diag_N = diag(N)
            min_diag = minimum(abs.(diag_N))
            if min_diag < 1e-6
                @warn "Small diagonal element in N: ik=$ik, neighbor=$j, k_i=$k_i, min_diag=$min_diag"
            end

            for n in 1:num_wann
                phase = angle(N[n, n])

                r_square_mean += weight * (1 - abs2(N[n, n]) + phase^2) / num_k
                r_mean[n] .+= -weight * phase * b_vector / num_k
            end
        end
    end

    r_mean_square = 0.0
    for n in 1:num_wann
        r_mean_square += sum(abs2, r_mean[n])
    end

    Omega = r_square_mean - r_mean_square
    return Omega
end

function get_d_Omega_matrix(kpoints::KPoints, U_vec::Vector{Matrix{ComplexF64}})
    num_k = length(kpoints)
    num_band = size(U_vec[1], 1)
    num_wann = size(U_vec[1], 2)

    d_Omega = [zeros(ComplexF64, size(U_vec[1])) for _ in 1:num_k]

    dim = length(kpoints[1].neighbors[1].b_vector)
    r_mean = [zeros(Float64, dim) for _ in 1:num_wann]

    # first pass: compute <r>_n
    for ik in 1:num_k
        for j in 1:kpoints[ik].n_neighbors
            k_i = kpoints[ik].neighbors[j].k_index
            b_vector = kpoints[ik].neighbors[j].b_vector
            weight = kpoints[ik].neighbors[j].weight
            M = kpoints[ik].neighbors[j].overlap

            N = U_vec[ik]' * M * U_vec[k_i]

            for n in 1:num_wann
                phase = angle(N[n, n])
                r_mean[n] .+= -weight * phase * b_vector / num_k
            end
        end
    end

    # second pass: compute gradient
    for ik in 1:num_k
        for j in 1:kpoints[ik].n_neighbors
            k_i = kpoints[ik].neighbors[j].k_index
            b_vector = kpoints[ik].neighbors[j].b_vector
            weight = kpoints[ik].neighbors[j].weight
            M = kpoints[ik].neighbors[j].overlap

            N = U_vec[ik]' * M * U_vec[k_i]
            M_U = M * U_vec[k_i]
            Mdag_U = M' * U_vec[ik]

            for n in 1:num_wann
                phase = angle(N[n, n])
                coeff = weight * (
                    -conj(N[n, n]) -
                    im * (phase + dot(r_mean[n], b_vector)) / N[n, n]
                )

                for m in 1:num_band
                    d_Omega[ik][m, n] += coeff * M_U[m, n]
                    d_Omega[k_i][m, n] += conj(coeff) * Mdag_U[m, n]
                end
            end
        end


    end

    for G in d_Omega; G .*= (2 / num_k); end
    return d_Omega
end



"""Recenter relative erfc bounds without overwriting either input boundary."""
function centered_window(ef, lower, upper)
    isfinite(ef) && isfinite(lower) && isfinite(upper) && lower < upper ||
        throw(ArgumentError("Emin and Emax must be finite increasing relative energies"))
    halfwidth=(upper-lower)/2
    return ef+(upper+lower)/2, -halfwidth, halfwidth
end

function gen_initial_guess_U(egval_vec::Vector{Vector{Float64}}, egvec_vec::Vector{Matrix{ComplexF64}}, config::Dict, rep_orbitals::Matrix{Int64})
    rep_orbitals = vec(rep_orbitals)
    fermi_level = config["fermi_level"]
    num_band = config["num_band"]
    num_wann = config["num_wann"]
    smearing_mode = config["smearing_mode"] 
    @info "using smearing: $smearing_mode"
    if smearing_mode == "Gaussian"
        smearing = config["smearing"]
    end 
    if smearing_mode == "double_erfc"
        smearing = config["smearing"]
        Emax = config["Emax"]
        Emin = config["Emin"]
        fermi_level, Emin, Emax = centered_window(fermi_level, Emin, Emax)
    end

    U = Vector{Matrix{ComplexF64}}(undef, length(egval_vec))

    for ik in 1:length(egval_vec)
        # 创建加权副本用于构造U
        egvec_weighted = copy(egvec_vec[ik])
        for i_band in 1:num_band
            if smearing_mode == "Gaussian"
                weight_factor = exp(-((egval_vec[ik][i_band] - fermi_level)/smearing)^2)
            elseif smearing_mode == "double_erfc"
                weight_factor = 1
                if egval_vec[ik][i_band] - fermi_level < Emin
                    weight_factor = 1 - erf((Emin-egval_vec[ik][i_band]+fermi_level)/smearing)
                end
                if egval_vec[ik][i_band] - fermi_level > Emax
                    weight_factor = 1 - erf((egval_vec[ik][i_band]-fermi_level-Emax)/smearing)
                end
            end
            egvec_weighted[:, i_band] *= weight_factor
        end
        
        # 从加权的本征向量构造U（影响轨道选择）
        egvec_ik = egvec_weighted'
        Ksi = zeros(ComplexF64, num_band, num_wann)
        Ksi[:, 1:num_wann] = egvec_ik[:, rep_orbitals]
        KsiKsi = Hermitian(Ksi' * Ksi)
        eigs_KsiKsi = eigvals(KsiKsi)
        min_eig = minimum(eigs_KsiKsi)
        if min_eig < 0
            # Roundoff-level negative eigenvalues are accepted; real negatives still fail.
            all(isfinite, eigs_KsiKsi) || error("Nonfinite Gram spectrum at ik=$ik")
            min_eig >= -1e-12 * maximum(abs, eigs_KsiKsi) || error("Ksi'*Ksi has negative eigenvalues at ik=$ik: min_eig=$min_eig. The chosen orbitals are not representative. Try different orbital selection.")
        end
        if min_eig < 1e-10
            @warn "Ksi'*Ksi has very small eigenvalue at ik=$ik: min_eig=$min_eig"
        end
        U[ik] = min_eig < 1e-10 ? (F_polar = svd(Ksi); F_polar.U * F_polar.Vt) : Ksi / sqrt(KsiKsi)
        
        # 注意：egvec_vec保持未加权状态（用于计算overlap和构造Wannier函数）
    end
    return U
end

end
