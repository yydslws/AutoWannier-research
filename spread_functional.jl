module spread_functional

using LinearAlgebra
using SparseArrays
using SpecialFunctions

using ..kmesh:KPoints

export gen_initial_guess_U, get_Omega, get_d_Omega_matrix
export get_Omega_I, get_d_Omega_I_matrix

"""Gauge-invariant subspace spread (part of the total get_Omega objective)."""
function get_Omega_I(K::KPoints,U::Vector{Matrix{ComplexF64}})
    nw=size(U[1],2);nk=length(K)
    sum(nb.weight*(nw-sum(abs2,U[i]'*nb.overlap*U[nb.k_index]))/nk
        for i in eachindex(K) for nb in K[i].neighbors)
end

"""Euclidean complex gradient of Omega_I, including both directed endpoints."""
function get_d_Omega_I_matrix(K::KPoints,U::Vector{Matrix{ComplexF64}})
    G=[zeros(ComplexF64,size(u)) for u in U];nk=length(K)
    for i in eachindex(K),nb in K[i].neighbors
        j=nb.k_index;N=U[i]'*nb.overlap*U[j]
        G[i].-=2nb.weight/nk*(nb.overlap*U[j]*N')
        G[j].-=2nb.weight/nk*(nb.overlap'*U[i]*N)
    end
    G
end

"""Validate the public spread discretization (standard preserves legacy behavior)."""
function validate_spread_form(form)
    form in ("standard", "log") || throw(ArgumentError("spread_form must be standard or log"))
    form
end

function get_Omega(kpoints::KPoints, U_vec::Vector{Matrix{ComplexF64}}; spread_form="standard")
    validate_spread_form(spread_form)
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
                @warn "Small diagonal element in N: ik=$ik, neighbor=$j, k_i=$k_i, min_diag=$min_diag" maxlog=5
            end

            for n in 1:num_wann
                phase = angle(N[n, n])

                radial = spread_form == "standard" ? 1 - abs2(N[n, n]) : -log(abs2(N[n, n]))
                r_square_mean += weight * (radial + phase^2) / num_k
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

function get_d_Omega_matrix(kpoints::KPoints, U_vec::Vector{Matrix{ComplexF64}}; spread_form="standard")
    validate_spread_form(spread_form)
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
                coeff = spread_form == "log" ? -weight * (1 + im * (phase + dot(r_mean[n], b_vector))) / N[n,n] : weight * (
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

"""Reject significant negative Gram eigenvalues, allowing relative roundoff."""
function check_gram_spectrum(values; rtol=1e-12)
    all(isfinite, values) || error("Nonfinite Gram spectrum")
    scale = maximum(abs, values)
    minimum(values) >= -rtol * scale || error("Gram matrix is not positive semidefinite: min=$(minimum(values)), scale=$scale")
    nothing
end

function gen_initial_guess_U(egval_vec::Vector{Vector{Float64}}, egvec_vec::Vector{Matrix{ComplexF64}}, config::Dict, rep_orbitals::Matrix{Int64})
    rep_orbitals = vec(rep_orbitals)
    fermi_level = config["fermi_level"]
    num_band = config["num_band"]
    num_wann = config["num_wann"]
    smearing_mode = config["smearing_mode"]
    smearing_mode in ("Gaussian", "double_erfc") ||
        throw(ArgumentError("smearing_mode must be \"Gaussian\" or \"double_erfc\", got $(repr(smearing_mode))"))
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
                    weight_factor = erfc((Emin-egval_vec[ik][i_band]+fermi_level)/smearing)
                end
                if egval_vec[ik][i_band] - fermi_level > Emax
                    weight_factor = erfc((egval_vec[ik][i_band]-fermi_level-Emax)/smearing)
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
        check_gram_spectrum(eigs_KsiKsi)
        if min_eig < 1e-10
            @warn "Ksi'*Ksi has very small eigenvalue at ik=$ik: min_eig=$min_eig"
        end
        # The rectangular polar factor avoids square roots of roundoff-negative
        # eigenvalues and division by zero for rank-deficient projections.
        factor = svd(Ksi)
        U[ik] = factor.U * factor.Vt
        
        # 注意：egvec_vec保持未加权状态（用于计算overlap和构造Wannier函数）
    end
    return U
end

end
