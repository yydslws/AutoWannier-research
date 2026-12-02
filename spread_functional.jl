module spread_functional

using LinearAlgebra
using SparseArrays
using SpecialFunctions

using ..kmesh:KPoints, k_chunks, foreach_k

export gen_initial_guess_U, get_Omega, get_d_Omega_matrix
export get_Omega_I, get_d_Omega_I_matrix
export SpreadWorkspace, build_spread_workspace, omega_and_grad!
export StallMonitor, stall_callback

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

"""Relative tolerance for pairing M(k+b,-b) with M(k,b)'. Real overlaps agree to ~1e-10;
paired blocks are then made exact adjoints inside the workspace."""
const SYM_RTOL = 1e-8

"""Optim callback that stops when the objective decreased by at most `rtol*|f|` over the
last `window` iterations. `window <= 0` disables it. Optim only calls it every
`show_every` iterations, so the effective window is rounded up to that stride."""
mutable struct StallMonitor
    window::Int
    rtol::Float64
    its::Vector{Int}
    vals::Vector{Float64}
    fired::Bool
end
StallMonitor(window::Integer, rtol::Real) = StallMonitor(Int(window), Float64(rtol), Int[], Float64[], false)
function (m::StallMonitor)(os)
    m.window > 0 || return false
    it = os.iteration; v = Float64(os.value)
    push!(m.its, it); push!(m.vals, v)
    idx = findlast(<=(it - m.window), m.its)
    idx === nothing && return false
    if m.vals[idx] - v <= m.rtol * abs(v)
        m.fired = true
        return true
    end
    return false
end
stall_callback(window, rtol) = window > 0 ? StallMonitor(window, rtol) : nothing

"""Preallocated zero-allocation workspace for spread value and gradient evaluation."""
struct SpreadWorkspace
    nk::Int
    nb::Int
    nw::Int
    nn::Int
    dim::Int
    k_idx::Matrix{Int}               # (nn, nk)
    weights::Matrix{Float64}         # (nn, nk)
    b_vecs::Array{Float64, 3}        # (dim, nn, nk)
    overlaps::Array{ComplexF64, 4}   # (nb, nb, nn, nk)
    rev_edge::Matrix{Int}            # (nn, nk): reverse slot j_rev at k_i if exact adjoint pair, else 0
    all_symmetric::Bool
    canon_edges::Vector{Tuple{Int,Int,Int,Int}} # (ik, j, k_i, j_rev) for half-edge value-only eval
    MU::Array{ComplexF64, 4}         # (nb, nw, nn, nk): cached M_{ik,j} * U_{k_i}
    MdagU_tmp::Vector{Matrix{ComplexF64}} # per-chunk fallback buffers when rev_edge == 0
    in_edges::Vector{Vector{Tuple{Int,Int}}} # incoming (k_src, j_in) -> ik for zero-conflict parallel fallback
    N_diag::Array{ComplexF64, 3}     # (nw, nn, nk)
    phases::Array{Float64, 3}        # (nw, nn, nk)
    r_mean::Matrix{Float64}          # (dim, nw)
end

function build_spread_workspace(kpoints::KPoints, nb::Int, nw::Int)
    nk = length(kpoints)
    nn = kpoints[1].n_neighbors
    dim = length(kpoints[1].neighbors[1].b_vector)
    for ik in 1:nk
        kpoints[ik].n_neighbors == nn || throw(ArgumentError("Inconsistent neighbor count at k=$ik"))
    end
    k_idx = Matrix{Int}(undef, nn, nk)
    weights = Matrix{Float64}(undef, nn, nk)
    b_vecs = Array{Float64, 3}(undef, dim, nn, nk)
    overlaps = Array{ComplexF64, 4}(undef, nb, nb, nn, nk)
    for ik in 1:nk, j in 1:nn
        nei = kpoints[ik].neighbors[j]
        k_idx[j, ik] = nei.k_index
        weights[j, ik] = nei.weight
        @inbounds for d in 1:dim
            b_vecs[d, j, ik] = nei.b_vector[d]
        end
        overlaps[:, :, j, ik] = nei.overlap
    end

    # Detect exact conjugate-symmetric edge pairs: (ik, j) <-> (k_i, j_rev)
    # where M(k_i, j_rev) == M(ik, j)', b_rev == -b_fwd, weight_rev == weight_fwd.
    rev_edge = zeros(Int, nn, nk)
    used_rev = falses(nn, nk)
    for ik in 1:nk, j in 1:nn
        rev_edge[j, ik] != 0 && continue
        k_i = k_idx[j, ik]
        w_f = weights[j, ik]
        M_f = @view overlaps[:, :, j, ik]
        scale = max(1.0, maximum(abs, M_f))
        for jr in 1:nn
            (ik == k_i && j == jr) && continue
            used_rev[jr, k_i] && continue
            k_idx[jr, k_i] == ik || continue
            abs(weights[jr, k_i] - w_f) <= 1e-12 * max(1.0, abs(w_f)) || continue
            b_match = true
            @inbounds for d in 1:dim
                if abs(b_vecs[d, jr, k_i] + b_vecs[d, j, ik]) > 1e-10
                    b_match = false
                    break
                end
            end
            b_match || continue
            M_r = @view overlaps[:, :, jr, k_i]
            adj_match = true
            @inbounds for col in 1:nb, row in 1:nb
                if abs(M_r[row, col] - conj(M_f[col, row])) > SYM_RTOL * scale
                    adj_match = false
                    break
                end
            end
            if adj_match
                # Enforce the exact adjoint in the workspace copy so the half-edge fast
                # path is valid on real data (AO-integral overlaps match only to ~1e-10).
                @inbounds for col in 1:nb, row in 1:nb
                    M_r[row, col] = conj(M_f[col, row])
                end
                rev_edge[j, ik] = jr
                rev_edge[jr, k_i] = j
                used_rev[j, ik] = true
                used_rev[jr, k_i] = true
                break
            end
        end
    end

    all_symmetric = all(!=(0), rev_edge)
    canon_edges = Tuple{Int,Int,Int,Int}[]
    if all_symmetric
        sizehint!(canon_edges, (nk * nn) ÷ 2)
        for ik in 1:nk, j in 1:nn
            k_i = k_idx[j, ik]
            jr = rev_edge[j, ik]
            if ik < k_i || (ik == k_i && j < jr)
                push!(canon_edges, (ik, j, k_i, jr))
            end
        end
    end

    MU = Array{ComplexF64, 4}(undef, nb, nw, nn, nk)
    nc = length(k_chunks(nk))
    MdagU_tmp = [Matrix{ComplexF64}(undef, nb, nw) for _ in 1:nc]
    in_edges = [Tuple{Int,Int}[] for _ in 1:nk]
    for ik in 1:nk, j in 1:nn
        push!(in_edges[k_idx[j, ik]], (ik, j))
    end
    N_diag = Array{ComplexF64, 3}(undef, nw, nn, nk)
    phases = Array{Float64, 3}(undef, nw, nn, nk)
    r_mean = zeros(Float64, dim, nw)
    return SpreadWorkspace(nk, nb, nw, nn, dim, k_idx, weights, b_vecs, overlaps,
                           rev_edge, all_symmetric, canon_edges, MU, MdagU_tmp, in_edges, N_diag, phases, r_mean)
end

@inline function _edge_coeff(Nnn::ComplexF64, phase::Float64, dot_rb::Float64, weight::Float64, is_log::Bool)
    if is_log
        return -weight * ComplexF64(1.0, phase + dot_rb) / Nnn
    else
        return weight * (-conj(Nnn) - ComplexF64(0.0, phase + dot_rb) / Nnn)
    end
end

"""Compute spread Omega (plus optional reference-anchor regularization) and/or Euclidean gradient G
in-place on 3D U_array (nb, nw, nk). Matches Optim.only_fg! calling conventions with zero heap allocations.
"""
function omega_and_grad!(ws::SpreadWorkspace, F, G, U_array::AbstractArray{ComplexF64, 3};
                         spread_form="standard", anchor_ref=nothing, anchor_gamma::Float64=0.0)
    validate_spread_form(spread_form)
    anchor_gamma >= 0.0 || throw(ArgumentError("anchor_gamma must be >= 0"))
    use_anchor = (anchor_ref !== nothing && anchor_gamma > 0.0)
    is_log = (spread_form == "log")
    nk = ws.nk; nb = ws.nb; nw = ws.nw; nn = ws.nn; dim = ws.dim
    inv_nk = 1.0 / nk
    fill!(ws.r_mean, 0.0)
    r_square_mean = 0.0

    # Fast value-only path when G === nothing and all neighbor pairs are conjugate-symmetric:
    # computes only half the directed GEMMs!
    if G === nothing && ws.all_symmetric
        # GEMMs and overlaps in parallel over edges (each edge owns its MU/N_diag slot);
        # the reduction below stays serial in edge order, so the value is thread-count independent.
        edges = ws.canon_edges
        foreach_k(length(edges)) do ie, _
            @inbounds begin
                (ik, j, k_i, jr) = edges[ie]
                M_f = @view ws.overlaps[:, :, j, ik]
                U_k = @view U_array[:, :, k_i]
                U_i = @view U_array[:, :, ik]
                MU_f = @view ws.MU[:, :, j, ik]
                mul!(MU_f, M_f, U_k)
                for n in 1:nw
                    s = zero(ComplexF64)
                    for m in 1:nb
                        s += conj(U_i[m, n]) * MU_f[m, n]
                    end
                    ws.N_diag[n, j, ik] = s
                end
            end
        end
        @inbounds for (ik, j, k_i, jr) in edges
            w = ws.weights[j, ik]
            w_inv_nk = w * inv_nk
            for n in 1:nw
                s = ws.N_diag[n, j, ik]
                s_rev = conj(s)
                p_f = angle(s)
                p_r = angle(s_rev)
                abs2_s = abs2(s)
                radial = is_log ? -log(abs2_s) : 1.0 - abs2_s
                # Forward + reverse contributions
                r_square_mean += w_inv_nk * (2.0 * radial + p_f * p_f + p_r * p_r)
                p_diff = p_f - p_r # equals 2*p_f off the negative real branch cut
                for d in 1:dim
                    ws.r_mean[d, n] -= w_inv_nk * p_diff * ws.b_vecs[d, j, ik]
                end
            end
        end
        r_mean_sq = 0.0
        @inbounds for n in 1:nw, d in 1:dim
            v = ws.r_mean[d, n]
            r_mean_sq += v * v
        end
        val = r_square_mean - r_mean_sq
        if use_anchor
            ov = 0.0
            @inbounds for ik in 1:nk, n in 1:nw, m in 1:nb
                ov += real(conj(anchor_ref[m, n, ik]) * U_array[m, n, ik])
            end
            val += anchor_gamma * (2.0 * nw - 2.0 * inv_nk * ov)
        end
        return val
    end

    # Pass 1: compute MU = M * U[k_i] once per directed edge, extract diagonal N[n,n],
    # accumulate r_mean (and r_square_mean if F !== nothing).
    # GEMMs, overlap diagonals and phases in parallel over k (k-local writes only);
    # the reductions stay serial in the original (ik, j, n) order.
    foreach_k(nk) do ik, _
        @inbounds begin
            U_i = @view U_array[:, :, ik]
            for j in 1:nn
                k_i = ws.k_idx[j, ik]
                M = @view ws.overlaps[:, :, j, ik]
                U_k = @view U_array[:, :, k_i]
                MU_ij = @view ws.MU[:, :, j, ik]
                mul!(MU_ij, M, U_k)
                for n in 1:nw
                    s = zero(ComplexF64)
                    for m in 1:nb
                        s += conj(U_i[m, n]) * MU_ij[m, n]
                    end
                    ws.N_diag[n, j, ik] = s
                    ws.phases[n, j, ik] = angle(s)
                end
            end
        end
    end
    @inbounds for ik in 1:nk
        for j in 1:nn
            w_inv_nk = ws.weights[j, ik] * inv_nk
            for n in 1:nw
                s = ws.N_diag[n, j, ik]
                p = ws.phases[n, j, ik]
                if F !== nothing
                    abs2_s = abs2(s)
                    radial = is_log ? -log(abs2_s) : 1.0 - abs2_s
                    r_square_mean += w_inv_nk * (radial + p * p)
                end
                for d in 1:dim
                    ws.r_mean[d, n] -= w_inv_nk * p * ws.b_vecs[d, j, ik]
                end
            end
        end
    end

    omega_val = 0.0
    if F !== nothing
        r_mean_sq = 0.0
        @inbounds for n in 1:nw, d in 1:dim
            v = ws.r_mean[d, n]
            r_mean_sq += v * v
        end
        omega_val = r_square_mean - r_mean_sq
        if use_anchor
            ov = 0.0
            @inbounds for ik in 1:nk, n in 1:nw, m in 1:nb
                ov += real(conj(anchor_ref[m, n, ik]) * U_array[m, n, ik])
            end
            omega_val += anchor_gamma * (2.0 * nw - 2.0 * inv_nk * ov)
        end
    end

    if G !== nothing
        fill!(G, zero(ComplexF64))
        scale = 2.0 * inv_nk
        if ws.all_symmetric
            # Zero write-conflict per-k pass: reuses MU[j, ik] for both forward edge (ik, j)
            # and adjoint reverse edge (k_i, j_rev), requiring ZERO additional GEMMs.
            foreach_k(nk) do ik, _
                @inbounds begin
                    G_i = @view G[:, :, ik]
                    for j in 1:nn
                        k_i = ws.k_idx[j, ik]
                        jr = ws.rev_edge[j, ik]
                        w_f = ws.weights[j, ik]
                        w_r = ws.weights[jr, k_i]
                        MU_ij = @view ws.MU[:, :, j, ik]
                        for n in 1:nw
                            dot_f = 0.0
                            dot_r = 0.0
                            for d in 1:dim
                                rm = ws.r_mean[d, n]
                                dot_f += rm * ws.b_vecs[d, j, ik]
                                dot_r += rm * ws.b_vecs[d, jr, k_i]
                            end
                            c_f = _edge_coeff(ws.N_diag[n, j, ik], ws.phases[n, j, ik], dot_f, w_f, is_log)
                            c_r = _edge_coeff(ws.N_diag[n, jr, k_i], ws.phases[n, jr, k_i], dot_r, w_r, is_log)
                            tot = scale * (c_f + conj(c_r))
                            for m in 1:nb
                                G_i[m, n] += tot * MU_ij[m, n]
                            end
                        end
                    end
                end
            end
        else
            # General fallback for asymmetric / custom synthetic KPoints (k-local writes, parallel safe)
            foreach_k(nk) do ik, ch
                @inbounds begin
                    G_i = @view G[:, :, ik]
                    buf = ws.MdagU_tmp[ch]
                    for j in 1:nn
                        w = ws.weights[j, ik]
                        MU_ij = @view ws.MU[:, :, j, ik]
                        for n in 1:nw
                            dot_rb = 0.0
                            for d in 1:dim
                                dot_rb += ws.r_mean[d, n] * ws.b_vecs[d, j, ik]
                            end
                            c = scale * _edge_coeff(ws.N_diag[n, j, ik], ws.phases[n, j, ik], dot_rb, w, is_log)
                            for m in 1:nb
                                G_i[m, n] += c * MU_ij[m, n]
                            end
                        end
                    end
                    for (ks, js) in ws.in_edges[ik]
                        w = ws.weights[js, ks]
                        jr = ws.rev_edge[js, ks]
                        if jr != 0
                            MdagU = @view ws.MU[:, :, jr, ik]
                        else
                            M = @view ws.overlaps[:, :, js, ks]
                            U_s = @view U_array[:, :, ks]
                            mul!(buf, M', U_s)
                            MdagU = buf
                        end
                        for n in 1:nw
                            dot_rb = 0.0
                            for d in 1:dim
                                dot_rb += ws.r_mean[d, n] * ws.b_vecs[d, js, ks]
                            end
                            cc = conj(scale * _edge_coeff(ws.N_diag[n, js, ks], ws.phases[n, js, ks], dot_rb, w, is_log))
                            for m in 1:nb
                                G_i[m, n] += cc * MdagU[m, n]
                            end
                        end
                    end
                end
            end
        end
        if use_anchor
            g_scale = -2.0 * anchor_gamma * inv_nk
            @inbounds for ik in 1:nk, n in 1:nw, m in 1:nb
                G[m, n, ik] += g_scale * anchor_ref[m, n, ik]
            end
        end
    end

    return F !== nothing ? omega_val : nothing
end

function get_Omega(kpoints::KPoints, U_vec::Vector{Matrix{ComplexF64}}; spread_form="standard")
    validate_spread_form(spread_form)
    num_k = length(kpoints)
    num_band, num_wann = size(U_vec[1])
    is_log = (spread_form == "log")

    r_square_mean = 0.0
    dim = length(kpoints[1].neighbors[1].b_vector)
    r_mean = [zeros(Float64, dim) for _ in 1:num_wann]
    MU = Matrix{ComplexF64}(undef, num_band, num_wann)

    for ik in 1:num_k
        U_i = U_vec[ik]
        for j in 1:kpoints[ik].n_neighbors
            nei = kpoints[ik].neighbors[j]
            k_i = nei.k_index
            b_vector = nei.b_vector
            weight = nei.weight
            mul!(MU, nei.overlap, U_vec[k_i])

            min_diag = Inf
            for n in 1:num_wann
                Nnn = dot(@view(U_i[:, n]), @view(MU[:, n]))
                an = abs(Nnn)
                an < min_diag && (min_diag = an)
                phase = angle(Nnn)
                radial = is_log ? -log(abs2(Nnn)) : 1.0 - abs2(Nnn)
                r_square_mean += weight * (radial + phase^2) / num_k
                r_mean[n] .+= -weight * phase * b_vector / num_k
            end
            if min_diag < 1e-6
                @warn "Small diagonal element in N: ik=$ik, neighbor=$j, k_i=$k_i, min_diag=$min_diag" maxlog=5
            end
        end
    end

    r_mean_square = 0.0
    for n in 1:num_wann
        r_mean_square += sum(abs2, r_mean[n])
    end

    return r_square_mean - r_mean_square
end

function get_d_Omega_matrix(kpoints::KPoints, U_vec::Vector{Matrix{ComplexF64}}; spread_form="standard")
    validate_spread_form(spread_form)
    num_k = length(kpoints)
    num_band, num_wann = size(U_vec[1])
    ws = build_spread_workspace(kpoints, num_band, num_wann)
    U_arr = Array{ComplexF64, 3}(undef, num_band, num_wann, num_k)
    G_arr = Array{ComplexF64, 3}(undef, num_band, num_wann, num_k)
    for ik in 1:num_k
        U_arr[:, :, ik] = U_vec[ik]
    end
    omega_and_grad!(ws, nothing, G_arr, U_arr; spread_form=spread_form)
    return [Matrix(G_arr[:, :, ik]) for ik in 1:num_k]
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
