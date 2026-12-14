# Experimental real-space Hamiltonian tail objective L_tail (X2 prototype).
# Kept strictly opt-in; does not modify any default AutoWannier workflow behavior.

import Wannier
using StaticArrays: SVector

"""Preallocated workspace for exact Wigner-Seitz real-space Hamiltonian tail objective:
    H_W(k) = U(k)' * diag(E(k)) * U(k)
    H_W(R) = (1/N_k) * sum_k exp(-2pi i k.R) * H_W(k),   R in WS supercell
    L_tail = sum_{R in WS} w(R) * ||H_W(R)||_F^2
where w(R) = 0 for |R| <= R_c, w(R) = (|R|/R_c)^2 for |R| > R_c, and R_c = max(|R|)/2.

Because exp(-2pi i k.R) on a uniform k-mesh depends only on R mod mesh, the sum over WS
vectors collapses exactly onto the 3D DFT grid with aggregated weights w_mod[m] = sum_{R mod N == m} w(R),
evaluated via three separable 1D BLAS matrix multiplies.
"""
struct TailWorkspace
    mesh::NTuple{3, Int}
    nk::Int
    nb::Int
    nw::Int
    energies::Vector{Vector{Float64}}
    ks::Matrix{Float64}
    R_ws::Matrix{Int}
    R_norms::Vector{Float64}
    R_max::Float64
    R_c::Float64
    w_R::Vector{Float64}
    n_tail_R::Int
    w_mod::Array{Float64, 3}         # (nz, ny, nx)
    Fz::Matrix{ComplexF64}
    Fy::Matrix{ComplexF64}
    Fx::Matrix{ComplexF64}
    Bz::Matrix{ComplexF64}
    By::Matrix{ComplexF64}
    Bx::Matrix{ComplexF64}
    EU::Array{ComplexF64, 3}         # (nb, nw, nk)
    H_k::Array{ComplexF64, 4}        # (nw*nw, nz, ny, nx)
    T1::Array{ComplexF64, 4}         # (nw*nw, nz, ny, nx)
    T2::Array{ComplexF64, 4}         # (nw*nw, nz, ny, nx)
    H_hat::Array{ComplexF64, 4}      # (nw*nw, nz, ny, nx)
    A_k::Array{ComplexF64, 4}        # (nw*nw, nz, ny, nx)
end

function _dft_matrix(n::Int)
    F = Matrix{ComplexF64}(undef, n, n)
    inv_n = 1.0 / n
    @inbounds for b in 1:n, a in 1:n
        F[a, b] = cis(-2π * (a - 1) * (b - 1) * inv_n)
    end
    return F
end

function build_tail_workspace(energies::Vector{Vector{Float64}},
                              lattice::AbstractMatrix{<:Real},
                              mesh::AbstractVector{<:Integer},
                              ks::AbstractMatrix{<:Real},
                              nb::Int, nw::Int)
    length(mesh) == 3 || throw(ArgumentError("mesh must have length 3"))
    nx, ny, nz = Int(mesh[1]), Int(mesh[2]), Int(mesh[3])
    nk = nx * ny * nz
    length(energies) == nk || throw(DimensionMismatch("energies length $(length(energies)) != nk=$nk"))
    size(ks) == (3, nk) || throw(DimensionMismatch("ks size $(size(ks)) != (3, $nk)"))
    ks_ref = kmesh.constructmeshkpts([nx, ny, nz])
    maximum(abs.(ks .- ks_ref)) < 1e-12 || throw(ArgumentError("ks ordering does not match kmesh.constructmeshkpts"))

    lat = Matrix{Float64}(lattice)
    if any(>(1), (nx, ny, nz))
        Rws = redirect_stdout(devnull) do
            Wannier.get_Rvectors_ws(Wannier.Mat3(lat), [nx, ny, nz])
        end
        nR = size(Rws.R, 2)
        R_mat = Matrix{Int}(undef, 3, nR)
        @inbounds for r in 1:nR
            R_mat[1, r] = Int(Rws.R[1, r])
            R_mat[2, r] = Int(Rws.R[2, r])
            R_mat[3, r] = Int(Rws.R[3, r])
        end
    else
        R_mat = zeros(Int, 3, 1)
        nR = 1
    end

    R_norms = Vector{Float64}(undef, nR)
    @inbounds for r in 1:nR
        rc = lat * SVector{3, Float64}(R_mat[1, r], R_mat[2, r], R_mat[3, r])
        R_norms[r] = norm(rc)
    end
    R_max = maximum(R_norms)
    R_c = 0.5 * R_max
    w_R = Vector{Float64}(undef, nR)
    w_mod = zeros(Float64, nz, ny, nx)
    n_tail_R = 0
    @inbounds for r in 1:nR
        rn = R_norms[r]
        if R_c > 0.0 && rn > R_c
            wr = (rn / R_c)^2
            w_R[r] = wr
            n_tail_R += 1
            mx = mod(R_mat[1, r], nx) + 1
            my = mod(R_mat[2, r], ny) + 1
            mz = mod(R_mat[3, r], nz) + 1
            w_mod[mz, my, mx] += wr
        else
            w_R[r] = 0.0
        end
    end

    Fz = _dft_matrix(nz); Fy = _dft_matrix(ny); Fx = _dft_matrix(nx)
    Bz = conj.(Fz); By = conj.(Fy); Bx = conj.(Fx)

    M = nw * nw
    EU = Array{ComplexF64, 3}(undef, nb, nw, nk)
    H_k = Array{ComplexF64, 4}(undef, M, nz, ny, nx)
    T1 = Array{ComplexF64, 4}(undef, M, nz, ny, nx)
    T2 = Array{ComplexF64, 4}(undef, M, nz, ny, nx)
    H_hat = Array{ComplexF64, 4}(undef, M, nz, ny, nx)
    A_k = Array{ComplexF64, 4}(undef, M, nz, ny, nx)

    return TailWorkspace((nx, ny, nz), nk, nb, nw, [Float64.(e) for e in energies], Matrix{Float64}(ks),
                         R_mat, R_norms, R_max, R_c, w_R, n_tail_R, w_mod,
                         Fz, Fy, Fx, Bz, By, Bx, EU, H_k, T1, T2, H_hat, A_k)
end

"""Direct O(nR * nk) reference evaluation of L_tail over WS lattice vectors (for parity checks)."""
function tail_value_direct(ws::TailWorkspace, U_buf::AbstractArray{ComplexF64, 3})
    nk = ws.nk; nw = ws.nw; nR = size(ws.R_ws, 2)
    H = [begin
             Uk = @view U_buf[:, :, k]
             Uk' * (ws.energies[k] .* Uk)
         end for k in 1:nk]
    val = 0.0
    hr = zeros(ComplexF64, nw, nw)
    inv_nk = 1.0 / nk
    for r in 1:nR
        wr = ws.w_R[r]
        wr == 0.0 && continue
        rx = ws.R_ws[1, r]; ry = ws.R_ws[2, r]; rz = ws.R_ws[3, r]
        fill!(hr, zero(ComplexF64))
        @inbounds for k in 1:nk
            ph = cis(-2π * (rx * ws.ks[1, k] + ry * ws.ks[2, k] + rz * ws.ks[3, k])) * inv_nk
            hr .+= ph .* H[k]
        end
        val += wr * sum(abs2, hr)
    end
    return val
end

function _apply_3d_transform!(out::Array{ComplexF64, 4}, src::Array{ComplexF64, 4},
                              T1::Array{ComplexF64, 4}, T2::Array{ComplexF64, 4},
                              Mz::Matrix{ComplexF64}, My::Matrix{ComplexF64}, Mx::Matrix{ComplexF64},
                              M::Int, nz::Int, ny::Int, nx::Int)
    # Axis 2 (z): (M, nz, ny*nx)
    src_z = reshape(src, M, nz, ny * nx)
    t1_z = reshape(T1, M, nz, ny * nx)
    foreach_k(ny * nx) do s, _
        mul!(@view(t1_z[:, :, s]), @view(src_z[:, :, s]), Mz)
    end
    # Axis 3 (y): (M*nz, ny, nx)
    t1_y = reshape(T1, M * nz, ny, nx)
    t2_y = reshape(T2, M * nz, ny, nx)
    foreach_k(nx) do ix, _
        mul!(@view(t2_y[:, :, ix]), @view(t1_y[:, :, ix]), My)
    end
    # Axis 4 (x): (M*nz*ny, nx) — chunked across Julia threads when BLAS is 1-threaded
    nrows = M * nz * ny
    t2_x = reshape(T2, nrows, nx)
    out_x = reshape(out, nrows, nx)
    ch = k_chunks(nrows)
    if length(ch) <= 1
        mul!(out_x, t2_x, Mx)
    else
        @sync for r in ch
            Threads.@spawn mul!(@view(out_x[r, :]), @view(t2_x[r, :]), Mx)
        end
    end
    return out
end

"""Evaluate L_tail and/or its Euclidean Wirtinger gradient wrt U_buf (nb x nw x nk).
When `add_to_grad=true`, adds `scale * grad` into `GU_buf`; otherwise overwrites `GU_buf`."""
function tail_and_grad!(ws::TailWorkspace, F, GU_buf, U_buf::AbstractArray{ComplexF64, 3};
                        scale::Float64=1.0, add_to_grad::Bool=false)
    nx, ny, nz = ws.mesh
    nk = ws.nk; nb = ws.nb; nw = ws.nw; M = nw * nw
    inv_nk = 1.0 / nk

    Hk_3d = reshape(ws.H_k, nw, nw, nk)
    foreach_k(nk) do k, _
        @inbounds begin
            Uk = @view U_buf[:, :, k]
            EUk = @view ws.EU[:, :, k]
            Ek = ws.energies[k]
            for c in 1:nw, r in 1:nb
                EUk[r, c] = Ek[r] * Uk[r, c]
            end
            mul!(@view(Hk_3d[:, :, k]), Uk', EUk)
        end
    end

    _apply_3d_transform!(ws.H_hat, ws.H_k, ws.T1, ws.T2, ws.Fz, ws.Fy, ws.Fx, M, nz, ny, nx)
    ws.H_hat .*= inv_nk

    val = 0.0
    if F !== nothing
        @inbounds for ix in 1:nx, iy in 1:ny, iz in 1:nz
            w = ws.w_mod[iz, iy, ix]
            w == 0.0 && continue
            s = 0.0
            for p in 1:M
                s += abs2(ws.H_hat[p, iz, iy, ix])
            end
            val += w * s
        end
    end

    if GU_buf !== nothing
        two_inv_nk = 2.0 * inv_nk
        @inbounds for ix in 1:nx, iy in 1:ny, iz in 1:nz
            c = two_inv_nk * ws.w_mod[iz, iy, ix]
            if c == 0.0
                for p in 1:M
                    ws.H_hat[p, iz, iy, ix] = zero(ComplexF64)
                end
            else
                for p in 1:M
                    ws.H_hat[p, iz, iy, ix] *= c
                end
            end
        end

        _apply_3d_transform!(ws.A_k, ws.H_hat, ws.T1, ws.T2, ws.Bz, ws.By, ws.Bx, M, nz, ny, nx)

        Ak_3d = reshape(ws.A_k, nw, nw, nk)
        alpha = 2.0 * scale
        beta = add_to_grad ? 1.0 : 0.0
        foreach_k(nk) do k, _
            @inbounds begin
                Ak = @view Ak_3d[:, :, k]
                for j in 1:nw, i in 1:j
                    v = 0.5 * (Ak[i, j] + conj(Ak[j, i]))
                    Ak[i, j] = v
                    Ak[j, i] = conj(v)
                end
                mul!(@view(GU_buf[:, :, k]), @view(ws.EU[:, :, k]), Ak, alpha, beta)
            end
        end
    end

    return F !== nothing ? (scale * val) : nothing
end

function get_L_tail(ws::TailWorkspace, U::Vector{Matrix{ComplexF64}})
    nb, nw = size(U[1]); nk = length(U)
    U_buf = Array{ComplexF64, 3}(undef, nb, nw, nk)
    for k in 1:nk
        U_buf[:, :, k] .= U[k]
    end
    return tail_and_grad!(ws, 1.0, nothing, U_buf)
end

"""Decompose U_init[k] (nb x nw) into exact frozen basis F_k and unfrozen complement Q0[k] (nu x nr)
restricted to outer_ids[k] (when provided), plus unitary gauge W0[k] (nw x nw)."""
function decompose_frozen_outer(U_init::Vector{Matrix{ComplexF64}},
                                frozen_ids::Vector{Vector{Int}};
                                outer_ids::Union{Nothing, Vector{Vector{Int}}}=nothing,
                                max_proj_err::Float64=1e-5)
    nk = length(U_init)
    nb, nw = size(U_init[1])
    unfrozen_ids = Vector{Vector{Int}}(undef, nk)
    Q0 = Vector{Matrix{ComplexF64}}(undef, nk)
    W0 = Vector{Matrix{ComplexF64}}(undef, nk)
    proj_err_max = 0.0
    for k in 1:nk
        frz = sort(unique(frozen_ids[k]))
        nf = length(frz)
        nf <= nw || error("Frozen count $nf exceeds num_wann=$nw at k=$k")
        ou = outer_ids === nothing ? collect(1:nb) : sort(unique(union(outer_ids[k], frz)))
        unfrz = setdiff(ou, frz)
        nu = length(unfrz)
        nr = nw - nf
        nu >= nr || error("Insufficient outer unfrozen bands ($nu < $nr) at k=$k")
        unfrozen_ids[k] = unfrz
        if nr > 0
            A_u = U_init[k][unfrz, :]
            f = svd(A_u; full=true)
            Qk = Matrix{ComplexF64}(f.U[:, 1:nr])
        else
            Qk = zeros(ComplexF64, nu, 0)
        end
        Q0[k] = Qk
        V = build_V(nb, nw, frz, unfrz, Qk)
        fw = svd(V' * U_init[k])
        Wk = fw.U * fw.Vt
        err = norm(V * Wk - U_init[k])
        err <= max_proj_err || error("Frozen+outer decomposition Frobenius error $err exceeds $max_proj_err at k=$k")
        proj_err_max = max(proj_err_max, err)
        W0[k] = Wk
    end
    return unfrozen_ids, Q0, W0, proj_err_max
end

"""Attempt exact decomposition of U_init into SplitJointManifold (valence + conduction pools).
Returns `nothing` if frozen states are non-contiguous, either side is empty, or U_init mixes across the gap."""
function try_decompose_split_outer(U_init::Vector{Matrix{ComplexF64}},
                                   frozen_ids::Vector{Vector{Int}},
                                   energies::Vector{Vector{Float64}};
                                   outer_ids::Union{Nothing, Vector{Vector{Int}}}=nothing,
                                   max_proj_err::Float64=1e-5)
    nk = length(U_init)
    nb, nw = size(U_init[1])
    v_ids = Vector{Vector{Int}}(undef, nk)
    c_ids = Vector{Vector{Int}}(undef, nk)
    nrv = Vector{Int}(undef, nk)
    nrc = Vector{Int}(undef, nk)
    Qv0 = Vector{Matrix{ComplexF64}}(undef, nk)
    Qc0 = Vector{Matrix{ComplexF64}}(undef, nk)
    W0 = Vector{Matrix{ComplexF64}}(undef, nk)
    proj_err_max = 0.0

    for k in 1:nk
        frz = sort(unique(frozen_ids[k]))
        isempty(frz) && return nothing
        e = energies[k]
        nf = length(frz); nr = nw - nf
        nr < 0 && return nothing
        ou = outer_ids === nothing ? collect(1:nb) : sort(unique(union(outer_ids[k], frz)))
        unfrz = setdiff(ou, frz)
        f_min = minimum(e[b] for b in frz)
        f_max = maximum(e[b] for b in frz)
        vk = Int[]; ck = Int[]
        for b in unfrz
            if e[b] <= f_min + 1e-12
                push!(vk, b)
            elseif e[b] >= f_max - 1e-12
                push!(ck, b)
            else
                return nothing
            end
        end
        # Infer exact valence / conduction subspace ranks from U_init[k]
        sv_v = isempty(vk) ? Float64[] : svdvals(U_init[k][vk, :])
        sv_c = isempty(ck) ? Float64[] : svdvals(U_init[k][ck, :])
        nv = count(>(0.5), sv_v)
        nc = count(>(0.5), sv_c)
        if nv + nc != nr
            return nothing
        end
        v_ids[k] = vk; c_ids[k] = ck
        nrv[k] = nv; nrc[k] = nc
        Qvk = nv > 0 ? Matrix{ComplexF64}(svd(U_init[k][vk, :]; full=true).U[:, 1:nv]) : zeros(ComplexF64, length(vk), 0)
        Qck = nc > 0 ? Matrix{ComplexF64}(svd(U_init[k][ck, :]; full=true).U[:, 1:nc]) : zeros(ComplexF64, length(ck), 0)
        Qv0[k] = Qvk; Qc0[k] = Qck
        V = zeros(ComplexF64, nb, nw)
        for (j, r) in enumerate(frz); V[r, j] = 1.0 + 0.0im; end
        if nv > 0; V[vk, nf+1:nf+nv] .= Qvk; end
        if nc > 0; V[ck, nf+nv+1:nw] .= Qck; end
        fw = svd(V' * U_init[k])
        Wk = fw.U * fw.Vt
        err = norm(V * Wk - U_init[k])
        err <= max_proj_err || return nothing
        proj_err_max = max(proj_err_max, err)
        W0[k] = Wk
    end
    any(>(0), nrv) && any(>(0), nrc) || return nothing
    return v_ids, c_ids, nrv, nrc, Qv0, Qc0, W0, proj_err_max
end

"""Packed objective and Euclidean gradient for FrozenJointManifold with L = w_tail*L_tail + w_omega*Omega."""
function tail_joint_fg!(F, G, x::AbstractVector{ComplexF64},
                        M::FrozenJointManifold,
                        ws_tail::Union{Nothing, TailWorkspace},
                        ws_spread::Union{Nothing, SpreadWorkspace},
                        U_buf::Array{ComplexF64, 3}, GU_buf::Array{ComplexF64, 3},
                        U_u_buf::Vector{Matrix{ComplexF64}}, GU_u_buf::Vector{Matrix{ComplexF64}},
                        frozen_ids::Vector{Vector{Int}}, unfrozen_ids::Vector{Vector{Int}},
                        w_tail::Float64, w_omega::Float64, spread_form::String)
    nk = M.nk; nw = M.nw; nr = M.nr
    fill!(U_buf, zero(ComplexF64))
    foreach_k(nk) do k, _
        @inbounds begin
            frz = frozen_ids[k]; unfrz = unfrozen_ids[k]; nf = length(frz); nrk = nr[k]
            Wk = _view_W(M, x, k)
            for c in 1:nw, (j, r) in enumerate(frz)
                U_buf[r, c, k] = Wk[j, c]
            end
            if nrk > 0
                Qk = _view_Q(M, x, k)
                Wqk = @view Wk[nf+1:nw, :]
                mul!(U_u_buf[k], Qk, Wqk)
                Uu = U_u_buf[k]
                for c in 1:nw, (i, r) in enumerate(unfrz)
                    U_buf[r, c, k] = Uu[i, c]
                end
            end
        end
    end

    val = 0.0
    has_omega = (w_omega != 0.0 && ws_spread !== nothing)
    has_tail = (w_tail != 0.0 && ws_tail !== nothing)
    if has_omega
        ov = omega_and_grad!(ws_spread, F, G === nothing ? nothing : GU_buf, U_buf; spread_form=spread_form)
        if F !== nothing
            val += w_omega * ov
        end
        if G !== nothing && w_omega != 1.0
            GU_buf .*= w_omega
        end
    elseif G !== nothing
        fill!(GU_buf, zero(ComplexF64))
    end

    if has_tail
        tv = tail_and_grad!(ws_tail, F, G === nothing ? nothing : GU_buf, U_buf;
                            scale=w_tail, add_to_grad=has_omega)
        if F !== nothing
            val += tv
        end
    end

    if G !== nothing
        fill!(G, zero(ComplexF64))
        foreach_k(nk) do k, _
            @inbounds begin
                frz = frozen_ids[k]; unfrz = unfrozen_ids[k]; nf = length(frz); nrk = nr[k]
                GUk = @view GU_buf[:, :, k]
                GWk = _view_W(M, G, k)
                for c in 1:nw, (j, r) in enumerate(frz)
                    GWk[j, c] = GUk[r, c]
                end
                if nrk > 0
                    Qk = _view_Q(M, x, k); Wk = _view_W(M, x, k)
                    Wqk = @view Wk[nf+1:nw, :]
                    GUu = GU_u_buf[k]
                    for c in 1:nw, (i, r) in enumerate(unfrz)
                        GUu[i, c] = GUk[r, c]
                    end
                    mul!(@view(GWk[nf+1:nw, :]), Qk', GUu)
                    GQk = _view_Q(M, G, k)
                    mul!(GQk, GUu, Wqk')
                end
            end
        end
    end

    return F !== nothing ? val : nothing
end

"""Packed objective and Euclidean gradient for SplitJointManifold with L = w_tail*L_tail + w_omega*Omega."""
function tail_split_fg!(F, G, x::AbstractVector{ComplexF64},
                        M::SplitJointManifold,
                        ws_tail::Union{Nothing, TailWorkspace},
                        ws_spread::Union{Nothing, SpreadWorkspace},
                        U_buf::Array{ComplexF64, 3}, GU_buf::Array{ComplexF64, 3},
                        frozen_ids::Vector{Vector{Int}}, v_ids::Vector{Vector{Int}}, c_ids::Vector{Vector{Int}},
                        w_tail::Float64, w_omega::Float64, spread_form::String)
    nk = M.nk; nw = M.nw; nrv = M.nrv; nrc = M.nrc
    fill!(U_buf, zero(ComplexF64))
    foreach_k(nk) do k, _
        @inbounds begin
            frz = frozen_ids[k]; nf = length(frz); nv = nrv[k]; nc = nrc[k]
            Wk = _view_Ws(M, x, k)
            for c in 1:nw, (j, r) in enumerate(frz)
                U_buf[r, c, k] = Wk[j, c]
            end
            if nv > 0
                Qv = _view_Qv(M, x, k)
                Uv = Qv * @view(Wk[nf+1:nf+nv, :])
                vk = v_ids[k]
                for c in 1:nw, (i, r) in enumerate(vk)
                    U_buf[r, c, k] = Uv[i, c]
                end
            end
            if nc > 0
                Qc = _view_Qc(M, x, k)
                Uc = Qc * @view(Wk[nf+nv+1:nw, :])
                ck = c_ids[k]
                for c in 1:nw, (i, r) in enumerate(ck)
                    U_buf[r, c, k] = Uc[i, c]
                end
            end
        end
    end

    val = 0.0
    has_omega = (w_omega != 0.0 && ws_spread !== nothing)
    has_tail = (w_tail != 0.0 && ws_tail !== nothing)
    if has_omega
        ov = omega_and_grad!(ws_spread, F, G === nothing ? nothing : GU_buf, U_buf; spread_form=spread_form)
        if F !== nothing
            val += w_omega * ov
        end
        if G !== nothing && w_omega != 1.0
            GU_buf .*= w_omega
        end
    elseif G !== nothing
        fill!(GU_buf, zero(ComplexF64))
    end

    if has_tail
        tv = tail_and_grad!(ws_tail, F, G === nothing ? nothing : GU_buf, U_buf;
                            scale=w_tail, add_to_grad=has_omega)
        if F !== nothing
            val += tv
        end
    end

    if G !== nothing
        fill!(G, zero(ComplexF64))
        foreach_k(nk) do k, _
            @inbounds begin
                frz = frozen_ids[k]; nf = length(frz); nv = nrv[k]; nc = nrc[k]
                GUk = @view GU_buf[:, :, k]
                Wk = _view_Ws(M, x, k); GWk = _view_Ws(M, G, k)
                for c in 1:nw, (j, r) in enumerate(frz)
                    GWk[j, c] = GUk[r, c]
                end
                if nv > 0
                    Qv = _view_Qv(M, x, k); GQv = _view_Qv(M, G, k)
                    GUv = GUk[v_ids[k], :]
                    Wqv = @view(Wk[nf+1:nf+nv, :])
                    GWk[nf+1:nf+nv, :] .= Qv' * GUv
                    mul!(GQv, GUv, Wqv')
                end
                if nc > 0
                    Qc = _view_Qc(M, x, k); GQc = _view_Qc(M, G, k)
                    GUc = GUk[c_ids[k], :]
                    Wqc = @view(Wk[nf+nv+1:nw, :])
                    GWk[nf+nv+1:nw, :] .= Qc' * GUc
                    mul!(GQc, GUc, Wqc')
                end
            end
        end
    end

    return F !== nothing ? val : nothing
end

"""Optimize L = w_tail * L_tail + w_omega * Omega starting from exact U_init under frozen constraints.
Uses SplitJointManifold when U_init cleanly decomposes into valence/conduction pools, and falls back
to FrozenJointManifold (exact same fallback rule as optimize_split_joint_manifold)."""
function optimize_tail_joint_manifold(K::KPoints, U_init::Vector{Matrix{ComplexF64}},
                                      energies::Vector{Vector{Float64}},
                                      lattice::AbstractMatrix{<:Real},
                                      mesh::AbstractVector{<:Integer},
                                      ks::AbstractMatrix{<:Real},
                                      frozen_ids::Vector{Vector{Int}};
                                      outer_ids::Union{Nothing, Vector{Vector{Int}}}=nothing,
                                      w_tail::Float64=1.0,
                                      w_omega::Float64=0.0,
                                      spread_form::String="log",
                                      iters::Int=2000,
                                      seconds::Float64=1800.0,
                                      g_tol::Float64=1e-6,
                                      optimizer::String="lbfgs",
                                      lbfgs_m::Int=20,
                                      use_grassmann::Bool=true,
                                      try_split::Bool=true)
    validate_spread_form(spread_form)
    w_tail >= 0.0 && w_omega >= 0.0 && (w_tail + w_omega > 0.0) || throw(ArgumentError("Need nonnegative weights with w_tail + w_omega > 0"))
    optimizer in ("cg", "lbfgs") || throw(ArgumentError("optimizer must be cg or lbfgs"))
    nk = length(K); nb, nw = size(U_init[1])

    # Clamp K only if any active overlap singular value exceeds 1.0 (exact_pao already satisfies <= 1.0)
    active_ids = [outer_ids === nothing ? collect(1:nb) : sort(unique(union(outer_ids[k], frozen_ids[k]))) for k in 1:nk]
    K_use, cstats = contract_kpoints(K, frozen_ids, frozen_ids; U_init=U_init, energies=energies, outer_ids=active_ids)

    ws_tail = build_tail_workspace(energies, lattice, mesh, ks, nb, nw)
    ws_spread = build_spread_workspace(K_use, nb, nw)
    U_buf = Array{ComplexF64, 3}(undef, nb, nw, nk)
    GU_buf = Array{ComplexF64, 3}(undef, nb, nw, nk)

    # Initial diagnostics directly on U_init
    for k in 1:nk; U_buf[:, :, k] .= U_init[k]; end
    omega_init_raw = get_Omega(K, U_init; spread_form=spread_form)
    omega_init_opt = omega_and_grad!(ws_spread, 1.0, nothing, U_buf; spread_form=spread_form)
    ltail_init = tail_and_grad!(ws_tail, 1.0, nothing, U_buf)

    split_decomp = try_split ? try_decompose_split_outer(U_init, frozen_ids, energies; outer_ids=outer_ids) : nothing

    t0 = time()
    if split_decomp !== nothing
        v_ids, c_ids, nrv, nrc, Qv0, Qc0, W0, init_proj_err_max = split_decomp
        nuv = length.(v_ids); nuc = length.(c_ids)
        M = SplitJointManifold(nuv, nrv, nuc, nrc, nw)
        x0 = zeros(ComplexF64, M.total_len)
        for k in 1:nk
            nrv[k] > 0 && (_view_Qv(M, x0, k) .= Qv0[k])
            nrc[k] > 0 && (_view_Qc(M, x0, k) .= Qc0[k])
            _view_Ws(M, x0, k) .= W0[k]
        end
        fg! = (F, G, x) -> tail_split_fg!(F, G, x, M, ws_tail, ws_spread, U_buf, GU_buf,
                                          frozen_ids, v_ids, c_ids, w_tail, w_omega, spread_form)
        manifold_name = "split_grassmann_v_x_c_x_unitary"
    else
        unfrozen_ids, Q0, W0, init_proj_err_max = decompose_frozen_outer(U_init, frozen_ids; outer_ids=outer_ids)
        nu = length.(unfrozen_ids); nr = [size(q, 2) for q in Q0]
        M = FrozenJointManifold(nu, nr, nw; use_grassmann=use_grassmann)
        x0 = pack_state(M, Q0, W0)
        U_u_buf = [Matrix{ComplexF64}(undef, nu[k], nw) for k in 1:nk]
        GU_u_buf = [Matrix{ComplexF64}(undef, nu[k], nw) for k in 1:nk]
        fg! = (F, G, x) -> tail_joint_fg!(F, G, x, M, ws_tail, ws_spread, U_buf, GU_buf, U_u_buf, GU_u_buf,
                                          frozen_ids, unfrozen_ids, w_tail, w_omega, spread_form)
        manifold_name = use_grassmann ? "grassmann_x_unitary" : "stiefel_x_unitary"
    end

    init_obj = fg!(1.0, nothing, x0)
    method = optimizer == "cg" ? Optim.ConjugateGradient(manifold=M) : Optim.LBFGS(manifold=M, m=lbfgs_m)
    opts = Optim.Options(iterations=iters, time_limit=seconds, g_tol=g_tol,
                         f_tol=0.0, x_tol=0.0, allow_f_increases=true)
    res = Optim.optimize(Optim.only_fg!(fg!), x0, method, opts)
    elapsed = time() - t0
    xmin = Optim.minimizer(res)
    final_obj = fg!(1.0, nothing, xmin)

    g_final = similar(xmin)
    fg!(nothing, g_final, xmin)
    Optim.project_tangent!(M, g_final, xmin)
    grad_inf = maximum(abs, g_final)

    # Reconstruct U_out from xmin (U_buf already populated by fg! above)
    fg!(1.0, nothing, xmin)
    U_out = [Matrix{ComplexF64}(@view U_buf[:, :, k]) for k in 1:nk]

    omega_final_raw = get_Omega(K, U_out; spread_form=spread_form)
    ltail_final = tail_and_grad!(ws_tail, 1.0, nothing, U_buf)

    # Audit constraints
    orth_err = maximum(norm(U_out[k]' * U_out[k] - I) for k in 1:nk)
    frz_err = 0.0
    for k in 1:nk
        ids = frozen_ids[k]
        isempty(ids) && continue
        Fk = Matrix{ComplexF64}(I, nb, nb)[:, ids]
        frz_err = max(frz_err, norm(Fk - U_out[k] * (U_out[k]' * Fk)))
    end
    drift_max = maximum(norm(U_out[k] * U_out[k]' - U_init[k] * U_init[k]') for k in 1:nk)

    n_iters = Optim.iterations(res)
    f_calls = Optim.f_calls(res)
    g_calls = Optim.g_calls(res)
    conv = (grad_inf <= g_tol)
    stop_reason = conv ? "g_tol" : (elapsed >= seconds ? "time_limit" : (n_iters >= iters ? "iteration_limit" : "early_stop"))

    audit = Dict{String, Any}(
        "mode" => "tail_joint_manifold",
        "manifold" => manifold_name,
        "optimizer" => optimizer,
        "w_tail" => w_tail,
        "w_omega" => w_omega,
        "spread_form" => spread_form,
        "R_max_angstrom" => ws_tail.R_max,
        "R_c_angstrom" => ws_tail.R_c,
        "n_ws_R" => size(ws_tail.R_ws, 2),
        "n_tail_R" => ws_tail.n_tail_R,
        "iterations" => n_iters,
        "f_calls" => f_calls,
        "g_calls" => g_calls,
        "converged" => conv,
        "stop_reason" => stop_reason,
        "seconds" => elapsed,
        "projected_gradient_inf" => grad_inf,
        "g_tol" => g_tol,
        "initial_objective" => init_obj,
        "final_objective" => final_obj,
        "Omega_init" => omega_init_raw,
        "Omega_init_contracted" => omega_init_opt,
        "Omega_final" => omega_final_raw,
        "L_tail_init" => ltail_init,
        "L_tail_final" => ltail_final,
        "orthonormality_error" => orth_err,
        "frozen_projector_error" => frz_err,
        "target_fidelity_loss_final" => 0.0,
        "subspace_projector_drift_max" => drift_max,
        "init_projection_frob_max" => init_proj_err_max,
        "contraction" => cstats,
        "optimizer_stopped_by" => Dict(string(k) => v for (k, v) in pairs(res.stopped_by)),
        "optimizer_g_converged" => Optim.g_converged(res),
        "optimizer_f_converged" => Optim.f_converged(res),
        "optimizer_x_converged" => Optim.x_converged(res),
        "optimizer_line_search_success" => hasproperty(res, :ls_success) ? res.ls_success : nothing,
    )
    return U_out, audit
end
