module subspace_opt

using LinearAlgebra
import Optim
using ..kmesh: KPoints
using ..spread_functional: SpreadWorkspace, build_spread_workspace, omega_and_grad!, get_Omega, get_Omega_I, validate_spread_form

export decompose_frozen, optimize_damped_smv, optimize_joint_manifold, run_subspace_opt

"""Decompose U_init[k] (nb x nw) into exact frozen basis F_k and unfrozen complement Q0[k] (nu x nr),
plus unitary gauge W0[k] (nw x nw) so that [F_k, E_u * Q0[k]] * W0[k] == U_init[k].
"""
function decompose_frozen(U_init::Vector{Matrix{ComplexF64}}, frozen_ids::Vector{Vector{Int}})
    nk = length(U_init)
    nb, nw = size(U_init[1])
    unfrozen_ids = Vector{Vector{Int}}(undef, nk)
    Q0 = Vector{Matrix{ComplexF64}}(undef, nk)
    W0 = Vector{Matrix{ComplexF64}}(undef, nk)
    for k in 1:nk
        frz = sort(unique(frozen_ids[k]))
        nf = length(frz)
        nf <= nw || error("Frozen count $nf exceeds num_wann=$nw at k=$k")
        unfrz = setdiff(1:nb, frz)
        nu = length(unfrz)
        nr = nw - nf
        unfrozen_ids[k] = unfrz
        if nr > 0
            A_u = U_init[k][unfrz, :]
            f = svd(A_u)
            length(f.S) >= nr || error("Insufficient unfrozen rank at k=$k")
            Qk = Matrix{ComplexF64}(f.U[:, 1:nr])
        else
            Qk = zeros(ComplexF64, nu, 0)
        end
        Q0[k] = Qk
        V = zeros(ComplexF64, nb, nw)
        for (col, r) in enumerate(frz)
            V[r, col] = 1.0 + 0.0im
        end
        if nr > 0
            V[unfrz, nf+1:nw] = Qk
        end
        fw = svd(V' * U_init[k])
        Wk = fw.U * fw.Vt
        err = norm(V * Wk - U_init[k])
        err <= 1e-7 || error("Frozen decomposition reconstruction error $err at k=$k")
        W0[k] = Wk
    end
    return unfrozen_ids, Q0, W0
end

function build_V(nb::Int, nw::Int, frz::Vector{Int}, unfrz::Vector{Int}, Q::AbstractMatrix{ComplexF64})
    nf = length(frz); nr = nw - nf
    V = zeros(ComplexF64, nb, nw)
    @inbounds for (col, r) in enumerate(frz)
        V[r, col] = 1.0 + 0.0im
    end
    if nr > 0
        @inbounds V[unfrz, nf+1:nw] .= Q
    end
    return V
end

function _ut_local_indices(unfrozen_ids::Vector{Vector{Int}}, target_ids::Vector{Vector{Int}})
    nk = length(unfrozen_ids)
    out = Vector{Vector{Int}}(undef, nk)
    for k in 1:nk
        tset = Set(target_ids[k])
        out[k] = [i for (i, b) in enumerate(unfrozen_ids[k]) if b in tset]
    end
    return out
end

function _retract_stiefel!(X::AbstractMatrix{ComplexF64})
    m, n = size(X)
    n == 0 && return X
    A = Hermitian(X' * X)
    F = cholesky(A; check=false)
    ok = issuccess(F)
    if ok
        min_d = Inf
        @inbounds for i in 1:n
            d = real(F.U[i, i])
            d < min_d && (min_d = d)
        end
        ok = isfinite(min_d) && min_d > 1e-4
    end
    if ok
        rdiv!(X, UpperTriangular(F.U))
    else
        f = svd(Matrix(X))
        mul!(X, f.U, f.Vt)
    end
    return X
end

function _project_stiefel!(G::AbstractMatrix{ComplexF64}, X::AbstractMatrix{ComplexF64})
    m, n = size(X)
    n == 0 && return G
    A = X' * G
    S = 0.5 .* (A .+ A')
    mul!(G, X, S, -1.0, 1.0)
    return G
end

"""Phase A (lightweight control): Frozen-exact damped SMV with target fidelity + SCDM proximal anchor."""
function optimize_damped_smv(K::KPoints, U_init::Vector{Matrix{ComplexF64}},
                             frozen_ids::Vector{Vector{Int}}, target_ids::Vector{Vector{Int}};
                             lambda::Float64=10.0, prox::Float64=0.5, alpha::Float64=0.2,
                             iters::Int=50, seconds::Float64=1200.0)
    lambda >= 0.0 && prox >= 0.0 && 0.0 < alpha <= 1.0 || throw(ArgumentError("Invalid damped_smv hyperparameters"))
    nk = length(K); nb, nw = size(U_init[1])
    unfrozen_ids, Q0, _ = decompose_frozen(U_init, frozen_ids)
    ut_local = _ut_local_indices(unfrozen_ids, target_ids)
    W0 = sum(nb_j.weight for nb_j in K[1].neighbors)
    Q = deepcopy(Q0)
    P0 = [size(Q0[k], 2) > 0 ? Q0[k] * Q0[k]' : zeros(ComplexF64, length(unfrozen_ids[k]), length(unfrozen_ids[k])) for k in 1:nk]
    P_full = Vector{Matrix{ComplexF64}}(undef, nk)
    for k in 1:nk
        V = build_V(nb, nw, frozen_ids[k], unfrozen_ids[k], Q[k])
        P_full[k] = V * V'
    end

    t0 = time()
    actual_iters = 0
    max_step = 0.0
    for it in 1:iters
        (time() - t0) >= seconds && break
        actual_iters = it
        Q_next = Vector{Matrix{ComplexF64}}(undef, nk)
        max_step = 0.0
        for k in 1:nk
            unfrz = unfrozen_ids[k]
            nu = length(unfrz)
            nr = size(Q[k], 2)
            if nr == 0
                Q_next[k] = Q[k]
                continue
            end
            Z = zeros(ComplexF64, nu, nu)
            for nei in K[k].neighbors
                Mu = nei.overlap[unfrz, :]
                Z .+= nei.weight .* (Mu * P_full[nei.k_index] * Mu')
            end
            if lambda > 0.0
                for idx in ut_local[k]
                    Z[idx, idx] += lambda * W0
                end
            end
            if prox > 0.0
                Z .+= (prox * W0) .* P0[k]
            end
            Pk_cur = Q[k] * Q[k]'
            Z_tilde = ((1.0 - alpha) * W0) .* Pk_cur .+ alpha .* Z
            ev = eigen(Hermitian(0.5 .* (Z_tilde .+ Z_tilde')))
            Qn = Matrix{ComplexF64}(ev.vectors[:, end-nr+1:end])
            max_step = max(max_step, norm(Qn * Qn' - Pk_cur))
            Q_next[k] = Qn
        end
        Q = Q_next
        for k in 1:nk
            V = build_V(nb, nw, frozen_ids[k], unfrozen_ids[k], Q[k])
            P_full[k] = V * V'
        end
        max_step < 1e-6 && break
    end

    U_out = Vector{Matrix{ComplexF64}}(undef, nk)
    drift_max = 0.0
    fid_loss = 0.0
    for k in 1:nk
        V = build_V(nb, nw, frozen_ids[k], unfrozen_ids[k], Q[k])
        # Polar-align to U_init[k] for smooth warm-start into log-MLWF
        f = svd(V' * U_init[k])
        U_out[k] = V * (f.U * f.Vt)
        drift_max = max(drift_max, norm(U_out[k] * U_out[k]' - U_init[k] * U_init[k]'))
        ut = ut_local[k]
        if !isempty(ut)
            fid_loss += (length(ut) - sum(abs2, Q[k][ut, :])) / nk
        end
    end
    audit = Dict(
        "mode" => "damped_smv",
        "iterations" => actual_iters,
        "seconds" => time() - t0,
        "final_step_projector_diff" => max_step,
        "subspace_projector_drift_max" => drift_max,
        "target_fidelity_loss_final" => fid_loss,
        "W0" => W0,
        "lambda" => lambda,
        "prox" => prox,
        "alpha" => alpha,
    )
    return U_out, audit
end

"""Product manifold prod_k (St(nu_k, nr_k) x U(nw)) packed into a single ComplexF64 vector."""
struct FrozenJointManifold <: Optim.Manifold
    nk::Int
    nw::Int
    nu::Vector{Int}
    nr::Vector{Int}
    q_off::Vector{Int}
    w_off::Vector{Int}
    total_len::Int
end

function FrozenJointManifold(nu::Vector{Int}, nr::Vector{Int}, nw::Int)
    nk = length(nu)
    q_off = Vector{Int}(undef, nk)
    w_off = Vector{Int}(undef, nk)
    pos = 1
    for k in 1:nk
        q_off[k] = pos
        pos += nu[k] * nr[k]
    end
    for k in 1:nk
        w_off[k] = pos
        pos += nw * nw
    end
    return FrozenJointManifold(nk, nw, nu, nr, q_off, w_off, pos - 1)
end

@inline function _view_Q(M::FrozenJointManifold, x::AbstractVector{ComplexF64}, k::Int)
    len = M.nu[k] * M.nr[k]
    return reshape(@view(x[M.q_off[k]:M.q_off[k]+len-1]), M.nu[k], M.nr[k])
end

@inline function _view_W(M::FrozenJointManifold, x::AbstractVector{ComplexF64}, k::Int)
    len = M.nw * M.nw
    return reshape(@view(x[M.w_off[k]:M.w_off[k]+len-1]), M.nw, M.nw)
end

function Optim.project_tangent!(M::FrozenJointManifold, g::AbstractVector{ComplexF64}, x::AbstractVector{ComplexF64})
    for k in 1:M.nk
        if M.nr[k] > 0
            _project_stiefel!(_view_Q(M, g, k), _view_Q(M, x, k))
        end
        _project_stiefel!(_view_W(M, g, k), _view_W(M, x, k))
    end
    return g
end

function Optim.retract!(M::FrozenJointManifold, x::AbstractVector{ComplexF64})
    for k in 1:M.nk
        if M.nr[k] > 0
            _retract_stiefel!(_view_Q(M, x, k))
        end
        _retract_stiefel!(_view_W(M, x, k))
    end
    return x
end

function pack_state(M::FrozenJointManifold, Q::Vector{Matrix{ComplexF64}}, W::Vector{Matrix{ComplexF64}})
    x = Vector{ComplexF64}(undef, M.total_len)
    for k in 1:M.nk
        if M.nr[k] > 0
            _view_Q(M, x, k) .= Q[k]
        end
        _view_W(M, x, k) .= W[k]
    end
    return x
end

"""Evaluate joint objective and Euclidean gradient for (Q, W) packed vector x.
Exported for direct finite-difference gradient verification in tests.
"""
function joint_fg!(F, G, x::AbstractVector{ComplexF64}, M::FrozenJointManifold, ws::SpreadWorkspace,
                   U_buf::Array{ComplexF64, 3}, GU_buf::Array{ComplexF64, 3},
                   frozen_ids::Vector{Vector{Int}}, unfrozen_ids::Vector{Vector{Int}},
                   ut_local::Vector{Vector{Int}}, Q0::Vector{Matrix{ComplexF64}},
                   W0::Float64, lambda::Float64, prox::Float64, spread_form::String)
    nk = M.nk; nb = ws.nb; nw = M.nw
    inv_nk = 1.0 / nk
    scale = W0 * inv_nk
    # Reconstruct U_buf[:,:,k] = [F_k, E_u * Q_k] * W_k
    fill!(U_buf, zero(ComplexF64))
    @inbounds for k in 1:nk
        frz = frozen_ids[k]; unfrz = unfrozen_ids[k]
        nf = length(frz); nr = M.nr[k]
        Wk = _view_W(M, x, k)
        for c in 1:nw, (j, r) in enumerate(frz)
            U_buf[r, c, k] = Wk[j, c]
        end
        if nr > 0
            Qk = _view_Q(M, x, k)
            Wqk = @view Wk[nf+1:nw, :]
            U_u = Qk * Wqk
            for c in 1:nw, (i, r) in enumerate(unfrz)
                U_buf[r, c, k] = U_u[i, c]
            end
        end
    end

    omega_val = omega_and_grad!(ws, F, G === nothing ? nothing : GU_buf, U_buf; spread_form=spread_form)

    val = F !== nothing ? omega_val : 0.0
    if F !== nothing
        @inbounds for k in 1:nk
            nr = M.nr[k]
            nr == 0 && continue
            Qk = _view_Q(M, x, k)
            ut = ut_local[k]
            if lambda > 0.0 && !isempty(ut)
                s_ut = 0.0
                for j in 1:nr, idx in ut
                    s_ut += abs2(Qk[idx, j])
                end
                val += lambda * scale * (length(ut) - s_ut)
            end
            if prox > 0.0
                ov = Q0[k]' * Qk
                val += prox * scale * (nr - sum(abs2, ov))
            end
        end
    end

    if G !== nothing
        fill!(G, zero(ComplexF64))
        @inbounds for k in 1:nk
            frz = frozen_ids[k]; unfrz = unfrozen_ids[k]
            nf = length(frz); nr = M.nr[k]
            GUk = @view GU_buf[:, :, k]
            Wk = _view_W(M, x, k)
            GWk = _view_W(M, G, k)
            # G_W = V_k' * G_U
            for c in 1:nw, (j, r) in enumerate(frz)
                GWk[j, c] = GUk[r, c]
            end
            if nr > 0
                Qk = _view_Q(M, x, k)
                GU_u = GUk[unfrz, :]
                GWk[nf+1:nw, :] .= Qk' * GU_u
                # G_Q = E_u' * G_U * W_Q' - 2*lambda*scale*(Pi_ut * Q_k) - 2*prox*scale*(Q0*(Q0'*Q_k))
                GQk = _view_Q(M, G, k)
                Wqk = @view Wk[nf+1:nw, :]
                mul!(GQk, GU_u, Wqk')
                if lambda > 0.0 && !isempty(ut_local[k])
                    c_lam = -2.0 * lambda * scale
                    for j in 1:nr, idx in ut_local[k]
                        GQk[idx, j] += c_lam * Qk[idx, j]
                    end
                end
                if prox > 0.0
                    c_prox = -2.0 * prox * scale
                    ov = Q0[k]' * Qk
                    mul!(GQk, Q0[k], ov, c_prox, 1.0)
                end
            end
        end
    end
    return F !== nothing ? val : nothing
end

"""Phase B (full version): Joint frozen-exact log-spread + fidelity + proximal manifold optimization."""
function optimize_joint_manifold(K::KPoints, U_init::Vector{Matrix{ComplexF64}},
                                 frozen_ids::Vector{Vector{Int}}, target_ids::Vector{Vector{Int}};
                                 spread_form::String="log", lambda::Float64=10.0, prox::Float64=0.5,
                                 iters::Int=2000, seconds::Float64=1200.0, g_tol::Float64=1e-6,
                                 lbfgs_m::Int=10)
    validate_spread_form(spread_form)
    lambda >= 0.0 && prox >= 0.0 || throw(ArgumentError("Invalid joint_manifold hyperparameters"))
    nk = length(K); nb, nw = size(U_init[1])
    unfrozen_ids, Q0, W0_gauge = decompose_frozen(U_init, frozen_ids)
    ut_local = _ut_local_indices(unfrozen_ids, target_ids)
    W0 = sum(nb_j.weight for nb_j in K[1].neighbors)
    nu = [length(u) for u in unfrozen_ids]
    nr = [size(q, 2) for q in Q0]
    M = FrozenJointManifold(nu, nr, nw)
    ws = build_spread_workspace(K, nb, nw)
    U_buf = Array{ComplexF64, 3}(undef, nb, nw, nk)
    GU_buf = Array{ComplexF64, 3}(undef, nb, nw, nk)
    x0 = pack_state(M, Q0, W0_gauge)

    fg!(F, G, x) = joint_fg!(F, G, x, M, ws, U_buf, GU_buf, frozen_ids, unfrozen_ids,
                             ut_local, Q0, W0, lambda, prox, spread_form)

    t0 = time()
    init_obj = fg!(1.0, nothing, x0)
    opts = Optim.Options(iterations=iters, time_limit=seconds, g_tol=g_tol, f_tol=0.0,
                         allow_f_increases=false, show_trace=false)
    res = Optim.optimize(Optim.only_fg!(fg!), x0, Optim.LBFGS(manifold=M, m=lbfgs_m), opts)
    elapsed = time() - t0
    xmin = Optim.minimizer(res)
    final_obj = fg!(1.0, nothing, xmin)

    # Reconstruct U_out and audit
    g_final = similar(xmin)
    fg!(nothing, g_final, xmin)
    Optim.project_tangent!(M, g_final, xmin)
    grad_inf = isempty(g_final) ? 0.0 : maximum(abs, g_final)

    U_out = Vector{Matrix{ComplexF64}}(undef, nk)
    drift_max = 0.0
    fid_loss = 0.0
    for k in 1:nk
        Qk = nr[k] > 0 ? Matrix(_view_Q(M, xmin, k)) : zeros(ComplexF64, nu[k], 0)
        Wk = Matrix(_view_W(M, xmin, k))
        V = build_V(nb, nw, frozen_ids[k], unfrozen_ids[k], Qk)
        U_out[k] = V * Wk
        drift_max = max(drift_max, norm(U_out[k] * U_out[k]' - U_init[k] * U_init[k]'))
        ut = ut_local[k]
        if !isempty(ut) && nr[k] > 0
            fid_loss += (length(ut) - sum(abs2, Qk[ut, :])) / nk
        end
    end

    audit = Dict(
        "mode" => "joint_manifold",
        "iterations" => Optim.iterations(res),
        "converged" => grad_inf <= g_tol,
        "projected_gradient_inf" => grad_inf,
        "seconds" => elapsed,
        "initial_objective" => init_obj,
        "final_objective" => final_obj,
        "subspace_projector_drift_max" => drift_max,
        "target_fidelity_loss_final" => fid_loss,
        "W0" => W0,
        "lambda" => lambda,
        "prox" => prox,
    )
    return U_out, audit
end

end # module subspace_opt
