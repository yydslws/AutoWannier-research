module maximally_localized

using LinearAlgebra
using Optim
using ..kmesh:KPoints, k_chunks, foreach_k
import ..spread_functional
using ..spread_functional: get_Omega, get_d_Omega_matrix, build_spread_workspace, omega_and_grad!

"""Zero-allocation concretely-typed Power Stiefel manifold for Optim.jl.
Replaces Optim.PowerManifold(Optim.Stiefel(), ...) which had abstract fields
and per-k-point dynamic dispatch/heap allocations consuming >80% of MLWF runtime.
"""
struct FastPowerStiefel <: Optim.Manifold
    nb::Int
    nw::Int
    nk::Int
    A::Vector{Matrix{ComplexF64}}   # one nw x nw buffer per k chunk (see kmesh.k_chunks)
    B::Vector{Matrix{ComplexF64}}
end

function FastPowerStiefel(nb::Int, nw::Int, nk::Int)
    nc = length(k_chunks(nk))
    FastPowerStiefel(nb, nw, nk, [Matrix{ComplexF64}(undef, nw, nw) for _ in 1:nc],
                     [Matrix{ComplexF64}(undef, nw, nw) for _ in 1:nc])
end

function Optim.project_tangent!(M::FastPowerStiefel, G::AbstractArray{ComplexF64, 3}, X::AbstractArray{ComplexF64, 3})
    nw = M.nw
    foreach_k(M.nk) do ik, c
        @inbounds begin
            A = M.A[c]; B = M.B[c]
            Xk = @view X[:, :, ik]
            Gk = @view G[:, :, ik]
            mul!(A, Xk', Gk)
            for j in 1:nw, i in 1:nw
                B[i, j] = 0.5 * (A[i, j] + conj(A[j, i]))
            end
            mul!(Gk, Xk, B, -1.0, 1.0)
        end
    end
    return G
end

function Optim.retract!(M::FastPowerStiefel, X::AbstractArray{ComplexF64, 3})
    nw = M.nw
    foreach_k(M.nk) do ik, c
        @inbounds begin
            A = M.A[c]
            Xk = @view X[:, :, ik]
            mul!(A, Xk', Xk)
            for j in 1:nw, i in 1:nw
                v = 0.5 * (A[i, j] + conj(A[j, i]))
                A[i, j] = v
                A[j, i] = conj(v)
            end
            F = cholesky!(Hermitian(A); check=false)
            ok = issuccess(F)
            if ok
                min_d = Inf
                for i in 1:nw
                    d = real(F.U[i, i])
                    d < min_d && (min_d = d)
                end
                ok = isfinite(min_d) && min_d > 1e-4
            end
            if ok
                rdiv!(Xk, UpperTriangular(F.U))
            else
                # Fallback to exact polar factor on large / ill-conditioned trial steps
                f = svd(Matrix(Xk))
                mul!(Xk, f.U, f.Vt)
            end
        end
    end
    return X
end


"""Exact polar unitary factor U = X (X'X)^{-1/2}, which commutes with Kramers TRS maps."""
function _polar_unitary(X::AbstractMatrix{ComplexF64})
    A = X' * X
    Ah = Hermitian(0.5 .* (A .+ A'))
    F = eigen(Ah)
    if minimum(F.values) > 1e-10
        inv_sqrt = inv.(sqrt.(F.values))
        return X * (F.vectors * Diagonal(inv_sqrt) * F.vectors')
    else
        f = svd(Matrix(X))
        return f.U * f.Vt
    end
end

"""Interleaved Kramers pairing matrix J = I_{nw/2} ⊗ [0 -1; 1 0] (J^T = -J, J^2 = -I)."""
function kramers_J(nw::Int)
    iseven(nw) || throw(ArgumentError("Kramers TRS manifold requires even num_wann, got $nw"))
    J = zeros(ComplexF64, nw, nw)
    for m in 1:2:nw
        J[m, m + 1] = -1.0
        J[m + 1, m] = 1.0
    end
    return J
end

"""Symplectic / Kramers TRS-constrained Power Unitary manifold for non-magnetic SOC MLWF.
Enforces the exact gauge constraint G(-k) = B_trs(k) * conj(G(k)) * J^T at every k-point
(including TRIMs where k == -k and B_trs(k)^T = -B_trs(k)), guaranteeing machine-precision
time-reversal symmetry H(-k') = J H^*(k') J^T at ALL off-grid k-points."""
struct FastTRSSymplecticPowerManifold <: Optim.Manifold
    nw::Int
    nk::Int
    k_partner::Vector{Int}
    B_trs::Vector{Matrix{ComplexF64}}
    JT::Matrix{ComplexF64}   # J^T = -J
end

function FastTRSSymplecticPowerManifold(nw::Int, k_partner::Vector{Int}, B_trs::Vector{Matrix{ComplexF64}})
    nk = length(k_partner)
    length(B_trs) == nk || throw(DimensionMismatch("B_trs length mismatch"))
    J = kramers_J(nw)
    return FastTRSSymplecticPowerManifold(nw, nk, k_partner, B_trs, Matrix{ComplexF64}(-J))
end

"""Exact Gram-Schmidt Kramers completion at a TRIM (B^T = -B, B'*B = I): constructs a unitary Q
maximally aligned with `G_ref` satisfying Q = B * conj(Q) * J^T to machine precision."""
function _kramers_trim_complete(B::AbstractMatrix{ComplexF64}, G_ref::AbstractMatrix{ComplexF64})
    nw = size(B, 1)
    p = nw ÷ 2
    Q = zeros(ComplexF64, nw, nw)
    for m in 1:p
        c_idx = 2 * m - 1
        v = copy(@view G_ref[:, c_idx])
        if c_idx > 1
            Qprev = @view Q[:, 1:(c_idx - 1)]
            v .-= Qprev * (Qprev' * v)
            v .-= Qprev * (Qprev' * v)
        end
        nv = norm(v)
        if nv < 1e-8
            # Fallback to any canonical basis vector outside span(Qprev)
            for e_i in 1:nw
                v .= 0.0
                v[e_i] = 1.0
                if c_idx > 1
                    Qprev = @view Q[:, 1:(c_idx - 1)]
                    v .-= Qprev * (Qprev' * v)
                    v .-= Qprev * (Qprev' * v)
                end
                nv = norm(v)
                nv > 1e-4 && break
            end
        end
        v ./= nv
        w = B * conj(v)
        # Re-orthogonalize against Qprev + v for numerical hygiene (exact algebra gives 0)
        if c_idx > 1
            Qprev = @view Q[:, 1:(c_idx - 1)]
            w .-= Qprev * (Qprev' * w)
        end
        w .-= v * dot(v, w)
        w ./= norm(w)
        Q[:, c_idx] = v
        Q[:, c_idx + 1] = w
    end
    return Q
end

"""Project an initial gauge vector `G0` onto the exact Kramers TRS manifold."""
function trs_project_initial_gauge(M::FastTRSSymplecticPowerManifold, G0::Vector{Matrix{ComplexF64}})
    G = [Matrix{ComplexF64}(g) for g in G0]
    JT = M.JT
    for ik in 1:M.nk
        ip = M.k_partner[ik]
        if ik < ip
            G[ik] = _polar_unitary(G[ik])
            G[ip] = M.B_trs[ik] * conj(G[ik]) * JT
        elseif ik == ip
            # Try damped polar symmetrization first (preserves closeness to SCDM gauge)
            X = _polar_unitary(G[ik])
            for _ in 1:25
                Y = 0.5 .* (X .+ M.B_trs[ik] * conj(X) * JT)
                if opnorm(Y) < 1e-6
                    break
                end
                X = _polar_unitary(Y)
                if norm(X .- M.B_trs[ik] * conj(X) * JT) < 1e-12
                    break
                end
            end
            if norm(X .- M.B_trs[ik] * conj(X) * JT) > 1e-10
                X = _kramers_trim_complete(M.B_trs[ik], G[ik])
            end
            G[ik] = X
        end
    end
    return G
end

function Optim.project_tangent!(M::FastTRSSymplecticPowerManifold, G::AbstractArray{ComplexF64, 3}, X::AbstractArray{ComplexF64, 3})
    JT = M.JT
    # Step 1: symmetrize Euclidean gradient across every (k, -k) pair and TRIM
    G_sym = [Matrix{ComplexF64}(undef, M.nw, M.nw) for _ in 1:M.nk]
    for ik in 1:M.nk
        ip = M.k_partner[ik]
        if ik <= ip
            Gk = @view G[:, :, ik]
            Gp = @view G[:, :, ip]
            # Partner pullback: B(-k) * conj(G(-k)) * J^T
            S = 0.5 .* (Gk .+ M.B_trs[ip] * conj(Gp) * JT)
            G_sym[ik] = S
            if ik < ip
                G_sym[ip] = M.B_trs[ik] * conj(S) * JT
            end
        end
    end
    # Step 2: standard unitary tangent projection at each k (preserves TRS algebraically)
    for ik in 1:M.nk
        Xk = @view X[:, :, ik]
        Sk = G_sym[ik]
        A = Xk' * Sk
        H = 0.5 .* (A .+ A')
        G[:, :, ik] .= Sk .- Xk * H
    end
    # Step 3: eliminate floating-point pair drift
    for ik in 1:M.nk
        ip = M.k_partner[ik]
        if ik < ip
            G[:, :, ip] .= M.B_trs[ik] * conj(@view(G[:, :, ik])) * JT
        elseif ik == ip
            Gk = Matrix(@view G[:, :, ik])
            G[:, :, ik] .= 0.5 .* (Gk .+ M.B_trs[ik] * conj(Gk) * JT)
        end
    end
    return G
end

function Optim.retract!(M::FastTRSSymplecticPowerManifold, X::AbstractArray{ComplexF64, 3})
    JT = M.JT
    for ik in 1:M.nk
        ip = M.k_partner[ik]
        if ik < ip
            Xk = 0.5 .* (Matrix(@view X[:, :, ik]) .+ M.B_trs[ip] * conj(Matrix(@view X[:, :, ip])) * JT)
            Uk = _polar_unitary(Xk)
            X[:, :, ik] .= Uk
            X[:, :, ip] .= M.B_trs[ik] * conj(Uk) * JT
        elseif ik == ip
            Xk = 0.5 .* (Matrix(@view X[:, :, ik]) .+ M.B_trs[ik] * conj(Matrix(@view X[:, :, ik])) * JT)
            Uk = _polar_unitary(Xk)
            if norm(Uk .- M.B_trs[ik] * conj(Uk) * JT) > 1e-8
                Uk = _kramers_trim_complete(M.B_trs[ik], Uk)
            end
            X[:, :, ik] .= Uk
        end
    end
    return X
end

function native_optimize(kpoints::KPoints, U_vec_0::Vector{Matrix{ComplexF64}};
    iterations=500, g_tol=1e-5, f_tol=1e-5, seconds=Inf, spread_form="standard",
    optimizer="cg", lbfgs_m=10, anchor_ref=nothing, anchor_gamma::Float64=0.0, show_trace::Bool=true,
    disable_early_stop::Bool=false, custom_manifold=nothing)
    spread_functional.validate_spread_form(spread_form)
    optimizer in ("cg", "lbfgs", "lbfgs_hz") ||
        throw(ArgumentError("mlwf_optimizer must be cg, lbfgs, or lbfgs_hz, got $(repr(optimizer))"))
    anchor_gamma >= 0.0 || throw(ArgumentError("anchor_gamma must be >= 0"))
    num_k = length(U_vec_0)
    num_band = size(U_vec_0[1], 1)
    num_wann = size(U_vec_0[1], 2)

    ws = build_spread_workspace(kpoints, num_band, num_wann)

    x0 = Array{ComplexF64, 3}(undef, num_band, num_wann, num_k)
    for ik in 1:num_k
        x0[:, :, ik] = U_vec_0[ik]
    end

    anchor_arr = nothing
    if anchor_ref !== nothing && anchor_gamma > 0.0
        if anchor_ref isa AbstractArray{ComplexF64, 3}
            size(anchor_ref) == (num_band, num_wann, num_k) || throw(DimensionMismatch("anchor_ref shape mismatch"))
            anchor_arr = anchor_ref
        else
            length(anchor_ref) == num_k || throw(DimensionMismatch("anchor_ref k count mismatch"))
            anchor_arr = Array{ComplexF64, 3}(undef, num_band, num_wann, num_k)
            for ik in 1:num_k
                anchor_arr[:, :, ik] = anchor_ref[ik]
            end
        end
    end

    if show_trace
        @info "Starting optimization on Stiefel manifold..."
        @info "Parameters: num_k = $num_k, num_band = $num_band, num_wann = $num_wann, optimizer = $optimizer, anchor_gamma = $anchor_gamma"
        @info "Initial Objective value: ", omega_and_grad!(ws, 1.0, nothing, x0; spread_form=spread_form, anchor_ref=anchor_arr, anchor_gamma=anchor_gamma)
    end

    function fg!(F, G, U_array)
        return omega_and_grad!(ws, F, G, U_array; spread_form=spread_form, anchor_ref=anchor_arr, anchor_gamma=anchor_gamma)
    end

    manifold = isnothing(custom_manifold) ? FastPowerStiefel(num_band, num_wann, num_k) : custom_manifold

    method = if optimizer == "cg"
        Optim.ConjugateGradient(manifold = manifold)
    elseif optimizer == "lbfgs"
        Optim.LBFGS(manifold = manifold, m = lbfgs_m)
    else
        Optim.LBFGS(manifold = manifold, linesearch = Optim.HagerZhang(), m = lbfgs_m)
    end

    options = if disable_early_stop
        Optim.Options(
            iterations = iterations,
            time_limit = seconds,
            g_abstol = -1.0,
            g_reltol = -1.0,
            f_abstol = -1.0,
            f_reltol = -1.0,
            x_abstol = -1.0,
            x_reltol = -1.0,
            show_trace = show_trace,
            show_every = 100,
            extended_trace = false,
            allow_f_increases = true
        )
    else
        Optim.Options(
            iterations = iterations,
            time_limit = seconds,
            g_tol = g_tol,
            f_tol = f_tol,
            show_trace = show_trace,
            show_every = 100,
            extended_trace = false,
            allow_f_increases = true
        )
    end

    result = Optim.optimize(Optim.only_fg!(fg!), x0, method, options)

    optimized_array = Optim.minimizer(result)
    optimized_U_vec = [Matrix(optimized_array[:, :, ik]) for ik in 1:num_k]

    if show_trace
        @info "Optimization complete!"
        @info "Converged: ", Optim.converged(result)
        @info "Iterations: ", Optim.iterations(result)
        @info "Final Objective value: ", omega_and_grad!(ws, 1.0, nothing, optimized_array; spread_form=spread_form, anchor_ref=anchor_arr, anchor_gamma=anchor_gamma)
        @info "Function calls: ", Optim.f_calls(result)
        @info "Gradient calls: ", Optim.g_calls(result)
    end
    return optimized_U_vec, result
end

include("mlwf_backend.jl")

end # module maximally_localized
