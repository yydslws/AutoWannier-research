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


function native_optimize(kpoints::KPoints, U_vec_0::Vector{Matrix{ComplexF64}};
    iterations=500, g_tol=1e-5, f_tol=1e-5, seconds=Inf, spread_form="standard",
    optimizer="cg", lbfgs_m=10, anchor_ref=nothing, anchor_gamma::Float64=0.0, show_trace::Bool=true,
    disable_early_stop::Bool=false)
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

    manifold = FastPowerStiefel(num_band, num_wann, num_k)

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
