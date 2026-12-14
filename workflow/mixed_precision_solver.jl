# Rank 8 Feasibility Prototype & Condition/Residual-Driven Auto-Fallback Solver:
#   - FP32 MKL Pardiso (iparm(28)=1) factorization (~1.75-2x less LU RAM, ~1.5-2x faster fact)
#     paired with FP64 Iterative Refinement (IR) and/or FP64 Right-Preconditioned GMRES
#     inside FP64 Thick-Restart Block Krylov-Schur.
#   - Also supports bare FP32 mode (:bare_fp32) strictly for diagnostic comparison (never default)
#     and adjacent-k / symmetry-rotated BKS subspace warm start (V0).
#   - OPT-IN ONLY: NEVER silently replaces FP64. Any factorization instability, inner solver
#     stagnation, or post-solve residual / S-orthogonality failure triggers automatic fallback
#     to exact FP64 `near_fermi`.

using LinearAlgebra, SparseArrays, Pardiso, Random

"""
Evaluate exact generalized eigenpair residual `max_j ||H c_j - e_j S c_j|| / ||S c_j||`
and S-orthonormality error `||C' S C - I||_F`.
"""
function evaluate_eigenpair_quality(H::AbstractMatrix, S::AbstractMatrix,
                                    e::AbstractVector{<:Real}, C::AbstractMatrix)
    SC = _bks_spmul(S, C)
    HC = _bks_spmul(H, C)
    nb = length(e)
    max_res = 0.0
    for j in 1:nb
        r = norm(@view(HC[:, j]) .- e[j] .* @view(SC[:, j])) / max(norm(@view(SC[:, j])), eps())
        r > max_res && (max_res = r)
    end
    orth_err = norm(_bks_AtB(C, SC) - I)
    return max_res, orth_err
end

function _fp32_pardiso_apply!(X64::AbstractMatrix{T64}, ps32::MKLPardisoSolver, Au32,
                              B64::AbstractMatrix{T64}) where {T64<:Union{Float64,ComplexF64}}
    T32 = T64 === Float64 ? Float32 : ComplexF32
    B32 = T32.(B64)
    X32 = Matrix{T32}(undef, size(B32))
    set_phase!(ps32, Pardiso.SOLVE_ITERATIVE_REFINE)
    pardiso(ps32, X32, Au32, B32)
    X64 .= T64.(X32)
    return X64
end

"""
FP32-LU + FP64 Iterative Refinement for multi-RHS `A64 * X = B64`.
Returns `(converged::Bool, iters::Int, max_rel_res::Float64)`.
"""
function _solve_fp32_ir!(
    X::Matrix{T64}, A64::AbstractMatrix{T64}, ps32::MKLPardisoSolver, Au32,
    B::AbstractMatrix{T64};
    tol::Float64=1e-11, max_iters::Int=5,
) where {T64<:Union{Float64,ComplexF64}}
    n, nrhs = size(B)
    bnorms = [max(norm(@view B[:, j]), eps()) for j in 1:nrhs]
    _fp32_pardiso_apply!(X, ps32, Au32, B)
    dX = Matrix{T64}(undef, n, nrhs)
    prev_res = Inf
    max_res = Inf
    for it in 1:max_iters
        AX = _bks_spmul(A64, X)
        R = B .- AX
        max_res = maximum(norm(@view R[:, j]) / bnorms[j] for j in 1:nrhs)
        if !isfinite(max_res)
            return false, it - 1, Inf
        end
        max_res <= tol && return true, it - 1, max_res
        # Detect stalling/divergence (ill-conditioned shift near eigenvalue)
        if it >= 2 && max_res > 0.6 * prev_res
            return false, it - 1, max_res
        end
        prev_res = max_res
        _fp32_pardiso_apply!(dX, ps32, Au32, R)
        X .+= dX
    end
    AX = _bks_spmul(A64, X)
    R = B .- AX
    max_res = maximum(norm(@view R[:, j]) / bnorms[j] for j in 1:nrhs)
    return (isfinite(max_res) && max_res <= tol), max_iters, max_res
end

"""
Batched FP64 Right-Preconditioned GMRES with FP32-Pardiso preconditioner `M^{-1}`
for multi-RHS `A64 * X = B64` (keeps all active columns batched into a single multi-RHS
Pardiso solve per GMRES iteration).
Returns `(converged::Bool, iters::Int, max_rel_res::Float64)`.
"""
function _solve_fp32_gmres!(
    X::Matrix{T64}, A64::AbstractMatrix{T64}, ps32::MKLPardisoSolver, Au32,
    B::AbstractMatrix{T64};
    tol::Float64=1e-11, max_iters::Int=8, use_initial_guess::Bool=false,
) where {T64<:Union{Float64,ComplexF64}}
    n, nrhs = size(B)
    bnorms = [max(norm(@view B[:, j]), eps()) for j in 1:nrhs]
    if !use_initial_guess
        fill!(X, zero(T64))
        R0 = copy(B)
    else
        R0 = B .- _bks_spmul(A64, X)
    end

    # Independent small Arnoldi basis per column, but batched M^{-1} and A64*Z across active columns!
    active = Int[]
    betas = zeros(Float64, nrhs)
    for j in 1:nrhs
        rn = norm(@view R0[:, j])
        betas[j] = rn
        if rn / bnorms[j] > tol
            push!(active, j)
        end
    end
    isempty(active) && return true, 0, maximum(betas ./ bnorms)

    V = [zeros(T64, n, max_iters + 1) for _ in 1:nrhs]
    Zbuf = [zeros(T64, n, max_iters) for _ in 1:nrhs]
    Hmat = [zeros(T64, max_iters + 1, max_iters) for _ in 1:nrhs]
    for j in active
        V[j][:, 1] .= @view(R0[:, j]) ./ betas[j]
    end

    iters_done = 0
    for k in 1:max_iters
        iters_done = k
        na = length(active)
        # Gather current Arnoldi vectors for all active RHS and apply batched M^{-1} then A64
        V_batch = Matrix{T64}(undef, n, na)
        for (idx, j) in enumerate(active)
            V_batch[:, idx] .= @view V[j][:, k]
        end
        Z_batch = Matrix{T64}(undef, n, na)
        _fp32_pardiso_apply!(Z_batch, ps32, Au32, V_batch)
        W_batch = _bks_spmul(A64, Z_batch)

        next_active = Int[]
        for (idx, j) in enumerate(active)
            Zbuf[j][:, k] .= @view Z_batch[:, idx]
            w = copy(@view W_batch[:, idx])
            # 2-pass Modified Gram-Schmidt for FP64 orthogonality
            for _ in 1:2
                for i in 1:k
                    vi = @view V[j][:, i]
                    hij = dot(vi, w)
                    Hmat[j][i, k] += hij
                    axpy!(-hij, vi, w)
                end
            end
            h_next = norm(w)
            Hmat[j][k + 1, k] = h_next
            if h_next > 1e-14
                V[j][:, k + 1] .= w ./ h_next
            end

            # Solve small (k+1) x k least-squares problem for residual check
            e1 = zeros(T64, k + 1)
            e1[1] = betas[j]
            Hk = @view Hmat[j][1:(k + 1), 1:k]
            y = Hk \ e1
            rel_est = norm(e1 - Hk * y) / bnorms[j]
            if !isfinite(rel_est)
                return false, k, Inf
            end
            if rel_est <= tol || k == max_iters || h_next <= 1e-14
                # Commit converged (or final) solution for column j
                X[:, j] .+= (@view Zbuf[j][:, 1:k]) * y
            else
                push!(next_active, j)
            end
        end
        active = next_active
        isempty(active) && break
    end

    R_final = B .- _bks_spmul(A64, X)
    max_res = maximum(norm(@view R_final[:, j]) / bnorms[j] for j in 1:nrhs)
    return (isfinite(max_res) && max_res <= tol), iters_done, max_res
end

"""
    near_fermi_mixed_precision(H, S, ef, nb; mode=:fp32_ir_gmres, ...)

Opt-in Rank 8 mixed-precision shift-invert eigensolver with strict condition/residual-driven
automatic fallback to exact FP64 `near_fermi`.

Modes:
  - `:bare_fp32`     : FP32 Pardiso with NO FP64 refinement (diagnostic baseline only; fallback disabled unless `allow_fallback=true`)
  - `:fp32_ir`       : FP32 Pardiso + FP64 Iterative Refinement
  - `:fp32_gmres`    : FP32 Pardiso + FP64 Right-Preconditioned GMRES
  - `:fp32_ir_gmres` : FP32 Pardiso + FP64 IR, escalating automatically to FP64 GMRES if IR stalls (Recommended)

Returns `(e::Vector{Float64}, C::Matrix{ComplexF64}, info::Dict{String,Any})`.
"""
function near_fermi_mixed_precision(
    h, s, ef, nb;
    mode::Symbol=:fp32_ir_gmres,
    ir_tol::Float64=1e-11,
    eig_tol::Float64=1e-7,
    s_orth_tol::Float64=1e-10,
    max_ir::Int=4,
    max_gmres::Int=8,
    V0::Union{Nothing,AbstractMatrix}=nothing,
    allow_fallback::Bool=true,
    mkl_threads::Union{Nothing,Int}=nothing,
)
    mode in (:bare_fp32, :fp32_ir, :fp32_gmres, :fp32_ir_gmres) ||
        error("Unsupported mixed-precision mode: $mode")
    n = size(h, 1)
    real_sym = _nf_is_real_symmetric_hs(h, s)
    if real_sym
        H_use = _nf_to_real_sym(h)
        S_use = _nf_to_real_sym(s)
        A64 = H_use - Float64(ef) * S_use
        T64 = Float64
        T32 = Float32
        mtype = Pardiso.REAL_SYM_INDEF
    else
        H_use = h isa SparseMatrixCSC{ComplexF64,Int} ? h : SparseMatrixCSC{ComplexF64,Int}(h)
        S_use = s isa SparseMatrixCSC{ComplexF64,Int} ? s : SparseMatrixCSC{ComplexF64,Int}(s)
        A64 = H_use - ComplexF64(ef) * S_use
        T64 = ComplexF64
        T32 = ComplexF32
        mtype = Pardiso.COMPLEX_HERM_INDEF
    end

    info = Dict{String,Any}(
        "mode" => String(mode),
        "is_real" => real_sym,
        "fallback_triggered" => false,
        "fallback_reason" => "",
        "inner_solve_calls" => 0,
        "inner_iters_total" => 0,
        "gmres_escalations" => 0,
        "max_linear_res" => 0.0,
    )

    t_total_start = time()
    fallback_reason = ""
    e_out = Float64[]
    c_out = zeros(ComplexF64, n, 0)
    bks_stats = Dict{String,Any}()

    ps32 = MKLPardisoSolver()
    fp32_active = false
    try
        set_matrixtype!(ps32, mtype)
        pardisoinit(ps32)
        fix_iparm!(ps32, :N)
        set_iparm!(ps32, 2, _nf_pardiso_iparm2())
        set_iparm!(ps32, 8, 0)
        set_iparm!(ps32, 28, 1) # Single-precision LU factorization & triangular solves
        if !isnothing(mkl_threads) && mkl_threads > 0
            set_nprocs!(ps32, mkl_threads)
        end

        A32 = SparseMatrixCSC{T32,Int}(A64.m, A64.n, copy(A64.colptr), copy(A64.rowval), T32.(A64.nzval))
        Au32 = get_matrix(ps32, A32, :N)
        b0_32 = zeros(T32, n)

        t_p11 = @elapsed (set_phase!(ps32, Pardiso.ANALYSIS); pardiso(ps32, Au32, b0_32))
        fp32_active = true
        t_p22 = @elapsed (set_phase!(ps32, Pardiso.NUM_FACT); pardiso(ps32, Au32, b0_32))

        lu_peak_kb = max(Int(get_iparm(ps32, 15)), Int(get_iparm(ps32, 16)) + Int(get_iparm(ps32, 17)))
        info["t_phase11"] = t_p11
        info["t_phase22"] = t_p22
        info["lu_peak_bytes"] = max(0, lu_peak_kb) * 1024
        info["perturbed_pivots_fp32"] = Int(get_iparm(ps32, 14))

        linear_failed = Ref(false)
        linear_fail_msg = Ref("")

        function solve_fn!(Z, RHS)
            info["inner_solve_calls"] += 1
            if mode == :bare_fp32
                _fp32_pardiso_apply!(Z, ps32, Au32, RHS)
                R = RHS .- _bks_spmul(A64, Z)
                lres = maximum(norm(@view R[:, j]) / max(norm(@view RHS[:, j]), eps()) for j in 1:size(RHS, 2))
                info["max_linear_res"] = max(info["max_linear_res"], lres)
                return Z
            elseif mode == :fp32_ir
                ok_ir, it_ir, lres = _solve_fp32_ir!(Z, A64, ps32, Au32, RHS; tol=ir_tol, max_iters=max_ir)
                info["inner_iters_total"] += it_ir
                info["max_linear_res"] = max(info["max_linear_res"], lres)
                if !ok_ir
                    linear_failed[] = true
                    linear_fail_msg[] = "fp32_ir_stalled(res=$(lres), iters=$(it_ir))"
                    error(linear_fail_msg[])
                end
                return Z
            elseif mode == :fp32_gmres
                ok_g, it_g, lres = _solve_fp32_gmres!(Z, A64, ps32, Au32, RHS; tol=ir_tol, max_iters=max_gmres)
                info["inner_iters_total"] += it_g
                info["max_linear_res"] = max(info["max_linear_res"], lres)
                if !ok_g
                    linear_failed[] = true
                    linear_fail_msg[] = "fp32_gmres_stalled(res=$(lres), iters=$(it_g))"
                    error(linear_fail_msg[])
                end
                return Z
            else # :fp32_ir_gmres
                ok_ir, it_ir, lres = _solve_fp32_ir!(Z, A64, ps32, Au32, RHS; tol=ir_tol, max_iters=max_ir)
                info["inner_iters_total"] += it_ir
                if ok_ir
                    info["max_linear_res"] = max(info["max_linear_res"], lres)
                    return Z
                end
                # Escalate to FP64 right-preconditioned GMRES starting from the IR iterate Z!
                info["gmres_escalations"] += 1
                ok_g, it_g, lres_g = _solve_fp32_gmres!(Z, A64, ps32, Au32, RHS;
                                                        tol=ir_tol, max_iters=max_gmres, use_initial_guess=true)
                info["inner_iters_total"] += it_g
                info["max_linear_res"] = max(info["max_linear_res"], lres_g)
                if !ok_g
                    linear_failed[] = true
                    linear_fail_msg[] = "fp32_ir_gmres_stalled(ir_res=$(lres), gmres_res=$(lres_g))"
                    error(linear_fail_msg[])
                end
                return Z
            end
        end

        e_bks, c_bks, ok_bks, res_bks = block_krylov_schur_solve(
            H_use, S_use, solve_fn!, Float64(ef), nb;
            residual_tol=eig_tol, V0=V0, stats=bks_stats,
        )
        e_out = Vector{Float64}(e_bks)
        c_out = Matrix{ComplexF64}(c_bks)
        eig_res, orth_err = evaluate_eigenpair_quality(H_use, S_use, e_out, c_bks)
        info["eig_residual"] = eig_res
        info["s_orth_err"] = orth_err
        info["bks_converged"] = ok_bks
        info["bks_stats"] = bks_stats

        if !ok_bks || !isfinite(eig_res) || eig_res >= eig_tol || !isfinite(orth_err) || orth_err >= s_orth_tol
            fallback_reason = "post_solve_quality_gate_failed(ok=$(ok_bks), res=$(eig_res), orth=$(orth_err))"
        end
    catch ex
        fallback_reason = "fp32_solver_exception($(sprint(showerror, ex)))"
    finally
        if fp32_active
            try
                set_phase!(ps32, Pardiso.RELEASE_ALL)
                pardiso(ps32)
            catch
            end
        end
    end

    if !isempty(fallback_reason) && allow_fallback
        info["fallback_triggered"] = true
        info["fallback_reason"] = fallback_reason
        fp64_stats = Dict{String,Any}()
        t_fb = @elapsed e_out, c_out = near_fermi(h, s, ef, nb; dense=false, V0=V0, stats=fp64_stats, mkl_threads=mkl_threads)
        eig_res, orth_err = evaluate_eigenpair_quality(H_use, S_use, e_out, c_out)
        info["fallback_seconds"] = t_fb
        info["eig_residual"] = eig_res
        info["s_orth_err"] = orth_err
        info["fp64_stats"] = fp64_stats
    elseif !isempty(fallback_reason)
        info["fallback_reason"] = fallback_reason
    end

    info["total_seconds"] = time() - t_total_start
    return e_out, c_out, info
end
