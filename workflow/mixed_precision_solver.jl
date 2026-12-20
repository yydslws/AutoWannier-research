# Rank 8 Mixed-Precision Shift-Invert Solver (Wave 3 Optimized):
#   - FP32 MKL Pardiso (iparm(28)=1) factorization (~40-45% less LU RAM) paired with:
#     1) Smart Shift Offset (sigma_eff = sigma + delta) via 1-vector FP32 health probe
#        with Phase-11 symbolic reuse + strict interior bracketing post-selection:
#        avoids near-singular FP32 pivots when sigma = E_F sits directly on degenerate
#        magic-angle flat bands (e.g. TBG11164 K-point 0.0018/0.111 meV cluster).
#     2) Column-normalized selective active-column batched multi-RHS FP64 Iterative Refinement
#        + zero-duplicate-SpMM escalation to active-column batched Right-Preconditioned FGMRES.
#     3) Adaptive inner tolerance (`adaptive_tol=true`) coupled to BKS outer Ritz residual
#        estimate (`outer_res_ref`) to eliminate redundant over-refinement while preserving
#        strict FP64 eigenpair residual (<= eig_tol) and S-orthonormality (< s_orth_tol).
#   - OPT-IN ONLY: NEVER silently replaces FP64. Any factorization instability, inner solver
#     stagnation, bracketing failure, or post-solve quality gate failure triggers automatic
#     lossless fallback to exact FP64 `near_fermi`.

using LinearAlgebra, SparseArrays, Pardiso, Random
isdefined(@__MODULE__, :AbstractFP32DirectSolver) || include(joinpath(@__DIR__, "fp32_direct_backend.jl"))
isdefined(@__MODULE__, :StallRetry) || include(joinpath(@__DIR__, "stall_retry.jl"))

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
        if !isfinite(r)
            max_res = Inf
            break
        end
        r > max_res && (max_res = r)
    end
    orth_err = norm(_bks_AtB(C, SC) - I)
    return max_res, orth_err
end

"""
Column-normalized batched FP32 MKL Pardiso triangular solve:
scales each RHS column to unit norm before casting to Float32/ComplexF32 (preventing
subnormal/underflow precision loss on 1e-8..1e-12 IR residuals!) and unscales in FP64.
"""
function _fp32_direct_apply!(X64::AbstractMatrix{T64}, solver::AbstractFP32DirectSolver,
                             B64::AbstractMatrix{T64}) where {T64<:Union{Float64,ComplexF64}}
    T32 = T64 === Float64 ? Float32 : ComplexF32
    n, nrhs = size(B64)
    scales = Vector{Float64}(undef, nrhs)
    B32 = Matrix{T32}(undef, n, nrhs)
    @inbounds for j in 1:nrhs
        sc = norm(@view B64[:, j])
        isfinite(sc) || error("Non-finite RHS norm in _fp32_direct_apply! at col $j")
        if sc > 1e-300
            scales[j] = sc
            inv_sc = 1.0 / sc
            for i in 1:n
                B32[i, j] = T32(B64[i, j] * inv_sc)
            end
        else
            scales[j] = 0.0
            fill!(@view(B32[:, j]), zero(T32))
        end
    end
    X32 = Matrix{T32}(undef, n, nrhs)
    solve32!(X32, solver, B32)
    @inbounds for j in 1:nrhs
        sc = scales[j]
        if sc > 0.0
            for i in 1:n
                X64[i, j] = T64(X32[i, j]) * sc
            end
        else
            fill!(@view(X64[:, j]), zero(T64))
        end
    end
    return X64
end

function _fp32_pardiso_apply!(X64::AbstractMatrix{T64}, ps32::MKLPardisoSolver, Au32,
                              B64::AbstractMatrix{T64}) where {T64<:Union{Float64,ComplexF64}}
    T32 = T64 === Float64 ? Float32 : ComplexF32
    n, nrhs = size(B64)
    scales = Vector{Float64}(undef, nrhs)
    B32 = Matrix{T32}(undef, n, nrhs)
    @inbounds for j in 1:nrhs
        sc = norm(@view B64[:, j])
        if sc > 1e-300
            scales[j] = sc
            inv_sc = 1.0 / sc
            for i in 1:n
                B32[i, j] = T32(B64[i, j] * inv_sc)
            end
        else
            scales[j] = 0.0
            fill!(@view(B32[:, j]), zero(T32))
        end
    end
    X32 = Matrix{T32}(undef, n, nrhs)
    set_phase!(ps32, Pardiso.SOLVE_ITERATIVE_REFINE)
    pardiso(ps32, X32, Au32, B32)
    @inbounds for j in 1:nrhs
        sc = scales[j]
        if sc > 0.0
            for i in 1:n
                X64[i, j] = T64(X32[i, j]) * sc
            end
        else
            fill!(@view(X64[:, j]), zero(T64))
        end
    end
    return X64
end

"""
Selective active-column batched FP32-LU + FP64 Iterative Refinement for multi-RHS `A64 * X = B64`.
Only unconverged columns participate in subsequent Pardiso Phase-33 and SpMM calls, and the
final residual matrix `R` plus `active` column indices are returned so FGMRES escalation reuses
`R[:, active]` with ZERO duplicate SpMM!
Returns `(converged::Bool, iters::Int, max_rel_res::Float64, rhs_solves::Int, R::Matrix{T64}, active::Vector{Int})`.
"""
function _solve_fp32_ir!(
    X::Matrix{T64}, A64::AbstractMatrix{T64}, solver::AbstractFP32DirectSolver,
    B::AbstractMatrix{T64};
    tol::Float64=1e-11, max_iters::Int=5,
) where {T64<:Union{Float64,ComplexF64}}
    n, nrhs = size(B)
    bnorms = [max(norm(@view B[:, j]), eps()) for j in 1:nrhs]
    _fp32_direct_apply!(X, solver, B)
    rhs_solves = nrhs

    # Initial FP64 residual across all columns
    R = B .- _bks_spmul(A64, X)
    rel_res = [norm(@view R[:, j]) / bnorms[j] for j in 1:nrhs]
    max_res = maximum(rel_res)
    if !isfinite(max_res)
        return false, 0, Inf, rhs_solves, R, collect(1:nrhs)
    end
    active = [j for j in 1:nrhs if rel_res[j] > tol]
    isempty(active) && return true, 0, max_res, rhs_solves, R, active

    prev_res = max_res
    iters_done = 0
    for it in 1:max_iters
        iters_done = it
        na = length(active)
        R_act = R[:, active]
        dX_act = Matrix{T64}(undef, n, na)
        _fp32_direct_apply!(dX_act, solver, R_act)
        rhs_solves += na

        # Update X and residual ONLY for active columns!
        AdX_act = _bks_spmul(A64, dX_act)
        next_active = Int[]
        for (idx, j) in enumerate(active)
            @views X[:, j] .+= dX_act[:, idx]
            @views R[:, j] .-= AdX_act[:, idx]
            rj = norm(@view R[:, j]) / bnorms[j]
            rel_res[j] = rj
            if !isfinite(rj)
                return false, it, Inf, rhs_solves, R, active
            end
            if rj > tol
                push!(next_active, j)
            end
        end
        max_res = maximum(rel_res)
        active = next_active
        isempty(active) && return true, it, max_res, rhs_solves, R, active

        # Detect stalling/divergence early so FGMRES takes over immediately
        if it >= 1 && max_res > 0.55 * prev_res
            return false, it, max_res, rhs_solves, R, active
        end
        prev_res = max_res
    end
    return (isfinite(max_res) && max_res <= tol), iters_done, max_res, rhs_solves, R, active
end

"""
Active-column batched FP64 Right-Preconditioned FGMRES with FP32-Pardiso preconditioner `M^{-1}`
for multi-RHS `A64 * X = B64`. Allocates Arnoldi storage ONLY for `active` unconverged columns
and accepts an already-computed residual `R_init` from `_solve_fp32_ir!` (zero redundant SpMM!).
Returns `(converged::Bool, iters::Int, max_rel_res::Float64, rhs_solves::Int)`.
"""
function _solve_fp32_gmres!(
    X::Matrix{T64}, A64::AbstractMatrix{T64}, solver::AbstractFP32DirectSolver,
    B::AbstractMatrix{T64};
    tol::Float64=1e-11, max_iters::Int=8, use_initial_guess::Bool=false,
    R_init::Union{Nothing,Matrix{T64}}=nothing,
    active_init::Union{Nothing,Vector{Int}}=nothing,
) where {T64<:Union{Float64,ComplexF64}}
    n, nrhs = size(B)
    bnorms = [max(norm(@view B[:, j]), eps()) for j in 1:nrhs]
    if !isnothing(R_init)
        R0 = R_init
    elseif !use_initial_guess
        fill!(X, zero(T64))
        R0 = copy(B)
    else
        R0 = B .- _bks_spmul(A64, X)
    end

    active_cols = if !isnothing(active_init)
        copy(active_init)
    else
        begin
            ac = Int[]
            for j in 1:nrhs
                rj = norm(@view R0[:, j]) / bnorms[j]
                if !isfinite(rj)
                    return false, 0, Inf, 0
                end
                rj > tol && push!(ac, j)
            end
            ac
        end
    end
    if isempty(active_cols)
        mr = maximum(norm(@view R0[:, j]) / bnorms[j] for j in 1:nrhs)
        return isfinite(mr) && mr <= tol, 0, mr, 0
    end

    na0 = length(active_cols)
    betas = [norm(@view R0[:, j]) for j in active_cols]
    V = [zeros(T64, n, max_iters + 1) for _ in 1:na0]
    Zbuf = [zeros(T64, n, max_iters) for _ in 1:na0]
    Hmat = [zeros(T64, max_iters + 1, max_iters) for _ in 1:na0]
    for (loc, j) in enumerate(active_cols)
        if betas[loc] > 0.0
            V[loc][:, 1] .= @view(R0[:, j]) ./ betas[loc]
        end
    end

    still = collect(1:na0)
    k_done = zeros(Int, na0)
    iters_done = 0
    rhs_solves = 0

    for k in 1:max_iters
        isempty(still) && break
        iters_done = k
        ns = length(still)
        V_batch = Matrix{T64}(undef, n, ns)
        for (s, loc) in enumerate(still)
            V_batch[:, s] .= @view V[loc][:, k]
        end
        Z_batch = Matrix{T64}(undef, n, ns)
        _fp32_direct_apply!(Z_batch, solver, V_batch)
        rhs_solves += ns
        W_batch = _bks_spmul(A64, Z_batch)

        next_still = Int[]
        for (s, loc) in enumerate(still)
            j = active_cols[loc]
            Zbuf[loc][:, k] .= @view Z_batch[:, s]
            w = copy(@view W_batch[:, s])
            Vk = @view V[loc][:, 1:k]
            # 2-pass BLAS2 CGS orthogonalization for FP64 accuracy
            for _ in 1:2
                h = Vk' * w
                @views Hmat[loc][1:k, k] .+= h
                mul!(w, Vk, h, -one(T64), one(T64))
            end
            h_next = norm(w)
            Hmat[loc][k + 1, k] = h_next
            if h_next > 1e-14
                V[loc][:, k + 1] .= w ./ h_next
            end
            k_done[loc] = k

            e1 = zeros(T64, k + 1)
            e1[1] = betas[loc]
            Hk = @view Hmat[loc][1:(k + 1), 1:k]
            y = Hk \ e1
            rel_est = norm(e1 - Hk * y) / bnorms[j]
            if !isfinite(rel_est)
                return false, k, Inf, rhs_solves
            end
            if rel_est <= tol || k == max_iters || h_next <= 1e-14
                X[:, j] .+= (@view Zbuf[loc][:, 1:k]) * y
            else
                push!(next_still, loc)
            end
        end
        still = next_still
    end

    # Verify residual on the columns that were refined
    X_chk = X[:, active_cols]
    R_chk = B[:, active_cols] .- _bks_spmul(A64, X_chk)
    max_res = 0.0
    for (loc, j) in enumerate(active_cols)
        rj = norm(@view R_chk[:, loc]) / bnorms[j]
        if !isfinite(rj)
            max_res = Inf
            break
        end
        rj > max_res && (max_res = rj)
    end
    return (isfinite(max_res) && max_res <= tol), iters_done, max_res, rhs_solves
end

"""
1-vector FP32 factorization health probe: checks perturbed pivots, 1-solve FP64 residual `r1`,
and 1-step IR contraction factor `rho = r2 / r1` in `< 0.05s`.
"""
function _probe_fp32_factorization(
    A64::SparseMatrixCSC{T64,Int}, solver::AbstractFP32DirectSolver,
) where {T64<:Union{Float64,ComplexF64}}
    n = size(A64, 1)
    rng = MersenneTwister(20261214)
    b = randn(rng, T64, n, 1)
    b ./= max(norm(b), eps())
    x = Matrix{T64}(undef, n, 1)
    _fp32_direct_apply!(x, solver, b)
    r = b .- _bks_spmul(A64, x)
    r1 = norm(r)
    if !isfinite(r1)
        return Inf, Inf, Inf
    end
    dx = Matrix{T64}(undef, n, 1)
    _fp32_direct_apply!(dx, solver, r)
    x .+= dx
    r2 = norm(b .- _bks_spmul(A64, x))
    rho = r2 / max(r1, 1e-30)
    return r1, r2, rho
end

"""
Factorize `A64 = H - sigma * S` via `AbstractFP32DirectSolver` using zero-temporary
`fused_shifted_csc` + direct lower-triangular FP32 extraction (`extract_tril_fp32`).
"""
function _factorize_fp32_at_shift!(
    solver::AbstractFP32DirectSolver,
    H_use::SparseMatrixCSC{T64,Int}, S_use::SparseMatrixCSC{T64,Int},
    sigma::Float64,
) where {T64<:Union{Float64,ComplexF64}}
    A64 = fused_shifted_csc(H_use, S_use, sigma)
    t_p11, t_p22, lu_bytes, pert = factorize_fp32!(solver, A64)
    return A64, t_p11, t_p22, lu_bytes, pert
end

"""
    near_fermi_mixed_precision(H, S, ef, nb; mode=:fp32_ir_gmres, ...)

Opt-in Rank 8 mixed-precision shift-invert eigensolver with:
  - Smart Shift Offset (`shift_offset=:auto` or explicit `Float64` eV offset) using a fast
    1-vector FP32 factorization health probe + Phase-11 reuse + strict bracketing selection.
  - Selective active-column batched multi-RHS FP64-IR + zero-duplicate-SpMM FGMRES escalation.
  - Adaptive inner tolerance (`adaptive_tol=true`) driven by live BKS outer residual estimate.
  - Strict condition/residual-driven automatic lossless fallback to exact FP64 `near_fermi`.

Modes:
  - `:bare_fp32`     : FP32 Pardiso with NO FP64 refinement (diagnostic baseline only)
  - `:fp32_ir`       : FP32 Pardiso + selective batched FP64 Iterative Refinement
  - `:fp32_gmres`    : FP32 Pardiso + active-column batched FP64 Right-Preconditioned FGMRES
  - `:fp32_ir_gmres` : FP32 Pardiso + FP64 IR escalating seamlessly to FGMRES (Recommended)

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
    shift_offset::Union{Symbol,Float64}=:auto,
    shift_candidates::Vector{Float64}=[0.045, -0.045, 0.085, -0.085, 0.14],
    probe_res_threshold::Float64=0.10,
    adaptive_tol::Bool=true,
    block_size::Int=0,
    direct_solver::Symbol=:pardiso,
    blr_tol::Float64=1e-5,
)
    mode in (:bare_fp32, :fp32_ir, :fp32_gmres, :fp32_ir_gmres) ||
        error("Unsupported mixed-precision mode: $mode")
    n = size(h, 1)
    ef_f = Float64(ef)
    nb_i = Int(nb)
    real_sym = _nf_is_real_symmetric_hs(h, s)
    if real_sym
        H_use = _nf_to_real_sym(h)
        S_use = _nf_to_real_sym(s)
        T64 = Float64
        mtype = Pardiso.REAL_SYM_INDEF
    else
        H_use = h isa SparseMatrixCSC{ComplexF64,Int} ? h : SparseMatrixCSC{ComplexF64,Int}(h)
        S_use = s isa SparseMatrixCSC{ComplexF64,Int} ? s : SparseMatrixCSC{ComplexF64,Int}(s)
        T64 = ComplexF64
        mtype = Pardiso.COMPLEX_HERM_INDEF
    end

    info = Dict{String,Any}(
        "mode" => String(mode),
        "is_real" => real_sym,
        "fallback_triggered" => false,
        "fallback_reason" => "",
        "inner_solve_calls" => 0,
        "inner_iters_total" => 0,
        "inner_rhs_solves_total" => 0,
        "gmres_escalations" => 0,
        "max_linear_res" => 0.0,
        "sigma_requested" => ef_f,
        "sigma_eff" => ef_f,
        "shift_offset_applied" => 0.0,
        "shift_retries" => 0,
        "adaptive_tol_enabled" => adaptive_tol,
    )

    t_total_start = time()
    fallback_reason = ""
    e_out = Float64[]
    c_out = zeros(ComplexF64, n, 0)
    bks_stats = Dict{String,Any}()

    info["direct_solver"] = String(direct_solver)
    if direct_solver == :mumps_blr
        error("[ERR_BACKEND_UNAVAILABLE] direct_solver=:mumps_blr requires MUMPS.jl installed in the active project; refusing silent FP64 fallback.")
    end
    solver = nothing
    try
        solver = create_fp32_direct_solver(T64, direct_solver; iparm2=_nf_pardiso_iparm2(), mkl_threads=mkl_threads, blr_tol=blr_tol)
        # Determine initial shift and run FP32 factorization + health probe
        init_delta = (shift_offset isa Float64) ? shift_offset : 0.0
        sigma_eff = ef_f + init_delta
        A64, t_p11, t_p22, lu_bytes, pert = _factorize_fp32_at_shift!(solver, H_use, S_use, sigma_eff)
        best_trial = 0
        last_trial = 0
        t_p22_tot = t_p22

        # Fast 1-vector FP32 factorization health probe
        t_probe = @elapsed r1, r2, rho_ir = _probe_fp32_factorization(A64, solver)
        info["probe_r1_initial"] = r1
        info["probe_r2_initial"] = r2
        info["probe_rho_initial"] = rho_ir
        info["perturbed_pivots_initial"] = pert

        unhealthy = (pert > 0) || !isfinite(r1) || !isfinite(rho_ir) || (r1 > probe_res_threshold) || (rho_ir > 0.25)
        if unhealthy && shift_offset == :auto && mode != :bare_fp32
            # Smart Shift Offset: keep Phase-11 symbolic ordering, re-factorize Phase-22 at sigma + delta!
            best_score = (pert > 0 ? 1e6 : 0.0) + (isfinite(rho_ir) ? rho_ir : 1e5) + (isfinite(r1) ? r1 : 1e5)
            for (trial_idx, delta) in enumerate(shift_candidates)
                info["shift_retries"] += 1
                cand_sigma = ef_f + delta
                A_c, _, t22_c, lub_c, pert_c = _factorize_fp32_at_shift!(solver, H_use, S_use, cand_sigma)
                last_trial = trial_idx
                t_p22_tot += t22_c
                t_probe += @elapsed r1_c, r2_c, rho_c = _probe_fp32_factorization(A_c, solver)
                cand_healthy = (pert_c == 0) && isfinite(r1_c) && isfinite(rho_c) && (r1_c <= probe_res_threshold) && (rho_c <= 0.25)
                score_c = (pert_c > 0 ? 1e6 : 0.0) + (isfinite(rho_c) ? rho_c : 1e5) + (isfinite(r1_c) ? r1_c : 1e5)
                if cand_healthy || score_c < best_score
                    best_score = score_c
                    best_trial = trial_idx
                    sigma_eff = cand_sigma
                    A64, lu_bytes, pert = A_c, lub_c, pert_c
                    r1, r2, rho_ir = r1_c, r2_c, rho_c
                    if cand_healthy
                        break
                    end
                end
            end
            # Exact trial-index restoration: if winning shift was not the last trial, restore its factors
            if best_trial != last_trial
                A64, _, t22_ref, lub_ref, pert = _factorize_fp32_at_shift!(solver, H_use, S_use, sigma_eff)
                t_p22_tot += t22_ref
                lu_bytes = max(lu_bytes, lub_ref)
                info["shift_refactorized_best"] = true
            end
        end

        info["t_phase11"] = t_p11
        info["t_phase22"] = t_p22_tot
        info["t_probe"] = t_probe
        info["lu_peak_bytes"] = lu_bytes
        info["perturbed_pivots_fp32"] = pert
        info["probe_r1_eff"] = r1
        info["probe_rho_eff"] = rho_ir
        info["sigma_eff"] = sigma_eff
        info["shift_offset_applied"] = sigma_eff - ef_f

        # Adaptive inner tolerance schedule:
        # Respect explicit ultra-tight ir_tol overrides (e.g. ir_tol < 1e-12 in unit tests),
        # otherwise use Simoncini-Szyld-bounded adaptive tolerance coupled to BKS outer residual.
        outer_res_ref = Ref(1.0)
        allow_adapt = adaptive_tol && (ir_tol >= 1e-12) && (mode != :bare_fp32)
        base_tol = allow_adapt ? max(ir_tol, min(1e-8, 0.1 * eig_tol)) : ir_tol
        min_tol = min(ir_tol, base_tol)
        max_adapt_tol = allow_adapt ? min(1e-7, 1e2 * base_tol) : ir_tol

        function current_inner_tol()
            if !allow_adapt
                return ir_tol
            end
            # Keep early Krylov basis accurate (~base_tol), allow mild relaxation as outer residual
            # drops (inexact Krylov theory), strictly capped at <= max_adapt_tol (<= 1e-7).
            ores = outer_res_ref[]
            if !isfinite(ores) || ores >= 1e-1
                return base_tol
            end
            return clamp(base_tol / max(ores, 1e-3), min_tol, max_adapt_tol)
        end

        linear_failed = Ref(false)
        linear_fail_msg = Ref("")

        function solve_fn!(Z, RHS)
            info["inner_solve_calls"] += 1
            cur_tol = current_inner_tol()
            if mode == :bare_fp32
                _fp32_direct_apply!(Z, solver, RHS)
                info["inner_rhs_solves_total"] += size(RHS, 2)
                R = RHS .- _bks_spmul(A64, Z)
                lres = maximum(norm(@view R[:, j]) / max(norm(@view RHS[:, j]), eps()) for j in 1:size(RHS, 2))
                info["max_linear_res"] = max(info["max_linear_res"], lres)
                return Z
            elseif mode == :fp32_ir
                ok_ir, it_ir, lres, nr, _, _ = _solve_fp32_ir!(Z, A64, solver, RHS; tol=cur_tol, max_iters=max_ir)
                info["inner_iters_total"] += it_ir
                info["inner_rhs_solves_total"] += nr
                info["max_linear_res"] = max(info["max_linear_res"], lres)
                if !ok_ir
                    linear_failed[] = true
                    linear_fail_msg[] = "fp32_ir_stalled(res=$(lres), iters=$(it_ir))"
                    error(linear_fail_msg[])
                end
                return Z
            elseif mode == :fp32_gmres
                ok_g, it_g, lres, nr = _solve_fp32_gmres!(Z, A64, solver, RHS; tol=cur_tol, max_iters=max_gmres)
                info["inner_iters_total"] += it_g
                info["inner_rhs_solves_total"] += nr
                info["max_linear_res"] = max(info["max_linear_res"], lres)
                if !ok_g
                    linear_failed[] = true
                    linear_fail_msg[] = "fp32_gmres_stalled(res=$(lres), iters=$(it_g))"
                    error(linear_fail_msg[])
                end
                return Z
            else # :fp32_ir_gmres
                ok_ir, it_ir, lres, nr_ir, R_ir, act_ir = _solve_fp32_ir!(Z, A64, solver, RHS; tol=cur_tol, max_iters=max_ir)
                info["inner_iters_total"] += it_ir
                info["inner_rhs_solves_total"] += nr_ir
                if ok_ir
                    info["max_linear_res"] = max(info["max_linear_res"], lres)
                    return Z
                end
                # Seamless zero-duplicate-SpMM escalation on ONLY the unconverged active columns!
                info["gmres_escalations"] += 1
                ok_g, it_g, lres_g, nr_g = _solve_fp32_gmres!(
                    Z, A64, solver, RHS;
                    tol=cur_tol, max_iters=max_gmres,
                    use_initial_guess=true, R_init=R_ir, active_init=act_ir,
                )
                info["inner_iters_total"] += it_g
                info["inner_rhs_solves_total"] += nr_g
                info["max_linear_res"] = max(info["max_linear_res"], lres_g)
                if !ok_g
                    linear_failed[] = true
                    linear_fail_msg[] = "fp32_ir_gmres_stalled(ir_res=$(lres), gmres_res=$(lres_g))"
                    error(linear_fail_msg[])
                end
                return Z
            end
        end

        # When shift_offset != 0, request a small buffer of extra bands around sigma_eff
        # and verify strict interior bracketing around the original ef!
        shifted = abs(sigma_eff - ef_f) > 1e-12
        nev_eff = shifted ? min(n - 2, nb_i + max(16, nb_i)) : nb_i
        info["nev_internal"] = nev_eff

        e_bks, c_bks, ok_bks, res_bks = block_krylov_schur_solve(
            H_use, S_use, solve_fn!, sigma_eff, nev_eff;
            block_size=block_size,
            residual_tol=eig_tol, max_restarts=18, V0=V0, stats=bks_stats,
            outer_res_ref=outer_res_ref, early_check=true,
        )

        # Post-select exact `nb` eigenpairs closest to original `ef` with strict bracketing check
        if shifted && length(e_bks) >= nb_i
            ord_ef = sortperm(abs.(e_bks .- ef_f))
            sel = sort!(ord_ef[1:nb_i])
            e_sel = Vector{Float64}(e_bks[sel])
            c_sel = c_bks[:, sel]
            r_sel = maximum(abs.(e_sel .- ef_f))
            # Strict bracketing: verify no missed band could be closer to ef than r_sel
            # Since BKS converged all nev_eff eigenvalues closest to sigma_eff, the converged
            # interval around sigma_eff has radius R_cov = max(|e_bks[1]-sigma_eff|, |e_bks[end]-sigma_eff|)
            # and strict containment requires [ef - r_sel, ef + r_sel] ⊂ (e_bks[1], e_bks[end])
            # (or nev_eff == n - 2).
            R_cov = max(abs(e_bks[1] - sigma_eff), abs(e_bks[end] - sigma_eff))
            bracketed = (r_sel + abs(sigma_eff - ef_f) < R_cov - 1e-9) ||
                        (e_bks[1] < ef_f - r_sel - 1e-9 && e_bks[end] > ef_f + r_sel + 1e-9) ||
                        (length(e_bks) >= n - 2)
            info["shift_bracketed"] = bracketed
            e_out = e_sel
            c_out = Matrix{ComplexF64}(c_sel)
            eig_res, orth_err = evaluate_eigenpair_quality(H_use, S_use, e_out, c_sel)
            if !bracketed
                fallback_reason = "shift_offset_not_strictly_bracketed(ef=$(ef_f), sigma_eff=$(sigma_eff), r_sel=$(r_sel), range=[$(e_bks[1]), $(e_bks[end])])"
            end
        else
            e_out = Vector{Float64}(e_bks)
            c_out = Matrix{ComplexF64}(c_bks)
            eig_res, orth_err = evaluate_eigenpair_quality(H_use, S_use, e_out, c_bks)
        end

        info["eig_residual"] = eig_res
        info["s_orth_err"] = orth_err
        info["bks_converged"] = ok_bks
        info["bks_stats"] = bks_stats

        if isempty(fallback_reason) && (!ok_bks || !isfinite(eig_res) || eig_res >= eig_tol || !isfinite(orth_err) || orth_err >= s_orth_tol)
            fallback_reason = "post_solve_quality_gate_failed(ok=$(ok_bks), res=$(eig_res), orth=$(orth_err))"
        end
    catch ex
        fallback_reason = "fp32_solver_exception($(sprint(showerror, ex)))"
    finally
        if !isnothing(solver)
            try
                release!(solver)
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
        info["fp64_fallback_lu_peak_bytes"] = Int(get(fp64_stats, "lu_peak_bytes", 0))
    elseif !isempty(fallback_reason)
        info["fallback_reason"] = fallback_reason
        rt = shift_offset == :auto ? StallRetry.retry_after_stall(fallback_reason, shift_candidates) do delta
            near_fermi_mixed_precision(h, s, ef, nb; mode, ir_tol, eig_tol, s_orth_tol, max_ir, max_gmres, V0, allow_fallback=false,
                                       mkl_threads, shift_offset=delta, shift_candidates, probe_res_threshold, adaptive_tol, block_size, direct_solver, blr_tol)
        end : nothing
        isnothing(rt) || return rt
    end

    info["total_seconds"] = time() - t_total_start
    return e_out, c_out, info
end
