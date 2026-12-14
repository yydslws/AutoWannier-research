# Module 1 input validator & automatic dimensionality detector.
# Checks Hermiticity H(-R) == H(R)', S(-R) == S(R)', positive definiteness of S(Gamma),
# and detects periodicity dimension (1D/2D/3D) from non-zero real-space hopping range.
using LinearAlgebra, SparseArrays

function _hermitian_residual(blocks::Dict{Vector{Int}, <:SparseMatrixCSC})
    max_diff = 0.0
    missing_pair = false
    for (r, mat) in blocks
        nr = -r
        if !haskey(blocks, nr)
            nnz(mat) > 0 && maximum(abs, nonzeros(mat); init=0.0) > 1e-10 && (missing_pair = true)
            max_diff = max(max_diff, maximum(abs, nonzeros(mat); init=0.0))
            continue
        end
        diff = mat - blocks[nr]'
        nnz(diff) > 0 && (max_diff = max(max_diff, maximum(abs, nonzeros(diff); init=0.0)))
    end
    return max_diff, missing_pair
end

function detect_dimensionality(H_R::Dict{Vector{Int}, <:SparseMatrixCSC};
                               S_R=nothing, n::Int=0, tol::Float64=1e-4)
    periodic = [false, false, false]
    for (r, mat) in H_R
        all(==(0), r) && continue
        nnz(mat) == 0 && continue
        maximum(abs, nonzeros(mat); init=0.0) <= tol && continue
        for ax in 1:3
            r[ax] != 0 && (periodic[ax] = true)
        end
    end
    # Origin-invariant dispersion check for small cells: a 2D slab or 1D chain straddling the
    # z=0 / z=c cell boundary has intra-layer bonds with R[ax]=±1 (large H) yet zero Bloch
    # dispersion E(0.5 e_ax) == E(0). Verify real dispersion along every candidate axis.
    if !isnothing(S_R) && 0 < n <= 512 && any(periodic)
        eval_k(k) = begin
            Hk = Matrix(sum(cis(2π * dot(k, r)) * v for (r, v) in H_R))
            Sk = Matrix(sum(cis(2π * dot(k, r)) * v for (r, v) in S_R))
            real.(eigvals(Hermitian(0.5 * (Hk + Hk')), Hermitian(0.5 * (Sk + Sk'))))
        end
        e0 = eval_k([0.0, 0.0, 0.0])
        for ax in 1:3
            periodic[ax] || continue
            k_half = [ax == j ? 0.5 : 0.0 for j in 1:3]
            eh = eval_k(k_half)
            if maximum(abs.(eh .- e0)) <= tol
                periodic[ax] = false
            end
        end
    end
    axes_tuple = (periodic[1], periodic[2], periodic[3])
    return count(periodic), axes_tuple
end

function _check_overlap_pd(S_R::Dict{Vector{Int}, <:SparseMatrixCSC}, n::Int)
    # Build S(Gamma) = sum_R S(R)
    T0 = isempty(S_R) ? Float64 : eltype(first(values(S_R)))
    S0 = spzeros(T0, n, n)
    for (_, mat) in S_R
        S0 = S0 + mat
    end
    S0 = 0.5 * (S0 + S0')
    diag_min = minimum(real(S0[i, i]) for i in 1:n)
    if diag_min <= 0.0
        return false, diag_min, "diagonal"
    end
    if n <= 1024
        ev_min = eigmin(Hermitian(Matrix(S0)))
        return ev_min > 1e-10, Float64(ev_min), "dense_eigmin"
    end
    # For large sparse matrices, avoid dense conversion; check sparse Cholesky / diagonal dominance guard.
    # Sparse real-part Cholesky on S(Gamma) (which is real symmetric for real-space S(R)).
    if n <= 50_000 && (T0 <: Real || maximum(x -> abs(imag(x)), nonzeros(S0); init=0.0) <= 1e-12)
        F = cholesky(Symmetric(T0 <: Real ? S0 : real.(S0)); check=false)
        return issuccess(F), Float64(diag_min), "sparse_cholesky"
    end
    return true, Float64(diag_min), "diagonal_only"
end

function validate_ao_inputs(d; hermitian_tol::Float64=1e-4, check_pd::Bool=true)
    d.n > 0 || error("[ERR_INPUT_INVALID] Input orbital dimension must be positive")
    !isempty(d.H) || error("[ERR_INPUT_INVALID] Input Hamiltonian H(R) is empty")
    !isempty(d.S) || error("[ERR_INPUT_INVALID] Input overlap S(R) is empty")

    h_res, h_miss = _hermitian_residual(d.H)
    if h_res > hermitian_tol
        error("[ERR_NON_HERMITIAN] Hamiltonian violates H(-R) == H(R)' (max residual $(round(h_res; sigdigits=4)) eV, missing_pair=$h_miss)")
    end
    s_res, s_miss = _hermitian_residual(d.S)
    if s_res > hermitian_tol
        error("[ERR_NON_HERMITIAN] Overlap matrix violates S(-R) == S(R)' (max residual $(round(s_res; sigdigits=4)), missing_pair=$s_miss)")
    end

    pd_ok, s_min, pd_method = check_pd ? _check_overlap_pd(d.S, d.n) : (true, NaN, "skipped")
    if !pd_ok
        error("[ERR_S_NOT_PD] Overlap matrix S(Gamma) is not positive definite (min=$(s_min), method=$(pd_method))")
    end

    dim, periodic_axes = detect_dimensionality(d.H; S_R=d.S, n=d.n)
    return Dict{String,Any}(
        "status" => "ok",
        "dimension" => dim,
        "periodic_axes" => collect(periodic_axes),
        "H_hermitian_residual_eV" => h_res,
        "S_hermitian_residual" => s_res,
        "S_gamma_pd_ok" => pd_ok,
        "S_gamma_min_metric" => s_min,
        "S_gamma_pd_method" => pd_method,
    )
end
