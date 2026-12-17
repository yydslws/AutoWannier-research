using Arpack, Pardiso, LinearMaps
include("eigen_cache.jl")
include("block_krylov_schur.jl")
using ..scdm_utils: construct_linear_map, s_orthonormal_eigenpairs

function _bloch_union_hermitian(blocks, k, ::Type{T}) where {T<:Union{Float64,ComplexF64}}
    isempty(blocks) && error("Cannot assemble Bloch matrix from empty block dictionary")
    first_v = first(values(blocks))
    n = size(first_v, 1)
    V = promote_type(Float64, eltype(first_v))
    for v in values(blocks)
        V = promote_type(V, eltype(v))
    end
    mats = Vector{SparseMatrixCSC{V,Int}}()
    phases = T[]
    sizehint!(mats, length(blocks))
    sizehint!(phases, length(blocks))
    for (r, v) in blocks
        sp = v isa SparseMatrixCSC{V,Int} ? v : SparseMatrixCSC{V,Int}(v isa SparseMatrixCSC ? v : sparse(v))
        size(sp) == (n, n) || throw(DimensionMismatch("Block size $(size(sp)) != ($n, $n)"))
        push!(mats, sp)
        if T === Float64
            push!(phases, Float64(round(cos(2π * dot(k, r)))))
        else
            push!(phases, cis(2π * dot(k, r)))
        end
    end
    return _bloch_union_hermitian_typed(mats, phases, n, T)
end

function _bloch_union_hermitian_typed(
    mats::Vector{SparseMatrixCSC{V,Int}},
    phases::Vector{T},
    n::Int,
    ::Type{T},
) where {V,T<:Union{Float64,ComplexF64}}
    # Two-pass union assembly with zero intermediate full-size CSC temporaries (fully specialized on V, T):
    seen = zeros(Int, n)
    dir_cp = Vector{Int}(undef, n + 1)
    dir_cp[1] = 1
    @inbounds for j in 1:n
        cnt = 0
        for sp in mats
            cp, rv = sp.colptr, sp.rowval
            for p in cp[j]:(cp[j + 1] - 1)
                row = rv[p]
                if seen[row] != j
                    seen[row] = j
                    cnt += 1
                end
            end
        end
        dir_cp[j + 1] = dir_cp[j] + cnt
    end
    nnz_dir = dir_cp[n + 1] - 1
    dir_rv = Vector{Int}(undef, nnz_dir)
    dir_val = zeros(T, nnz_dir)
    fill!(seen, 0)
    pos_map = zeros(Int, n)
    @inbounds for j in 1:n
        q = dir_cp[j]
        for (idx_m, sp) in enumerate(mats)
            ph = phases[idx_m]
            cp, rv, nz = sp.colptr, sp.rowval, sp.nzval
            for p in cp[j]:(cp[j + 1] - 1)
                row = rv[p]
                val = T === Float64 ? ph * Float64(real(nz[p])) : ph * ComplexF64(nz[p])
                if seen[row] != j
                    seen[row] = j
                    pos_map[row] = q
                    dir_rv[q] = row
                    dir_val[q] = val
                    q += 1
                else
                    dir_val[pos_map[row]] += val
                end
            end
        end
        # Zero-allocation in-place insertion sort for column j (typical nnz/col ~ 100-500, nearly sorted)
        lo, hi = dir_cp[j], dir_cp[j + 1] - 1
        for p in (lo + 1):hi
            rkey = dir_rv[p]
            vkey = dir_val[p]
            q2 = p - 1
            while q2 >= lo && dir_rv[q2] > rkey
                dir_rv[q2 + 1] = dir_rv[q2]
                dir_val[q2 + 1] = dir_val[q2]
                q2 -= 1
            end
            dir_rv[q2 + 1] = rkey
            dir_val[q2 + 1] = vkey
        end
    end

    # Now dir_A = SparseMatrixCSC(n, n, dir_cp, dir_rv, dir_val) is EXACT sum_R ph_R * B_R
    # with only ONE sparse allocation. Build 0.5 * (dir_A + dir_A') in a single merged pass!
    # Build transpose row counts of dir_A:
    tr_cp = zeros(Int, n + 1)
    @inbounds for p in 1:nnz_dir
        tr_cp[dir_rv[p] + 1] += 1
    end
    tr_cp[1] = 1
    @inbounds for j in 1:n
        tr_cp[j + 1] += tr_cp[j]
    end
    tr_rv = Vector{Int}(undef, nnz_dir)
    tr_val = Vector{T}(undef, nnz_dir)
    tr_next = copy(tr_cp)
    @inbounds for j in 1:n
        for p in dir_cp[j]:(dir_cp[j + 1] - 1)
            row = dir_rv[p]
            q = tr_next[row]
            tr_rv[q] = j
            tr_val[q] = T === Float64 ? dir_val[p] : conj(dir_val[p])
            tr_next[row] = q + 1
        end
    end
    # Note: because j runs 1..n in ascending order, every column of tr is ALREADY sorted!

    # Merge sorted columns of dir and tr into final Hermitian CSC:
    out_cp = Vector{Int}(undef, n + 1)
    out_cp[1] = 1
    @inbounds for j in 1:n
        id, id_end = dir_cp[j], dir_cp[j + 1] - 1
        it, it_end = tr_cp[j], tr_cp[j + 1] - 1
        cnt = 0
        while id <= id_end && it <= it_end
            rd, rt = dir_rv[id], tr_rv[it]
            if rd == rt
                cnt += 1; id += 1; it += 1
            elseif rd < rt
                cnt += 1; id += 1
            else
                cnt += 1; it += 1
            end
        end
        cnt += (id_end - id + 1) + (it_end - it + 1)
        out_cp[j + 1] = out_cp[j] + cnt
    end
    nnz_out = out_cp[n + 1] - 1
    out_rv = Vector{Int}(undef, nnz_out)
    out_val = Vector{T}(undef, nnz_out)
    @inbounds for j in 1:n
        id, id_end = dir_cp[j], dir_cp[j + 1] - 1
        it, it_end = tr_cp[j], tr_cp[j + 1] - 1
        q = out_cp[j]
        while id <= id_end && it <= it_end
            rd, rt = dir_rv[id], tr_rv[it]
            if rd == rt
                out_rv[q] = rd
                v = 0.5 * (dir_val[id] + tr_val[it])
                out_val[q] = (T === ComplexF64 && rd == j) ? ComplexF64(real(v), 0.0) : v
                id += 1; it += 1; q += 1
            elseif rd < rt
                out_rv[q] = rd
                out_val[q] = 0.5 * dir_val[id]
                id += 1; q += 1
            else
                out_rv[q] = rt
                out_val[q] = 0.5 * tr_val[it]
                it += 1; q += 1
            end
        end
        while id <= id_end
            out_rv[q] = dir_rv[id]
            out_val[q] = 0.5 * dir_val[id]
            id += 1; q += 1
        end
        while it <= it_end
            out_rv[q] = tr_rv[it]
            out_val[q] = 0.5 * tr_val[it]
            it += 1; q += 1
        end
    end
    return SparseMatrixCSC{T,Int}(n, n, out_cp, out_rv, out_val)
end

function bloch_sparse(blocks, k)
    return _bloch_union_hermitian(blocks, k, ComplexF64)
end

function _nf_is_trim_k(k; atol::Float64=1e-9)
    return all(x -> abs(2.0 * Float64(x) - round(2.0 * Float64(x))) <= atol, k)
end

function bloch_sparse_real(blocks, k)
    # Only call when blocks are real and k is TRIM (2k in Z^3, so exp(i 2pi k.R) = +-1)
    return _bloch_union_hermitian(blocks, k, Float64)
end

function _nf_is_effectively_real(a::SparseMatrixCSC; atol::Float64=1e-12)
    eltype(a) <: Real && return true
    return maximum(x -> abs(imag(x)), nonzeros(a); init=0.0) <= atol
end

function _nf_is_effectively_real(a::AbstractMatrix; atol::Float64=1e-12)
    eltype(a) <: Real && return true
    return maximum(x -> abs(imag(x)), a; init=0.0) <= atol
end

function _nf_to_real_sym(a::SparseMatrixCSC)
    ar = eltype(a) <: Real ? SparseMatrixCSC{Float64,Int}(a) :
         SparseMatrixCSC{Float64,Int}(a.m, a.n, copy(a.colptr), copy(a.rowval), Float64.(real.(a.nzval)))
    return 0.5 .* (ar + transpose(ar))
end

function _nf_to_real_sym(a::AbstractMatrix)
    ar = Float64.(real.(a))
    return 0.5 .* (ar + transpose(ar))
end

"""Explicitly verify that both H(k) and S(k) are real AND symmetric (never true for complex SOC/magnetic H(k))."""
function _nf_is_real_symmetric_hs(h, s; atol_imag::Float64=1e-12, atol_sym::Float64=1e-10)
    size(h, 1) == size(h, 2) && size(s) == size(h) || return false
    _nf_is_effectively_real(h; atol=atol_imag) || return false
    _nf_is_effectively_real(s; atol=atol_imag) || return false
    hr = h isa SparseMatrixCSC ? (eltype(h) <: Real ? h : SparseMatrixCSC(h.m, h.n, h.colptr, h.rowval, real.(h.nzval))) : real.(h)
    sr = s isa SparseMatrixCSC ? (eltype(s) <: Real ? s : SparseMatrixCSC(s.m, s.n, s.colptr, s.rowval, real.(s.nzval))) : real.(s)
    h_scale = max(1.0, norm(hr, Inf))
    s_scale = max(1.0, norm(sr, Inf))
    return norm(hr - transpose(hr), Inf) <= atol_sym * h_scale &&
           norm(sr - transpose(sr), Inf) <= atol_sym * s_scale
end

function _nf_pardiso_iparm2()
    v = strip(get(ENV, "AW_PARDISO_IPARM2", "3"))
    return something(tryparse(Int, v), 3)
end

function _nf_pardiso_iparm8()
    # Verified on w003 MKL 2025.0.1: iparm(8)=0 skips redundant iterative refinement when no
    # perturbed pivots occur (3.6x faster Phase-33 solve, res ~1e-12) and auto-refines on
    # perturbed pivots; iparm(8)=-1 turns on slow extended-precision accumulation (~9x slower).
    v = strip(get(ENV, "AW_PARDISO_IPARM8", "0"))
    return something(tryparse(Int, v), 0)
end

"""Reusable Phase-11 symbolic analysis pool (separate handles for real -2 and complex -4)."""
mutable struct PardisoSymbolicEntry
    ps::Union{Nothing,MKLPardisoSolver}
    n::Int
    mtype::Pardiso.MatrixType
    colptr::Vector{Int}
    rowval::Vector{Int}
    peak_bytes::Int
    analyzed::Bool
end

PardisoSymbolicEntry(mtype::Pardiso.MatrixType) =
    PardisoSymbolicEntry(nothing, 0, mtype, Int[], Int[], 0, false)

mutable struct PardisoSymbolicPool
    real_entry::PardisoSymbolicEntry
    complex_entry::PardisoSymbolicEntry
    phase11_count::Int
    phase11_reused::Int
end

PardisoSymbolicPool() = PardisoSymbolicPool(
    PardisoSymbolicEntry(Pardiso.REAL_SYM_INDEF),
    PardisoSymbolicEntry(Pardiso.COMPLEX_HERM_INDEF),
    0, 0,
)

function _release_entry!(e::PardisoSymbolicEntry)
    if !isnothing(e.ps)
        try
            set_phase!(e.ps, Pardiso.RELEASE_ALL)
            pardiso(e.ps)
        catch
        end
        e.ps = nothing
        e.n = 0
        empty!(e.colptr)
        empty!(e.rowval)
        e.peak_bytes = 0
        e.analyzed = false
    end
    return nothing
end

function release!(pool::PardisoSymbolicPool)
    _release_entry!(pool.real_entry)
    _release_entry!(pool.complex_entry)
    return nothing
end

function _configure_pardiso!(ps::MKLPardisoSolver, mtype::Pardiso.MatrixType;
                             iparm2::Int=_nf_pardiso_iparm2(),
                             iparm8::Int=_nf_pardiso_iparm8(),
                             mkl_threads::Union{Nothing,Int}=nothing)
    set_matrixtype!(ps, mtype)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    set_iparm!(ps, 2, iparm2)
    set_iparm!(ps, 8, iparm8)
    if !isnothing(mkl_threads) && mkl_threads > 0
        set_nprocs!(ps, mkl_threads)
    end
    return ps
end

function _sparse_solver_mode(n::Int, nb::Int)
    mode = lowercase(strip(get(ENV, "AW_SPARSE_SOLVER", "auto")))
    if mode == "block_krylov" || mode == "bks"
        return :block_krylov
    elseif mode == "arpack"
        return :arpack
    else
        # Auto-enable multi-RHS Block Krylov-Schur on large sparse systems (3x+ faster at FP64 machine precision)
        return (n >= 4096 && nb >= 16) ? :block_krylov : :arpack
    end
end

function _dense_blas_threads(n::Int)
    n < 512 && return BLAS.get_num_threads()
    env_t = get(ENV, "AW_DENSE_BLAS_THREADS", get(ENV, "MKL_NUM_THREADS", ""))
    parsed = tryparse(Int, strip(env_t))
    return !isnothing(parsed) && parsed > 0 ? parsed : Sys.CPU_THREADS
end

function near_fermi(
    h, s, ef, nb;
    dense::Bool=false,
    tol::Float64=1e-11,
    sym_pool::Union{Nothing,PardisoSymbolicPool}=nothing,
    inertia_out::Union{Nothing,Base.RefValue{Int}}=nothing,
    peak_lu_out::Union{Nothing,Base.RefValue{Int}}=nothing,
    V0::Union{Nothing,AbstractMatrix}=nothing,
    stats::Union{Nothing,Dict{String,Any}}=nothing,
    mkl_threads::Union{Nothing,Int}=nothing,
)
    n = size(h, 1)
    disable_trim_real = lowercase(strip(get(ENV, "AW_DISABLE_TRIM_REAL", "0"))) in ("1", "true", "yes")
    real_sym = !disable_trim_real && _nf_is_real_symmetric_hs(h, s)

    if dense
        1 <= nb <= n || error("Invalid number of interior eigenpairs")
        prev_blas = BLAS.get_num_threads()
        target_blas = _dense_blas_threads(n)
        if target_blas != prev_blas
            BLAS.set_num_threads(target_blas)
        end
        try
            f = if real_sym
                eigen(Symmetric(Matrix(_nf_to_real_sym(h))), Symmetric(Matrix(_nf_to_real_sym(s))))
            else
                eigen(Hermitian(Matrix{ComplexF64}(h)), Hermitian(Matrix{ComplexF64}(s)))
            end
            if !isnothing(inertia_out)
                inertia_out[] = count(<(Float64(ef)), f.values)
            end
            if !isnothing(stats)
                stats["backend"] = real_sym ? "dense_dsygvd" : "dense_zhegvd"
                stats["is_real"] = real_sym
            end
            if nb == n
                return Vector{Float64}(f.values), Matrix{ComplexF64}(f.vectors)
            end
            ids = sort(partialsortperm(abs.(f.values .- ef), 1:nb))
            return Vector{Float64}(f.values[ids]), Matrix{ComplexF64}(f.vectors[:, ids])
        finally
            if BLAS.get_num_threads() != prev_blas
                BLAS.set_num_threads(prev_blas)
            end
        end
    end

    1 <= nb < n - 1 || error("Invalid number of interior eigenpairs")

    if real_sym
        H_use = _nf_to_real_sym(h)
        S_use = _nf_to_real_sym(s)
        A = H_use - Float64(ef) * S_use
        mtype = Pardiso.REAL_SYM_INDEF
        T = Float64
    else
        H_use = h isa SparseMatrixCSC{ComplexF64,Int} ? h : SparseMatrixCSC{ComplexF64,Int}(h)
        S_use = s isa SparseMatrixCSC{ComplexF64,Int} ? s : SparseMatrixCSC{ComplexF64,Int}(s)
        A = H_use - ComplexF64(ef) * S_use
        mtype = Pardiso.COMPLEX_HERM_INDEF
        T = ComplexF64
    end

    own_ps = isnothing(sym_pool)
    local ps::MKLPardisoSolver
    local A_pardiso
    reused_p11 = false
    t_p11 = 0.0
    t_p22 = 0.0

    prev_blas_fact = BLAS.get_num_threads()
    if prev_blas_fact > 1
        BLAS.set_num_threads(1)
    end
    try
        b0 = zeros(T, n)
        if own_ps
            ps = MKLPardisoSolver()
            _configure_pardiso!(ps, mtype; mkl_threads=mkl_threads)
            A_pardiso = get_matrix(ps, A, :N)
            t_p11 = @elapsed begin
                set_phase!(ps, Pardiso.ANALYSIS)
                pardiso(ps, A_pardiso, b0)
            end
            t_p22 = @elapsed begin
                set_phase!(ps, Pardiso.NUM_FACT)
                pardiso(ps, A_pardiso, b0)
            end
        else
            entry = real_sym ? sym_pool.real_entry : sym_pool.complex_entry
            can_check = entry.analyzed && !isnothing(entry.ps) && entry.n == n && entry.mtype == mtype
            ps = can_check ? entry.ps : _configure_pardiso!(MKLPardisoSolver(), mtype; mkl_threads=mkl_threads)
            A_pardiso = get_matrix(ps, A, :N)
            if can_check && (A_pardiso.colptr == entry.colptr) && (A_pardiso.rowval == entry.rowval)
                reused_p11 = true
                sym_pool.phase11_reused += 1
                if !isnothing(mkl_threads) && mkl_threads > 0
                    set_nprocs!(ps, mkl_threads)
                end
                t_p22 = @elapsed begin
                    set_phase!(ps, Pardiso.NUM_FACT)
                    pardiso(ps, A_pardiso, b0)
                end
            else
                if can_check
                    _release_entry!(entry)
                    ps = _configure_pardiso!(MKLPardisoSolver(), mtype; mkl_threads=mkl_threads)
                    A_pardiso = get_matrix(ps, A, :N)
                end
                t_p11 = @elapsed begin
                    set_phase!(ps, Pardiso.ANALYSIS)
                    pardiso(ps, A_pardiso, b0)
                end
                t_p22 = @elapsed begin
                    set_phase!(ps, Pardiso.NUM_FACT)
                    pardiso(ps, A_pardiso, b0)
                end
                entry.ps = ps
                entry.n = n
                entry.mtype = mtype
                entry.colptr = copy(A_pardiso.colptr)
                entry.rowval = copy(A_pardiso.rowval)
                entry.analyzed = true
                sym_pool.phase11_count += 1
            end
        end

        lu_peak_kb = max(Int(get_iparm(ps, 15)), Int(get_iparm(ps, 16)) + Int(get_iparm(ps, 17)))
        lu_peak_bytes = max(0, lu_peak_kb) * 1024
        if !own_ps
            entry = real_sym ? sym_pool.real_entry : sym_pool.complex_entry
            entry.peak_bytes = max(entry.peak_bytes, lu_peak_bytes)
        end
        if !isnothing(peak_lu_out)
            peak_lu_out[] = lu_peak_bytes
        end

        sigma_use = Float64(ef)
        n_pert = Int(get_iparm(ps, 14))
        if n_pert > 0
            # Exact eigenvalue pole (H - sigma*S singular): detune shift on the same symbolic pattern
            for delta_sig in (1.37e-3, -2.91e-3, 6.13e-3)
                sig_try = Float64(ef) + delta_sig
                A_try = real_sym ? (H_use - sig_try * S_use) : (H_use - ComplexF64(sig_try) * S_use)
                A_p_try = get_matrix(ps, A_try, :N)
                if A_p_try.colptr == A_pardiso.colptr && A_p_try.rowval == A_pardiso.rowval
                    @warn "Pardiso detected perturbed_pivots=$(n_pert) at sigma=$(round(sigma_use; digits=6)) eV (eigenvalue pole); detuning shift by $(round(delta_sig*1e3; digits=2)) meV"
                    A_pardiso = A_p_try
                    t_p22 += @elapsed begin
                        set_phase!(ps, Pardiso.NUM_FACT)
                        pardiso(ps, A_pardiso, b0)
                    end
                    sigma_use = sig_try
                    n_pert = Int(get_iparm(ps, 14))
                    n_pert == 0 && break
                end
            end
        end

        # Free exact inertia from REAL_SYM_INDEF factorization at TRIM/real k-points (only if unshifted & unperturbed)!
        if real_sym && !isnothing(inertia_out) && sigma_use == Float64(ef) && n_pert == 0
            neg = Int(get_iparm(ps, 23))
            pos = Int(get_iparm(ps, 22))
            if neg + pos == n
                inertia_out[] = neg
            end
        end

        if !isnothing(stats)
            stats["is_real"] = real_sym
            stats["mtype"] = Int(mtype)
            stats["reused_phase11"] = reused_p11
            stats["t_phase11"] = t_p11
            stats["t_phase22"] = t_p22
            stats["lu_peak_bytes"] = lu_peak_bytes
            stats["perturbed_pivots"] = n_pert
            stats["sigma_used"] = sigma_use
        end

        if _sparse_solver_mode(n, nb) == :block_krylov
            e_bks, c_bks, ok, res_bks = block_krylov_schur_si(
                H_use, S_use, ps, A_pardiso, sigma_use, nb;
                residual_tol=1e-7, V0=V0, stats=stats,
            )
            if ok
                return Vector{Float64}(e_bks), Matrix{ComplexF64}(c_bks)
            end
            @warn "Block Krylov-Schur did not reach 1e-7 residual (got $res_bks); falling back to Arpack on same LU factorization"
        end

        op = LinearMap{T}(
            (y, x) -> begin
                set_phase!(ps, Pardiso.SOLVE_ITERATIVE_REFINE)
                pardiso(ps, y, A_pardiso, S_use * x)
            end,
            n;
            ismutating=true,
        )
        ncv_use = min(n, max(2 * nb + 1, nb + 32))
        d, x, nconv = eigs(op; nev=nb, ncv=ncv_use, which=:LM, tol=tol, maxiter=2000)
        nconv >= nb || error("Only $nconv of $nb eigenpairs converged")
        # Extract S-independent span (handling real-ARPACK conjugate/duplicate columns via real+imag split)
        function _rr_extract(x_in)
            Xm = if eltype(x_in) <: Complex && T <: Real
                # Separate real & imaginary parts of complex conjugate pairs so span is preserved strictly
                cols = Vector{Vector{ComplexF64}}()
                for j in 1:size(x_in, 2)
                    vj = Vector{ComplexF64}(x_in[:, j])
                    if maximum(abs, imag.(vj)) > 1e-10 * max(1.0, norm(vj))
                        push!(cols, ComplexF64.(real.(vj)))
                        push!(cols, ComplexF64.(imag.(vj)))
                    else
                        push!(cols, ComplexF64.(real.(vj)))
                    end
                end
                reduce(hcat, cols)
            else
                Matrix{ComplexF64}(x_in)
            end
            G_raw = Xm' * (S_use * Xm)
            Fg = eigen(Hermitian(0.5 .* (G_raw .+ G_raw')))
            g_thr = max(1e-10, 1e-10 * maximum(Fg.values))
            g_keep = findall(>(g_thr), Fg.values)
            return Xm, Fg, g_keep
        end
        Xm, Fg, g_keep = _rr_extract(x)
        if length(g_keep) < nb && ncv_use < min(n, 3 * nb + 24)
            @warn "ARPACK Ritz span rank $(length(g_keep)) < $nb; retrying with larger ncv=$(min(n, 3 * nb + 24))"
            d, x, nconv = eigs(op; nev=nb + 8, ncv=min(n, 3 * nb + 24), which=:LM, tol=tol, maxiter=2500)
            Xm, Fg, g_keep = _rr_extract(x)
        end
        if length(g_keep) >= nb
            Q_s = Xm * (Fg.vectors[:, g_keep] * Diagonal(1.0 ./ sqrt.(Fg.values[g_keep])))
            H_sub = Q_s' * (H_use * Q_s)
            Fh = eigen(Hermitian(0.5 .* (H_sub .+ H_sub')))
            ord_rr = sortperm(abs.(Fh.values .- Float64(ef)))[1:nb]
            ord_rr = ord_rr[sortperm(Fh.values[ord_rr])]
            e = Float64.(Fh.values[ord_rr])
            c = Matrix{ComplexF64}(Q_s * Fh.vectors[:, ord_rr])
        else
            e, c = s_orthonormal_eigenpairs(real.(inv.(d[1:nb])) .+ sigma_use, Matrix{ComplexF64}(x[:, 1:nb]), S_use)
        end
        sc = S_use * c
        defect = H_use * c - sc * Diagonal(e)
        residual = maximum(norm(view(defect, :, i)) / max(norm(view(sc, :, i)), eps()) for i in eachindex(e))
        residual < 1e-7 || error("Interior eigenpair residual $residual eV")
        return e, c
    finally
        if BLAS.get_num_threads() != prev_blas_fact
            BLAS.set_num_threads(prev_blas_fact)
        end
        if own_ps && @isdefined(ps)
            set_phase!(ps, Pardiso.RELEASE_ALL)
            pardiso(ps)
        end
    end
end

# A request directory is unique to one batch. Array workers read the same immutable request.
function shard_request(deeph, ks, ef, nb; channel=nothing)
    req = Dict{String,Any}("input" => realpath(deeph), "points" => collect(eachcol(ks)), "ef" => ef, "nb" => nb)
    if !isnothing(channel) && !isempty(string(channel))
        req["spin_channel"] = string(channel)
    end
    return req
end

function local_shards(dir, request, workers, cpus; cache=nothing)
    path = joinpath(dir, "request.json")
    open(io -> JSON.print(io, request), path, "w")
    cache_env = isnothing(cache) ? "" : abspath(cache)
    solver = joinpath(@__DIR__, "../experiments/sparse-m0/kworker.jl")
    mkl_t = max(1, cpus ÷ workers)
    julia_t = min(mkl_t, 8)
    threads_s = string(mkl_t)
    @sync for id in 1:workers
        indices = collect(id:workers:length(request["points"]))
        isempty(indices) && continue
        cmd = `$(Base.julia_cmd()) -t $julia_t --project=$(dirname(Base.active_project())) $solver $path $indices`
        # Keep OPENBLAS_NUM_THREADS=1 to prevent OpenBLAS spin contention with MKL Pardiso OpenMP threads.
        @async Base.run(addenv(cmd,
            "AW_WORKER_CACHE" => cache_env,
            "MKL_NUM_THREADS" => threads_s,
            "OMP_NUM_THREADS" => threads_s,
            "OPENBLAS_NUM_THREADS" => "1",
        ))
    end
end

function read_shards(dir, request)
    stored = read(joinpath(dir, "request.json"), String)
    JSON.parse(stored) == request || error("Shard request does not match the current solve")
    return map(eachindex(request["points"])) do idx
        h5open(joinpath(dir, "k-$idx.h5"), "r") do f
            read(f["request"]) == stored && read(f["index"]) == idx || error("Wrong k shard")
            return read(f["energy"]), read(f["vectors"]), read(f["peak_bytes"])
        end
    end
end

struct LazyBlochS{M<:SparseMatrixCSC} <: AbstractVector{SparseMatrixCSC{ComplexF64,Int}}
    S_R::Dict{Vector{Int}, M}
    ks::Matrix{Float64}
end
Base.size(L::LazyBlochS) = (size(L.ks, 2),)
Base.getindex(L::LazyBlochS, i::Int) = bloch_sparse(L.S_R, L.ks[:, i])

function _choose_packed_workers(n::Int, n_missing_unique::Int, cpus::Int, budget::Int,
                                est_worker_bytes::Int, max_k_workers::Int)
    (n_missing_unique < 2 || cpus < 2 || est_worker_bytes <= 0) && return 1
    mem_workers = max(1, floor(Int, 0.72 * budget / est_worker_bytes))
    # Ensure each packed worker retains enough MKL threads for fast sparse LU factorization
    min_threads = n >= 40000 ? 6 : (n >= 10000 ? 4 : 2)
    cpu_workers = max(1, cpus ÷ min_threads)
    # Cap concurrency on very large systems to avoid memory-bandwidth saturation
    bw_cap = n >= 40000 ? 3 : (n >= 10000 ? 4 : cpus)
    return min(mem_workers, cpu_workers, bw_cap, max_k_workers, n_missing_unique)
end

function prepare_interior(config, H_R, S_R, B, pos, deeph, ks, mesh, build_neighbors)
    ef = Float64(config["fermi_level"])
    nb = Int(get(config, "num_band", 32))
    dense = config["eigensolver"] == "dense_interior"
    channel = get(config, "spin_channel", nothing)
    trs = is_real_hs(H_R, S_R)
    nk = size(ks, 2)
    E = Vector{Vector{Float64}}(undef, nk)
    C = Vector{Matrix{ComplexF64}}(undef, nk)
    peaks = Vector{Int}(undef, nk)
    cpus = Int(get(config, "node_cpus", 24))
    peak_cfg = get(config, "single_k_peak_bytes", nothing)
    budget = Int(get(config, "node_memory_bytes", 93 * 2^30))
    max_k_workers = Int(get(config, "max_k_workers", cpus))
    shards = get(config, "k_shard_dir", get(ENV, "AW_K_SHARDS", nothing))
    cache = get(config, "eigen_cache_dir", get(ENV, "AW_EIGEN_CACHE", nothing))
    directory = eigen_cache_directory(cache, deeph; channel)
    n = size(first(values(H_R)), 1)
    lazy_s = n > 4096
    S_eager = lazy_s ? SparseMatrixCSC{ComplexF64,Int}[] : Vector{SparseMatrixCSC{ComplexF64,Int}}(undef, nk)
    use_warmstart = Bool(get(config, "bks_warmstart", lowercase(strip(get(ENV, "AW_BKS_WARMSTART", "0"))) in ("1", "true", "yes")))
    disable_packing = lowercase(strip(get(ENV, "AW_DISABLE_K_PACKING", "0"))) in ("1", "true", "yes")

    isdefined(Main, :RunTiming) && Main.RunTiming.phase!("k_solve")
    solve_seconds = @elapsed begin
        if !dense && shards !== nothing
            request = shard_request(deeph, ks, ef, nb; channel=channel)
            results = read_shards(shards, request)
            for (idx, (e, c, peak_bytes)) in enumerate(results)
                E[idx] = e; C[idx] = c; peaks[idx] = peak_bytes
                lazy_s || (S_eager[idx] = bloch_sparse(S_R, ks[:, idx]))
            end
        else
            # Identify irreducible unique k-points (fold TRS k <-> -k before solving or packing!)
            # and check which ones are cache misses.
            canonical_owner = Dict{NTuple{3,Int64}, Int}()
            solve_order = Int[]
            trs_partner_of = Dict{Int, Int}()
            for ik in 1:nk
                kn = _normalize_k(ks[:, ik])
                ki = _k_ints(kn)
                if trs
                    kn_neg = _trs_k(kn)
                    ki_neg = _k_ints(kn_neg)
                    if ki != ki_neg && haskey(canonical_owner, ki_neg)
                        trs_partner_of[ik] = canonical_owner[ki_neg]
                        continue
                    end
                end
                canonical_owner[ki] = ik
                push!(solve_order, ik)
            end

            # Partition unique k-points into cache hits vs cache misses.
            miss_unique = Int[]
            hit_unique = Int[]
            for ik in solve_order
                st = probe_eigenpair(directory, ks[:, ik], ef, nb, dense; trs=trs)
                if st in (:exact, :trs, :superset, :superset_trs)
                    push!(hit_unique, ik)
                else
                    push!(miss_unique, ik)
                end
            end

            # Load cache hits immediately.
            for ik in hit_unique
                k = ks[:, ik]
                e, c = cached_eigenpairs(directory, k, ef, nb, dense; trs=trs) do
                    error("Unexpected cache miss after probe")
                end
                E[ik] = e; C[ik] = c; peaks[ik] = Sys.maxrss()
                lazy_s || (S_eager[ik] = bloch_sparse(S_R, k))
            end

            sym_pool = PardisoSymbolicPool()
            try
                # Helper to solve a single k-point in-process with Phase-11 symbolic reuse + TRIM real solver + free TRIM inertia!
                function _solve_inproc!(ik::Int; V0_in=nothing)
                    k = ks[:, ik]
                    s_local = lazy_s ? nothing : bloch_sparse(S_R, k)
                    inertia_ref = Ref(-1)
                    lu_peak_ref = Ref(0)
                    e, c = cached_eigenpairs(directory, k, ef, nb, dense; trs=trs) do
                        use_real_asm = trs && _nf_is_trim_k(k)
                        if use_real_asm
                            s_use = bloch_sparse_real(S_R, k)
                            h_use = bloch_sparse_real(H_R, k)
                            near_fermi(h_use, s_use, ef, nb; dense=dense, sym_pool=sym_pool,
                                       inertia_out=inertia_ref, peak_lu_out=lu_peak_ref, V0=V0_in)
                        else
                            s_use = isnothing(s_local) ? bloch_sparse(S_R, k) : s_local
                            h_use = bloch_sparse(H_R, k)
                            near_fermi(h_use, s_use, ef, nb; dense=dense, sym_pool=sym_pool,
                                       inertia_out=inertia_ref, peak_lu_out=lu_peak_ref, V0=V0_in)
                        end
                    end
                    if inertia_ref[] >= 0 && !isnothing(directory)
                        cached_inertia(() -> inertia_ref[], directory, k, ef; trs=trs)
                    end
                    E[ik] = e; C[ik] = c; peaks[ik] = Sys.maxrss()
                    lazy_s || (S_eager[ik] = s_local)
                    return lu_peak_ref[], (trs && _nf_is_trim_k(k))
                end

                # Decide whether memory-aware multi-k node packing is beneficial & safe for remaining misses.
                remaining = copy(miss_unique)
                if !dense && !disable_packing && length(remaining) >= 2 && (n >= 4096 || !isnothing(peak_cfg))
                    est_worker_bytes = if !isnothing(peak_cfg)
                        Int(peak_cfg)
                    else
                        # Solve 1 probe k-point (preferring TRIM Gamma so its inertia is cached for free!)
                        # to obtain an exact MKL Pardiso LU peak-memory measurement before packing.
                        probe_pos = something(findfirst(ik -> _nf_is_trim_k(ks[:, ik]), remaining), 1)
                        probe_ik = popat!(remaining, probe_pos)
                        rss_before = Sys.maxrss()
                        lu_bytes, was_real = _solve_inproc!(probe_ik)
                        # Complex non-TRIM LU takes ~1.8-2.0x real TRIM LU peak memory.
                        est_complex_lu = was_real ? 2 * lu_bytes : lu_bytes
                        # Base per-worker process memory (~RSS of loaded H_R/S_R + Julia runtime + safety margin).
                        base_bytes = max(rss_before, 512 * 2^20)
                        round(Int, 1.15 * (base_bytes + est_complex_lu))
                    end

                    workers = _choose_packed_workers(n, length(remaining), cpus, budget, est_worker_bytes, max_k_workers)
                    # Only launch subprocess workers when >= 2 workers fit AND enough work amortizes worker startup.
                    if workers >= 2 && (length(remaining) >= workers) && (n >= 8000 || !isnothing(peak_cfg))
                        # Release parent symbolic pool before spawning packed workers so RAM stays minimal!
                        release!(sym_pool)
                        ks_sub = ks[:, remaining]
                        request = shard_request(deeph, ks_sub, ef, nb; channel=channel)
                        results = mktempdir() do dir
                            local_shards(dir, request, workers, cpus; cache=cache)
                            read_shards(dir, request)
                        end
                        for (pos_i, ik) in enumerate(remaining)
                            e, c, peak_bytes = results[pos_i]
                            E[ik] = e; C[ik] = c; peaks[ik] = peak_bytes
                            lazy_s || (S_eager[ik] = bloch_sparse(S_R, ks[:, ik]))
                        end
                        empty!(remaining)
                    end
                end

                # Solve any remaining unique k-points in-process with Phase-11 symbolic reuse
                # (and optional adjacent-k BKS warm start).
                prev_c = nothing
                for ik in remaining
                    V0_in = (use_warmstart && !dense) ? prev_c : nothing
                    _solve_inproc!(ik; V0_in=V0_in)
                    prev_c = C[ik]
                end

                # Populate TRS partners (-k -> conj(C(k)), same E(k)) at zero solve cost!
                for (ik, owner_ik) in trs_partner_of
                    E[ik] = copy(E[owner_ik])
                    C[ik] = conj.(C[owner_ik])
                    peaks[ik] = peaks[owner_ik]
                    lazy_s || (S_eager[ik] = bloch_sparse(S_R, ks[:, ik]))
                end
            finally
                release!(sym_pool)
            end
        end
    end
    S = lazy_s ? LazyBlochS(S_R, ks) : S_eager
    isdefined(Main, :RunTiming) && Main.RunTiming.phase!("neighbor_overlaps")
    overlap_seconds = @elapsed K = build_neighbors ? cached_neighbors(directory, mesh, ef, nb, dense, get(config, "overlap_mode", "midpoint"), C) do
        kmesh.get_kpoints(mesh, B, C, S_R, pos; config, deeph_dir=deeph)
    end : nothing
    return (; E, C, S, K, ks, offset=0, full_E=E, worker_peak_bytes=peaks, solve_seconds, overlap_seconds)
end
