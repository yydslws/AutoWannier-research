using LinearAlgebra, Pardiso, SparseArrays

function _is_effectively_real(a::SparseMatrixCSC; atol::Float64=1e-12)
    eltype(a) <: Real && return true
    return maximum(x -> abs(imag(x)), nonzeros(a); init=0.0) <= atol
end

function _is_effectively_real(a::AbstractMatrix; atol::Float64=1e-12)
    eltype(a) <: Real && return true
    return maximum(x -> abs(imag(x)), a; init=0.0) <= atol
end

function _is_real_symmetric_matrix(a::AbstractMatrix; atol_imag::Float64=1e-12, atol_sym::Float64=1e-10)
    size(a, 1) == size(a, 2) || return false
    _is_effectively_real(a; atol=atol_imag) || return false
    ar = a isa SparseMatrixCSC ? (eltype(a) <: Real ? a : SparseMatrixCSC(a.m, a.n, a.colptr, a.rowval, real.(a.nzval))) : real.(a)
    scale = max(1.0, norm(ar, Inf))
    return norm(ar - transpose(ar), Inf) <= atol_sym * scale
end

"""Return true iff fractional k-point is a time-reversal invariant momentum (2k in Z^3)."""
function _is_trim_kpoint(k; atol::Float64=1e-9)
    return all(x -> abs(2.0 * Float64(x) - round(2.0 * Float64(x))) <= atol, k)
end

function _pardiso_iparm2_default()
    v = strip(get(ENV, "AW_PARDISO_IPARM2", "3"))
    return something(tryparse(Int, v), 3)
end

"""Reusable Phase-11 symbolic analysis handle for inertia factorizations with identical CSC pattern."""
mutable struct InertiaSymbolicHandle
    ps::Union{Nothing,MKLPardisoSolver}
    n::Int
    colptr::Vector{Int}
    rowval::Vector{Int}
    analyzed::Bool
    fp32::Bool
end

InertiaSymbolicHandle(; fp32::Bool=false) = InertiaSymbolicHandle(nothing, 0, Int[], Int[], false, fp32)

function release!(h::InertiaSymbolicHandle)
    if !isnothing(h.ps)
        try
            set_phase!(h.ps, Pardiso.RELEASE_ALL)
            pardiso(h.ps)
        catch
        end
        h.ps = nothing
        h.n = 0
        empty!(h.colptr)
        empty!(h.rowval)
        h.analyzed = false
    end
    return nothing
end

function _pardiso_inertia_real_sym(
    mat::SparseMatrixCSC{<:AbstractFloat,Int};
    sym_handle::Union{Nothing,InertiaSymbolicHandle}=nothing,
    iparm2::Int=_pardiso_iparm2_default(),
    fp32::Bool=false,
)
    T = fp32 ? Float32 : Float64
    mat_use = mat isa SparseMatrixCSC{T,Int} ? mat : SparseMatrixCSC{T,Int}(mat)
    n = size(mat_use, 1)
    b0 = zeros(T, n)
    if isnothing(sym_handle)
        ps = MKLPardisoSolver()
        set_matrixtype!(ps, Pardiso.REAL_SYM_INDEF)
        pardisoinit(ps)
        fix_iparm!(ps, :N)
        set_iparm!(ps, 2, iparm2)
        set_iparm!(ps, 8, 0)
        fp32 && set_iparm!(ps, 28, 1)
        Au = get_matrix(ps, mat_use, :N)
        try
            set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
            pardiso(ps, Au, b0)
            neg = Int(get_iparm(ps, 23))
            pos = Int(get_iparm(ps, 22))
            return neg, pos
        finally
            set_phase!(ps, Pardiso.RELEASE_ALL)
            pardiso(ps)
        end
    else
        reuse = sym_handle.analyzed && !isnothing(sym_handle.ps) && sym_handle.n == n && sym_handle.fp32 == fp32
        ps = reuse ? sym_handle.ps : MKLPardisoSolver()
        if !reuse
            release!(sym_handle)
            set_matrixtype!(ps, Pardiso.REAL_SYM_INDEF)
            pardisoinit(ps)
            fix_iparm!(ps, :N)
            set_iparm!(ps, 2, iparm2)
            set_iparm!(ps, 8, 0)
            fp32 && set_iparm!(ps, 28, 1)
        end
        Au = get_matrix(ps, mat_use, :N)
        pattern_match = reuse && (Au.colptr == sym_handle.colptr) && (Au.rowval == sym_handle.rowval)
        if pattern_match
            set_phase!(ps, Pardiso.NUM_FACT)
            pardiso(ps, Au, b0)
        else
            if reuse
                release!(sym_handle)
                ps = MKLPardisoSolver()
                set_matrixtype!(ps, Pardiso.REAL_SYM_INDEF)
                pardisoinit(ps)
                fix_iparm!(ps, :N)
                set_iparm!(ps, 2, iparm2)
                set_iparm!(ps, 8, 0)
                fp32 && set_iparm!(ps, 28, 1)
                Au = get_matrix(ps, mat_use, :N)
            end
            set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
            pardiso(ps, Au, b0)
            sym_handle.ps = ps
            sym_handle.n = n
            sym_handle.colptr = copy(Au.colptr)
            sym_handle.rowval = copy(Au.rowval)
            sym_handle.analyzed = true
            sym_handle.fp32 = fp32
        end
        neg = Int(get_iparm(ps, 23))
        pos = Int(get_iparm(ps, 22))
        return neg, pos
    end
end

function occupied_below(
    h, s, shift;
    sym_real::Union{Nothing,InertiaSymbolicHandle}=nothing,
    sym_complex::Union{Nothing,InertiaSymbolicHandle}=nothing,
    iparm2::Int=_pardiso_iparm2_default(),
    fp32::Bool=false,
)
    a = h - shift * s
    T = fp32 ? Float32 : Float64
    # MKL reports exact inertia (iparm(22)=pos, iparm(23)=neg) for real symmetric indefinite matrices.
    # At TRIM points (when H(k), S(k) are verified real symmetric), factor N×N real(a) directly
    # instead of doubling to a 2N×2N real block matrix.
    real_only = _is_real_symmetric_matrix(a)
    if real_only
        mat = a isa SparseMatrixCSC ?
            (eltype(a) <: Real ? SparseMatrixCSC{T,Int}(a) : SparseMatrixCSC(a.m, a.n, copy(a.colptr), copy(a.rowval), T.(real.(a.nzval)))) :
            sparse(T.(real.(a)))
        mat = SparseMatrixCSC{T,Int}(T(0.5) .* (mat + transpose(mat)))
        neg, pos = _pardiso_inertia_real_sym(mat; sym_handle=sym_real, iparm2=iparm2, fp32=fp32)
        neg + pos == size(mat, 1) || error("Inconsistent inertia (real): neg=$neg pos=$pos n=$(size(mat, 1))")
        return neg
    else
        r, im_a = if a isa SparseMatrixCSC
            SparseMatrixCSC{T,Int}(a.m, a.n, copy(a.colptr), copy(a.rowval), T.(real.(a.nzval))),
            SparseMatrixCSC{T,Int}(a.m, a.n, copy(a.colptr), copy(a.rowval), T.(imag.(a.nzval)))
        else
            SparseMatrixCSC{T,Int}(sparse(T.(real.(Matrix(a))))),
            SparseMatrixCSC{T,Int}(sparse(T.(imag.(Matrix(a)))))
        end
        r = SparseMatrixCSC{T,Int}(T(0.5) .* (r + transpose(r)))
        im_a = SparseMatrixCSC{T,Int}(T(0.5) .* (im_a - transpose(im_a)))
        mat = SparseMatrixCSC{T,Int}([r -im_a; im_a r])
        neg, pos = _pardiso_inertia_real_sym(mat; sym_handle=sym_complex, iparm2=iparm2, fp32=fp32)
        if fp32 && !(neg + pos == size(mat, 1) && iseven(neg))
            # Release 2N FP32 matrix before retrying at a tiny shifted pivot (avoids instant >88 GB FP64 OOM on 10k-atom systems).
            mat = nothing
            GC.gc(false)
            for delta in (1e-4, -1e-4)
                a_d = h - (shift + delta) * s
                rd, im_d = if a_d isa SparseMatrixCSC
                    SparseMatrixCSC{T,Int}(a_d.m, a_d.n, copy(a_d.colptr), copy(a_d.rowval), T.(real.(a_d.nzval))),
                    SparseMatrixCSC{T,Int}(a_d.m, a_d.n, copy(a_d.colptr), copy(a_d.rowval), T.(imag.(a_d.nzval)))
                else
                    SparseMatrixCSC{T,Int}(sparse(T.(real.(Matrix(a_d))))),
                    SparseMatrixCSC{T,Int}(sparse(T.(imag.(Matrix(a_d)))))
                end
                rd = SparseMatrixCSC{T,Int}(T(0.5) .* (rd + transpose(rd)))
                im_d = SparseMatrixCSC{T,Int}(T(0.5) .* (im_d - transpose(im_d)))
                mat_d = SparseMatrixCSC{T,Int}([rd -im_d; im_d rd])
                nd, pd = _pardiso_inertia_real_sym(mat_d; sym_handle=sym_complex, iparm2=iparm2, fp32=true)
                mat_d = nothing
                GC.gc(false)
                if nd + pd == 2 * size(h, 1) && iseven(nd)
                    @info "FP32 2N inertia recovered at nudged pivot shift=$(shift + delta) (neg=$nd pos=$pd)."
                    return nd ÷ 2
                end
            end
            n_ao_in = size(h, 1)
            if n_ao_in > 40_000
                error("FP32 2N inertia odd/mismatch (neg=$neg pos=$pos) on n_ao=$n_ao_in; skipping FP64 2N fallback to avoid OOM.")
            end
            @warn "FP32 2N inertia odd/mismatch (neg=$neg pos=$pos); retrying FP64."
            return occupied_below(h, s, shift; iparm2=iparm2, fp32=false)
        end
        (neg + pos == size(mat, 1) && iseven(neg)) ||
            error("Inconsistent inertia (2N real block): neg=$neg pos=$pos 2n=$(size(mat, 1))")
        return neg ÷ 2
    end
end

"""Periodic minimum-image distance between two fractional k-points in [-0.5, 0.5)^3."""
function _periodic_k_dist(k1, k2)
    s = 0.0
    for d in 1:min(length(k1), length(k2))
        dk = Float64(k1[d]) - Float64(k2[d])
        dk -= round(dk)
        s += dk * dk
    end
    return sqrt(s)
end

"""
    check_global_gap_inertia_reusable(E, ks, ef; gap_margin=0.05, edge_margin=1e-3, max_jump_ratio=0.85)

Strictly gate global-gap inertia reuse across k-points.
Returns `(; reusable, reason, e_gap, gap_eV, contains_ef, m_below_gap, max_adj_jump_lo, max_adj_jump_hi)`.

ALL three conditions must hold simultaneously:
  (a) Local spectrum completeness: every `E[k]` is sorted, finite, has >= 2 bands, and
      strictly brackets `ef` with symmetric shift-invert disk radius
      `r_k = min(ef - E[k][1], E[k][end] - ef) > edge_margin`.
  (b) Verified global spectral gap inside the common symmetric shift-invert disk
      `[ef - r_common + edge_margin, ef + r_common - edge_margin]`:
      `min_k E[k][m_k+1] - max_k E[k][m_k] >= gap_margin`, with `1 <= m_k < length(E[k])`.
      Prefers a global gap containing `ef` when one exists.
  (c) Band-order & nearest-neighbor dispersion non-crossing check:
      across nearest-neighbor k-point pairs on `ks`, the boundary-band energy jumps
      are strictly smaller than `max_jump_ratio * gap_eV`.
"""
function check_global_gap_inertia_reusable(
    E::AbstractVector{<:AbstractVector{<:Real}},
    ks::AbstractMatrix{<:Real},
    ef::Real;
    gap_margin::Float64=0.05,
    edge_margin::Float64=1e-3,
    max_jump_ratio::Float64=0.85,
)
    nk = length(E)
    fail(reason::String) = (; reusable=false, reason=reason, e_gap=NaN, gap_eV=0.0,
                              contains_ef=false, m_below_gap=Int[],
                              max_adj_jump_lo=Inf, max_adj_jump_hi=Inf)
    nk == 0 && return fail("empty_k_list")
    size(ks, 2) == nk || return fail("ks_length_mismatch")
    ef_f = Float64(ef)

    # (a) Local spectrum completeness & symmetric shift-invert disk check
    r_common = Inf
    for ik in 1:nk
        ek = E[ik]
        length(ek) >= 2 || return fail("too_few_bands_at_k_$ik")
        all(isfinite, ek) || return fail("nonfinite_eigenvalues_at_k_$ik")
        issorted(ek) || return fail("unsorted_eigenvalues_at_k_$ik")
        lo_rad = ef_f - Float64(ek[1])
        hi_rad = Float64(ek[end]) - ef_f
        (lo_rad > edge_margin && hi_rad > edge_margin) ||
            return fail("edge_clipping_at_k_$ik")
        r_common = min(r_common, min(lo_rad, hi_rad))
    end

    win_lo = ef_f - r_common + edge_margin
    win_hi = ef_f + r_common - edge_margin
    win_hi > win_lo + gap_margin || return fail("symmetric_disk_too_narrow")

    all_e = Float64[]
    for ek in E
        for x in ek
            xf = Float64(x)
            (win_lo - gap_margin <= xf <= win_hi + gap_margin) && push!(all_e, xf)
        end
    end
    sort!(all_e)
    length(all_e) >= 2 || return fail("insufficient_interior_eigenvalues")

    best_gap = -1.0
    best_egap = NaN
    best_m = Int[]
    best_contains_ef = false

    for i in 1:(length(all_e) - 1)
        a = all_e[i]
        b = all_e[i + 1]
        g = b - a
        g >= gap_margin || continue
        mid = 0.5 * (a + b)
        (win_lo < mid < win_hi) || continue

        m_vec = Vector{Int}(undef, nk)
        ok = true
        true_lo = -Inf
        true_hi = Inf
        for ik in 1:nk
            ek = E[ik]
            mk = searchsortedlast(ek, mid)
            if mk < 1 || mk >= length(ek)
                ok = false
                break
            end
            elo = Float64(ek[mk])
            ehi = Float64(ek[mk + 1])
            if elo >= mid || ehi <= mid
                ok = false
                break
            end
            m_vec[ik] = mk
            true_lo = max(true_lo, elo)
            true_hi = min(true_hi, ehi)
        end
        ok || continue
        true_g = true_hi - true_lo
        true_g >= gap_margin || continue
        contains_ef = (true_lo + 1e-6 < ef_f < true_hi - 1e-6)
        egap_use = contains_ef ? ef_f : 0.5 * (true_lo + true_hi)

        if (contains_ef && !best_contains_ef) || (contains_ef == best_contains_ef && true_g > best_gap)
            best_gap = true_g
            best_egap = egap_use
            best_m = m_vec
            best_contains_ef = contains_ef
        end
    end

    best_gap >= gap_margin || return fail("no_verified_global_gap")

    # (c) Nearest-neighbor k-point dispersion non-crossing check
    max_jump_lo = 0.0
    max_jump_hi = 0.0
    if nk >= 2
        for i in 1:nk
            ki = @view ks[:, i]
            dmin = Inf
            for j in 1:nk
                i == j && continue
                d = _periodic_k_dist(ki, @view ks[:, j])
                if d > 1e-12 && d < dmin
                    dmin = d
                end
            end
            isfinite(dmin) || continue
            cutoff = 1.05 * dmin
            for j in (i + 1):nk
                d = _periodic_k_dist(ki, @view ks[:, j])
                if 1e-12 < d <= cutoff
                    jlo = abs(Float64(E[i][best_m[i]]) - Float64(E[j][best_m[j]]))
                    jhi = abs(Float64(E[i][best_m[i] + 1]) - Float64(E[j][best_m[j] + 1]))
                    max_jump_lo = max(max_jump_lo, jlo)
                    max_jump_hi = max(max_jump_hi, jhi)
                end
            end
        end
        if max_jump_lo >= max_jump_ratio * best_gap || max_jump_hi >= max_jump_ratio * best_gap
            return (; reusable=false, reason="adjacent_k_dispersion_exceeds_gap_safety",
                      e_gap=best_egap, gap_eV=best_gap, contains_ef=best_contains_ef,
                      m_below_gap=best_m, max_adj_jump_lo=max_jump_lo, max_adj_jump_hi=max_jump_hi)
        end
    end

    return (; reusable=true, reason="verified_global_gap",
              e_gap=best_egap, gap_eV=best_gap, contains_ef=best_contains_ef,
              m_below_gap=best_m, max_adj_jump_lo=max_jump_lo, max_adj_jump_hi=max_jump_hi)
end

"""
    occupied_below_all(H_R, S_R, ks, E, ef; ...) -> Vector{Int}

Compute exact `occupied_below(H(k), S(k), ef)` for every k-point `ik = 1:size(ks, 2)`.
Uses strictly gated global-gap inertia reuse ONLY when:
  1. `check_global_gap_inertia_reusable` passes all completeness, global-gap, and
     nearest-neighbor dispersion checks; AND
  2. When `nk >= 2`, a mandatory 2nd-k-point exact inertia cross-check agrees on the
     exact band count below `e_gap`:
       - prefers another distinct TRIM point in `ks` (fast real N×N);
       - if `contains_ef` is true and no 2nd TRIM is in `ks` (e.g. 3×3×1 odd mesh of
         an insulator like `hBN_72x72_Vb`), cross-checks an off-mesh real TRIM point
         along the active periodic axis (e.g. `M = [0.5, 0, 0]`) via fast real N×N
         `REAL_SYM_INDEF` instead of an expensive 2N×2N complex factorization;
       - otherwise cross-checks the mesh k-point farthest from the anchor.

In ALL unverified / metallic / gapless cases (or if `force_per_k=true` or the 2nd-k-point
cross-check disagrees), UNCONDITIONALLY falls back to exact per-k `occupied_below` with
TRIM real factorization and Phase-11 symbolic reuse.
"""
function occupied_below_all(
    H_R, S_R,
    ks::AbstractMatrix{<:Real},
    E::AbstractVector{<:AbstractVector{<:Real}},
    ef::Real;
    S_list=nothing,
    bloch_fn=nothing,
    cached_inertia_fn=nothing,
    store_inertia_fn=nothing,
    gap_margin::Float64=0.05,
    edge_margin::Float64=1e-3,
    force_per_k::Bool=false,
    diag_out::Union{Nothing,Dict{String,Any}}=nothing,
    fp32::Bool=false,
)
    nk = size(ks, 2)
    nk == 0 && return Int[]
    ef_f = Float64(ef)

    _bloch = isnothing(bloch_fn) ? ((blocks, k) -> begin
        a = sum(cis(2π * dot(k, r)) * v for (r, v) in blocks)
        (a + a') / 2
    end) : bloch_fn

    sym_real = InertiaSymbolicHandle(; fp32=fp32)
    sym_complex = InertiaSymbolicHandle(; fp32=fp32)

    computed_count = Ref(0)
    function _exact_below_point(k_vec, S_override=nothing)
        solve_k = () -> begin
            computed_count[] += 1
            Hk = _bloch(H_R, k_vec)
            Sk = isnothing(S_override) ? _bloch(S_R, k_vec) : S_override
            occupied_below(Hk, Sk, ef_f; sym_real=sym_real, sym_complex=sym_complex, fp32=fp32)
        end
        return isnothing(cached_inertia_fn) ? solve_k() : Int(cached_inertia_fn(solve_k, k_vec, ef_f))
    end
    _exact_below_k(ik::Int) = _exact_below_point(ks[:, ik], isnothing(S_list) ? nothing : S_list[ik])

    env_disable = lowercase(strip(get(ENV, "AW_DISABLE_GAP_INERTIA_REUSE", "0"))) in ("1", "true", "yes")
    try
        if !force_per_k && !env_disable && nk >= 1
            chk = check_global_gap_inertia_reusable(E, ks, ef_f; gap_margin=gap_margin, edge_margin=edge_margin)
            if chk.reusable
                trim_ids = [ik for ik in 1:nk if _is_trim_kpoint(@view ks[:, ik])]
                gamma_id = findfirst(ik -> all(x -> abs(mod(Float64(x), 1.0)) <= 1e-9 || abs(mod(Float64(x), 1.0) - 1.0) <= 1e-9, @view ks[:, ik]), 1:nk)
                anchor = !isnothing(gamma_id) ? gamma_id : (!isempty(trim_ids) ? first(trim_ids) : 1)

                below_anchor = _exact_below_k(anchor)
                n_gap_anchor = below_anchor + (chk.m_below_gap[anchor] - count(<(ef_f), E[anchor]))

                verified = true
                verify_label = "none"
                verify_id = nothing
                if nk >= 2
                    other_trims = [ik for ik in trim_ids if ik != anchor && _periodic_k_dist(@view(ks[:, ik]), @view(ks[:, anchor])) > 1e-6]
                    if !isempty(other_trims)
                        verify_id = first(other_trims)
                        verify_label = "mesh_trim_k#$verify_id"
                        below_verify = _exact_below_k(verify_id)
                        n_gap_verify = below_verify + (chk.m_below_gap[verify_id] - count(<(ef_f), E[verify_id]))
                    elseif chk.contains_ef
                        # Construct an off-mesh real TRIM point along the first active k-axis (e.g. M=[0.5,0,0])
                        k_dim = size(ks, 1)
                        k_probe = zeros(Float64, k_dim)
                        active_axis = findfirst(d -> maximum(abs, @view ks[d, :]) > 1e-9, 1:k_dim)
                        k_probe[something(active_axis, 1)] = 0.5
                        if _periodic_k_dist(k_probe, @view ks[:, anchor]) <= 1e-6 && k_dim >= 2
                            k_probe[min(2, k_dim)] = 0.5
                        end
                        verify_label = "offmesh_trim_$(round.(k_probe; digits=3))"
                        below_verify = _exact_below_point(k_probe)
                        n_gap_verify = below_verify
                    else
                        _, idx_far = findmax([_periodic_k_dist(@view(ks[:, ik]), @view(ks[:, anchor])) for ik in 1:nk])
                        verify_id = idx_far == anchor ? (anchor == 1 ? 2 : 1) : idx_far
                        verify_label = "mesh_far_k#$verify_id"
                        below_verify = _exact_below_k(verify_id)
                        n_gap_verify = below_verify + (chk.m_below_gap[verify_id] - count(<(ef_f), E[verify_id]))
                    end
                    if n_gap_verify != n_gap_anchor
                        @warn "Global-gap inertia cross-check disagreed (anchor k#$anchor -> $n_gap_anchor vs $verify_label -> $n_gap_verify); falling back to exact per-k inertia"
                        verified = false
                    end
                end

                if verified
                    below = Vector{Int}(undef, nk)
                    for ik in 1:nk
                        below[ik] = n_gap_anchor + (count(<(ef_f), E[ik]) - chk.m_below_gap[ik])
                        if !isnothing(store_inertia_fn) && ik != anchor && ik != verify_id
                            store_inertia_fn(ks[:, ik], ef_f, below[ik])
                        end
                    end
                    if !isnothing(diag_out)
                        diag_out["mode"] = "global_gap_reuse"
                        diag_out["gap_eV"] = chk.gap_eV
                        diag_out["e_gap"] = chk.e_gap
                        diag_out["contains_ef"] = chk.contains_ef
                        diag_out["anchor_k_index"] = anchor
                        diag_out["verify_point"] = verify_label
                        diag_out["factorizations_run"] = computed_count[]
                        diag_out["nk"] = nk
                        diag_out["max_adj_jump_lo"] = chk.max_adj_jump_lo
                        diag_out["max_adj_jump_hi"] = chk.max_adj_jump_hi
                    end
                    return below
                end
            else
                if !isnothing(diag_out)
                    diag_out["mode"] = "per_k_fallback"
                    diag_out["reason"] = chk.reason
                    diag_out["nk"] = nk
                end
            end
        end

        # Unconditional exact per-k fallback (with TRIM real + Phase-11 symbolic reuse)
        below = [_exact_below_k(ik) for ik in 1:nk]
        if !isnothing(diag_out)
            diag_out["mode"] = get(diag_out, "mode", "per_k_fallback")
            diag_out["factorizations_run"] = computed_count[]
            diag_out["nk"] = nk
        end
        return below
    finally
        release!(sym_real)
        release!(sym_complex)
    end
end
