module ShiftedCorrection

using LinearAlgebra
using SparseArrays
using HDF5
using JSON
using Printf

export BaseWannierModel, load_base_model, build_base_model_in_memory, build_W_in_memory,
       reconstruct_W_ao, interp_weights, hermitianize_d_map, build_paired_correction,
       compute_shift_axis, compute_all_shift_axes, load_d_file, rebuild_base_hr, export_corrected_hr,
       check_hr_hermiticity, compute_window_projector, prepare_factored_operator,
       precompute_kpoint_terms, eval_precomputed_kpoints, eval_corrected_kpoints,
       check_trs_compatibility, write_shifted_kpath_band_overlay!, save_hk_wann_with_meta

include("shifted_correction_io.jl")
include("shifted_parallel_d.jl")

function interp_weights(k::AbstractVector{<:Real}, m::BaseWannierModel)
    nr = length(m.Rs)
    inv_nk = 1.0 / m.nk
    w = Vector{ComplexF64}(undef, m.nk)
    @inbounds for b in 1:m.nk
        dk = (Float64(k[1]) - m.kb[b][1], Float64(k[2]) - m.kb[b][2], Float64(k[3]) - m.kb[b][3])
        s = zero(ComplexF64)
        for i in 1:nr
            r = m.Rs[i]
            s += cis(2π * (dk[1] * r[1] + dk[2] * r[2] + dk[3] * r[3])) / m.degs[i]
        end
        w[b] = s * inv_nk
    end
    return w
end

"""Divide degeneracy weights into coefficients, merge identical `R`, and Hermitianize:
`D'(R) = (D(R) + D(-R)†) / 2` (treating missing `-R` as zero)."""
function hermitianize_d_map(D_arr::Array{ComplexF64,3}, Rs::AbstractVector{NTuple{3,Int}}, degs::AbstractVector{<:Real})
    raw = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
    for i in eachindex(Rs)
        r = Rs[i]
        M = @view(D_arr[:, :, i]) ./ Float64(degs[i])
        if haskey(raw, r)
            raw[r] .+= M
        else
            raw[r] = Matrix{ComplexF64}(M)
        end
    end
    nw = size(D_arr, 1)
    zero_m = zeros(ComplexF64, nw, nw)
    out = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
    for (r, M) in raw
        nr = (-r[1], -r[2], -r[3])
        Mneg = get(raw, nr, zero_m)
        out[r] = 0.5 .* (M .+ Mneg')
        if !haskey(raw, nr)
            out[nr] = copy(out[r]')
        end
    end
    return out
end

"""Average target-window projector `P_avg` over the base construction mesh (zero test-point leakage)."""
function compute_window_projector(base_Hb::Array{ComplexF64,3}, win::Tuple{Float64,Float64}; win_buf::Float64=0.10)
    nw, _, nk = size(base_Hb)
    P_sum = zeros(ComplexF64, nw, nw)
    n_used = 0
    wlo, whi = win
    for b in 1:nk
        Mb = 0.5 .* (@view(base_Hb[:, :, b]) .+ @view(base_Hb[:, :, b])')
        ev, X = eigen(Hermitian(Mb))
        sel = findall(x -> (wlo - win_buf) <= x <= (whi + win_buf), ev)
        if !isempty(sel)
            Z = X[:, sel]
            mul!(P_sum, Z, Z', 1.0, 1.0)
            n_used += 1
        end
    end
    return n_used > 0 ? (P_sum ./ n_used) : nothing
end

function _rank_d_pairs(D_items::AbstractVector; rank_mode::Symbol=:proj,
                       base_Hb::Union{Nothing,Array{ComplexF64,3}}=nothing,
                       win::Union{Nothing,Tuple{Float64,Float64}}=nothing,
                       win_buf::Float64=0.10, P_avg=nothing)
    pairs = Any[]
    for item in D_items
        visited = Set{NTuple{3,Int}}()
        for r in sort!(collect(keys(item.Dmap)))
            r in visited && continue
            nr = (-r[1], -r[2], -r[3])
            push!(visited, r); push!(visited, nr)
            push!(pairs, (; axis=item.axis, L=item.L, R=r, nr=nr, Dp=item.Dmap[r], is_zero=(r == nr)))
        end
    end
    if isnothing(P_avg) && rank_mode == :proj && !isnothing(base_Hb) && !isnothing(win)
        P_avg = compute_window_projector(base_Hb, win; win_buf=win_buf)
    end
    scored = map(pairs) do p
        mult = p.is_zero ? 1.0 : sqrt(2.0)
        sc = if !isnothing(P_avg)
            A = P_avg * p.Dp
            sqrt(max(0.0, real(dot(A, A)))) * mult
        else
            norm(p.Dp) * mult
        end
        (sc, p)
    end
    sort!(scored; by=first, rev=true)
    return scored
end

"""Build exact Hermitianized paired real-space correction `ΔH'(R)` from per-axis Hermitianized `Dmap`s.
Uses `0.5 * [D'(R)(e^{2πik·R} - e^{2πik·(R+Le_a)}) + h.c.] = D'(R) e^{2πik·R} [1 - cos(2π L k_a)]`."""
function build_paired_correction(
    D_items::AbstractVector;
    keep_frac::Float64=1.0,
    rank_mode::Symbol=:proj,
    base_Hb::Union{Nothing,Array{ComplexF64,3}}=nothing,
    win::Union{Nothing,Tuple{Float64,Float64}}=nothing,
    win_buf::Float64=0.10,
    P_avg=nothing,
)
    0.0 < keep_frac <= 1.0 || throw(ArgumentError("keep_frac must be in (0, 1], got $keep_frac"))
    scored = _rank_d_pairs(D_items; rank_mode=rank_mode, base_Hb=base_Hb, win=win, win_buf=win_buf, P_avg=P_avg)
    n_keep = isempty(scored) ? 0 : clamp(round(Int, keep_frac * length(scored)), 1, length(scored))
    kept = [x[2] for x in scored[1:n_keep]]

    corr = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
    function add_r!(r::NTuple{3,Int}, M::AbstractMatrix{ComplexF64})
        if haskey(corr, r)
            corr[r] .+= M
        else
            corr[r] = Matrix{ComplexF64}(M)
        end
    end

    for p in kept
        r = p.R; Dp = p.Dp; Dp_d = Matrix{ComplexF64}(Dp')
        e = ntuple(i -> i == p.axis ? p.L : 0, 3)
        rpe = (r[1] + e[1], r[2] + e[2], r[3] + e[3])
        rme = (r[1] - e[1], r[2] - e[2], r[3] - e[3])
        if p.is_zero
            add_r!(r, Dp)
            add_r!(rpe, -0.5 .* Dp)
            add_r!(rme, -0.5 .* Dp_d)
        else
            nr = p.nr
            nrpe = (-rpe[1], -rpe[2], -rpe[3])
            nrme = (-rme[1], -rme[2], -rme[3])
            add_r!(r, Dp); add_r!(nr, Dp_d)
            add_r!(rpe, -0.5 .* Dp); add_r!(nrpe, -0.5 .* Dp_d)
            add_r!(nrme, -0.5 .* Dp_d); add_r!(rme, -0.5 .* Dp)
        end
    end
    return corr, n_keep, length(scored)
end

function _eval_delta_at_k(k::AbstractVector{<:Real}, m::BaseWannierModel, W::Array{ComplexF64,3},
                          d_solver, bloch_sparse_fn;
                          cheap_win::Union{Nothing,Tuple{Float64,Float64}}=nothing, cheap_buf::Float64=0.10)
    ti = @elapsed begin
        f = interp_weights(k, m)
        Q = zeros(ComplexF64, m.n_ao, m.nw)
        HW = zeros(ComplexF64, m.nw, m.nw)
        for c in 1:m.nk
            abs(f[c]) < 1e-12 && continue
            @views Q .+= f[c] .* W[:, :, c]
            @views HW .+= f[c] .* m.Hb[:, :, c]
        end
        HW_h = 0.5 .* (HW .+ HW')
    end
    ta = @elapsed begin
        Sk = bloch_sparse_fn(d_solver.S, k)
        Hk = bloch_sparse_fn(d_solver.H, k)
        if isnothing(cheap_win)
            buf = Matrix{ComplexF64}(undef, m.n_ao, m.nw)
            mul!(buf, Sk, Q); G = Hermitian(Q' * buf)
            mul!(buf, Hk, Q); B = Hermitian(Q' * buf)
            eg = eigen(G); isq = 1.0 ./ sqrt.(max.(eg.values, 1e-14))
            Gih = (eg.vectors .* isq') * eg.vectors'
            P = Gih * (Matrix(B) * Gih)
            Dk = 0.5 .* (P .+ P') .- HW_h
        else
            eW, XW = eigen(Hermitian(HW_h))
            wlo, whi = cheap_win
            sel = findall(x -> (wlo - cheap_buf) <= x <= (whi + cheap_buf), eW)
            Dk = zeros(ComplexF64, m.nw, m.nw)
            if !isempty(sel)
                Z = XW[:, sel]
                QZ = Q * Z
                GZ = Hermitian(QZ' * (Sk * QZ))
                QZt = QZ * Matrix(GZ^(-1 // 2))
                PZ = QZt' * (Hk * QZt)
                HWZ = Z' * (HW_h * Z)
                dZ = 0.5 .* (PZ .+ PZ') .- 0.5 .* (HWZ .+ HWZ')
                Dk = Z * dZ * Z'
                Dk = 0.5 .* (Dk .+ Dk')
            end
        end
    end
    return Dk, ti, ta
end

"""Compute shifted-mesh projection correction `D_axis` along one axis (no AO eigensolve).
When `trs_half=true`, solves only one representative per `(k_s, -k_s)` pair (`Δ(-k_s) = conj(Δ(k_s))`).
Reuses any `precomputed_deltas::Dict{Int,Matrix{ComplexF64}}` and evaluates independent
representatives concurrently across up to `max_threads` Julia threads."""
function compute_shift_axis(
    m::BaseWannierModel,
    W::Array{ComplexF64,3},
    d_solver,
    bloch_sparse_fn,
    axis::Int,
    out_path::Union{Nothing,AbstractString};
    trs_half::Bool=false,
    cheap_win::Union{Nothing,Tuple{Float64,Float64}}=nothing,
    cheap_buf::Float64=0.10,
    save_deltas::Bool=false,
    precomputed_deltas::Union{Nothing,AbstractDict{Int,Matrix{ComplexF64}}}=nothing,
    max_threads::Int=8,
)
    t_tot0 = time()
    1 <= axis <= 3 || throw(ArgumentError("axis must be 1, 2, or 3"))
    L = m.mesh_L[axis]
    delta = zeros(Float64, 3); delta[axis] = 1.0 / (2.0 * L)
    ks = [m.kb[b] .+ delta for b in 1:m.nk]

    kkey(kv) = ntuple(i -> mod(round(Int, kv[i] * 2 * m.mesh_L[i]), 2 * m.mesh_L[i]), 3)
    key_to_idx = Dict{NTuple{3,Int},Int}(kkey(ks[b]) => b for b in 1:m.nk)
    partner = zeros(Int, m.nk)
    if trs_half
        for b in 1:m.nk
            partner[b] = get(key_to_idx, kkey(-ks[b]), 0)
        end
    end

    computed_Dk = Dict{Int,Matrix{ComplexF64}}()
    reused = 0
    if !isnothing(precomputed_deltas)
        for (idx, M) in precomputed_deltas
            computed_Dk[idx] = M
        end
    end
    reps = Int[]
    for b in 1:m.nk
        if haskey(computed_Dk, b)
            reused += 1
            continue
        end
        if trs_half && partner[b] > 0 && partner[b] < b
            continue
        end
        push!(reps, b)
    end

    t_ao = 0.0; t_interp = 0.0; computed = 0
    nt = clamp(max_threads, 1, max(1, Threads.nthreads()))
    if nt > 1 && length(reps) > 1
        sem = Channel{Nothing}(nt)
        for _ in 1:nt; put!(sem, nothing); end
        res_arr = Vector{Tuple{Int,Matrix{ComplexF64},Float64,Float64}}(undef, length(reps))
        @sync for (idx, b) in enumerate(reps)
            take!(sem)
            Threads.@spawn begin
                try
                    Dk, ti, ta = _eval_delta_at_k(ks[b], m, W, d_solver, bloch_sparse_fn;
                                                  cheap_win=cheap_win, cheap_buf=cheap_buf)
                    res_arr[idx] = (b, Dk, ti, ta)
                finally
                    put!(sem, nothing)
                end
            end
        end
        for (b, Dk, ti, ta) in res_arr
            computed_Dk[b] = Dk; t_interp += ti; t_ao += ta; computed += 1
        end
    else
        for b in reps
            Dk, ti, ta = _eval_delta_at_k(ks[b], m, W, d_solver, bloch_sparse_fn;
                                          cheap_win=cheap_win, cheap_buf=cheap_buf)
            computed_Dk[b] = Dk; t_interp += ti; t_ao += ta; computed += 1
        end
    end

    nr = length(m.Rs)
    Dk_flat = Matrix{ComplexF64}(undef, m.nw * m.nw, m.nk)
    nrm = zeros(Float64, m.nk)
    saved_deltas = save_deltas ? Array{ComplexF64,3}(undef, m.nw, m.nw, m.nk) : nothing
    inv_2nk = 1.0 / (2.0 * m.nk)
    for b in 1:m.nk
        Dk = haskey(computed_Dk, b) ? computed_Dk[b] : conj.(computed_Dk[partner[b]])
        save_deltas && (saved_deltas[:, :, b] = Dk)
        nrm[b] = norm(Dk) / sqrt(Float64(m.nw))
        Dk_flat[:, b] .= vec(Dk)
    end
    Ph = Matrix{ComplexF64}(undef, m.nk, nr)
    @inbounds for i in 1:nr
        r1, r2, r3 = m.Rs[i]
        for b in 1:m.nk
            k = ks[b]
            Ph[b, i] = cis(-2π * (k[1] * r1 + k[2] * r2 + k[3] * r3)) * inv_2nk
        end
    end
    D = reshape(Dk_flat * Ph, m.nw, m.nw, nr)
    t_tot = time() - t_tot0
    R_mat = Matrix{Float64}(undef, 3, nr)
    for i in 1:nr
        R_mat[1, i] = m.Rs[i][1]; R_mat[2, i] = m.Rs[i][2]; R_mat[3, i] = m.Rs[i][3]
    end
    if !isnothing(out_path) && !isempty(out_path)
        mkpath(dirname(abspath(out_path)))
        h5open(out_path, "w") do f
            f["D_re"] = real.(D); f["D_im"] = imag.(D)
            f["R"] = R_mat; f["deg"] = m.degs
            f["axis"] = axis; f["L"] = L
            f["delta_norm_eV"] = nrm
            f["t_ao_s"] = t_ao; f["t_interp_s"] = t_interp; f["t_total_s"] = t_tot
            f["n_samples_computed"] = computed; f["n_samples_reused"] = reused
            f["trs_half"] = trs_half ? 1 : 0
            if save_deltas
                f["Delta_re"] = real.(saved_deltas); f["Delta_im"] = imag.(saved_deltas)
            end
        end
    end
    Dmap = hermitianize_d_map(D, m.Rs, m.degs)
    @printf("done axis %d: L=%d trs_half=%s threads=%d computed=%d reused=%d/%d max||Delta||=%.1f meV AO_sum=%.1fs wall=%.1fs\n",
            axis, L, string(trs_half), nt, computed, reused, m.nk, 1e3 * maximum(nrm), t_ao, t_tot)
    flush(stdout)
    return (; axis, L, Dmap, nw=m.nw, t_ao_s=t_ao, t_interp_s=t_interp, t_total_s=t_tot,
              n_samples_computed=computed, n_samples_reused=reused, trs_half=trs_half,
              max_delta_eV=maximum(nrm), path=isnothing(out_path) ? "" : String(out_path))
end

"""Task 62/68: build compacted lossless factored real-space operator on the base R grid:
    H(k) = H0(k) + sum_a alpha_a * [1 - cos(2*pi*L_a*k_a)] * F_a(k)
Compacts non-zero R columns per axis (`F_ridx[ax]`) so pruned pairs never enter Fourier GEMMs."""
function prepare_factored_operator(
    m::BaseWannierModel,
    D_items::AbstractVector;
    keep_frac::Float64=1.0,
    rank_mode::Symbol=:proj,
    win::Union{Nothing,Tuple{Float64,Float64}}=nothing,
    win_buf::Float64=0.10,
    base_hr=nothing,
    P_avg=nothing,
    compact::Bool=true,
)
    bhr = isnothing(base_hr) ? rebuild_base_hr(m; verify_path=nothing) : base_hr
    Rs_u = sort!(collect(keys(bhr)))
    nR = length(Rs_u)
    r_idx = Dict{NTuple{3,Int},Int}(r => i for (i, r) in enumerate(Rs_u))
    nw = m.nw
    H0_flat = Matrix{ComplexF64}(undef, nw * nw, nR)
    for (i, r) in enumerate(Rs_u)
        H0_flat[:, i] = vec(bhr[r])
    end

    scored = _rank_d_pairs(D_items; rank_mode=rank_mode, base_Hb=m.Hb, win=win, win_buf=win_buf, P_avg=P_avg)
    n_keep = isempty(scored) ? 0 : clamp(round(Int, keep_frac * length(scored)), 1, length(scored))

    axis_L = Dict{Int,Int}(item.axis => item.L for item in D_items)
    F_full = Dict{Int,Matrix{ComplexF64}}(ax => zeros(ComplexF64, nw * nw, nR) for ax in keys(axis_L))
    nz_sets = Dict{Int,Set{Int}}(ax => Set{Int}() for ax in keys(axis_L))
    for (_, p) in scored[1:n_keep]
        Fa = F_full[p.axis]
        if haskey(r_idx, p.R)
            ri = r_idx[p.R]
            @views Fa[:, ri] .+= vec(p.Dp)
            push!(nz_sets[p.axis], ri)
        end
        if !p.is_zero && haskey(r_idx, p.nr)
            nri = r_idx[p.nr]
            @views Fa[:, nri] .+= vec(Matrix{ComplexF64}(p.Dp'))
            push!(nz_sets[p.axis], nri)
        end
    end
    F_axes = Dict{Int,Matrix{ComplexF64}}()
    F_ridx = Dict{Int,Vector{Int}}()
    for ax in keys(axis_L)
        if compact
            nz = sort!(collect(nz_sets[ax]))
            F_axes[ax] = F_full[ax][:, nz]
            F_ridx[ax] = nz
        else
            F_axes[ax] = F_full[ax]
            F_ridx[ax] = collect(1:nR)
        end
    end
    R_mat = Matrix{Float64}(undef, nR, 3)
    for (i, r) in enumerate(Rs_u)
        R_mat[i, 1] = r[1]; R_mat[i, 2] = r[2]; R_mat[i, 3] = r[3]
    end
    return (; nw, nR, R_mat, H0_flat, F_axes, F_ridx, axis_L, pairs_kept=n_keep, pairs_total=length(scored))
end

@inline function _axis_weight(ax::Int, ik::Int, s_axes::Matrix{Float64}, alphas::NTuple{3,Float64}, beta::Float64)
    sa = s_axes[ax, ik]
    if beta != 0.0
        sb = ax == 1 ? s_axes[2, ik] : s_axes[1, ik]
        sc = ax == 3 ? s_axes[2, ik] : s_axes[3, ik]
        return alphas[ax] * 2.0 * sa * (1.0 - 0.5 * beta * (sb + sc))
    end
    return alphas[ax] * 2.0 * sa
end

"""Task 68: precompute `H0(k)` and per-axis directional Fourier terms `F_a(k)` ONCE for a fixed
`keep_frac` operator so multiple `alphas` / `beta` values share zero extra Fourier matmuls."""
function precompute_kpoint_terms(op::NamedTuple, ks::AbstractVector{<:AbstractVector{<:Real}})
    nk = length(ks); nw = op.nw; nR = op.nR
    K = Matrix{Float64}(undef, 3, nk)
    @inbounds for ik in 1:nk
        K[1, ik] = ks[ik][1]; K[2, ik] = ks[ik][2]; K[3, ik] = ks[ik][3]
    end
    s_axes = zeros(Float64, 3, nk)
    @inbounds for ax in 1:3
        L = get(op.axis_L, ax, 0); L == 0 && continue
        for ik in 1:nk
            v = sin(Float64(pi) * L * K[ax, ik]); s_axes[ax, ik] = v * v
        end
    end
    if nk == 0
        return (; nw, nk, K, s_axes, H0_k=zeros(ComplexF64, nw * nw, 0),
                  F_k=Dict{Int,Matrix{ComplexF64}}(), axis_L=op.axis_L)
    end
    RK = op.R_mat * K
    phases = Matrix{ComplexF64}(undef, nR, nk)
    twopi = 2.0 * Float64(pi)
    @inbounds for ik in 1:nk, r in 1:nR
        phases[r, ik] = cis(twopi * RK[r, ik])
    end
    H0_k = op.H0_flat * phases
    F_k = Dict{Int,Matrix{ComplexF64}}()
    has_ridx = hasproperty(op, :F_ridx)
    for (ax, Fa) in op.F_axes
        ridx = has_ridx ? op.F_ridx[ax] : collect(1:nR)
        F_k[ax] = isempty(ridx) ? zeros(ComplexF64, nw * nw, nk) :
                  (length(ridx) == nR ? Fa * phases : Fa * phases[ridx, :])
    end
    return (; nw, nk, K, s_axes, H0_k, F_k, axis_L=op.axis_L)
end

"""Evaluate eigenvalues from precomputed `H0(k)` + per-axis `F_a(k)` without repeating Fourier GEMMs."""
function eval_precomputed_kpoints(
    pre::NamedTuple;
    alphas::NTuple{3,Float64}=(1.0, 1.0, 1.0),
    beta::Float64=0.0,
)
    nk = pre.nk; nw = pre.nw
    nk == 0 && return Vector{Vector{Float64}}()
    Hk_all = copy(pre.H0_k)
    for (ax, Fka) in pre.F_k
        alphas[ax] == 0.0 && continue
        @inbounds for ik in 1:nk
            w = _axis_weight(ax, ik, pre.s_axes, alphas, beta)
            w == 0.0 && continue
            LinearAlgebra.axpy!(w, @view(Fka[:, ik]), @view(Hk_all[:, ik]))
        end
    end
    out = Vector{Vector{Float64}}(undef, nk)
    @inbounds for ik in 1:nk
        Hk = reshape(@view(Hk_all[:, ik]), nw, nw)
        out[ik] = eigvals(Hermitian(0.5 .* (Hk .+ Hk')))
    end
    return out
end

"""Task 61/62/68: evaluate eigenvalues of H(alpha, beta, k) directly in memory using compacted
factored R columns and a single shared phase table."""
function eval_corrected_kpoints(
    op::NamedTuple,
    ks::AbstractVector{<:AbstractVector{<:Real}};
    alphas::NTuple{3,Float64}=(1.0, 1.0, 1.0),
    beta::Float64=0.0,
)
    nk = length(ks)
    nk == 0 && return Vector{Vector{Float64}}()
    nw = op.nw; nR = op.nR
    K = Matrix{Float64}(undef, 3, nk)
    @inbounds for ik in 1:nk
        K[1, ik] = ks[ik][1]; K[2, ik] = ks[ik][2]; K[3, ik] = ks[ik][3]
    end
    s_axes = zeros(Float64, 3, nk)
    @inbounds for ax in 1:3
        L = get(op.axis_L, ax, 0); L == 0 && continue
        for ik in 1:nk
            v = sin(Float64(pi) * L * K[ax, ik]); s_axes[ax, ik] = v * v
        end
    end
    RK = op.R_mat * K
    phases = Matrix{ComplexF64}(undef, nR, nk)
    twopi = 2.0 * Float64(pi)
    @inbounds for ik in 1:nk, r in 1:nR
        phases[r, ik] = cis(twopi * RK[r, ik])
    end
    Hk_all = op.H0_flat * phases
    has_ridx = hasproperty(op, :F_ridx)
    for (ax, Fa) in op.F_axes
        alphas[ax] == 0.0 && continue
        ridx = has_ridx ? op.F_ridx[ax] : collect(1:nR)
        isempty(ridx) && continue
        nr_a = length(ridx)
        w_phases = Matrix{ComplexF64}(undef, nr_a, nk)
        @inbounds for ik in 1:nk
            fac = _axis_weight(ax, ik, s_axes, alphas, beta)
            for j in 1:nr_a
                w_phases[j, ik] = fac * phases[ridx[j], ik]
            end
        end
        mul!(Hk_all, Fa, w_phases, 1.0, 1.0)
    end
    out = Vector{Vector{Float64}}(undef, nk)
    @inbounds for ik in 1:nk
        Hk = reshape(@view(Hk_all[:, ik]), nw, nw)
        out[ik] = eigvals(Hermitian(0.5 .* (Hk .+ Hk')))
    end
    return out
end

function eval_corrected_kpoints(
    m::BaseWannierModel,
    D_items::AbstractVector,
    ks::AbstractVector{<:AbstractVector{<:Real}};
    alphas::NTuple{3,Float64}=(1.0, 1.0, 1.0),
    beta::Float64=0.0,
    keep_frac::Float64=1.0,
    rank_mode::Symbol=:proj,
    win::Union{Nothing,Tuple{Float64,Float64}}=nothing,
)
    op = prepare_factored_operator(m, D_items; keep_frac=keep_frac, rank_mode=rank_mode, win=win)
    return eval_corrected_kpoints(op, ks; alphas=alphas, beta=beta)
end

end # module ShiftedCorrection
