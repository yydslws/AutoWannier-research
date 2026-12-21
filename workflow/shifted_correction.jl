module ShiftedCorrection

using LinearAlgebra
using SparseArrays
using HDF5
using JSON
using Printf

export BaseWannierModel, load_base_model, reconstruct_W_ao, read_hr_r_deg, hermitianize_d_map,
       build_paired_correction, load_d_file, compute_shift_axis, export_corrected_hr,
       check_hr_hermiticity, eval_corrected_kpoints, prepare_factored_operator, check_trs_compatibility, eval_corrected_kpoints

include("shifted_correction_io.jl")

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

"""Build exact Hermitianized paired real-space correction `ΔH'(R)` from per-axis Hermitianized `Dmap`s.

Uses the identity:
    0.5 * [ D'(R)(e^{2πik·R} - e^{2πik·(R+Le_a)}) + h.c. ]
  = D'(R) e^{2πik·R} [1 - cos(2π L k_a)],
which is strictly Hermitian at every k, strictly zero on the construction mesh (`L k_a ∈ Z`),
equals `2 D'(k_s) = Δ(k_s)` on axis `a`'s half-shifted mesh, and vanishes on the other two shifted meshes.
"""
function build_paired_correction(
    D_items::AbstractVector;
    keep_frac::Float64=1.0,
    rank_mode::Symbol=:proj,
    base_Hb::Union{Nothing,Array{ComplexF64,3}}=nothing,
    win::Union{Nothing,Tuple{Float64,Float64}}=nothing,
    win_buf::Float64=0.10,
)
    0.0 < keep_frac <= 1.0 || throw(ArgumentError("keep_frac must be in (0, 1], got $keep_frac"))
    nw = D_items[1].nw
    pairs = Any[]
    for item in D_items
        ax = item.axis
        L = item.L
        visited = Set{NTuple{3,Int}}()
        for r in sort!(collect(keys(item.Dmap)))
            r in visited && continue
            nr = (-r[1], -r[2], -r[3])
            push!(visited, r); push!(visited, nr)
            Dp = item.Dmap[r]
            push!(pairs, (; axis=ax, L=L, R=r, Dp=Dp, is_zero=(r == nr)))
        end
    end

    # Compute ranking score purely from the model (zero test-point leakage)
    P_avg = nothing
    if rank_mode == :proj && !isnothing(base_Hb) && !isnothing(win)
        nk = size(base_Hb, 3)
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
        n_used > 0 && (P_avg = P_sum ./ n_used)
    end

    scored = map(pairs) do p
        Dp = p.Dp
        mult = p.is_zero ? 1.0 : sqrt(2.0)
        sc = if !isnothing(P_avg)
            A = P_avg * Dp
            sqrt(max(0.0, real(dot(A, P_avg * Dp)))) * mult
        else
            norm(Dp) * mult
        end
        (sc, p)
    end
    sort!(scored; by=first, rev=true)
    n_keep = clamp(round(Int, keep_frac * length(scored)), 1, length(scored))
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
        r = p.R
        Dp = p.Dp
        Dp_d = Matrix{ComplexF64}(Dp')
        e = ntuple(i -> i == p.axis ? p.L : 0, 3)
        rpe = (r[1] + e[1], r[2] + e[2], r[3] + e[3])
        rme = (r[1] - e[1], r[2] - e[2], r[3] - e[3])
        if p.is_zero
            add_r!(r, Dp)
            add_r!(rpe, -0.5 .* Dp)
            add_r!(rme, -0.5 .* Dp_d)
        else
            nr = (-r[1], -r[2], -r[3])
            nrpe = (-rpe[1], -rpe[2], -rpe[3])
            nrme = (-rme[1], -rme[2], -rme[3])
            add_r!(r, Dp)
            add_r!(nr, Dp_d)
            add_r!(rpe, -0.5 .* Dp)
            add_r!(nrpe, -0.5 .* Dp_d)
            add_r!(nrme, -0.5 .* Dp_d)
            add_r!(rme, -0.5 .* Dp)
        end
    end
    return corr, n_keep, length(scored)
end

"""Compute shifted-mesh projection correction `D_axis` along one axis (no AO eigensolve).
When `trs_half=true`, solves only one representative per `(k_s, -k_s)` pair and fills its partner
by complex conjugation `Δ(-k_s) = conj(Δ(k_s))`.
When `cheap_win=(wlo, whi)` is provided, projects only `H_W` eigenvectors within `[wlo-buf, whi+buf]`
and embeds the small residual back via `Z * (P_Z - H_WZ) * Z'`.
"""
function compute_shift_axis(
    m::BaseWannierModel,
    W::Array{ComplexF64,3},
    d_solver,
    bloch_sparse_fn,
    axis::Int,
    out_path::AbstractString;
    trs_half::Bool=false,
    cheap_win::Union{Nothing,Tuple{Float64,Float64}}=nothing,
    cheap_buf::Float64=0.10,
    save_deltas::Bool=false,
)
    t_tot0 = time()
    1 <= axis <= 3 || throw(ArgumentError("axis must be 1, 2, or 3"))
    L = m.mesh_L[axis]
    delta = zeros(Float64, 3)
    delta[axis] = 1.0 / (2.0 * L)
    ks = [m.kb[b] .+ delta for b in 1:m.nk]

    # Build TRS pairing map on shifted mesh (k_s mod 1 quantized at 2L)
    kkey(kv) = ntuple(i -> mod(round(Int, kv[i] * 2 * m.mesh_L[i]), 2 * m.mesh_L[i]), 3)
    key_to_idx = Dict{NTuple{3,Int},Int}(kkey(ks[b]) => b for b in 1:m.nk)
    partner = zeros(Int, m.nk)
    if trs_half
        for b in 1:m.nk
            mk = kkey(-ks[b])
            partner[b] = get(key_to_idx, mk, 0)
        end
    end

    nr = length(m.Rs)
    D = zeros(ComplexF64, m.nw, m.nw, nr)
    nrm = zeros(Float64, m.nk)
    t_ao = 0.0
    t_interp = 0.0
    computed = 0
    computed_Dk = Dict{Int,Matrix{ComplexF64}}()
    saved_deltas = save_deltas ? Array{ComplexF64,3}(undef, m.nw, m.nw, m.nk) : nothing

    for b in 1:m.nk
        k = ks[b]
        if trs_half && partner[b] > 0 && partner[b] < b && haskey(computed_Dk, partner[b])
            Dk = conj.(computed_Dk[partner[b]])
        else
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
            t_interp += ti
            ta = @elapsed begin
                Sk = bloch_sparse_fn(d_solver.S, k)
                Hk = bloch_sparse_fn(d_solver.H, k)
                if isnothing(cheap_win)
                    G = Hermitian(Q' * (Sk * Q))
                    Gis = Matrix(G^(-1 // 2))
                    Qt = Q * Gis
                    P = Qt' * (Hk * Qt)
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
                        Gis = Matrix(GZ^(-1 // 2))
                        QZt = QZ * Gis
                        PZ = QZt' * (Hk * QZt)
                        HWZ = Z' * (HW_h * Z)
                        dZ = 0.5 .* (PZ .+ PZ') .- 0.5 .* (HWZ .+ HWZ')
                        Dk = Z * dZ * Z'
                        Dk = 0.5 .* (Dk .+ Dk')
                    end
                end
            end
            t_ao += ta
            computed += 1
            trs_half && (computed_Dk[b] = Dk)
        end
        save_deltas && (saved_deltas[:, :, b] = Dk)
        nrm[b] = opnorm(Dk)
        inv_2nk = 1.0 / (2.0 * m.nk)
        for i in 1:nr
            r = m.Rs[i]
            ph = cis(-2π * (k[1] * r[1] + k[2] * r[2] + k[3] * r[3])) * inv_2nk
            @views D[:, :, i] .+= Dk .* ph
        end
        if b % 8 == 0 || b == m.nk
            @printf("axis %d: %d/%d samples (computed=%d), ||Delta||=%.1f meV, AO=%.1fs, interp=%.1fs\n",
                    axis, b, m.nk, computed, 1e3 * nrm[b], t_ao, t_interp)
            flush(stdout)
        end
    end
    t_tot = time() - t_tot0
    R_mat = Matrix{Float64}(undef, 3, nr)
    for i in 1:nr
        R_mat[1, i] = m.Rs[i][1]
        R_mat[2, i] = m.Rs[i][2]
        R_mat[3, i] = m.Rs[i][3]
    end
    mkpath(dirname(abspath(out_path)))
    h5open(out_path, "w") do f
        f["D_re"] = real.(D)
        f["D_im"] = imag.(D)
        f["R"] = R_mat
        f["deg"] = m.degs
        f["axis"] = axis
        f["L"] = L
        f["delta_norm_eV"] = nrm
        f["t_ao_s"] = t_ao
        f["t_interp_s"] = t_interp
        f["t_total_s"] = t_tot
        f["n_samples_computed"] = computed
        f["trs_half"] = trs_half ? 1 : 0
        if save_deltas
            f["Delta_re"] = real.(saved_deltas)
            f["Delta_im"] = imag.(saved_deltas)
        end
    end
    @printf("done axis %d: L=%d trs_half=%s computed=%d/%d max||Delta||=%.1f meV AO=%.1fs total=%.1fs -> %s\n",
            axis, L, string(trs_half), computed, m.nk, 1e3 * maximum(nrm), t_ao, t_tot, out_path)
    return (; axis, L, t_ao_s=t_ao, t_interp_s=t_interp, t_total_s=t_tot,
              n_samples_computed=computed, max_delta_eV=maximum(nrm))
end


"""Task 62: build lossless factored real-space operator on the base R grid:
    H(k) = H0(k) + sum_a alpha_a * [1 - cos(2*pi*L_a*k_a)] * F_a(k),
where H0 and each F_a share ONE single phase table over `m.Rs` (at most 4*nR_base blocks
instead of ~725 expanded blocks). Supports pair-retention `keep_frac` and strength `alphas`."""
function prepare_factored_operator(
    m::BaseWannierModel,
    D_items::AbstractVector;
    keep_frac::Float64=1.0,
    rank_mode::Symbol=:proj,
    win::Union{Nothing,Tuple{Float64,Float64}}=nothing,
    win_buf::Float64=0.10,
)
    base_hr = rebuild_base_hr(m; verify_path=nothing)
    Rs_u = sort!(collect(keys(base_hr)))
    nR = length(Rs_u)
    r_idx = Dict{NTuple{3,Int},Int}(r => i for (i, r) in enumerate(Rs_u))
    nw = m.nw
    H0_flat = Matrix{ComplexF64}(undef, nw * nw, nR)
    for (i, r) in enumerate(Rs_u)
        H0_flat[:, i] = vec(base_hr[r])
    end

    # Collect & rank conjugate pairs identically to build_paired_correction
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
    P_avg = nothing
    if rank_mode == :proj && !isnothing(win)
        P_sum = zeros(ComplexF64, nw, nw); n_used = 0
        wlo, whi = win
        for b in 1:m.nk
            Mb = 0.5 .* (@view(m.Hb[:, :, b]) .+ @view(m.Hb[:, :, b])')
            ev, X = eigen(Hermitian(Mb))
            sel = findall(x -> (wlo - win_buf) <= x <= (whi + win_buf), ev)
            if !isempty(sel)
                Z = X[:, sel]; mul!(P_sum, Z, Z', 1.0, 1.0); n_used += 1
            end
        end
        n_used > 0 && (P_avg = P_sum ./ n_used)
    end
    scored = map(pairs) do p
        mult = p.is_zero ? 1.0 : sqrt(2.0)
        sc = !isnothing(P_avg) ? sqrt(max(0.0, real(dot(P_avg * p.Dp, P_avg * p.Dp)))) * mult : norm(p.Dp) * mult
        (sc, p)
    end
    sort!(scored; by=first, rev=true)
    n_keep = isempty(scored) ? 0 : clamp(round(Int, keep_frac * length(scored)), 1, length(scored))

    axis_L = Dict{Int,Int}(item.axis => item.L for item in D_items)
    F_axes = Dict{Int,Matrix{ComplexF64}}(ax => zeros(ComplexF64, nw * nw, nR) for ax in keys(axis_L))
    for (_, p) in scored[1:n_keep]
        Fa = F_axes[p.axis]
        haskey(r_idx, p.R) && (@views Fa[:, r_idx[p.R]] .+= vec(p.Dp))
        if !p.is_zero && haskey(r_idx, p.nr)
            @views Fa[:, r_idx[p.nr]] .+= vec(Matrix{ComplexF64}(p.Dp'))
        end
    end
    R_mat = Matrix{Float64}(undef, nR, 3)
    for (i, r) in enumerate(Rs_u)
        R_mat[i, 1] = r[1]; R_mat[i, 2] = r[2]; R_mat[i, 3] = r[3]
    end
    return (; nw, nR, R_mat, H0_flat, F_axes, axis_L, pairs_kept=n_keep, pairs_total=length(scored))
end

"""Task 61 & 62: evaluate eigenvalues of H(alpha, k) = H0(k) + sum_a alpha_a [1 - cos(2pi L_a k_a)] F_a(k)
directly in memory without writing wannier90_hr.dat, sharing a single phase table across H0 and all axes."""
function eval_corrected_kpoints(
    op::NamedTuple,
    ks::AbstractVector{<:AbstractVector{<:Real}};
    alphas::NTuple{3,Float64}=(1.0, 1.0, 1.0),
)
    nk = length(ks)
    nk == 0 && return Vector{Vector{Float64}}()
    nw = op.nw; nR = op.nR
    K = Matrix{Float64}(undef, 3, nk)
    @inbounds for ik in 1:nk
        K[1, ik] = ks[ik][1]; K[2, ik] = ks[ik][2]; K[3, ik] = ks[ik][3]
    end
    RK = op.R_mat * K
    phases = Matrix{ComplexF64}(undef, nR, nk)
    twopi = 2.0 * Float64(pi)
    @inbounds for ik in 1:nk, r in 1:nR
        phases[r, ik] = cis(twopi * RK[r, ik])
    end
    Hk_all = op.H0_flat * phases
    for (ax, Fa) in op.F_axes
        a = alphas[ax]
        a == 0.0 && continue
        L = op.axis_L[ax]
        w_phases = similar(phases)
        @inbounds for ik in 1:nk
            fac = a * (1.0 - cos(twopi * L * K[ax, ik]))
            for r in 1:nR
                w_phases[r, ik] = fac * phases[r, ik]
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
    keep_frac::Float64=1.0,
    rank_mode::Symbol=:proj,
    win::Union{Nothing,Tuple{Float64,Float64}}=nothing,
)
    op = prepare_factored_operator(m, D_items; keep_frac=keep_frac, rank_mode=rank_mode, win=win)
    return eval_corrected_kpoints(op, ks; alphas=alphas)
end

"""Task 62: probe `n_pairs` (k_s, -k_s) pairs on a shifted axis to verify whether the current
Wannier gauge supports complex-conjugate TRS reconstruction `Delta(-k_s) ≈ conj(Delta(k_s))`."""
function check_trs_compatibility(
    m::BaseWannierModel,
    W::Array{ComplexF64,3},
    d_solver,
    bloch_sparse_fn,
    axis::Int;
    n_pairs::Int=3,
    rel_tol::Float64=0.15,
)
    L = m.mesh_L[axis]
    delta = zeros(Float64, 3); delta[axis] = 1.0 / (2.0 * L)
    ks = [m.kb[b] .+ delta for b in 1:m.nk]
    kkey(kv) = ntuple(i -> mod(round(Int, kv[i] * 2 * m.mesh_L[i]), 2 * m.mesh_L[i]), 3)
    k2i = Dict{NTuple{3,Int},Int}(kkey(ks[b]) => b for b in 1:m.nk)
    pairs = Tuple{Int,Int}[]
    for b in 1:m.nk
        j = get(k2i, kkey(-ks[b]), 0)
        j > b && push!(pairs, (b, j))
        length(pairs) >= n_pairs && break
    end
    function _calc_delta(k)
        f = interp_weights(k, m)
        Q = zeros(ComplexF64, m.n_ao, m.nw); HW = zeros(ComplexF64, m.nw, m.nw)
        for c in 1:m.nk
            abs(f[c]) < 1e-12 && continue
            @views Q .+= f[c] .* W[:, :, c]; @views HW .+= f[c] .* m.Hb[:, :, c]
        end
        Sk = bloch_sparse_fn(d_solver.S, k); Hk = bloch_sparse_fn(d_solver.H, k)
        G = Hermitian(Q' * (Sk * Q)); Qt = Q * Matrix(G^(-1 // 2))
        P = Qt' * (Hk * Qt)
        return 0.5 .* (P .+ P') .- 0.5 .* (HW .+ HW')
    end
    rels = Float64[]
    for (i, j) in pairs
        Di = _calc_delta(ks[i]); Dj = _calc_delta(ks[j])
        push!(rels, norm(Dj .- conj.(Di)) / max(1e-12, norm(Di)))
    end
    max_rel = isempty(rels) ? Inf : maximum(rels)
    return (; compatible=(max_rel <= rel_tol), max_rel_diff=max_rel, pair_diffs=rels)
end

end # module ShiftedCorrection
