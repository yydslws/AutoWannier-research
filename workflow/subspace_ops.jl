"""
Tasks 131–137 subspace recovery & physics primitives (included inside `SubspaceRecovery`):
- Task 132: Rayleigh energy-residual decomposition (`energy_residual_decomposition`) &
  spurious Ritz coupling residual (`spurious_coupling_directions`).
- Task 133: Singular-value-gap global rank proposals (`propose_global_ranks`) &
  strictly uniform-NW cross-k subspace expansion (`expand_subspace_uniform_nw`).
- Task 134: Unitary-invariant neighbor-overlap + spectral-coupling free-direction selection
  (`select_free_directions_by_neighbor`), shared by pruning and same-NW replacement.
- Task 135/137: Conditional signed-crossing lower bound (`signed_crossing_lower_bound`) &
  overlap-tracked 1D Fermi crossings (`fermi_crossings_1d_tracked`).
"""

"""Task 132: Exact Rayleigh energy-residual decomposition of target eigenstate `(c, E)` in `Q`."""
function energy_residual_decomposition(H, S, c::AbstractVector{<:Number}, E::Real,
                                       Q::AbstractMatrix{<:Number})
    cc = Vector{ComplexF64}(c); Qc = Matrix{ComplexF64}(Q); Ef = Float64(E)
    cnorm = sqrt(max(1e-18, real(dot(cc, S * cc))))
    cc ./= cnorm
    a = Qc' * (S * cc)
    n2 = real(dot(a, a))
    w = clamp(1.0 - n2, 0.0, 1.0)
    q = (Qc * a) ./ sqrt(max(1e-18, n2))
    delta_R = real(dot(q, H * q)) - Ef
    HP = Hermitian(0.5 .* (Qc' * (H * Qc) .+ (Qc' * (H * Qc))'))
    r_P = HP * a .- Ef .* a
    F = eigen(HP)
    ritz_weights = abs2.(F.vectors' * a)
    return (; a, w, delta_R, r_P, r_P_norm=norm(r_P), ritz_evals=Float64.(F.values), ritz_weights)
end

"""Task 132: Spurious Ritz coupling residual `V_perp' (H - theta S) x` for spurious Ritz states."""
function spurious_coupling_directions(H, S, Q::AbstractMatrix{<:Number},
                                      V_outer::AbstractMatrix{<:Number},
                                      spur_ritz_vecs::AbstractMatrix{<:Number},
                                      spur_thetas::AbstractVector{<:Real}; tol::Float64=1e-6)
    size(spur_ritz_vecs, 2) == 0 && return (; dirs=Matrix{ComplexF64}(undef, size(Q, 1), 0), svs=Float64[])
    Qc = Matrix{ComplexF64}(Q); Vc = Matrix{ComplexF64}(V_outer)
    V_perp = s_orthonormalize(S, Vc .- Qc * ((Qc' * (S * Vc))))
    size(V_perp, 2) == 0 && return (; dirs=Matrix{ComplexF64}(undef, size(Q, 1), 0), svs=Float64[])
    R = zeros(ComplexF64, size(V_perp, 2), size(spur_ritz_vecs, 2))
    for j in 1:size(spur_ritz_vecs, 2)
        x = Qc * Vector{ComplexF64}(spur_ritz_vecs[:, j])
        th = Float64(spur_thetas[j])
        R[:, j] = V_perp' * (H * x .- th .* (S * x))
    end
    F = svd(R)
    keep = count(>(tol), F.S)
    dirs = keep == 0 ? Matrix{ComplexF64}(undef, size(Q, 1), 0) : V_perp * F.U[:, 1:keep]
    return (; dirs, svs=Float64.(F.S[1:keep]))
end

"""Task 133: Propose a small set of global integer rank increments `r` from per-k singular value spectra
without splitting near-degenerate singular value multiplets (`deg_rel_tol`)."""
function propose_global_ranks(sv_by_k::AbstractVector{<:AbstractVector{<:Real}};
                              max_r::Int=6, sv_floor::Float64=1e-2, deg_rel_tol::Float64=0.10,
                              step_mult::Int=1)
    max_len = isempty(sv_by_k) ? 0 : maximum(length, sv_by_k)
    max_len == 0 && return Int[]
    # Aggregate spectral profile across k-points using max singular value at each slot
    agg = zeros(Float64, min(max_len, max_r + 2))
    for sv in sv_by_k
        for j in 1:min(length(sv), length(agg))
            agg[j] = max(agg[j], Float64(sv[j]))
        end
    end
    sig_n = count(>(sv_floor), agg)
    sig_n == 0 && return Int[]
    # Find clean gap cuts (never cut inside a near-degenerate multiplet where agg[j+1]/agg[j] > 1 - deg_rel_tol)
    cands = Int[]
    for j in 1:min(sig_n, max_r)
        is_deg_cut = (j < length(agg)) && agg[j] > 0 && (agg[j+1] / agg[j] > 1.0 - deg_rel_tol)
        is_deg_cut && continue
        r = step_mult > 1 ? step_mult * cld(j, step_mult) : j
        (1 <= r <= max_r && !(r in cands)) && push!(cands, r)
    end
    if isempty(cands)
        r_fb = min(max_r, step_mult > 1 ? step_mult * cld(sig_n, step_mult) : sig_n)
        r_fb >= 1 && push!(cands, r_fb)
    end
    sort!(cands)
    return cands[1:min(3, end)]
end

"""Task 133: Strictly uniform-NW cross-k subspace expansion `NW -> NW + r` across ALL k-points.
Strong-signal k-points take top-`r` orthogonalized directions from `B_list[ik]` inside `U_list[ik]^perp`;
weak/zero-signal k-points receive parallel-transported directions via `neighbor_edges[ik]` (vector of
`(ik_nbr, M_k_nbr)` where `M_k_nbr = V_k' S_mid V_nbr`), aligned by polar decomposition, with smooth
mother-space completion fallback so every k has exact width `NW + r`."""
function expand_subspace_uniform_nw(U_list::AbstractVector{<:AbstractMatrix{<:Number}},
                                    B_list::AbstractVector{<:AbstractMatrix{<:Number}},
                                    neighbor_edges::AbstractVector,
                                    r::Int;
                                    sv_thr::Float64=1e-4,
                                    trs_partner::Union{Nothing,AbstractVector{<:Integer}}=nothing)
    nk = length(U_list)
    r <= 0 && return [Matrix{ComplexF64}(U) for U in U_list]
    nb, nw = size(U_list[1])
    nw + r > nb && error("expand_subspace_uniform_nw: target nw+r=$(nw+r) exceeds nb=$nb")

    # Pass 1: Extract local strong-signal additions (projected strictly into U_k^perp)
    add_cols = Vector{Matrix{ComplexF64}}(undef, nk)
    has_full = falses(nk)
    for ik in 1:nk
        Uk = Matrix{ComplexF64}(U_list[ik])
        Bk = Matrix{ComplexF64}(B_list[ik])
        Bp = size(Bk, 2) == 0 ? zeros(ComplexF64, nb, 0) : (Bk .- Uk * (Uk' * Bk))
        if size(Bp, 2) > 0
            F = svd(Bp)
            keep = min(r, count(>(sv_thr), F.S))
            add_cols[ik] = keep > 0 ? Matrix{ComplexF64}(F.U[:, 1:keep]) : zeros(ComplexF64, nb, 0)
        else
            add_cols[ik] = zeros(ComplexF64, nb, 0)
        end
        has_full[ik] = (size(add_cols[ik], 2) == r)
    end

    # Pass 2: Iterative parallel transport via neighbor overlaps from filled k-points to weak k-points
    for _pass in 1:max(2, nk)
        all(has_full) && break
        changed = false
        for ik in 1:nk
            has_full[ik] && continue
            Uk = Matrix{ComplexF64}(U_list[ik])
            cur = add_cols[ik]
            need = r - size(cur, 2)
            # Gather parallel-transported proposals from neighbors that have added columns
            acc = Matrix{ComplexF64}[]
            for (jn, M_kn) in neighbor_edges[ik]
                size(add_cols[jn], 2) == 0 && continue
                T = Matrix{ComplexF64}(M_kn) * add_cols[jn]
                # Project orthogonal to [Uk, cur]
                Qocc = size(cur, 2) == 0 ? Uk : hcat(Uk, cur)
                Tp = T .- Qocc * (Qocc' * T)
                size(Tp, 2) > 0 && push!(acc, Tp)
            end
            isempty(acc) && continue
            F = svd(hcat(acc...))
            take = min(need, count(>(1e-8), F.S))
            if take > 0
                add_cols[ik] = size(cur, 2) == 0 ? Matrix{ComplexF64}(F.U[:, 1:take]) : hcat(cur, F.U[:, 1:take])
                has_full[ik] = (size(add_cols[ik], 2) == r)
                changed = true
            end
        end
        !changed && break
    end

    # Pass 3: Smooth deterministic complement completion for any remaining unfilled slot + polar alignment
    U_out = Vector{Matrix{ComplexF64}}(undef, nk)
    for ik in 1:nk
        Uk = Matrix{ComplexF64}(U_list[ik])
        cur = add_cols[ik]
        if size(cur, 2) < r
            Qocc = size(cur, 2) == 0 ? Uk : hcat(Uk, cur)
            need = r - size(cur, 2)
            # Deterministic smooth complement from projector I - Qocc Qocc'
            Pperp = Matrix{ComplexF64}(I, nb, nb) .- Qocc * Qocc'
            Fp = eigen(Hermitian(0.5 .* (Pperp .+ Pperp')))
            top_i = sortperm(Fp.values; rev=true)[1:need]
            cur = size(cur, 2) == 0 ? Matrix{ComplexF64}(Fp.vectors[:, top_i]) : hcat(cur, Fp.vectors[:, top_i])
        end
        # Re-orthonormalize strictly against Uk (exact Stiefel!)
        cur = cur .- Uk * (Uk' * cur)
        Fc = svd(cur)
        cur_orth = Matrix{ComplexF64}(Fc.U[:, 1:r] * Fc.Vt[1:r, :])
        U_out[ik] = hcat(Uk, cur_orth)
    end

    # Pass 4: Multi-neighbor polar gauge alignment of added r columns across neighbors
    for ik in 2:nk
        Aref = zeros(ComplexF64, r, r)
        for (jn, M_kn) in neighbor_edges[ik]
            jn < ik || continue
            Aref .+= U_out[ik][:, (nw+1):end]' * (Matrix{ComplexF64}(M_kn) * U_out[jn][:, (nw+1):end])
        end
        if norm(Aref) > 1e-10
            Fa = svd(Aref)
            U_out[ik][:, (nw+1):end] .= U_out[ik][:, (nw+1):end] * (Fa.U * Fa.Vt)
        end
    end

    # Optional TRS pairing check (for spinless TRS where U(-k) ~ conj(U(k)) up to gauge)
    if !isnothing(trs_partner)
        for ik in 1:nk
            jp = Int(trs_partner[ik])
            if jp > ik && jp <= nk
                Uref = conj.(U_out[ik][:, (nw+1):end])
                Uref .= Uref .- U_out[jp][:, 1:nw] * (U_out[jp][:, 1:nw]' * Uref)
                Ft = svd(Uref)
                if count(>(1e-6), Ft.S) == r
                    U_out[jp][:, (nw+1):end] .= Ft.U[:, 1:r] * Ft.Vt[1:r, :]
                end
            end
        end
    end
    return U_out
end

"""Task 134: Unitary-invariant free-direction ranking inside mother subspace `U_k` (nb x nw).
Splits `U_k` into locked frozen block `F_k` (exact span of `frz_k` projected into `U_k`) and free
complement `Z_k`, then diagonalizes the neighbor+probe target Gram operator:
  B_k = sum_q w_q * (Z_k' A_kq) (Z_k' A_kq)'
which is strictly invariant under any unitary rotation `Z_k -> Z_k R` of the free columns!
Optional cheap mother-space spectral check (`H_k`, `win`) guards against spurious intrusion when pruning."""
function select_free_directions_by_neighbor(U_k::AbstractMatrix{<:Number},
                                            frz_k::AbstractVector{<:Integer},
                                            neighbor_A_list::AbstractVector{<:AbstractMatrix{<:Number}},
                                            weights::AbstractVector{<:Real};
                                            n_keep::Int,
                                            H_k::Union{Nothing,AbstractMatrix{<:Number}}=nothing,
                                            win::Union{Nothing,Tuple{Real,Real}}=nothing,
                                            block_size::Int=2)
    nb, nw = size(U_k)
    Uc = Matrix{ComplexF64}(U_k)
    n_keep = clamp(n_keep, 1, nw)
    n_keep == nw && return (; U_new=Uc, B_evals=Float64[], n_frozen=length(frz_k), swapped_guard=false)

    # 1. Exact decomposition of U_k into frozen span F_k and free orthogonal complement Z_k
    frz = filter(i -> 1 <= i <= nb, unique(Int.(frz_k)))
    if isempty(frz)
        F_basis = zeros(ComplexF64, nb, 0)
        Z_basis = Uc
        n_f = 0
    else
        C_frz = zeros(ComplexF64, nb, length(frz))
        for (j, fi) in enumerate(frz); C_frz[fi, j] = 1.0; end
        # Project C_frz into U_k: coordinates M_f = U_k' C_frz (nw x length(frz))
        Ff = svd(Uc' * C_frz; full=true)
        n_f = min(nw, count(>(1e-8), Ff.S))
        F_basis = Uc * Ff.U[:, 1:n_f]
        Z_basis = n_f < nw ? Uc * Ff.U[:, (n_f+1):nw] : zeros(ComplexF64, nb, 0)
    end
    if n_keep < n_f
        return (; ok=false, U_new=Matrix{ComplexF64}(undef, nb, 0), B_evals=Float64[], n_frozen=n_f, swapped_guard=false)
    end
    n_free = size(Z_basis, 2)
    k_free_keep = clamp(n_keep - n_f, 0, n_free)
    if k_free_keep == 0
        return (; ok=true, U_new=F_basis, B_evals=Float64[], n_frozen=n_f, swapped_guard=false)
    end

    # 2. Form unitary-invariant neighbor/probe operator B_k in Z_basis (normalized per cluster!)
    Bk = zeros(ComplexF64, n_free, n_free)
    for (q, Aq) in enumerate(neighbor_A_list)
        size(Aq, 2) == 0 && continue
        wq = q <= length(weights) ? Float64(weights[q]) : 1.0
        # Normalize per cluster (by 1 / cols) so dense probe cluster doesn't double-count!
        Pq = Z_basis' * Matrix{ComplexF64}(Aq)
        Bk .+= (wq / max(1, size(Aq, 2))) .* (Pq * Pq')
    end
    FB = eigen(Hermitian(0.5 .* (Bk .+ Bk')))
    perm = sortperm(FB.values; rev=true)
    evals_B = Float64.(real.(FB.values[perm]))
    Z_ranked = Z_basis * FB.vectors[:, perm]

    # 3. Optional cheap mother-space trial-deletion check against spurious intrusion into `win`
    keep_idx = collect(1:k_free_keep)
    swapped_guard = false
    if !isnothing(H_k) && !isnothing(win) && k_free_keep < n_free
        Hc = Matrix{ComplexF64}(H_k); wlo, whi = Float64(win[1]), Float64(win[2])
        ev_full = Float64.(eigvals(Hermitian(0.5 .* (Uc' * Hc * Uc .+ (Uc' * Hc * Uc)'))))
        _d11(ev_m) = begin
            r_in = sort(Float64[x for x in ev_full if wlo <= x <= whi])
            m_in = sort(Float64[x for x in ev_m if wlo <= x <= whi])
            u_m = falses(length(ev_m)); ms = 0
            for er in r_in
                bj = 0; bd = 0.08
                for j in eachindex(ev_m); !u_m[j] && abs(ev_m[j] - er) < bd && (bd = abs(ev_m[j] - er); bj = j); end
                bj > 0 ? (u_m[bj] = true) : (ms += 1)
            end
            u_r = falses(length(ev_full)); sp = 0
            for em in m_in
                bi = 0; bd = 0.08
                for i in eachindex(ev_full); !u_r[i] && abs(ev_full[i] - em) < bd && (bd = abs(ev_full[i] - em); bi = i); end
                bi > 0 ? (u_r[bi] = true) : (sp += 1)
            end
            return sp + ms
        end
        U_try = hcat(F_basis, Z_ranked[:, keep_idx])
        d_try = _d11(Float64.(eigvals(Hermitian(0.5 .* (U_try' * Hc * U_try .+ (U_try' * Hc * U_try)')))))
        if d_try > 0 && k_free_keep + block_size <= n_free
            alt = copy(keep_idx); b = min(block_size, k_free_keep, n_free - k_free_keep)
            alt[(k_free_keep - b + 1):k_free_keep] .= (k_free_keep + 1):(k_free_keep + b)
            U_alt = hcat(F_basis, Z_ranked[:, alt])
            d_alt = _d11(Float64.(eigvals(Hermitian(0.5 .* (U_alt' * Hc * U_alt .+ (U_alt' * Hc * U_alt)')))))
            if d_alt < d_try
                keep_idx = alt; swapped_guard = true
            end
        end
    end
    U_new = hcat(F_basis, Z_ranked[:, keep_idx])
    return (; ok=true, U_new, B_evals=evals_B, n_frozen=n_f, swapped_guard)
end

"""Task 135 optional conditional bound: along a tracked continuous path where net signed crossings
across `E*` give below-`E*` state count shifts `d_k` relative to start, with strictly below/above
in-window mandatory counts `l_k` and `u_k`:
  N_W >= max_k(l_k - d_k) + max_k(u_k + d_k)."""
function signed_crossing_lower_bound(d_k::AbstractVector{<:Integer},
                                     l_k::AbstractVector{<:Integer},
                                     u_k::AbstractVector{<:Integer})
    isempty(d_k) && return 0
    @assert length(d_k) == length(l_k) == length(u_k)
    return maximum(Int.(l_k) .- Int.(d_k)) + maximum(Int.(u_k) .+ Int.(d_k))
end

"""Task 137: Overlap-tracked 1D Fermi crossing extractor using cross-k overlaps `M_list[i] = C_i' S_mid C_{i+1}`.
Resolves band-swap / X-crossing blind spots (e.g. `H(s) = diag(-s, s)`) where sorted-index sign changes miss crossings."""
function fermi_crossings_1d_tracked(s_coord::AbstractVector{<:Real},
                                    evals_line::AbstractVector{<:AbstractVector{<:Real}},
                                    M_list::AbstractVector{<:AbstractMatrix{<:Number}},
                                    ef::Real; ov_min::Float64=0.15)
    ef_f = Float64(ef)
    crossings = NamedTuple[]
    for i in 1:(length(s_coord) - 1)
        ds = Float64(s_coord[i + 1]) - Float64(s_coord[i])
        abs(ds) < 1e-12 && continue
        e1 = Float64.(evals_line[i]); e2 = Float64.(evals_line[i + 1])
        W = abs2.(Matrix{ComplexF64}(M_list[i]))
        n1, n2 = size(W)
        cands = [(W[a, b], a, b) for a in 1:n1 for b in 1:n2 if W[a, b] > ov_min]
        sort!(cands; by=x -> x[1], rev=true)
        u1 = falses(n1); u2 = falses(n2)
        for (w, a, b) in cands
            (u1[a] || u2[b]) && continue
            u1[a] = true; u2[b] = true
            d1 = e1[a] - ef_f; d2 = e2[b] - ef_f
            if (d1 <= 0.0 && d2 > 0.0) || (d1 >= 0.0 && d2 < 0.0)
                t = abs(d2 - d1) > 1e-14 ? clamp(-d1 / (d2 - d1), 0.0, 1.0) : 0.5
                sf = Float64(s_coord[i]) + t * ds
                vel = (e2[b] - e1[a]) / ds
                push!(crossings, (; seg=i, band_j=a, band_jp1=b, swapped=(a != b), s_fermi=sf, v_eVA=vel, overlap=w))
            end
        end
    end
    sort!(crossings; by=x -> x.s_fermi)
    return crossings
end

"""Task 141: Propose integer expansion ranks in physical energy units (meV), avoiding multiplet cuts."""
function propose_energy_residual_ranks(res_meV_by_k::AbstractVector{<:AbstractVector{<:Real}};
                                       max_r::Int=6, e_floor_meV::Float64=5.0, deg_rel_tol::Float64=0.10,
                                       step_mult::Int=1)
    max_len = isempty(res_meV_by_k) ? 0 : maximum(length, res_meV_by_k)
    max_len == 0 && return Int[]
    agg = zeros(Float64, min(max_len, max_r + 2))
    for rv in res_meV_by_k
        for j in 1:min(length(rv), length(agg)); agg[j] = max(agg[j], Float64(rv[j])); end
    end
    sig_n = count(>=(e_floor_meV), agg)
    sig_n == 0 && return Int[]
    cands = Int[]
    for j in 1:min(sig_n, max_r)
        is_deg = (j < length(agg)) && agg[j] > 0 && (agg[j+1] / agg[j] > 1.0 - deg_rel_tol)
        is_deg && continue
        r = step_mult > 1 ? step_mult * cld(j, step_mult) : j
        (1 <= r <= max_r && !(r in cands)) && push!(cands, r)
    end
    isempty(cands) && (rf = min(max_r, step_mult > 1 ? step_mult * cld(sig_n, step_mult) : sig_n); rf >= 1 && push!(cands, rf))
    sort!(cands)
    return cands[1:min(3, end)]
end

"""Task 144: Global-assignment 1D Fermi crossings with dummy unmatched cost."""
function fermi_crossings_1d_global_assign(s_coord::AbstractVector{<:Real},
                                          evals_line::AbstractVector{<:AbstractVector{<:Real}},
                                          M_list::AbstractVector{<:AbstractMatrix{<:Number}},
                                          ef::Real; ov_min::Float64=0.15,
                                          lsa_fn::Union{Nothing,Function}=nothing)
    ef_f = Float64(ef)
    crossings = NamedTuple[]
    for i in 1:(length(s_coord) - 1)
        ds = Float64(s_coord[i + 1]) - Float64(s_coord[i])
        abs(ds) < 1e-12 && continue
        e1 = Float64.(evals_line[i]); e2 = Float64.(evals_line[i + 1])
        W = abs2.(Matrix{ComplexF64}(M_list[i]))
        n1, n2 = size(W)
        pairs = Tuple{Int,Int,Float64}[]
        if !isnothing(lsa_fn)
            big = 10.0; dum = 1.0 - ov_min
            C = fill(big, n1 + n2, n1 + n2)
            for a in 1:n1, b in 1:n2
                C[a, b] = W[a, b] >= ov_min ? (1.0 - W[a, b]) : big
            end
            for a in 1:n1; C[a, n2 + a] = dum; end
            for b in 1:n2; C[n1 + b, b] = dum; end
            for a in 1:n2, b in 1:n1; C[n1 + a, n2 + b] = 0.0; end
            ri, ci = lsa_fn(C)
            for (a, b) in zip(ri, ci)
                (a <= n1 && b <= n2 && W[a, b] >= ov_min) && push!(pairs, (a, b, W[a, b]))
            end
        else
            cands = [(W[a, b], a, b) for a in 1:n1 for b in 1:n2 if W[a, b] >= ov_min]
            sort!(cands; by=x -> x[1], rev=true)
            u1 = falses(n1); u2 = falses(n2)
            for (w, a, b) in cands
                (u1[a] || u2[b]) && continue
                u1[a] = true; u2[b] = true; push!(pairs, (a, b, w))
            end
        end
        for (a, b, w) in pairs
            d1 = e1[a] - ef_f; d2 = e2[b] - ef_f
            if (d1 <= 0.0 && d2 > 0.0) || (d1 >= 0.0 && d2 < 0.0)
                t = abs(d2 - d1) > 1e-14 ? clamp(-d1 / (d2 - d1), 0.0, 1.0) : 0.5
                push!(crossings, (; seg=i, band_j=a, band_jp1=b, swapped=(a != b),
                                    s_fermi=Float64(s_coord[i]) + t * ds, v_eVA=(e2[b] - e1[a]) / ds, overlap=w))
            end
        end
    end
    sort!(crossings; by=x -> x.s_fermi)
    return crossings
end
