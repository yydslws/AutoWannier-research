# Native non-orthogonal LCAO projectability p_{nk}(A) and unified PDWF/PW-SCDM subspace builder.
# Uses DeepH overlap S(k) directly: p_{nk}(A) = Re((S C)_{A,n}^H S_{AA}^{-1} (S C)_{A,n}) in [0, 1].
# Dense Cholesky/eigen for |A| <= 1024; sparse Block-Jacobi PCG for |A| > 1024 (scales to 150k AO).

module LCAOProjectability

using LinearAlgebra, SparseArrays, Statistics

export precompute_SC,
       compute_projectability,
       select_target_chemical_shells,
       classify_states_by_projectability,
       build_projectability_initial_subspace,
       recommend_shell_nw_ladder

"""Precompute Y[k] = S[k] * C[k] once per k-point for zero-SpMM reuse across (pmax, pmin) trials."""
function precompute_SC(S::AbstractVector, C::AbstractVector{<:AbstractMatrix{ComplexF64}})
    return Matrix{ComplexF64}[Matrix{ComplexF64}(S[k] * C[k]) for k in eachindex(C)]
end

function _build_block_jacobi_inv(S_AA::SparseMatrixCSC{ComplexF64,Int}, A_ids::Vector{Int},
                                 counts::Union{Nothing,AbstractVector{<:Integer}})
    nA = length(A_ids)
    if isnothing(counts) || isempty(counts)
        dinv = Float64[(v = real(S_AA[i, i]); v > 1e-8 ? 1.0 / v : 1.0) for i in 1:nA]
        return nothing, dinv
    end
    n_ao = sum(Int, counts)
    atom_of = Vector{Int}(undef, n_ao)
    pos = 1
    for (a, c) in enumerate(counts)
        ci = Int(c)
        @inbounds atom_of[pos:(pos + ci - 1)] .= a
        pos += ci
    end
    # Build block index ranges in O(nA) and fill dense small blocks in ONE O(nnz) pass
    ranges = UnitRange{Int}[]
    blk_of = Vector{Int}(undef, nA)
    i = 1
    while i <= nA
        a0 = atom_of[A_ids[i]]
        j = i
        while j < nA && atom_of[A_ids[j + 1]] == a0 && (j - i + 1) < 32
            j += 1
        end
        push!(ranges, i:j)
        @inbounds blk_of[i:j] .= length(ranges)
        i = j + 1
    end
    B_list = [zeros(ComplexF64, length(r), length(r)) for r in ranges]
    colptr = S_AA.colptr; rowval = S_AA.rowval; nzval = S_AA.nzval
    @inbounds for col in 1:nA
        bi = blk_of[col]
        r0 = first(ranges[bi]) - 1
        B = B_list[bi]
        lc = col - r0
        for ptr in colptr[col]:(colptr[col + 1] - 1)
            row = rowval[ptr]
            if blk_of[row] == bi
                B[row - r0, lc] = nzval[ptr]
            end
        end
    end
    blocks = Vector{Tuple{UnitRange{Int},Matrix{ComplexF64}}}(undef, length(ranges))
    for (bi, rng) in enumerate(ranges)
        B = B_list[bi]
        Bh = Hermitian(0.5 .* (B .+ B'))
        F = cholesky(Bh; check=false)
        Binv = if issuccess(F)
            Matrix{ComplexF64}(inv(F))
        else
            E = eigen(Bh)
            iv = [v > 1e-8 ? 1.0 / v : 0.0 for v in E.values]
            Matrix{ComplexF64}(E.vectors * (iv .* E.vectors'))
        end
        blocks[bi] = (rng, Binv)
    end
    return blocks, nothing
end

function _apply_precond!(Z::Matrix{ComplexF64}, R::Matrix{ComplexF64}, blocks, dinv)
    if !isnothing(blocks)
        for (rng, Binv) in blocks
            mul!(@view(Z[rng, :]), Binv, @view(R[rng, :]))
        end
    else
        @inbounds for col in 1:size(R, 2), i in 1:size(R, 1)
            Z[i, col] = dinv[i] * R[i, col]
        end
    end
    return Z
end

function _solve_saa_pcg(S_AA::SparseMatrixCSC{ComplexF64,Int}, X::Matrix{ComplexF64}, A_ids::Vector{Int};
                        counts::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                        tol::Float64=1e-8, maxiter::Int=80)
    nA, nb = size(X)
    blocks, dinv = _build_block_jacobi_inv(S_AA, A_ids, counts)
    Z = zeros(ComplexF64, nA, nb)
    R = copy(X)
    W = Matrix{ComplexF64}(undef, nA, nb)
    _apply_precond!(W, R, blocks, dinv)
    P = copy(W)
    AP = Matrix{ComplexF64}(undef, nA, nb)
    b_norms = [max(norm(@view(X[:, j])), 1e-15) for j in 1:nb]
    rz = [real(dot(@view(R[:, j]), @view(W[:, j]))) for j in 1:nb]
    active = [norm(@view(R[:, j])) > tol * b_norms[j] for j in 1:nb]
    !any(active) && return Z
    for _ in 1:maxiter
        mul!(AP, S_AA, P)
        any_active = false
        @inbounds for j in 1:nb
            active[j] || continue
            pAp = real(dot(@view(P[:, j]), @view(AP[:, j])))
            if pAp <= 1e-18 || rz[j] <= 1e-30
                active[j] = false; continue
            end
            alpha = rz[j] / pAp
            @views Z[:, j] .+= alpha .* P[:, j]
            @views R[:, j] .-= alpha .* AP[:, j]
            if norm(@view(R[:, j])) <= tol * b_norms[j]
                active[j] = false
            else
                any_active = true
            end
        end
        !any_active && break
        _apply_precond!(W, R, blocks, dinv)
        @inbounds for j in 1:nb
            if !active[j]
                P[:, j] .= 0; continue
            end
            rz_new = real(dot(@view(R[:, j]), @view(W[:, j])))
            beta = rz[j] > 1e-30 ? (rz_new / rz[j]) : 0.0
            rz[j] = rz_new
            @views P[:, j] .= W[:, j] .+ beta .* P[:, j]
        end
    end
    return Z
end

"""Exact non-orthogonal LCAO projectability p_{nk}(A) in [0, 1] via S_{AA}^{-1}."""
function compute_projectability(SC::AbstractVector{<:AbstractMatrix{ComplexF64}}, S::AbstractVector,
                                A_ids_in::AbstractVector{<:Integer};
                                need_A::Bool=false, counts::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                                cg_tol::Float64=1e-4, cg_maxiter::Int=35, pcg_threshold::Int=1024)
    A_ids = sort(unique(Int.(A_ids_in)))
    nA = length(A_ids); nk = length(SC)
    nA > 0 || throw(ArgumentError("A_ids must be non-empty"))
    p_all = Vector{Vector{Float64}}(undef, nk)
    A_all = need_A ? Vector{Matrix{ComplexF64}}(undef, nk) : nothing
    Threads.@threads for k in 1:nk
        nb_k = size(SC[k], 2)
        X = Matrix{ComplexF64}(@view SC[k][A_ids, :])
        Sk_sub = S[k][A_ids, A_ids]
        if need_A || nA <= pcg_threshold
            Sd = Matrix{ComplexF64}(Sk_sub)
            H_AA = Hermitian(0.5 .* (Sd .+ Sd'))
            if need_A
                F = eigen(H_AA)
                ev_floor = max(1e-10, 1e-10 * max(1.0, maximum(F.values)))
                inv_sq = [v > ev_floor ? 1.0 / sqrt(v) : 0.0 for v in F.values]
                isq = F.vectors * (inv_sq .* F.vectors')
                Ak = Matrix{ComplexF64}((isq * X)')
                A_all[k] = Ak
                p_all[k] = [clamp(sum(abs2, @view(Ak[n, :])), 0.0, 1.0) for n in 1:nb_k]
            else
                F = cholesky(H_AA; check=false)
                Z = if issuccess(F)
                    F \ X
                else
                    E = eigen(H_AA)
                    ev_floor = max(1e-10, 1e-10 * max(1.0, maximum(E.values)))
                    iv = [v > ev_floor ? 1.0 / v : 0.0 for v in E.values]
                    E.vectors * (iv .* (E.vectors' * X))
                end
                p_all[k] = [clamp(real(dot(@view(X[:, n]), @view(Z[:, n]))), 0.0, 1.0) for n in 1:nb_k]
            end
        else
            S_sp = Sk_sub isa SparseMatrixCSC ?
                SparseMatrixCSC{ComplexF64,Int}(0.5 .* (Sk_sub .+ Sk_sub')) :
                sparse(ComplexF64.(0.5 .* (Sk_sub .+ Sk_sub')))
            Z = _solve_saa_pcg(S_sp, X, A_ids; counts=counts, tol=cg_tol, maxiter=cg_maxiter)
            p_all[k] = [clamp(real(dot(@view(X[:, n]), @view(Z[:, n]))), 0.0, 1.0) for n in 1:nb_k]
        end
    end
    return (; p=p_all, A=A_all, A_ids=A_ids)
end

"""Rank complete angular-momentum shells using O(nnz) sparse Mulliken weights + IPR localization check."""
function select_target_chemical_shells(shells::AbstractVector, counts::AbstractVector{<:Integer},
                                       E::AbstractVector{<:AbstractVector{<:Real}},
                                       C::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                       S::AbstractVector,
                                       target_ids::AbstractVector{<:AbstractVector{<:Integer}};
                                       SC::Union{Nothing,AbstractVector{<:AbstractMatrix{ComplexF64}}}=nothing,
                                       min_capture::Float64=0.85, ipr_loc_thresh::Float64=0.15,
                                       max_k_sample::Int=16)
    n_ao = sum(Int, counts); n_atoms = length(counts); nk = length(E)
    SC_use = isnothing(SC) ? precompute_SC(S, C) : SC
    active_ks = [k for k in 1:nk if !isempty(target_ids[k])]
    isempty(active_ks) && (active_ks = collect(1:nk))
    ks_use = active_ks[1:max(1, cld(length(active_ks), max_k_sample)):end]

    orb_w = zeros(Float64, n_ao)
    for k in ks_use
        tids = isempty(target_ids[k]) ? collect(1:size(C[k], 2)) : Int.(target_ids[k])
        Ck = C[k]; SCk = SC_use[k]
        @inbounds for b in tids, mu in 1:n_ao
            orb_w[mu] += real(conj(Ck[mu, b]) * SCk[mu, b])
        end
    end
    orb_pos = max.(orb_w, 0.0)
    w_sum = sum(orb_pos)
    w_sum > 1e-12 ? (orb_pos ./= w_sum) : (orb_pos .= 1.0 / max(1, n_ao))

    atom_w = zeros(Float64, n_atoms)
    pos = 1
    for a in 1:n_atoms
        ci = Int(counts[a])
        atom_w[a] = sum(@view(orb_pos[pos:(pos + ci - 1)]))
        pos += ci
    end
    aw_sum = sum(atom_w)
    aw_sum > 1e-12 && (atom_w ./= aw_sum)
    ipr_denom = sum(abs2, atom_w)
    ipr_fraction = ipr_denom > 1e-15 ? (1.0 / (n_atoms * ipr_denom)) : 1.0
    is_localized = (n_atoms >= 16) && (ipr_fraction < ipr_loc_thresh)

    groups = Dict{Tuple{String,Int,Int},Vector{Any}}()
    for sh in shells
        push!(get!(Vector{Any}, groups, (String(sh.species), Int(sh.shell_in_atom), Int(sh.l))), sh)
    end
    scored = NamedTuple{(:key, :species, :l, :orbs, :total_weight, :mean_weight, :dim),
                        Tuple{Tuple{String,Int,Int},String,Int,Vector{Int},Float64,Float64,Int}}[]
    for (key, shs) in groups
        orbs = sort!(reduce(vcat, [collect(Int, s.orbs) for s in shs]))
        tw = sum(@view(orb_pos[orbs]))
        push!(scored, (; key, species=key[1], l=key[3], orbs, total_weight=tw,
                         mean_weight=tw / max(1, length(orbs)), dim=length(orbs)))
    end
    sort!(scored; by=g -> (-g.mean_weight, -g.total_weight))

    seen_sl = Set{Tuple{String,Int}}()
    primary = typeof(scored)(); secondary = typeof(scored)()
    for g in scored
        sl = (g.species, g.l)
        if 0 <= g.l <= 2 && !(sl in seen_sl)
            push!(seen_sl, sl); push!(primary, g)
        else
            push!(secondary, g)
        end
    end
    ordered = vcat(primary, secondary)

    shell_ladder = Vector{Vector{Int}}()
    acc = Int[]; captured = 0.0; active_ids_deloc = Int[]
    for g in ordered
        append!(acc, g.orbs); captured += g.total_weight
        cur = sort(acc); push!(shell_ladder, cur)
        isempty(active_ids_deloc) && captured >= min_capture && (active_ids_deloc = cur)
    end
    isempty(active_ids_deloc) && !isempty(shell_ladder) && (active_ids_deloc = shell_ladder[end])

    active_ids = active_ids_deloc
    if is_localized
        ord_atoms = sortperm(atom_w; rev=true)
        keep_atoms = Set{Int}(); cum_a = 0.0; max_loc = max(8, cld(n_atoms, 4))
        for a in ord_atoms
            push!(keep_atoms, a); cum_a += atom_w[a]
            length(keep_atoms) >= 4 && (cum_a >= 0.92 || length(keep_atoms) >= max_loc) && break
        end
        loc_shells = [sh for sh in shells if Int(sh.atom) in keep_atoms]
        sort!(loc_shells; by=sh -> -sum(@view(orb_pos[sh.orbs])) / max(1, length(sh.orbs)))
        loc_orbs = Int[]; cum_loc = 0.0
        for sh in loc_shells
            append!(loc_orbs, collect(Int, sh.orbs)); cum_loc += sum(@view(orb_pos[sh.orbs]))
            cum_loc >= 0.88 * cum_a && break
        end
        !isempty(loc_orbs) && (active_ids = sort!(unique(loc_orbs)))
    end
    return (; active_ids, shell_ladder, ordered_groups=ordered, is_localized, ipr_fraction, orb_weights=orb_pos)
end

"""Unified Jiang & Marzari (2025) state partition: p >= pmax frozen, pmin <= p < pmax disentangled, p < pmin excluded."""
function classify_states_by_projectability(p_all::AbstractVector{<:AbstractVector{<:Real}},
                                           E::AbstractVector{<:AbstractVector{<:Real}}, nw::Int;
                                           pmax::Float64=0.95, pmin::Float64=0.01,
                                           win::Union{Nothing,Tuple{<:Real,<:Real},AbstractVector{<:Real}}=nothing,
                                           target_ids::Union{Nothing,AbstractVector{<:AbstractVector{<:Integer}}}=nothing)
    0.0 <= pmin < pmax <= 1.0 || throw(ArgumentError("Expected 0 <= pmin < pmax <= 1"))
    nk = length(p_all)
    frozen = Vector{Vector{Int}}(undef, nk); disentangled = Vector{Vector{Int}}(undef, nk)
    outer = Vector{Vector{Int}}(undef, nk); excluded = Vector{Vector{Int}}(undef, nk)
    soft_targets = Vector{Vector{Int}}(undef, nk)
    low_p_in_win = 0; capped_k = 0; relaxed_k = 0
    for k in 1:nk
        pk = Float64.(p_all[k]); ek = Float64.(E[k]); nb_k = length(pk)
        in_reg = if !isnothing(win)
            wlo, whi = Float64(win[1]), Float64(win[2])
            [wlo <= ek[n] <= whi for n in 1:nb_k]
        elseif !isnothing(target_ids) && !isempty(target_ids[k])
            tset = Set(Int.(target_ids[k]))
            [n in tset for n in 1:nb_k]
        else
            trues(nb_k)
        end
        fr_cand = [n for n in 1:nb_k if in_reg[n] && pk[n] >= pmax]
        if length(fr_cand) > nw
            fr = sort!(fr_cand[sortperm(pk[fr_cand]; rev=true)[1:nw]]); capped_k += 1
        else
            fr = sort!(fr_cand)
        end
        ou = sort!(union(findall(x -> x >= pmin, pk), fr))
        free = setdiff(ou, fr); nr = nw - length(fr)
        min_free = min(nb_k - length(fr), nr > 0 ? nr + 2 : 0)
        if length(free) < min_free
            rem = setdiff(1:nb_k, ou)
            need = min(length(rem), min_free - length(free))
            ou = sort!(vcat(ou, rem[sortperm(pk[rem]; rev=true)[1:need]]))
            free = setdiff(ou, fr); relaxed_k += 1
        end
        length(free) >= nr || error("Insufficient states for nw=$nw at k=$k (nb=$nb_k, frozen=$(length(fr)))")
        frozen[k] = fr; disentangled[k] = free; outer[k] = ou; excluded[k] = setdiff(1:nb_k, ou)
        soft_targets[k] = [n for n in free if in_reg[n]]
        low_p_in_win += count(n -> in_reg[n] && pk[n] < pmin, 1:nb_k)
    end
    return (; frozen, disentangled, outer, excluded, soft_targets, pmax, pmin,
              low_p_in_window=low_p_in_win, kpoints_frozen_capped=capped_k,
              kpoints_outer_relaxed=relaxed_k, frozen_min=minimum(length, frozen),
              frozen_max=maximum(length, frozen), outer_min=minimum(length, outer))
end

"""Unified initial subspace: exact Lowdin PDWF when |A| == nw, or Projectability-Weighted SCDM-k when |A| != nw."""
function build_projectability_initial_subspace(E::AbstractVector{<:AbstractVector{<:Real}},
                                               C::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                               S::AbstractVector,
                                               SC::AbstractVector{<:AbstractMatrix{ComplexF64}},
                                               A_ids::AbstractVector{<:Integer},
                                               p_all::AbstractVector{<:AbstractVector{<:Real}},
                                               cls, nw::Int;
                                               win::Union{Nothing,Tuple{<:Real,<:Real},AbstractVector{<:Real}}=nothing,
                                               A_proj::Union{Nothing,AbstractVector{<:AbstractMatrix{ComplexF64}}}=nothing,
                                               tau_eV::Union{Nothing,Float64}=nothing)
    nk = length(E); A_vec = sort(unique(Int.(A_ids)))
    pmax, pmin = cls.pmax, cls.pmin; dp = max(pmax - pmin, 1e-6)
    if length(A_vec) == nw
        A_use = isnothing(A_proj) ? compute_projectability(SC, S, A_vec; need_A=true).A : A_proj
        U = Vector{Matrix{ComplexF64}}(undef, nk); smin = Inf
        for k in 1:nk
            nb_k = size(C[k], 2); fr = cls.frozen[k]; free = cls.disentangled[k]; nr = nw - length(fr)
            Uk = zeros(ComplexF64, nb_k, nw)
            for (j, b) in enumerate(fr); Uk[b, j] = 1.0; end
            if nr > 0
                g = svd(A_use[k][free, :]; full=true)
                smin = min(smin, nr <= length(g.S) ? g.S[nr] : 0.0)
                Uk[free, (length(fr) + 1):nw] = g.U[:, 1:nr]
            end
            U[k] = Uk
        end
        return (; U, A_proj=A_use, mode="exact_shell_pdwf", anchor_orbs=A_vec,
                  min_free_sv=isfinite(smin) ? smin : nothing)
    end

    tau = !isnothing(tau_eV) ? Float64(tau_eV) : (!isnothing(win) ? max(0.25, 0.75 * (Float64(win[2]) - Float64(win[1]))) : 1.5)
    function _state_weight(k::Int, n::Int)
        n in cls.frozen[k] && return 1.0
        n in cls.excluded[k] && return 0.0
        ramp = clamp((Float64(p_all[k][n]) - pmin) / dp, 0.05, 1.0)
        if !isnothing(win)
            ek = Float64(E[k][n])
            dist = ek < win[1] ? (win[1] - ek) : (ek > win[2] ? (ek - win[2]) : 0.0)
            return ramp * exp(-0.5 * (dist / tau)^2)
        end
        return ramp
    end

    k_anchor = argmax([sum(_state_weight(k, n) for n in 1:length(E[k])) for k in 1:nk])
    wa = Float64[_state_weight(k_anchor, n) for n in 1:length(E[k_anchor])]
    Psi_A = Matrix{ComplexF64}(@view SC[k_anchor][A_vec, :])
    for n in eachindex(wa); @views Psi_A[:, n] .*= wa[n]; end
    F_qr = qr(Matrix(Psi_A'), ColumnNorm())
    anchor_orbs = A_vec[F_qr.p[1:min(nw, length(A_vec))]]

    U = Vector{Matrix{ComplexF64}}(undef, nk); A_out = Vector{Matrix{ComplexF64}}(undef, nk); smin = Inf
    for k in 1:nk
        nb_k = size(C[k], 2); fr = cls.frozen[k]; free = cls.disentangled[k]; nr = nw - length(fr)
        wk = Float64[_state_weight(k, n) for n in 1:nb_k]
        Ak = Matrix{ComplexF64}((@view SC[k][anchor_orbs, :])')
        A_out[k] = Ak
        Uk = zeros(ComplexF64, nb_k, nw)
        for (j, b) in enumerate(fr); Uk[b, j] = 1.0; end
        if nr > 0
            Aw = copy(Ak[free, :])
            for (ii, b) in enumerate(free); @views Aw[ii, :] .*= max(wk[b], 1e-4); end
            g = svd(Aw; full=true)
            smin = min(smin, nr <= length(g.S) ? g.S[nr] : 0.0)
            Uk[free, (length(fr) + 1):nw] = g.U[:, 1:nr]
        end
        U[k] = Uk
    end
    return (; U, A_proj=A_out, mode="pw_scdm", anchor_orbs, min_free_sv=isfinite(smin) ? smin : nothing)
end

"""Build upward complete-shell N_W escalation ladder (metals up to >= 0.75 * n_atoms)."""
function recommend_shell_nw_ladder(shell_info, nw_init::Int, nb_avail::Int, n_atoms::Int;
                                   is_metal::Bool=false, spinful::Bool=false, max_tiers::Int=4, nf_max::Int=1)
    rp(x) = spinful ? (iseven(x) ? x : x + 1) : x
    nw0 = rp(max(nw_init, nf_max))
    tiers = Int[nw0]
    cap_in_pool = max(nw0, floor(Int, 0.85 * nb_avail))
    if hasproperty(shell_info, :shell_ladder)
        for s_orbs in shell_info.shell_ladder
            d = rp(length(s_orbs))
            d > nw0 && d <= nb_avail && !(d in tiers) && push!(tiers, d)
        end
    end
    if is_metal && n_atoms > 0
        for raw in (ceil(Int, 0.75 * n_atoms), n_atoms)
            d = rp(raw)
            d > nw0 && d <= cap_in_pool && !(d in tiers) && push!(tiers, d)
        end
    end
    for mult in (1.5, 2.0)
        length(tiers) >= max_tiers && break
        d = min(rp(ceil(Int, mult * nw0)), cap_in_pool)
        d > maximum(tiers) && d <= cap_in_pool && !(d in tiers) && push!(tiers, d)
    end
    sort!(tiers)
    length(tiers) > max_tiers && (tiers = vcat(tiers[1:(max_tiers - 1)], tiers[end]))
    metal_target_nw = is_metal ? rp(ceil(Int, 0.75 * n_atoms)) : nw0
    return (; tiers, metal_target_nw, needs_nb_expand=(is_metal && metal_target_nw > nb_avail))
end

end # module LCAOProjectability
