module subspace_opt

using LinearAlgebra
using Random
include("hamiltonian_objective.jl")
import Optim
using ..kmesh
using ..kmesh: KPoints, k_chunks, foreach_k
using ..spread_functional: SpreadWorkspace, build_spread_workspace, omega_and_grad!, get_Omega, get_Omega_I, validate_spread_form

export decompose_frozen, contract_kpoints, optimize_damped_smv, optimize_joint_manifold, optimize_split_joint_manifold, run_subspace_opt
export band_connectivity_pinch_audit, select_k_selective_frozen_ids, trs_symmetrize_subspace!, compute_min_subspace_sv, smooth_outer_subspace_continuity!
export TailWorkspace, build_tail_workspace, tail_value_direct, tail_and_grad!, get_L_tail, decompose_frozen_outer, try_decompose_split_outer, tail_joint_fg!, tail_split_fg!, optimize_tail_joint_manifold

"""Decompose U_init[k] (nb x nw) into exact frozen basis F_k and unfrozen complement Q0[k] (nu x nr),
plus unitary gauge W0[k] (nw x nw) so that [F_k, E_u * Q0[k]] * W0[k] == U_init[k].
"""
function _decompose_frozen_checked(U_init::Vector{Matrix{ComplexF64}}, frozen_ids::Vector{Vector{Int}};
                                   max_proj_err::Float64=0.35)
    nk = length(U_init)
    nb, nw = size(U_init[1])
    unfrozen_ids = Vector{Vector{Int}}(undef, nk)
    Q0 = Vector{Matrix{ComplexF64}}(undef, nk)
    W0 = Vector{Matrix{ComplexF64}}(undef, nk)
    proj_err_max = 0.0
    for k in 1:nk
        frz = sort(unique(frozen_ids[k]))
        nf = length(frz)
        nf <= nw || error("Frozen count $nf exceeds num_wann=$nw at k=$k")
        unfrz = setdiff(1:nb, frz)
        nu = length(unfrz)
        nr = nw - nf
        unfrozen_ids[k] = unfrz
        if nr > 0
            A_u = U_init[k][unfrz, :]
            f = _robust_svd(A_u)
            length(f.S) >= nr || error("Insufficient unfrozen rank at k=$k")
            Qk = Matrix{ComplexF64}(f.U[:, 1:nr])
        else
            Qk = zeros(ComplexF64, nu, 0)
        end
        Q0[k] = Qk
        V = zeros(ComplexF64, nb, nw)
        for (col, r) in enumerate(frz)
            V[r, col] = 1.0 + 0.0im
        end
        if nr > 0
            V[unfrz, nf+1:nw] = Qk
        end
        fw = _robust_svd(V' * U_init[k])
        Wk = fw.U * fw.Vt
        err = norm(V * Wk - U_init[k])
        err <= max_proj_err || error("Frozen decomposition Frobenius error $err exceeds max_proj_err=$max_proj_err at k=$k")
        proj_err_max = max(proj_err_max, err)
        W0[k] = Wk
    end
    return unfrozen_ids, Q0, W0, proj_err_max
end

function decompose_frozen(U_init::Vector{Matrix{ComplexF64}}, frozen_ids::Vector{Vector{Int}};
                          max_proj_err::Float64=0.35)
    unfrozen_ids, Q0, W0, _ = _decompose_frozen_checked(U_init, frozen_ids; max_proj_err=max_proj_err)
    return unfrozen_ids, Q0, W0
end

function build_V(nb::Int, nw::Int, frz::Vector{Int}, unfrz::Vector{Int}, Q::AbstractMatrix{ComplexF64})
    nf = length(frz); nr = nw - nf
    V = zeros(ComplexF64, nb, nw)
    @inbounds for (col, r) in enumerate(frz)
        V[r, col] = 1.0 + 0.0im
    end
    if nr > 0
        @inbounds V[unfrz, nf+1:nw] .= Q
    end
    return V
end

function _ut_local_indices(unfrozen_ids::Vector{Vector{Int}}, target_ids::Vector{Vector{Int}})
    nk = length(unfrozen_ids)
    out = Vector{Vector{Int}}(undef, nk)
    for k in 1:nk
        tset = Set(target_ids[k])
        out[k] = [i for (i, b) in enumerate(unfrozen_ids[k]) if b in tset]
    end
    return out
end

function _retract_stiefel!(X::AbstractMatrix{ComplexF64})
    m, n = size(X)
    n == 0 && return X
    A = Hermitian(X' * X)
    F = cholesky(A; check=false)
    ok = issuccess(F)
    if ok
        min_d = Inf
        @inbounds for i in 1:n
            d = real(F.U[i, i])
            d < min_d && (min_d = d)
        end
        ok = isfinite(min_d) && min_d > 1e-4
    end
    if ok
        rdiv!(X, UpperTriangular(F.U))
    else
        f = _robust_svd(Matrix(X))
        mul!(X, f.U, f.Vt)
    end
    return X
end

function _project_stiefel!(G::AbstractMatrix{ComplexF64}, X::AbstractMatrix{ComplexF64})
    m, n = size(X)
    n == 0 && return G
    A = X' * G
    S = 0.5 .* (A .+ A')
    mul!(G, X, S, -1.0, 1.0)
    return G
end


"""Audit full-BZ overlap-weighted band connectivity for a frozen band set `frozen_ids`.
For each k-point and each band b in frozen_ids[k], measures:
  - gap_out(k, b): energy distance to nearest exterior band b' not in frozen_ids[k] [eV]
  - leak_out(k, b): max over BZ neighbor edges (k, k+b) of sum_{n not in F_{k+b}} |M_{k,k+b}[b, n]|^2
  - partner(k, b): strongest coupled exterior band index at k (by energy proximity)
"""
function band_connectivity_pinch_audit(K::KPoints, energies::Vector{Vector{Float64}},
                                       frozen_ids::Vector{Vector{Int}};
                                       gap_pinch_eV::Float64=0.015,
                                       leak_thr::Float64=0.08)
    nk = length(K)
    frz_sets = [Set(f) for f in frozen_ids]
    pinched_per_k = [Int[] for _ in 1:nk]
    max_leak = 0.0
    min_gap = Inf
    details = Dict{String, Any}[]
    for k in 1:nk
        ek = energies[k]
        nb = length(ek)
        fk = frozen_ids[k]
        isempty(fk) && continue
        ext_k = [i for i in 1:nb if !(i in frz_sets[k])]
        isempty(ext_k) && continue
        for b in fk
            eb = ek[b]
            best_gap = Inf
            best_ext = ext_k[1]
            @inbounds for j in ext_k
                dg = abs(eb - ek[j])
                if dg < best_gap
                    best_gap = dg
                    best_ext = j
                end
            end
            leak_b = 0.0
            for nbr in K[k].neighbors
                kp = nbr.k_index
                fkp = frz_sets[kp]
                M = nbr.overlap
                s_leak = 0.0
                @inbounds for n in axes(M, 2)
                    if !(n in fkp)
                        s_leak += abs2(M[b, n])
                    end
                end
                leak_b = max(leak_b, s_leak)
            end
            max_leak = max(max_leak, leak_b)
            min_gap = min(min_gap, best_gap)
            if best_gap < gap_pinch_eV || leak_b > leak_thr
                push!(pinched_per_k[k], b)
                if length(details) < 64
                    push!(details, Dict{String, Any}(
                        "k" => k, "band" => b, "gap_out_eV" => best_gap,
                        "leak_out" => leak_b, "nearest_ext_band" => best_ext,
                    ))
                end
            end
        end
    end
    n_k_pinched = count(!isempty, pinched_per_k)
    n_states_pinched = sum(length, pinched_per_k)
    return Dict{String, Any}(
        "pinched_per_k" => pinched_per_k,
        "n_k_pinched" => n_k_pinched,
        "n_states_pinched" => n_states_pinched,
        "max_leak_out" => max_leak,
        "min_gap_out_eV" => isfinite(min_gap) ? min_gap : nothing,
        "has_pinch" => n_states_pinched > 0,
        "details" => details,
    )
end

"""Construct k-selective smoothly unfrozen band indices from full-BZ overlap-weighted connectivity.
CRITICAL INVARIANT: `target_ids` is NEVER shrunk! Pinching boundary bands are moved locally from
`frozen_ids[k]` to the unfrozen-target pool `ut_local[k]` (where they are protected by the Omega-scaled
soft target-fidelity penalty), while deeply isolated interior/flat bands remain strictly frozen at all k.
"""
function select_k_selective_frozen_ids(K::KPoints, energies::Vector{Vector{Float64}},
                                       frozen_ids::Vector{Vector{Int}},
                                       target_ids::Vector{Vector{Int}};
                                       gap_pinch_eV::Float64=0.015,
                                       leak_thr::Float64=0.08,
                                       protect_core_gap_eV::Float64=0.050,
                                       max_iter_peel::Int=2,
                                       max_peel_per_side::Int=2,
                                       kramers_trs::Bool=false,
                                       trs_partners::Union{Nothing, Vector{Int}}=nothing,
                                       soc_deg_tol_eV::Float64=0.005)
    nk = length(K)
    orig_frozen = [sort(unique(f)) for f in frozen_ids]
    cur_frozen = [copy(f) for f in orig_frozen]
    initial_audit = band_connectivity_pinch_audit(K, energies, cur_frozen; gap_pinch_eV=gap_pinch_eV, leak_thr=leak_thr)
    if !initial_audit["has_pinch"]
        return cur_frozen, Dict{String, Any}(
            "modified" => false,
            "n_k_unfrozen" => 0,
            "n_states_unfrozen" => 0,
            "max_leak_before" => initial_audit["max_leak_out"],
            "min_gap_before_eV" => initial_audit["min_gap_out_eV"],
            "max_leak_after" => initial_audit["max_leak_out"],
            "min_gap_after_eV" => initial_audit["min_gap_out_eV"],
        )
    end

    # Record initial external states and protect interior core bands from inward peeling:
    # ONLY bands on the outer boundary of cur_frozen[k] whose initial gap to ext_init[k] is
    # < protect_core_gap_eV (and within max_peel_per_side of original frozen edge) may be unfrozen.
    ext_init = [begin
        fset = Set(orig_frozen[k])
        [i for i in eachindex(energies[k]) if !(i in fset)]
    end for k in 1:nk]
    peeled_lo = zeros(Int, nk)
    peeled_hi = zeros(Int, nk)
    peel_step = kramers_trs ? 2 : 1
    eff_max_side = kramers_trs ? max(2, 2 * cld(max_peel_per_side, 2)) : max_peel_per_side

    for _ in 1:max_iter_peel
        aud = band_connectivity_pinch_audit(K, energies, cur_frozen; gap_pinch_eV=gap_pinch_eV, leak_thr=leak_thr)
        !aud["has_pinch"] && break
        changed = false
        for k in 1:nk
            pinched = aud["pinched_per_k"][k]
            isempty(pinched) && continue
            fk = cur_frozen[k]
            # Always keep a protected core of interior bands (at least 2, or 4 when >= 6 bands)
            min_keep = length(orig_frozen[k]) >= 6 ? 4 : min(length(orig_frozen[k]), 2)
            length(fk) <= min_keep && continue
            ek = energies[k]
            fset = Set(fk)
            ext_k = [i for i in eachindex(ek) if !(i in fset)]
            isempty(ext_k) && continue
            ext0 = ext_init[k]
            isempty(ext0) && continue

            # Allowed boundary candidates: outermost 1 band (or Kramers pair) on lower/upper edge
            lo_cand = Set{Int}()
            hi_cand = Set{Int}()
            if peeled_lo[k] + peel_step <= eff_max_side
                for r in 1:min(peel_step, length(fk))
                    push!(lo_cand, fk[r])
                end
            end
            if peeled_hi[k] + peel_step <= eff_max_side
                for r in max(1, length(fk) - peel_step + 1):length(fk)
                    push!(hi_cand, fk[r])
                end
            end

            drop_k = Set{Int}()
            for b in pinched
                in_lo = b in lo_cand
                in_hi = b in hi_cand
                (in_lo || in_hi) || continue
                g_out_cur = minimum(abs(ek[b] - ek[j]) for j in ext_k)
                g_out_init = minimum(abs(ek[b] - ek[j]) for j in ext0)
                # Core protection: never peel states deeply separated from initial exterior!
                g_out_init < protect_core_gap_eV || continue
                should_drop = (g_out_cur < gap_pinch_eV)
                if !should_drop
                    leak_b = 0.0
                    for nbr in K[k].neighbors
                        fkp = Set(cur_frozen[nbr.k_index])
                        M = nbr.overlap
                        s_l = 0.0
                        @inbounds for n in axes(M, 2)
                            !(n in fkp) && (s_l += abs2(M[b, n]))
                        end
                        leak_b = max(leak_b, s_l)
                    end
                    should_drop = (leak_b > leak_thr)
                end
                if should_drop
                    if kramers_trs
                        # Peel entire outermost Kramers pair so frozen count stays strictly even!
                        if in_lo
                            for r in 1:min(2, length(fk)); push!(drop_k, fk[r]); end
                        elseif in_hi
                            for r in max(1, length(fk) - 1):length(fk); push!(drop_k, fk[r]); end
                        end
                    else
                        push!(drop_k, b)
                        # If adjacent boundary band is nearly degenerate with b (< soc_deg_tol_eV), peel it only if within budget
                        if in_lo && length(fk) >= 2 && fk[1] == b && abs(ek[fk[2]] - ek[b]) < soc_deg_tol_eV && peeled_lo[k] + 2 <= eff_max_side
                            push!(drop_k, fk[2])
                        elseif in_hi && length(fk) >= 2 && fk[end] == b && abs(ek[fk[end - 1]] - ek[b]) < soc_deg_tol_eV && peeled_hi[k] + 2 <= eff_max_side
                            push!(drop_k, fk[end - 1])
                        end
                    end
                end
            end

            if !isempty(drop_k) && (length(fk) - length(drop_k) >= min_keep)
                n_lo_drop = count(b -> b in lo_cand && b in drop_k, fk)
                n_hi_drop = count(b -> b in hi_cand && b in drop_k && !(b in lo_cand), fk)
                peeled_lo[k] += n_lo_drop
                peeled_hi[k] += n_hi_drop
                cur_frozen[k] = [b for b in fk if !(b in drop_k)]
                changed = true
            end
        end

        # Enforce strict (k, -k) symmetry on frozen sets when Kramers TRS is active
        if kramers_trs && !isnothing(trs_partners)
            for k in 1:nk
                ip = trs_partners[k]
                if k < ip && cur_frozen[k] != cur_frozen[ip]
                    common = sort(intersect(cur_frozen[k], cur_frozen[ip]))
                    # Keep even cardinality
                    if isodd(length(common)) && !isempty(common)
                        pop!(common)
                    end
                    cur_frozen[k] = copy(common)
                    cur_frozen[ip] = copy(common)
                end
            end
        end
        !changed && break
    end

    final_audit = band_connectivity_pinch_audit(K, energies, cur_frozen; gap_pinch_eV=gap_pinch_eV, leak_thr=leak_thr)
    n_states_unfrozen = sum(length(orig_frozen[k]) - length(cur_frozen[k]) for k in 1:nk)
    n_k_unfrozen = count(k -> length(cur_frozen[k]) < length(orig_frozen[k]), 1:nk)
    return cur_frozen, Dict{String, Any}(
        "modified" => n_states_unfrozen > 0,
        "n_k_unfrozen" => n_k_unfrozen,
        "n_states_unfrozen" => n_states_unfrozen,
        "max_leak_before" => initial_audit["max_leak_out"],
        "min_gap_before_eV" => initial_audit["min_gap_out_eV"],
        "max_leak_after" => final_audit["max_leak_out"],
        "min_gap_after_eV" => final_audit["min_gap_out_eV"],
        "kramers_trs_paired" => kramers_trs,
    )
end

"""Project subspace frames U[k] (nb x nw) onto exact Kramers time-reversal symmetry across (k, -k) pairs
and TRIMs using Bloch sewing matrices B_bloch[k] = C(-k)' S(-k) Theta C(k), preserving frozen states."""
function trs_symmetrize_subspace!(U::Vector{Matrix{ComplexF64}},
                                  partners::Vector{Int},
                                  B_bloch::Vector{Matrix{ComplexF64}},
                                  frozen_ids::Vector{Vector{Int}};
                                  has_frozen::Bool=true)
    nk = length(U)
    nb, nw = size(U[1])
    iseven(nw) || return U
    JT = zeros(ComplexF64, nw, nw)
    half = nw ÷ 2
    @inbounds for j in 1:half
        JT[j, half + j] = -1.0
        JT[half + j, j] =  1.0
    end
    for ik in 1:nk
        ip = partners[ik]
        B_bl = B_bloch[ik]
        norm(B_bl' * B_bl - I) < 1e-4 || continue
        if ik < ip
            f_p = _robust_svd(B_bl * conj(U[ik]) * JT)
            U_pair = f_p.U * f_p.Vt
            ok_froz = true
            if has_frozen && !isempty(frozen_ids[ip])
                ids = frozen_ids[ip]
                F = Matrix{ComplexF64}(I, nb, nb)[:, ids]
                ok_froz = norm(F - U_pair * (U_pair' * F)) < 1e-6
            end
            ok_froz && (U[ip] = U_pair)
        elseif ik == ip
            P = U[ik] * U[ik]'
            P_sym = 0.5 .* (P .+ B_bl * conj(P) * B_bl')
            P_sym = 0.5 .* (P_sym .+ P_sym')
            if has_frozen && !isempty(frozen_ids[ik])
                ids = frozen_ids[ik]
                nf_k = length(ids); rem = nw - nf_k
                F = Matrix{ComplexF64}(I, nb, nb)[:, ids]
                if rem == 0
                    U[ik] = F
                else
                    Q_perp = Matrix{ComplexF64}(I, nb, nb)[:, setdiff(1:nb, ids)]
                    Fp = eigen(Hermitian(Q_perp' * P_sym * Q_perp))
                    V_extra = Q_perp * Fp.vectors[:, (end - rem + 1):end]
                    U_cand = hcat(F, V_extra)
                    fa = _robust_svd(U_cand' * U[ik])
                    U[ik] = U_cand * (fa.U * fa.Vt)
                end
            else
                Fp = eigen(Hermitian(P_sym))
                U_cand = Fp.vectors[:, (end - nw + 1):end]
                fa = _robust_svd(U_cand' * U[ik])
                U[ik] = U_cand * (fa.U * fa.Vt)
            end
        end
    end
    return U
end

"""Compute minimum cross-k subspace overlap singular value sigma_min(U[k]' M(k,b) U[k+b]) across all bonds."""
function compute_min_subspace_sv(K::KPoints, U::Vector{Matrix{ComplexF64}})
    min_sv = Inf
    worst_k = 0
    worst_kp = 0
    for k in eachindex(K)
        Uk = U[k]
        for nbr in K[k].neighbors
            kp = nbr.k_index
            Mw = Uk' * (nbr.overlap * U[kp])
            sv = minimum(svdvals(Mw))
            if sv < min_sv
                min_sv = sv
                worst_k = k
                worst_kp = kp
            end
        end
    end
    return min_sv, worst_k, worst_kp
end

"""Kramers-pair-aware continuity-regularized outer-subspace boundary smoothing.

Strictly preserves all frozen states (`frozen_ids[k]`) to machine precision while optimizing ONLY the
free outer-subspace orthogonal complement Q[k] in St(nu_k, nr_k) to minimize the gauge-invariant
continuity-regularized functional:

  L_cont(Q) = Omega_I(V(Q)) + gamma_eff * (1/nk) sum_{k,b} w_b sum_m max(0, target_sv - sigma_m(M_W(k,b)))^2

where M_W(k,b) = V[k]' M(k,b) V[k+b]. When `trs_partners` and `trs_B_bloch` are supplied (TRS-protected
SOC such as Bi2Se3_SOC / MoTe2_SOC), preserves exact Kramers TRS across (k, -k) pairs and TRIMs.
When `trs_partners === nothing` (non-collinear magnetic SOC such as Fe_NC_111 or spinless systems),
optimizes cleanly without imposing TRS.

No-op when initial m_min_sv >= trigger_sv (zero perturbation on already-continuous models like MoTe2_SOC).
Fail-closed: restores incoming U if m_min_sv does not improve or frozen states drift > 1e-10.
"""
function smooth_outer_subspace_continuity!(
    K::KPoints,
    U::Vector{Matrix{ComplexF64}},
    frozen_ids::Vector{Vector{Int}};
    energies::Union{Nothing, Vector{Vector{Float64}}}=nothing,
    outer_pad_eV::Float64=25.0,
    trigger_sv::Float64=0.20,
    target_sv::Float64=0.35,
    gamma_cont::Float64=80.0,
    prox_weight::Float64=1.0,
    oi_weight::Float64=0.05,
    iters::Int=180,
    seconds::Float64=45.0,
    trs_partners::Union{Nothing, Vector{Int}}=nothing,
    trs_B_bloch::Union{Nothing, Vector{Matrix{ComplexF64}}}=nothing,
)
    nk = length(K)
    nb, nw = size(U[1])
    sv_init, wk0, wkp0 = compute_min_subspace_sv(K, U)
    has_free = any(k -> length(frozen_ids[k]) < nw, 1:nk)
    if !has_free || sv_init >= trigger_sv
        return Dict{String, Any}(
            "performed" => false,
            "reason" => !has_free ? "no_free_outer_dimensions" : "already_continuous",
            "m_min_sv_before" => sv_init,
            "m_min_sv_after" => sv_init,
            "worst_bond_before" => [wk0, wkp0],
        )
    end

    t0 = time()
    U_orig = deepcopy(U)
    has_trs = !isnothing(trs_partners) && !isnothing(trs_B_bloch) && iseven(nw)
    has_froz = any(!isempty, frozen_ids)

    K_use, _ = contract_kpoints(K, frozen_ids, frozen_ids; U_init=U, energies=energies, outer_pad_eV=outer_pad_eV)
    unfrozen_ids, Q_full, _ = _decompose_frozen_checked(U, frozen_ids; max_proj_err=0.5)
    nu = length.(unfrozen_ids)
    nr = [size(q, 2) for q in Q_full]

    # Try split-side (below-frozen valence vs above-frozen conduction) outer partitioning when energies are given!
    # This strictly forbids mixing deep valence (E < E_froz_min) with high conduction (E > E_froz_max),
    # mathematically preventing artificial mid-gap ghost states while still fixing outer-window discontinuities.
    use_split = false
    v_ids = Vector{Vector{Int}}(undef, nk)
    c_ids = Vector{Vector{Int}}(undef, nk)
    nrv = zeros(Int, nk)
    nrc = zeros(Int, nk)
    Qv = Vector{Matrix{ComplexF64}}(undef, nk)
    Qc = Vector{Matrix{ComplexF64}}(undef, nk)

    if !isnothing(energies) && has_froz && all(!isempty, frozen_ids)
        can_split = true
        w_v_est = zeros(Float64, nk)
        for k in 1:nk
            ek = energies[k]; fk = frozen_ids[k]; uf = unfrozen_ids[k]
            f_min = minimum(ek[b] for b in fk)
            f_max = maximum(ek[b] for b in fk)
            vk = Int[]; ck = Int[]; v_loc = Int[]; c_loc = Int[]
            for (li, b) in enumerate(uf)
                if ek[b] <= f_min + 1e-12
                    push!(vk, b); push!(v_loc, li)
                elseif ek[b] >= f_max - 1e-12
                    push!(ck, b); push!(c_loc, li)
                else
                    can_split = false; break
                end
            end
            !can_split && break
            v_ids[k] = vk; c_ids[k] = ck
            if !isempty(v_loc) && nr[k] > 0
                w_v_est[k] = sum(abs2, @view(Q_full[k][v_loc, :]))
            end
        end
        has_global_gap = false
        if can_split
            # Search for a TRUE global band-index gap inside the frozen span across all k:
            # max_k E[k][b] < min_k E[k][b+1] - 0.05 guarantees constant band count b below gap_mid everywhere!
            gap_mid = nothing
            best_gap = 0.05  # at least 50 meV fundamental gap
            e_froz_lo_min = minimum(minimum(energies[k][b] for b in frozen_ids[k]) for k in 1:nk)
            e_froz_hi_max = maximum(maximum(energies[k][b] for b in frozen_ids[k]) for k in 1:nk)
            for b in 1:(nb - 1)
                e_top = maximum(energies[k][b] for k in 1:nk)
                e_bot = minimum(energies[k][b + 1] for k in 1:nk)
                g_val = e_bot - e_top
                (g_val > 0.05) || continue
                mid = 0.5 * (e_top + e_bot)
                (e_froz_lo_min < mid < e_froz_hi_max) || continue
                has_global_gap = true
                # Check feasibility of constant-occupation split for this global gap
                nfb = [count(bi -> energies[k][bi] < mid, frozen_ids[k]) for k in 1:nk]
                nfa = [length(frozen_ids[k]) - nfb[k] for k in 1:nk]
                occ_lo = maximum(k -> max(nfb[k], nw - nfa[k] - length(c_ids[k])), 1:nk)
                occ_hi = minimum(k -> min(nfb[k] + length(v_ids[k]), nw - nfa[k]), 1:nk)
                if occ_lo <= occ_hi && g_val > best_gap
                    best_gap = g_val
                    gap_mid = mid
                end
            end

            if !isnothing(gap_mid)
                nf_below = [count(b -> energies[k][b] < gap_mid, frozen_ids[k]) for k in 1:nk]
                nf_above = [length(frozen_ids[k]) - nf_below[k] for k in 1:nk]
                n_occ_min = maximum(k -> max(nf_below[k], nw - nf_above[k] - length(c_ids[k])), 1:nk)
                n_occ_max = minimum(k -> min(nf_below[k] + length(v_ids[k]), nw - nf_above[k]), 1:nk)
                if n_occ_min <= n_occ_max
                    raw_occ = sum(nf_below[k] + w_v_est[k] for k in 1:nk) / nk
                    n_occ_W = clamp(round(Int, raw_occ), n_occ_min, n_occ_max)
                    if has_trs && isodd(n_occ_W)
                        cand_up = n_occ_W + 1 <= n_occ_max ? n_occ_W + 1 : n_occ_W - 1
                        cand_dn = n_occ_W - 1 >= n_occ_min ? n_occ_W - 1 : n_occ_W + 1
                        n_occ_W = abs(cand_up - raw_occ) <= abs(cand_dn - raw_occ) ? cand_up : cand_dn
                    end
                    if n_occ_min <= n_occ_W <= n_occ_max && (!has_trs || iseven(n_occ_W))
                        ok_dims = true
                        for k in 1:nk
                            nrv[k] = n_occ_W - nf_below[k]
                            nrc[k] = (nw - n_occ_W) - nf_above[k]
                            if nrv[k] < 0 || nrc[k] < 0 || nrv[k] > length(v_ids[k]) || nrc[k] > length(c_ids[k]) || (has_trs && (isodd(nrv[k]) || isodd(nrc[k])))
                                ok_dims = false; break
                            end
                        end
                        use_split = ok_dims
                    end
                end
            elseif !has_global_gap
                # Metallic / gapless: per-k split matching incoming SCDM valence/conduction weight
                ok_dims = true
                for k in 1:nk
                    nv = clamp(round(Int, w_v_est[k]), max(0, nr[k] - length(c_ids[k])), min(length(v_ids[k]), nr[k]))
                    if has_trs && isodd(nv)
                        nv = (nv + 1 <= min(length(v_ids[k]), nr[k])) ? nv + 1 : max(0, nv - 1)
                    end
                    nc = nr[k] - nv
                    if nc < 0 || nc > length(c_ids[k]) || (has_trs && (isodd(nv) || isodd(nc)))
                        ok_dims = false; break
                    end
                    nrv[k] = nv; nrc[k] = nc
                end
                use_split = ok_dims
            end
        end
        # Never perform unsplit cross-gap valence-conduction mixing on a gapped system (prevents mid-gap ghosts!)
        if has_global_gap && !use_split && any(!isempty, v_ids) && any(!isempty, c_ids)
            return Dict{String, Any}(
                "performed" => false,
                "reason" => "split_side_infeasible_across_gap",
                "m_min_sv_before" => sv_init,
                "m_min_sv_after" => sv_init,
                "worst_bond_before" => [wk0, wkp0],
            )
        end
    end

    if use_split
        for k in 1:nk
            uf = unfrozen_ids[k]
            v_loc = Int[findfirst(==(b), uf) for b in v_ids[k]]
            c_loc = Int[findfirst(==(b), uf) for b in c_ids[k]]
            if nrv[k] > 0
                sv_v = _robust_svd(Q_full[k][v_loc, :])
                Qv[k] = Matrix{ComplexF64}(sv_v.U[:, 1:nrv[k]])
            else
                Qv[k] = zeros(ComplexF64, length(v_ids[k]), 0)
            end
            if nrc[k] > 0
                sv_c = _robust_svd(Q_full[k][c_loc, :])
                Qc[k] = Matrix{ComplexF64}(sv_c.U[:, 1:nrc[k]])
            else
                Qc[k] = zeros(ComplexF64, length(c_ids[k]), 0)
            end
        end
    end

    # Unified state representation: list of Stiefel blocks per k:
    # - split mode: [(v_ids[k], Qv[k]), (c_ids[k], Qc[k])]
    # - unsplit mode: [(unfrozen_ids[k], Q_full[k])]
    Q_state = use_split ? vcat(Qv, Qc) : deepcopy(Q_full)
    block_ids = use_split ? vcat(v_ids, c_ids) : unfrozen_ids
    block_k = use_split ? vcat(collect(1:nk), collect(1:nk)) : collect(1:nk)
    block_nr = [size(q, 2) for q in Q_state]
    n_blocks = length(Q_state)

    function build_V_all(Qs::Vector{Matrix{ComplexF64}})
        V = Vector{Matrix{ComplexF64}}(undef, nk)
        for k in 1:nk
            Vk = zeros(ComplexF64, nb, nw)
            fk = frozen_ids[k]; nf_k = length(fk)
            for (j, r) in enumerate(fk); Vk[r, j] = 1.0; end
            if use_split
                nv = nrv[k]; nc = nrc[k]
                if nv > 0; Vk[v_ids[k], (nf_k + 1):(nf_k + nv)] .= Qs[k]; end
                if nc > 0; Vk[c_ids[k], (nf_k + nv + 1):nw] .= Qs[nk + k]; end
            else
                if nr[k] > 0; Vk[unfrozen_ids[k], (nf_k + 1):nw] .= Qs[k]; end
            end
            V[k] = Vk
        end
        return V
    end

    function symmetrize_state_trs!(Qs::Vector{Matrix{ComplexF64}})
        has_trs || return Qs
        V_tmp = build_V_all(Qs)
        trs_symmetrize_subspace!(V_tmp, trs_partners, trs_B_bloch, frozen_ids; has_frozen=has_froz)
        for k in 1:nk
            if use_split
                if nrv[k] > 0
                    fv = _robust_svd(V_tmp[k][v_ids[k], :])
                    Qn = fv.U[:, 1:nrv[k]]
                    fa = _robust_svd(Qn' * Qs[k])
                    Qs[k] .= Qn * (fa.U * fa.Vt)
                end
                if nrc[k] > 0
                    fc = _robust_svd(V_tmp[k][c_ids[k], :])
                    Qn = fc.U[:, 1:nrc[k]]
                    fa = _robust_svd(Qn' * Qs[nk + k])
                    Qs[nk + k] .= Qn * (fa.U * fa.Vt)
                end
            else
                if nr[k] > 0
                    fu = _robust_svd(V_tmp[k][unfrozen_ids[k], :])
                    Qn = fu.U[:, 1:nr[k]]
                    fa = _robust_svd(Qn' * Qs[k])
                    Qs[k] .= Qn * (fa.U * fa.Vt)
                end
            end
        end
        return Qs
    end

    Q_init_ref = deepcopy(Q_state)
    V0 = build_V_all(Q_state)
    oi_init = get_Omega_I(K_use, V0)
    W0_sum = sum(nb_j.weight for nb_j in K_use[1].neighbors)
    gamma_eff = gamma_cont * max(1.0, (oi_weight * oi_init + prox_weight) / max(W0_sum, 1e-6))

    function eval_fg(Qs::Vector{Matrix{ComplexF64}}; need_grad::Bool=true)
        V = build_V_all(Qs)
        GV = need_grad ? [zeros(ComplexF64, nb, nw) for _ in 1:nk] : nothing
        oi_acc = 0.0
        hinge_acc = 0.0
        min_sv_loc = Inf
        inv_nk = 1.0 / nk
        for k in 1:nk
            Vk = V[k]
            for nbr in K_use[k].neighbors
                kp = nbr.k_index
                wb = nbr.weight
                M = nbr.overlap
                MVkp = M * V[kp]
                Mw = Vk' * MVkp
                if oi_weight > 0.0
                    oi_acc += wb * (nw - real(dot(Mw, Mw)))
                    if need_grad
                        c_oi = -2.0 * oi_weight * inv_nk * wb
                        mul!(GV[k], MVkp, Mw', ComplexF64(c_oi), one(ComplexF64))
                        mul!(GV[kp], M' * Vk, Mw, ComplexF64(c_oi), one(ComplexF64))
                    end
                end
                F = _robust_svd(Mw)
                smin = F.S[end]
                smin < min_sv_loc && (min_sv_loc = smin)
                if smin < target_sv
                    dphi = zeros(Float64, nw)
                    @inbounds for m in 1:nw
                        gap = target_sv - F.S[m]
                        if gap > 0.0
                            hinge_acc += wb * gap * gap
                            dphi[m] = -2.0 * gap
                        end
                    end
                    if need_grad
                        Gamma = (F.U .* transpose(dphi)) * F.Vt
                        c_h = gamma_eff * inv_nk * wb
                        mul!(GV[k], MVkp, Gamma', ComplexF64(c_h), one(ComplexF64))
                        mul!(GV[kp], M' * Vk, Gamma, ComplexF64(c_h), one(ComplexF64))
                    end
                end
            end
        end
        # Gauge-invariant subspace proximity penalty: 0.5*||Q Q' - Q0 Q0'||_F^2 = r - ||Q0' Q||_F^2
        # Keeps low-energy SCDM outer states anchored except where m_min_sv < target_sv!
        prox_acc = 0.0
        if prox_weight > 0.0
            for bi in 1:n_blocks
                nc_b = block_nr[bi]
                nc_b == 0 && continue
                Ov = Q_init_ref[bi]' * Qs[bi]
                prox_acc += max(0.0, nc_b - real(dot(Ov, Ov)))
            end
        end
        f_val = inv_nk * (oi_weight * oi_acc + gamma_eff * hinge_acc + prox_weight * prox_acc)
        if !need_grad
            return f_val, nothing, min_sv_loc
        end
        GQ = Vector{Matrix{ComplexF64}}(undef, n_blocks)
        for bi in 1:n_blocks
            k = block_k[bi]
            ids = block_ids[bi]
            nc_b = block_nr[bi]
            if nc_b == 0
                GQ[bi] = zeros(ComplexF64, length(ids), 0)
            else
                nf_k = length(frozen_ids[k])
                col_rng = if use_split
                    bi <= nk ? ((nf_k + 1):(nf_k + nrv[k])) : ((nf_k + nrv[k] + 1):nw)
                else
                    (nf_k + 1):nw
                end
                gk = GV[k][ids, col_rng]
                if prox_weight > 0.0
                    Ov = Q_init_ref[bi]' * Qs[bi]
                    mul!(gk, Q_init_ref[bi], Ov, ComplexF64(-2.0 * prox_weight * inv_nk), one(ComplexF64))
                end
                _project_stiefel!(gk, Qs[bi])
                GQ[bi] = gk
            end
        end
        return f_val, GQ, min_sv_loc
    end

    f_cur, G_cur, sv_cur = eval_fg(Q_state; need_grad=true)
    Q_best = deepcopy(Q_state)
    sv_best = sv_cur
    f_best = f_cur
    step = 0.05
    prev_Q = nothing
    prev_G = nothing
    iters_done = 0

    for it in 1:iters
        (time() - t0) > seconds && break
        gnorm2 = sum(real(dot(g, g)) for g in G_cur)
        gnorm2 < 1e-14 && break
        iters_done = it

        if !isnothing(prev_Q) && !isnothing(prev_G)
            sy = 0.0; ss = 0.0
            for bi in 1:n_blocks
                block_nr[bi] == 0 && continue
                sk = Q_state[bi] .- prev_Q[bi]
                yk = G_cur[bi] .- prev_G[bi]
                ss += real(dot(sk, sk))
                sy += real(dot(sk, yk))
            end
            if sy > 1e-14 && ss > 1e-14
                step = clamp(ss / sy, 1e-5, 2.0)
            end
        end

        alpha = step
        accepted = false
        Q_try = [similar(q) for q in Q_state]
        f_try = f_cur; sv_try = sv_cur
        for _ in 1:14
            for bi in 1:n_blocks
                if block_nr[bi] == 0
                    Q_try[bi] = copy(Q_state[bi])
                else
                    Q_try[bi] .= Q_state[bi] .- alpha .* G_cur[bi]
                    _retract_stiefel!(Q_try[bi])
                end
            end
            f_try, _, sv_try = eval_fg(Q_try; need_grad=false)
            if f_try <= f_cur - 1e-4 * alpha * gnorm2
                accepted = true
                break
            end
            alpha *= 0.4
        end
        if !accepted
            step = max(step * 0.25, 1e-6)
            step <= 1e-6 && break
            continue
        end

        prev_Q = deepcopy(Q_state)
        prev_G = deepcopy(G_cur)
        Q_state = Q_try
        if has_trs && (it % 10 == 0)
            symmetrize_state_trs!(Q_state)
            prev_Q = nothing; prev_G = nothing
        end
        f_cur, G_cur, sv_cur = eval_fg(Q_state; need_grad=true)
        if (sv_cur > sv_best + 1e-4) || (sv_cur >= target_sv && f_cur < f_best)
            Q_best = deepcopy(Q_state)
            sv_best = sv_cur
            f_best = f_cur
        end
        if sv_cur >= target_sv && it >= 10 && sqrt(gnorm2) < 5e-3
            break
        end
    end

    if has_trs
        symmetrize_state_trs!(Q_best)
    end
    V_fin = build_V_all(Q_best)
    U_cand = Vector{Matrix{ComplexF64}}(undef, nk)
    for k in 1:nk
        fa = _robust_svd(V_fin[k]' * U_orig[k])
        U_cand[k] = V_fin[k] * (fa.U * fa.Vt)
    end

    # Verify exact frozen state preservation (<1e-12 by construction of build_V_all!) and strict m_min_sv improvement
    max_froz_err = 0.0
    for k in 1:nk
        ids = frozen_ids[k]
        isempty(ids) && continue
        Fmat = Matrix{ComplexF64}(I, nb, nb)[:, ids]
        max_froz_err = max(max_froz_err, norm(Fmat - U_cand[k] * (U_cand[k]' * Fmat)))
    end
    sv_after, wk1, wkp1 = compute_min_subspace_sv(K, U_cand)
    accepted_final = (max_froz_err <= 1e-10) && (sv_after > sv_init + 1e-4)
    if accepted_final
        for k in 1:nk
            U[k] = U_cand[k]
        end
    end

    return Dict{String, Any}(
        "performed" => true,
        "accepted" => accepted_final,
        "split_side" => use_split,
        "iterations" => iters_done,
        "seconds" => round(time() - t0; digits=2),
        "m_min_sv_before" => sv_init,
        "m_min_sv_after" => accepted_final ? sv_after : sv_init,
        "m_min_sv_candidate" => sv_after,
        "worst_bond_before" => [wk0, wkp0],
        "worst_bond_after" => accepted_final ? [wk1, wkp1] : [wk0, wkp0],
        "max_frozen_err" => max_froz_err,
        "trs_symmetrized" => has_trs,
        "gamma_eff" => gamma_eff,
    )
end

"""Build a physical outer-window contraction-clamped copy of K for subspace optimization.
Non-orthogonal AO midpoint overlaps can have singular values > 1 (especially on high-energy
ghost bands with ill-conditioned S(k)), which otherwise allow Omega_I < 0.
Bands outside the outer window (E > E_outer) are zeroed in M_sub so subspace optimization
never mixes ghost bands, and singular values > 1.0 on the retained block are clamped to 1.0,
mathematically guaranteeing Omega_I >= 0 and log-spread >= 0.
"""
function contract_kpoints(K::KPoints, frozen_ids::Vector{Vector{Int}}, target_ids::Vector{Vector{Int}};
                          U_init::Union{Nothing, Vector{Matrix{ComplexF64}}}=nothing,
                          energies::Union{Nothing, Vector{Vector{Float64}}}=nothing,
                          outer_pad_eV::Float64=25.0,
                          outer_ids::Union{Nothing, Vector{Vector{Int}}}=nothing)
    nk = length(K)
    nb = size(K[1].neighbors[1].overlap, 1)
    active_ids = Vector{Vector{Int}}(undef, nk)
    for k in 1:nk
        keep = Set{Int}(frozen_ids[k])
        union!(keep, target_ids[k])
        if outer_ids !== nothing
            # Explicit per-k outer manifold (e.g. projectability-selected states); ghosts still dropped.
            for b in outer_ids[k]
                ghost = any(norm(@view nei.overlap[b, :]) > 2.5 for nei in K[k].neighbors)
                (!ghost || b in frozen_ids[k]) && push!(keep, b)
            end
        elseif energies !== nothing
            Ek = energies[k]
            t_max = isempty(target_ids[k]) ? maximum(Ek) : maximum(Ek[b] for b in target_ids[k])
            e_cut = t_max + outer_pad_eV
            for b in 1:nb
                in_win = Ek[b] <= e_cut
                in_init = U_init !== nothing && norm(@view U_init[k][b, :]) > 1e-3
                if in_win || in_init
                    # Exclude extreme non-orthogonal ghost bands whose row norm explodes
                    ghost = false
                    for nei in K[k].neighbors
                        if norm(@view nei.overlap[b, :]) > 2.5
                            ghost = true; break
                        end
                    end
                    !ghost && push!(keep, b)
                end
            end
        else
            for b in 1:nb
                bad = false
                for nei in K[k].neighbors
                    if norm(@view nei.overlap[b, :]) > 2.0
                        bad = true; break
                    end
                end
                !bad && push!(keep, b)
            end
        end
        min_keep = U_init === nothing ? 0 : min(nb, size(U_init[1], 2))
        if length(keep) < min_keep
            rem = [b for b in 1:nb if !(b in keep)]
            sort!(rem; by = b -> maximum(nei -> norm(@view nei.overlap[b, :]), K[k].neighbors))
            for b in rem
                push!(keep, b)
                length(keep) >= min_keep && break
            end
        end
        active_ids[k] = sort!(collect(keep))
    end

    K_sub = KPoints(undef, nk)
    max_sv_before = 0.0
    max_sv_clamped = 0.0
    for k in 1:nk
        nbs = K[k].neighbors
        new_nbs = Vector{kmesh.Neighbor}(undef, length(nbs))
        r_idx = active_ids[k]
        for (j, nei) in enumerate(nbs)
            jk = nei.k_index
            c_idx = active_ids[jk]
            M = nei.overlap
            M_new = zeros(ComplexF64, size(M))
            if !isempty(r_idx) && !isempty(c_idx)
                M_sub = M[r_idx, c_idx]
                F = _robust_svd(M_sub)
                smax = maximum(F.S)
                max_sv_before = max(max_sv_before, smax)
                if smax > 1.0 + 1e-12
                    S_clamped = min.(F.S, 1.0)
                    max_sv_clamped = max(max_sv_clamped, smax)
                    M_new[r_idx, c_idx] .= F.U * Diagonal(S_clamped) * F.Vt
                else
                    M_new[r_idx, c_idx] .= M_sub
                end
            end
            new_nbs[j] = kmesh.Neighbor(jk, nei.b_vector, nei.weight, M_new)
        end
        K_sub[k] = kmesh.KPoint(k, length(new_nbs), new_nbs)
    end
    stats = Dict(
        "outer_pad_eV" => outer_pad_eV,
        "active_bands_min" => minimum(length.(active_ids)),
        "active_bands_max" => maximum(length.(active_ids)),
        "max_sv_before_clamp" => max_sv_before,
        "clamped" => max_sv_clamped > 0.0,
    )
    return K_sub, stats
end

"""Phase A (lightweight control): Frozen-exact damped SMV with target fidelity + SCDM proximal anchor."""
function optimize_damped_smv(K::KPoints, U_init::Vector{Matrix{ComplexF64}},
                             frozen_ids::Vector{Vector{Int}}, target_ids::Vector{Vector{Int}};
                             energies::Union{Nothing, Vector{Vector{Float64}}}=nothing,
                             outer_pad_eV::Float64=20.0,
                             lambda::Float64=10.0, prox::Float64=0.5, alpha::Float64=0.2,
                             iters::Int=50, seconds::Float64=1200.0,
                             outer_ids::Union{Nothing, Vector{Vector{Int}}}=nothing,
                             disable_early_stop::Bool=false)
    lambda >= 0.0 && prox >= 0.0 && 0.0 < alpha <= 1.0 || throw(ArgumentError("Invalid damped_smv hyperparameters"))
    K, cstats = contract_kpoints(K, frozen_ids, target_ids; U_init=U_init, energies=energies, outer_pad_eV=outer_pad_eV, outer_ids=outer_ids)
    nk = length(K); nb, nw = size(U_init[1])
    unfrozen_ids, Q0, _, init_proj_err_max = _decompose_frozen_checked(U_init, frozen_ids)
    ut_local = _ut_local_indices(unfrozen_ids, target_ids)
    W0 = sum(nb_j.weight for nb_j in K[1].neighbors)
    Q = deepcopy(Q0)
    P0 = [size(Q0[k], 2) > 0 ? Q0[k] * Q0[k]' : zeros(ComplexF64, length(unfrozen_ids[k]), length(unfrozen_ids[k])) for k in 1:nk]
    P_full = Vector{Matrix{ComplexF64}}(undef, nk)
    for k in 1:nk
        V = build_V(nb, nw, frozen_ids[k], unfrozen_ids[k], Q[k])
        P_full[k] = V * V'
    end

    t0 = time()
    actual_iters = 0
    max_step = 0.0
    for it in 1:iters
        (time() - t0) >= seconds && break
        actual_iters = it
        Q_next = Vector{Matrix{ComplexF64}}(undef, nk)
        max_step = 0.0
        for k in 1:nk
            unfrz = unfrozen_ids[k]
            nu = length(unfrz)
            nr = size(Q[k], 2)
            if nr == 0
                Q_next[k] = Q[k]
                continue
            end
            Z = zeros(ComplexF64, nu, nu)
            for nei in K[k].neighbors
                Mu = nei.overlap[unfrz, :]
                Z .+= nei.weight .* (Mu * P_full[nei.k_index] * Mu')
            end
            if lambda > 0.0
                for idx in ut_local[k]
                    Z[idx, idx] += lambda * W0
                end
            end
            if prox > 0.0
                Z .+= (prox * W0) .* P0[k]
            end
            Pk_cur = Q[k] * Q[k]'
            Z_tilde = ((1.0 - alpha) * W0) .* Pk_cur .+ alpha .* Z
            ev = eigen(Hermitian(0.5 .* (Z_tilde .+ Z_tilde')))
            Qn = Matrix{ComplexF64}(ev.vectors[:, end-nr+1:end])
            max_step = max(max_step, norm(Qn * Qn' - Pk_cur))
            Q_next[k] = Qn
        end
        Q = Q_next
        for k in 1:nk
            V = build_V(nb, nw, frozen_ids[k], unfrozen_ids[k], Q[k])
            P_full[k] = V * V'
        end
        !disable_early_stop && max_step < 1e-6 && break
    end

    U_out = Vector{Matrix{ComplexF64}}(undef, nk)
    drift_max = 0.0
    fid_loss = 0.0
    for k in 1:nk
        V = build_V(nb, nw, frozen_ids[k], unfrozen_ids[k], Q[k])
        # Polar-align to U_init[k] for smooth warm-start into log-MLWF
        f = _robust_svd(V' * U_init[k])
        U_out[k] = V * (f.U * f.Vt)
        drift_max = max(drift_max, norm(U_out[k] * U_out[k]' - U_init[k] * U_init[k]'))
        ut = ut_local[k]
        if !isempty(ut)
            fid_loss += (length(ut) - sum(abs2, Q[k][ut, :])) / nk
        end
    end
    elapsed_smv = time() - t0
    smv_conv = (!disable_early_stop && max_step < 1e-6)
    smv_stop = smv_conv ? "step_tolerance" : (elapsed_smv >= seconds ? "time_limit" : "iteration_limit")
    audit = Dict(
        "mode" => "damped_smv",
        "iterations" => actual_iters,
        "converged" => smv_conv,
        "stop_reason" => smv_stop,
        "seconds" => elapsed_smv,
        "final_step_projector_diff" => max_step,
        "subspace_projector_drift_max" => drift_max,
        "target_fidelity_loss_final" => fid_loss,
        "W0" => W0,
        "lambda" => lambda,
        "prox" => prox,
        "alpha" => alpha,
        "contraction" => cstats,
        "init_projection_frob_max" => init_proj_err_max,
        "init_projection_frob_limit" => 0.35,
    )
    return U_out, audit
end

"""Product manifold prod_k (Gr(nu_k, nr_k) x U(nw)) (or Stiefel when use_grassmann=false)
packed into a single ComplexF64 vector, with zero-allocation per-k scratch buffers.
Grassmann horizontal projection on Q eliminates the exact U(nr_k) gauge nullspace
between Q_k and W_k while preserving exact KKT stationarity wrt U_k = [F_k, E_u Q_k] W_k.
"""
struct FrozenJointManifold <: Optim.Manifold
    nk::Int
    nw::Int
    nu::Vector{Int}
    nr::Vector{Int}
    q_off::Vector{Int}
    w_off::Vector{Int}
    total_len::Int
    use_grassmann::Bool
    A_w::Vector{Matrix{ComplexF64}}   # one nw x nw buffer per k chunk (see kmesh.k_chunks)
    B_w::Vector{Matrix{ComplexF64}}
    A_q::Vector{Matrix{ComplexF64}}
    B_q::Vector{Matrix{ComplexF64}}
end

function FrozenJointManifold(nu::Vector{Int}, nr::Vector{Int}, nw::Int; use_grassmann::Bool=true)
    nk = length(nu)
    q_off = Vector{Int}(undef, nk)
    w_off = Vector{Int}(undef, nk)
    pos = 1
    for k in 1:nk
        q_off[k] = pos
        pos += nu[k] * nr[k]
    end
    for k in 1:nk
        w_off[k] = pos
        pos += nw * nw
    end
    nc = length(k_chunks(nk))
    A_w = [Matrix{ComplexF64}(undef, nw, nw) for _ in 1:nc]
    B_w = [Matrix{ComplexF64}(undef, nw, nw) for _ in 1:nc]
    A_q = [Matrix{ComplexF64}(undef, nr[k], nr[k]) for k in 1:nk]
    B_q = [Matrix{ComplexF64}(undef, nr[k], nr[k]) for k in 1:nk]
    return FrozenJointManifold(nk, nw, nu, nr, q_off, w_off, pos - 1, use_grassmann, A_w, B_w, A_q, B_q)
end

@inline function _view_Q(M::FrozenJointManifold, x::AbstractVector{ComplexF64}, k::Int)
    len = M.nu[k] * M.nr[k]
    return reshape(@view(x[M.q_off[k]:M.q_off[k]+len-1]), M.nu[k], M.nr[k])
end

@inline function _view_W(M::FrozenJointManifold, x::AbstractVector{ComplexF64}, k::Int)
    len = M.nw * M.nw
    return reshape(@view(x[M.w_off[k]:M.w_off[k]+len-1]), M.nw, M.nw)
end

function _retract_buf!(X::AbstractMatrix{ComplexF64}, A::Matrix{ComplexF64})
    n = size(X, 2)
    n == 0 && return X
    mul!(A, X', X)
    @inbounds for j in 1:n, i in 1:n
        v = 0.5 * (A[i, j] + conj(A[j, i]))
        A[i, j] = v
        A[j, i] = conj(v)
    end
    F = cholesky!(Hermitian(A); check=false)
    ok = issuccess(F)
    if ok
        min_d = Inf
        @inbounds for i in 1:n
            d = real(F.U[i, i])
            d < min_d && (min_d = d)
        end
        ok = isfinite(min_d) && min_d > 1e-4
    end
    if ok
        rdiv!(X, UpperTriangular(F.U))
    else
        f = _robust_svd(Matrix(X))
        mul!(X, f.U, f.Vt)
    end
    return X
end

function Optim.project_tangent!(M::FrozenJointManifold, g::AbstractVector{ComplexF64}, x::AbstractVector{ComplexF64})
    nw = M.nw
    foreach_k(M.nk) do k, c
        @inbounds begin
            Aw = M.A_w[c]; Bw = M.B_w[c]
            nrk = M.nr[k]
            if nrk > 0
                Qk = _view_Q(M, x, k); GQk = _view_Q(M, g, k); Aq = M.A_q[k]
                mul!(Aq, Qk', GQk)
                if M.use_grassmann
                    # Horizontal Grassmann tangent projection: G_Q <- (I - Q Q') G_Q
                    mul!(GQk, Qk, Aq, -1.0, 1.0)
                else
                    Bq = M.B_q[k]
                    for j in 1:nrk, i in 1:nrk
                        Bq[i, j] = 0.5 * (Aq[i, j] + conj(Aq[j, i]))
                    end
                    mul!(GQk, Qk, Bq, -1.0, 1.0)
                end
            end
            Wk = _view_W(M, x, k); GWk = _view_W(M, g, k)
            mul!(Aw, Wk', GWk)
            for j in 1:nw, i in 1:nw
                Bw[i, j] = 0.5 * (Aw[i, j] + conj(Aw[j, i]))
            end
            mul!(GWk, Wk, Bw, -1.0, 1.0)
        end
    end
    return g
end

function Optim.retract!(M::FrozenJointManifold, x::AbstractVector{ComplexF64})
    foreach_k(M.nk) do k, c
        if M.nr[k] > 0
            _retract_buf!(_view_Q(M, x, k), M.A_q[k])
        end
        _retract_buf!(_view_W(M, x, k), M.A_w[c])
    end
    return x
end

"""Physically compress K, U_init, frozen_ids, target_ids onto the union of active outer-window bands
with singular-value contraction clamping (<= 1.0). Eliminates zero-padded ghost/outer rows from
omega_and_grad! and Q_k without altering the active-band objective.
"""
function compress_active_problem(K::KPoints, U_init::Vector{Matrix{ComplexF64}},
                                 frozen_ids::Vector{Vector{Int}}, target_ids::Vector{Vector{Int}};
                                 energies::Union{Nothing, Vector{Vector{Float64}}}=nothing,
                                 outer_pad_eV::Float64=25.0)
    nk = length(K)
    nb, nw = size(U_init[1])
    active_ids = Vector{Vector{Int}}(undef, nk)
    all_keep = Set{Int}()
    for k in 1:nk
        keep = Set{Int}(frozen_ids[k])
        union!(keep, target_ids[k])
        if energies !== nothing
            Ek = energies[k]
            t_max = isempty(target_ids[k]) ? maximum(Ek) : maximum(Ek[b] for b in target_ids[k])
            e_cut = t_max + outer_pad_eV
            for b in 1:nb
                in_win = Ek[b] <= e_cut
                in_init = norm(@view U_init[k][b, :]) > 1e-3
                if in_win || in_init
                    ghost = false
                    for nei in K[k].neighbors
                        if norm(@view nei.overlap[b, :]) > 2.5
                            ghost = true; break
                        end
                    end
                    !ghost && push!(keep, b)
                end
            end
        else
            for b in 1:nb
                bad = false
                for nei in K[k].neighbors
                    if norm(@view nei.overlap[b, :]) > 2.0
                        bad = true; break
                    end
                end
                !bad && push!(keep, b)
            end
        end
        if length(keep) < nw
            rem = [b for b in 1:nb if !(b in keep)]
            sort!(rem; by = b -> maximum(nei -> norm(@view nei.overlap[b, :]), K[k].neighbors))
            for b in rem
                push!(keep, b)
                length(keep) >= nw && break
            end
        end
        active_ids[k] = sort!(collect(keep))
        union!(all_keep, keep)
    end
    act_union = sort!(collect(all_keep))
    nb_c = length(act_union)
    old_to_new = Dict{Int, Int}(b => i for (i, b) in enumerate(act_union))

    K_c = KPoints(undef, nk)
    sv_bef_k = zeros(Float64, nk)
    sv_clp_k = zeros(Float64, nk)
    foreach_k(nk) do k, _
        r_old = active_ids[k]
        r_new = [old_to_new[b] for b in r_old]
        nbs = K[k].neighbors
        new_nbs = Vector{kmesh.Neighbor}(undef, length(nbs))
        lb = 0.0; lc = 0.0
        for (j, nei) in enumerate(nbs)
            jk = nei.k_index
            c_old = active_ids[jk]
            c_new = [old_to_new[b] for b in c_old]
            M_new = zeros(ComplexF64, nb_c, nb_c)
            if !isempty(r_old) && !isempty(c_old)
                M_sub = nei.overlap[r_old, c_old]
                F = _robust_svd(M_sub)
                smax = maximum(F.S)
                lb = max(lb, smax)
                if smax > 1.0 + 1e-12
                    lc = max(lc, smax)
                    M_new[r_new, c_new] .= F.U * Diagonal(min.(F.S, 1.0)) * F.Vt
                else
                    M_new[r_new, c_new] .= M_sub
                end
            end
            new_nbs[j] = kmesh.Neighbor(jk, nei.b_vector, nei.weight, M_new)
        end
        sv_bef_k[k] = lb; sv_clp_k[k] = lc
        K_c[k] = kmesh.KPoint(k, length(new_nbs), new_nbs)
    end
    max_sv_before = maximum(sv_bef_k)
    max_sv_clamped = maximum(sv_clp_k)
    U_c = Vector{Matrix{ComplexF64}}(undef, nk)
    foreach_k(nk) do k, _
        Uk = U_init[k][act_union, :]
        if nb_c < nb
            f = _robust_svd(Uk)
            Uk = f.U * f.Vt
        end
        U_c[k] = Uk
    end
    frz_c = [[old_to_new[b] for b in frozen_ids[k]] for k in 1:nk]
    tgt_c = [[old_to_new[b] for b in target_ids[k]] for k in 1:nk]
    stats = Dict(
        "outer_pad_eV" => outer_pad_eV,
        "nb_original" => nb,
        "nb_compressed" => nb_c,
        "active_bands_min" => minimum(length.(active_ids)),
        "active_bands_max" => maximum(length.(active_ids)),
        "max_sv_before_clamp" => max_sv_before,
        "clamped" => max_sv_clamped > 0.0,
    )
    return K_c, U_c, frz_c, tgt_c, act_union, stats
end

function pack_state(M::FrozenJointManifold, Q::Vector{Matrix{ComplexF64}}, W::Vector{Matrix{ComplexF64}})
    x = Vector{ComplexF64}(undef, M.total_len)
    for k in 1:M.nk
        if M.nr[k] > 0
            _view_Q(M, x, k) .= Q[k]
        end
        _view_W(M, x, k) .= W[k]
    end
    return x
end

"""Evaluate joint objective and Euclidean gradient for (Q, W) packed vector x.
Exported for direct finite-difference gradient verification in tests.
"""
# gesdd (divide & conquer, Julia's default) occasionally fails to converge on the Split pool
# initial guesses (LAPACKException(1); Al5 5^3 and NB=320 at NW=208): retry with QR iteration.
function _robust_svd(A; kw...)
    try
        return svd(A; kw...)
    catch err
        err isa LinearAlgebra.LAPACKException || rethrow()
        return svd(A; kw..., alg=LinearAlgebra.QRIteration())
    end
end

function joint_fg!(F, G, x::AbstractVector{ComplexF64}, M::FrozenJointManifold, ws::SpreadWorkspace,
                   U_buf::Array{ComplexF64, 3}, GU_buf::Array{ComplexF64, 3},
                   frozen_ids::Vector{Vector{Int}}, unfrozen_ids::Vector{Vector{Int}},
                   ut_local::Vector{Vector{Int}}, Q0::Vector{Matrix{ComplexF64}},
                   W0::Float64, lambda::Float64, prox::Float64, spread_form::String;
                   scale_lam::Float64=W0 / M.nk,
                   U_u_buf::Union{Nothing, Vector{Matrix{ComplexF64}}}=nothing,
                   GU_u_buf::Union{Nothing, Vector{Matrix{ComplexF64}}}=nothing,
                   ov_buf::Union{Nothing, Vector{Matrix{ComplexF64}}}=nothing,
                   lam_buf::Union{Nothing, Vector{Float64}}=nothing,
                   prox_buf::Union{Nothing, Vector{Float64}}=nothing)
    nk = M.nk; nw = M.nw
    scale = W0 / nk
    u_scratch = isnothing(U_u_buf) ? [Matrix{ComplexF64}(undef, M.nu[k], nw) for k in 1:nk] : U_u_buf
    gu_scratch = isnothing(GU_u_buf) ? [Matrix{ComplexF64}(undef, M.nu[k], nw) for k in 1:nk] : GU_u_buf
    ov_scratch = isnothing(ov_buf) ? [Matrix{ComplexF64}(undef, M.nr[k], M.nr[k]) for k in 1:nk] : ov_buf
    l_scratch = isnothing(lam_buf) ? zeros(Float64, nk) : lam_buf
    p_scratch = isnothing(prox_buf) ? zeros(Float64, nk) : prox_buf

    fill!(U_buf, zero(ComplexF64))
    foreach_k(nk) do k, _
        @inbounds begin
            frz = frozen_ids[k]; unfrz = unfrozen_ids[k]
            nf = length(frz); nrk = M.nr[k]
            Wk = _view_W(M, x, k)
            for c in 1:nw, (j, r) in enumerate(frz)
                U_buf[r, c, k] = Wk[j, c]
            end
            if nrk > 0
                Qk = _view_Q(M, x, k)
                Wqk = @view Wk[nf+1:nw, :]
                Uu = u_scratch[k]
                mul!(Uu, Qk, Wqk)
                for c in 1:nw, (i, r) in enumerate(unfrz)
                    U_buf[r, c, k] = Uu[i, c]
                end
            end
        end
    end

    omega_val = omega_and_grad!(ws, F, G === nothing ? nothing : GU_buf, U_buf; spread_form=spread_form)

    val = F !== nothing ? omega_val : 0.0
    if F !== nothing
        foreach_k(nk) do k, _
            @inbounds begin
                nrk = M.nr[k]
                l_scratch[k] = 0.0; p_scratch[k] = 0.0
                if nrk > 0
                    Qk = _view_Q(M, x, k)
                    ut = ut_local[k]
                    if lambda > 0.0 && !isempty(ut)
                        s_ut = 0.0
                        for j in 1:nrk, idx in ut
                            s_ut += abs2(Qk[idx, j])
                        end
                        l_scratch[k] = lambda * scale_lam * (length(ut) - s_ut)
                    end
                    if prox > 0.0
                        mul!(ov_scratch[k], Q0[k]', Qk)
                        p_scratch[k] = prox * scale * (nrk - sum(abs2, ov_scratch[k]))
                    end
                end
            end
        end
        @inbounds for k in 1:nk
            val += l_scratch[k] + p_scratch[k]
        end
    end

    if G !== nothing
        fill!(G, zero(ComplexF64))
        foreach_k(nk) do k, _
            @inbounds begin
                frz = frozen_ids[k]; unfrz = unfrozen_ids[k]
                nf = length(frz); nrk = M.nr[k]
                GUk = @view GU_buf[:, :, k]
                Wk = _view_W(M, x, k)
                GWk = _view_W(M, G, k)
                for c in 1:nw, (j, r) in enumerate(frz)
                    GWk[j, c] = GUk[r, c]
                end
                if nrk > 0
                    Qk = _view_Q(M, x, k)
                    GUu = gu_scratch[k]
                    for c in 1:nw, (i, r) in enumerate(unfrz)
                        GUu[i, c] = GUk[r, c]
                    end
                    mul!(@view(GWk[nf+1:nw, :]), Qk', GUu)
                    GQk = _view_Q(M, G, k)
                    Wqk = @view Wk[nf+1:nw, :]
                    mul!(GQk, GUu, Wqk')
                    if lambda > 0.0 && !isempty(ut_local[k])
                        c_lam = -2.0 * lambda * scale_lam
                        for j in 1:nrk, idx in ut_local[k]
                            GQk[idx, j] += c_lam * Qk[idx, j]
                        end
                    end
                    if prox > 0.0
                        c_prox = -2.0 * prox * scale
                        mul!(ov_scratch[k], Q0[k]', Qk)
                        mul!(GQk, Q0[k], ov_scratch[k], c_prox, 1.0)
                    end
                end
            end
        end
    end
    return F !== nothing ? val : nothing
end


"""Tangent-space-preserving block-diagonal SPD preconditioner for (Q, W).
Scales each Q_k block by a positive scalar inv_curv[k], which strictly preserves
Grassmann horizontal orthogonality (Q_k' * (s * G_Q) == 0) while balancing stiff
prox / lambda curvature on Q against O(1) gauge curvature on W.
"""
struct JointBlockPrecond
    inv_diag::Vector{Float64}
end

function LinearAlgebra.ldiv!(y::AbstractVector{ComplexF64}, P::JointBlockPrecond, x::AbstractVector{ComplexF64})
    d = P.inv_diag
    @inbounds for i in eachindex(y)
        y[i] = d[i] * x[i]
    end
    return y
end

function LinearAlgebra.dot(x::AbstractVector{ComplexF64}, P::JointBlockPrecond, y::AbstractVector{ComplexF64})
    d = P.inv_diag
    s = zero(ComplexF64)
    @inbounds for i in eachindex(x)
        s += conj(x[i]) * (y[i] / d[i])
    end
    return s
end

"""Phase B (mature): Joint frozen-exact log-spread + fidelity + proximal manifold optimization
on compressed active bands with Grassmann horizontal projection on Q and CG (default) or L-BFGS.
"""
function optimize_joint_manifold(K::KPoints, U_init::Vector{Matrix{ComplexF64}},
                                 frozen_ids::Vector{Vector{Int}}, target_ids::Vector{Vector{Int}};
                                 energies::Union{Nothing, Vector{Vector{Float64}}}=nothing,
                                 outer_pad_eV::Float64=25.0,
                                 spread_form::String="log", lambda::Float64=10.0, prox::Float64=0.5,
                                 iters::Int=6000, seconds::Float64=1800.0, g_tol::Float64=1e-6,
                                 optimizer::String="cg", lbfgs_m::Int=20, checkpoint=nothing, checkpoint_iters=Int[],
                                 extra_weight=0.0, probe=nothing, check_extra=false,
                                 use_grassmann::Bool=true,
                                 allow_freeze_fallback::Bool=true,
                                 fallback_frozen_ids::Union{Nothing, Vector{Vector{Int}}}=nothing,
                                 disable_early_stop::Bool=false,
                                 lambda_scale::String="auto",
                                 trs_partners::Union{Nothing, Vector{Int}}=nothing,
                                 trs_B_bloch::Union{Nothing, Vector{Matrix{ComplexF64}}}=nothing,
                                 ghost_weight::Float64=0.0,
                                 ghost_guard_eV::Float64=0.02,
                                 energy_weight::Float64=0.0,
                                 energy_tau_eV::Float64=0.5,
                                 coverage_miss_weight::Float64=0.0,
                                 coverage_spur_weight::Float64=0.0,
                                 coverage_tau_eV::Float64=0.025,
                                 dos_weight::Float64=0.0,
                                 dos_n_samples::Int=7,
                                 dos_tau_eV::Float64=0.03,
                                 proj_miss_weight::Float64=0.0,
                                 fermi_level_eV::Union{Nothing,Float64}=nothing,
                                 target_window_eV::Union{Nothing,Tuple{Float64,Float64}}=nothing,
                                 side_weight::Float64=0.0,
                                 side_nlo::Union{Nothing,AbstractVector{<:Integer}}=nothing,
                                 side_q_mode::String="given")
    validate_spread_form(spread_form)
    lambda >= 0.0 && prox >= 0.0 && ghost_weight >= 0.0 && energy_weight >= 0.0 && side_weight >= 0.0 &&
        coverage_miss_weight >= 0.0 && coverage_spur_weight >= 0.0 &&
        dos_weight >= 0.0 && proj_miss_weight >= 0.0 ||
        throw(ArgumentError("Invalid joint_manifold hyperparameters"))
    optimizer in ("cg", "lbfgs") || throw(ArgumentError("Invalid joint_manifold optimizer: $optimizer"))
    nk = length(K); nb_orig, nw = size(U_init[1])
    K_c, U_c, frz_c, tgt_c, act_union, cstats = compress_active_problem(
        K, U_init, frozen_ids, target_ids; energies=energies, outer_pad_eV=outer_pad_eV
    )
    nb_c = length(act_union)
    target_freeze_fallback = false
    target_freeze_rejected_err = nothing
    if fallback_frozen_ids !== nothing && fallback_frozen_ids != frozen_ids
        unfrozen_ids, Q0, W0_gauge, init_proj_err_max = _decompose_frozen_checked(U_c, frz_c; max_proj_err=Inf)
        if allow_freeze_fallback && init_proj_err_max > 0.35
            old_to_new = Dict{Int, Int}(b => i for (i, b) in enumerate(act_union))
            frz_c = [[old_to_new[b] for b in fallback_frozen_ids[k]] for k in 1:nk]
            target_freeze_fallback = true
            target_freeze_rejected_err = init_proj_err_max
            unfrozen_ids, Q0, W0_gauge, init_proj_err_max = _decompose_frozen_checked(U_c, frz_c)
        end
    else
        unfrozen_ids, Q0, W0_gauge, init_proj_err_max = _decompose_frozen_checked(U_c, frz_c)
    end
    ut_local = _ut_local_indices(unfrozen_ids, tgt_c)
    W0 = sum(nb_j.weight for nb_j in K_c[1].neighbors)
    nu = [length(u) for u in unfrozen_ids]
    nr = [size(q, 2) for q in Q0]
    M = FrozenJointManifold(nu, nr, nw; use_grassmann=use_grassmann)
    ws = build_spread_workspace(K_c, nb_c, nw)
    U_buf = Array{ComplexF64, 3}(undef, nb_c, nw, nk)
    GU_buf = Array{ComplexF64, 3}(undef, nb_c, nw, nk)
    U_u_buf = [Matrix{ComplexF64}(undef, nu[k], nw) for k in 1:nk]
    GU_u_buf = [Matrix{ComplexF64}(undef, nu[k], nw) for k in 1:nk]
    ov_buf = [Matrix{ComplexF64}(undef, nr[k], nr[k]) for k in 1:nk]
    x0 = pack_state(M, Q0, W0_gauge)
    scale = W0 / nk
    omega_init_est = get_Omega(K_c, U_c; spread_form=spread_form)
    omega_per_wf = omega_init_est / max(nw, 1)
    use_omega_scale = (lambda_scale == "omega") || (lambda_scale == "auto" && omega_per_wf > 2.0 * W0)
    scale_lam = use_omega_scale ? max(W0, omega_per_wf) / nk : scale

    extra_energies = extra_weight == 0 ? nothing : [e[act_union] for e in energies]
    extra_grad = extra_weight == 0 ? nothing : similar(GU_buf)
    base_factor = 1.0
    extra_factor = 0.0
    lam_buf = zeros(Float64, nk); prox_buf = zeros(Float64, nk)
    use_spec_pen = (ghost_weight > 0.0 || energy_weight > 0.0) && !isnothing(target_window_eV) && !isnothing(energies)
    use_cov_pen = (coverage_miss_weight > 0.0 || coverage_spur_weight > 0.0) && !isnothing(target_window_eV) && !isnothing(energies)
    use_dos_pen = (dos_weight > 0.0) && !isnothing(target_window_eV) && !isnothing(energies)
    use_pmiss_pen = (proj_miss_weight > 0.0) && !isnothing(target_window_eV) && !isnothing(energies)
    # Task 32 side constraint: only where every target state is frozen (no unfrozen target rows)
    # side_q_mode = "given": q(k) = side_nlo (global split slice); "initial": keep the starting point's own
    # lower/upper partition, q(k) = #extra levels of Q0'DQ0 below the window centre
    use_side = side_weight > 0.0 && !isnothing(target_window_eV) && !isnothing(energies) &&
               (side_q_mode == "initial" || (!isnothing(side_nlo) && length(side_nlo) == nk))
    side_buf = zeros(Float64, nk)
    ghost_buf = zeros(Float64, nk); eng_buf = zeros(Float64, nk); cov_buf = zeros(Float64, nk)
    dos_buf = zeros(Float64, nk); pmiss_buf = zeros(Float64, nk)
    cov_E = (use_cov_pen || use_dos_pen || use_pmiss_pen) ? [Float64[Float64(energies[k][i]) for i in act_union] for k in 1:nk] : Vector{Float64}[]
    dos_e_samples = Float64[]; dos_w_samples = Float64[]; dos_ao_cum = Vector{Float64}[]
    if use_dos_pen
        wlo_d, whi_d = target_window_eV
        ef_d = isnothing(fermi_level_eV) ? 0.5 * (wlo_d + whi_d) : Float64(fermi_level_eV)
        dos_e_samples, dos_w_samples = SpectralCoverage.build_dos_energy_samples(wlo_d, whi_d, ef_d; n_pts=dos_n_samples)
        dos_ao_cum = [SpectralCoverage.cumulative_dos_ao(cov_E[k], dos_e_samples, wlo_d, dos_tau_eV) for k in 1:nk]
    end
    pmiss_rows = Vector{Int}[]; pmiss_wts = Vector{Float64}[]
    if use_pmiss_pen
        wlo_pm, whi_pm = target_window_eV
        ef_pm = isnothing(fermi_level_eV) ? 0.5 * (wlo_pm + whi_pm) : Float64(fermi_level_eV)
        for k in 1:nk
            # Only penalize unfrozen target rows (strictly frozen rows have exact p_{nk} == 1!)
            fset_k = Set(frz_c[k])
            rr = Int[i for i in eachindex(cov_E[k]) if !(i in fset_k) && wlo_pm <= cov_E[k][i] <= whi_pm]
            push!(pmiss_rows, rr)
            push!(pmiss_wts, OuterBufferPolicy.fermi_target_weights(cov_E[k], rr, ef_pm))
        end
    end
    cov_n_tgt = if use_cov_pen
        wlo_cv, whi_cv = target_window_eV
        Float64[Float64(count(x -> wlo_cv <= x <= whi_cv, cov_E[k])) for k in 1:nk]
    else
        Float64[]
    end
    unfrz_E = if (use_spec_pen || use_side || !isnothing(fermi_level_eV)) && !isnothing(energies)
        [Float64[Float64(energies[k][act_union[i]]) for i in unfrozen_ids[k]] for k in 1:nk]
    else
        Vector{Float64}[]
    end
    if use_side && side_q_mode == "initial"
        c_mid = 0.5 * (target_window_eV[1] + target_window_eV[2])
        side_nlo = Int[nr[k] == 0 ? 0 : count(<(c_mid), eigvals(Hermitian(Q0[k]' * (unfrz_E[k] .* Q0[k])))) for k in 1:nk]
    end
    ut_weights = if !isnothing(fermi_level_eV) && !isempty(unfrz_E)
        [OuterBufferPolicy.fermi_target_weights(unfrz_E[k], ut_local[k], fermi_level_eV) for k in 1:nk]
    else
        [ones(Float64, length(ut_local[k])) for k in 1:nk]
    end
    unfrz_a = if use_spec_pen && energy_weight > 0.0
        wlo_p, whi_p = target_window_eV
        [OuterBufferPolicy.compute_energy_penalty_weights(unfrz_E[k], wlo_p, whi_p, energy_tau_eV) for k in 1:nk]
    else
        Vector{Float64}[]
    end
    function fg!(F, G, x::AbstractVector{ComplexF64})
        fill!(U_buf, zero(ComplexF64))
        foreach_k(nk) do k, _
            @inbounds begin
                frz = frz_c[k]; unfrz = unfrozen_ids[k]; nf = length(frz); nrk = nr[k]
                Wk = _view_W(M, x, k)
                for c in 1:nw, (j, r) in enumerate(frz)
                    U_buf[r, c, k] = Wk[j, c]
                end
                if nrk > 0
                    Qk = _view_Q(M, x, k)
                    Wqk = @view Wk[nf+1:nw, :]
                    mul!(U_u_buf[k], Qk, Wqk)
                    Uu = U_u_buf[k]
                    for c in 1:nw, (i, r) in enumerate(unfrz)
                        U_buf[r, c, k] = Uu[i, c]
                    end
                end
            end
        end
        omega_val = omega_and_grad!(ws, F, G === nothing ? nothing : GU_buf, U_buf; spread_form=spread_form)
        val = F !== nothing ? omega_val : 0.0
        if F !== nothing
            # Per-k penalty terms in parallel; added serially in the original order (thread-count independent).
            foreach_k(nk) do k, _
                @inbounds begin
                    nrk = nr[k]
                    if nrk > 0
                        Qk = _view_Q(M, x, k)
                        ut = ut_local[k]
                        if lambda > 0.0 && !isempty(ut)
                            wt = ut_weights[k]
                            w_sum = 0.0
                            s_ut = 0.0
                            for (ii, idx) in enumerate(ut)
                                wi = wt[ii]
                                w_sum += wi
                                for j in 1:nrk
                                    s_ut += wi * abs2(Qk[idx, j])
                                end
                            end
                            lam_buf[k] = lambda * scale_lam * (w_sum - s_ut)
                        end
                        if prox > 0.0
                            mul!(ov_buf[k], Q0[k]', Qk)
                            prox_buf[k] = prox * scale * (nrk - sum(abs2, ov_buf[k]))
                        end
                        if use_side && isempty(ut_local[k])
                            side_buf[k] = SideGhost.side_ghost_penalty_and_grad!(
                                nothing, Qk, unfrz_E[k], target_window_eV[1], target_window_eV[2], Int(side_nlo[k]), side_weight * scale_lam)
                        end
                        if use_spec_pen
                            if energy_weight > 0.0
                                eng_buf[k] = OuterBufferPolicy.energy_penalty_and_grad!(nothing, Qk, unfrz_a[k], energy_weight * scale)
                            end
                            if ghost_weight > 0.0
                                wlo_p, whi_p = target_window_eV
                                ghost_buf[k] = OuterBufferPolicy.complementary_ghost_penalty_and_grad!(
                                    nothing, Qk, unfrz_E[k], wlo_p, whi_p, ghost_guard_eV, ghost_weight * scale_lam;
                                    exclude_rows=ut_local[k],
                                )
                            end
                        end
                    end
                    if use_cov_pen
                        wlo_cv, whi_cv = target_window_eV
                        cov_buf[k] = OuterBufferPolicy.spectral_coverage_penalty_and_grad!(
                            nothing, @view(U_buf[:, :, k]), cov_E[k], wlo_cv, whi_cv,
                            cov_n_tgt[k], coverage_tau_eV,
                            coverage_miss_weight * scale_lam, coverage_spur_weight * scale_lam,
                        )
                    end
                    if use_dos_pen
                        wlo_d, _ = target_window_eV
                        dos_buf[k] = SpectralCoverage.cumulative_dos_penalty_and_grad!(
                            nothing, @view(U_buf[:, :, k]), cov_E[k], dos_e_samples, dos_w_samples,
                            dos_ao_cum[k], wlo_d, dos_tau_eV, dos_weight * scale_lam,
                        )
                    end
                    if use_pmiss_pen && !isempty(pmiss_rows[k])
                        pmiss_buf[k] = SpectralCoverage.projection_miss_penalty_and_grad!(
                            nothing, @view(U_buf[:, :, k]), pmiss_rows[k], pmiss_wts[k],
                            proj_miss_weight * scale_lam,
                        )
                    end
                end
            end
            @inbounds for k in 1:nk
                use_cov_pen && (val += cov_buf[k])
                use_dos_pen && (val += dos_buf[k])
                use_pmiss_pen && !isempty(pmiss_rows[k]) && (val += pmiss_buf[k])
                nr[k] == 0 && continue
                lambda > 0.0 && !isempty(ut_local[k]) && (val += lam_buf[k])
                prox > 0.0 && (val += prox_buf[k])
                use_spec_pen && energy_weight > 0.0 && (val += eng_buf[k])
                use_spec_pen && ghost_weight > 0.0 && (val += ghost_buf[k])
                use_side && (val += side_buf[k])
            end
        end
        if extra_factor != 0
            extra = hamiltonian_term!(isnothing(G) ? nothing : extra_grad, U_buf, extra_energies, K_c, probe)
            val += extra_factor * extra
            isnothing(G) || (GU_buf .+= extra_factor .* extra_grad)
        end
        if G !== nothing
            if use_cov_pen || use_dos_pen || use_pmiss_pen
                foreach_k(nk) do k, _
                    if use_cov_pen
                        wlo_cv, whi_cv = target_window_eV
                        OuterBufferPolicy.spectral_coverage_penalty_and_grad!(
                            @view(GU_buf[:, :, k]), @view(U_buf[:, :, k]), cov_E[k], wlo_cv, whi_cv,
                            cov_n_tgt[k], coverage_tau_eV,
                            coverage_miss_weight * scale_lam, coverage_spur_weight * scale_lam,
                        )
                    end
                    if use_dos_pen
                        wlo_d, _ = target_window_eV
                        SpectralCoverage.cumulative_dos_penalty_and_grad!(
                            @view(GU_buf[:, :, k]), @view(U_buf[:, :, k]), cov_E[k], dos_e_samples, dos_w_samples,
                            dos_ao_cum[k], wlo_d, dos_tau_eV, dos_weight * scale_lam,
                        )
                    end
                    if use_pmiss_pen && !isempty(pmiss_rows[k])
                        SpectralCoverage.projection_miss_penalty_and_grad!(
                            @view(GU_buf[:, :, k]), @view(U_buf[:, :, k]), pmiss_rows[k], pmiss_wts[k],
                            proj_miss_weight * scale_lam,
                        )
                    end
                end
            end
            fill!(G, zero(ComplexF64))
            foreach_k(nk) do k, _
                @inbounds begin
                    frz = frz_c[k]; unfrz = unfrozen_ids[k]; nf = length(frz); nrk = nr[k]
                    GUk = @view GU_buf[:, :, k]
                    GWk = _view_W(M, G, k)
                    for c in 1:nw, (j, r) in enumerate(frz)
                        GWk[j, c] = GUk[r, c]
                    end
                    if nrk > 0
                        Qk = _view_Q(M, x, k); Wk = _view_W(M, x, k)
                        Wqk = @view Wk[nf+1:nw, :]
                        GUu = GU_u_buf[k]
                        for c in 1:nw, (i, r) in enumerate(unfrz)
                            GUu[i, c] = GUk[r, c]
                        end
                        mul!(@view(GWk[nf+1:nw, :]), Qk', GUu)
                        GQk = _view_Q(M, G, k)
                        mul!(GQk, GUu, Wqk')
                        if lambda > 0.0 && !isempty(ut_local[k])
                            c_lam = -2.0 * lambda * scale_lam
                            wt = ut_weights[k]
                            for (ii, idx) in enumerate(ut_local[k])
                                cw = c_lam * wt[ii]
                                for j in 1:nrk
                                    GQk[idx, j] += cw * Qk[idx, j]
                                end
                            end
                        end
                        if prox > 0.0
                            c_prox = -2.0 * prox * scale
                            mul!(ov_buf[k], Q0[k]', Qk)
                            mul!(GQk, Q0[k], ov_buf[k], c_prox, 1.0)
                        end
                        if use_side && isempty(ut_local[k])
                            SideGhost.side_ghost_penalty_and_grad!(
                                GQk, Qk, unfrz_E[k], target_window_eV[1], target_window_eV[2], Int(side_nlo[k]), side_weight * scale_lam)
                        end
                        if use_spec_pen
                            if energy_weight > 0.0
                                OuterBufferPolicy.energy_penalty_and_grad!(GQk, Qk, unfrz_a[k], energy_weight * scale)
                            end
                            if ghost_weight > 0.0
                                wlo_p, whi_p = target_window_eV
                                OuterBufferPolicy.complementary_ghost_penalty_and_grad!(
                                    GQk, Qk, unfrz_E[k], wlo_p, whi_p, ghost_guard_eV, ghost_weight * scale_lam;
                                    exclude_rows=ut_local[k],
                                )
                            end
                        end
                    end
                end
            end
        end
        if base_factor != 1
            val *= base_factor
            isnothing(G) || (G .*= base_factor)
        end
        return F !== nothing ? val : nothing
    end

    t0 = time()
    init_obj = fg!(1.0, nothing, x0)
    if extra_weight != 0
        extra0 = hamiltonian_term!(nothing, U_buf, extra_energies, K_c, probe)
        all(v -> isfinite(v) && v > 0, (init_obj, extra0)) || error("Invalid initial objective normalization")
        base_factor = inv(init_obj)
        extra_factor = extra_weight * init_obj / extra0
        if check_extra
            # Isolate the new packed gradient by subtracting the baseline.
            rng = MersenneTwister(20261204)
            g = similar(x0)
            function extra_only(x, grad)
                saved = extra_factor
                total = fg!(1.0, grad, x)
                extra_factor = 0.0
                gb = isnothing(grad) ? nothing : similar(grad)
                base = fg!(1.0, gb, x)
                extra_factor = saved
                isnothing(grad) || (grad .-= gb)
                return total-base
            end
            extra_only(x0, g)
            for trial in 1:3
                direction = randn(rng, ComplexF64, length(x0))
                direction ./= norm(direction)
                h = 1e-5
                fd = (extra_only(x0+h*direction,nothing)-extra_only(x0-h*direction,nothing))/(2h)
                analytic = real(dot(g,direction))
                err = abs(fd-analytic)/max(abs(fd),abs(analytic),eps())
                println(stderr,"EXTRA_GRADIENT_RELATIVE_ERROR ",err)
                err < 1e-5 || error("BP gradient mismatch: $err")
            end
        end
        init_obj = fg!(1.0, nothing, x0)
    end
    inv_diag = ones(Float64, M.total_len)
    for k in 1:nk
        nrk = nr[k]
        nrk == 0 && continue
        s_q = 1.0 / (1.0 + 2.0 * prox + (isempty(ut_local[k]) ? 0.0 : 2.0 * lambda))
        q_start = M.q_off[k]
        q_end = q_start + nu[k] * nrk - 1
        @inbounds for idx in q_start:q_end
            inv_diag[idx] = s_q
        end
    end
    P_precond = JointBlockPrecond(inv_diag)
    method = optimizer == "cg" ? Optim.ConjugateGradient(manifold=M, P=P_precond) : Optim.LBFGS(manifold=M, m=lbfgs_m, P=P_precond)
    # Capture accepted iterates without copying the full Optim trace at every step.
    milestones = isempty(checkpoint_iters) ? [600, 1200, 1800] : copy(checkpoint_iters)
    function record(trace)
        elapsed = time() - t0
        progress = isempty(checkpoint_iters) ? elapsed : trace.iteration
        if !isempty(milestones) && progress >= first(milestones)
            x = state.x
            frames = map(1:nk) do k
                V = build_V(nb_c, nw, frz_c[k], unfrozen_ids[k], _view_Q(M, x, k))
                U = zeros(ComplexF64, nb_orig, nw)
                U[act_union, :] .= V * _view_W(M, x, k)
                U
            end
            checkpoint(string(popfirst!(milestones)), elapsed, trace.g_norm, frames)
        end
        false
    end
    opts = if disable_early_stop
        Optim.Options(iterations=iters, time_limit=seconds,
                      g_abstol=-1.0, g_reltol=-1.0, f_abstol=-1.0, f_reltol=-1.0,
                      x_abstol=-1.0, x_reltol=-1.0,
                      allow_f_increases=true, callback=isnothing(checkpoint) ? nothing : record)
    else
        Optim.Options(iterations=iters, time_limit=seconds, g_tol=g_tol, f_tol=0.0,
                      allow_f_increases=true, callback=isnothing(checkpoint) ? nothing : record)
    end
    fg = Optim.only_fg!(fg!)
    if isnothing(checkpoint)
        res = Optim.optimize(fg, x0, method, opts)
    else
        objective = Optim.OnceDifferentiable(fg, x0)
        state = Optim.initial_state(method, opts, objective, x0)
        res = Optim.optimize(objective, x0, method, opts, state)
    end
    elapsed = time() - t0
    xmin = Optim.minimizer(res)
    final_obj = fg!(1.0, nothing, xmin)

    g_final = similar(xmin)
    fg!(nothing, g_final, xmin)
    Optim.project_tangent!(M, g_final, xmin)
    grad_q = maximum(nr[k] > 0 ? maximum(abs, _view_Q(M, g_final, k)) : 0.0 for k in 1:nk)
    grad_w = maximum(maximum(abs, _view_W(M, g_final, k)) for k in 1:nk)
    grad_inf = max(grad_q, grad_w)

    U_out = Vector{Matrix{ComplexF64}}(undef, nk)
    drift_max = 0.0
    fid_loss = 0.0
    for k in 1:nk
        Qk = nr[k] > 0 ? Matrix(_view_Q(M, xmin, k)) : zeros(ComplexF64, nu[k], 0)
        Wk = Matrix(_view_W(M, xmin, k))
        Vc = build_V(nb_c, nw, frz_c[k], unfrozen_ids[k], Qk)
        Uc = Vc * Wk
        Uf = zeros(ComplexF64, nb_orig, nw)
        Uf[act_union, :] .= Uc
        U_out[k] = Uf
        drift_max = max(drift_max, norm(U_out[k] * U_out[k]' - U_init[k] * U_init[k]'))
        ut = ut_local[k]
        if !isempty(ut) && nr[k] > 0
            fid_loss += (length(ut) - sum(abs2, Qk[ut, :])) / nk
        end
    end

    jm_iters = Optim.iterations(res)
    jm_f_calls = Optim.f_calls(res)
    jm_g_calls = Optim.g_calls(res)
    jm_conv = (!disable_early_stop && grad_inf <= g_tol)
    jm_stop = jm_conv ? "optimizer_criterion" : (elapsed >= seconds ? "time_limit" : (jm_iters >= iters ? "iteration_limit" : "early_stop"))
    audit = Dict(
        "mode" => "joint_manifold",
        "optimizer" => optimizer,
        "manifold" => use_grassmann ? "grassmann_x_unitary" : "stiefel_x_unitary",
        "iterations" => jm_iters,
        "f_calls" => jm_f_calls,
        "g_calls" => jm_g_calls,
        "n_f_g_calls" => jm_f_calls + jm_g_calls,
        "converged" => jm_conv,
        "projected_gradient_inf" => grad_inf,
        "projected_gradient_Q_inf" => grad_q,
        "projected_gradient_W_inf" => grad_w,
        "g_tol" => g_tol,
        "stop_reason" => jm_stop,
        "seconds" => elapsed,
        "joint_iterations" => jm_iters,
        "joint_converged" => jm_conv,
        "joint_projected_gradient_inf" => grad_inf,
        "joint_stop_reason" => jm_stop,
        "optimizer_stopped_by" => Dict(string(k) => v for (k,v) in pairs(res.stopped_by)),
        "optimizer_termination_code" => hasproperty(res, :termination_code) ? string(res.termination_code) : nothing,
        "optimizer_x_converged" => Optim.x_converged(res),
        "optimizer_f_converged" => Optim.f_converged(res),
        "optimizer_g_converged" => Optim.g_converged(res),
        "optimizer_line_search_success" => hasproperty(res, :ls_success) ? res.ls_success : nothing,
        "joint_seconds" => elapsed,
        "initial_objective" => init_obj,
        "final_objective" => final_obj,
        "subspace_projector_drift_max" => drift_max,
        "target_fidelity_loss_final" => fid_loss,
        "W0" => W0,
        "lambda" => lambda,
        "prox" => prox,
        "contraction" => cstats,
        "init_projection_frob_max" => init_proj_err_max,
        "init_projection_frob_limit" => 0.35,
        "target_freeze_fallback" => target_freeze_fallback,
        "target_freeze_rejected_frob_max" => target_freeze_rejected_err,
        "lambda_scale_mode" => use_omega_scale ? "omega" : "w0",
        "scale_lam_over_w0" => scale_lam / max(scale, 1e-12),
    )
    if !isnothing(trs_partners) && !isnothing(trs_B_bloch)
        trs_symmetrize_subspace!(U_out, trs_partners, trs_B_bloch, frozen_ids; has_frozen=any(!isempty, frozen_ids))
        audit["trs_subspace_symmetrized"] = true
    end
    return U_out, audit
end


# ==============================================================================
# Split-side frozen-exact joint manifold optimization:
#   prod_k (Gr(nu_v(k), nr_v(k)) x Gr(nu_c(k), nr_c(k)) x U(nw))
# Prevents cross-gap valence-conduction mixing in Q_k (eliminating mid-gap ghost
# states by construction) while letting the global gauge W_k in U(nw) freely
# localize the combined [F_k, Q_{v,k}, Q_{c,k}] Wannier manifold.
# ==============================================================================
struct SplitJointManifold <: Optim.Manifold
    nk::Int
    nw::Int
    nuv::Vector{Int}
    nrv::Vector{Int}
    nuc::Vector{Int}
    nrc::Vector{Int}
    qv_off::Vector{Int}
    qc_off::Vector{Int}
    w_off::Vector{Int}
    total_len::Int
    A_w::Vector{Matrix{ComplexF64}}
    B_w::Vector{Matrix{ComplexF64}}
    A_qv::Vector{Matrix{ComplexF64}}
    A_qc::Vector{Matrix{ComplexF64}}
end

function SplitJointManifold(nuv::Vector{Int}, nrv::Vector{Int}, nuc::Vector{Int}, nrc::Vector{Int}, nw::Int)
    nk = length(nuv)
    qv_off = Vector{Int}(undef, nk)
    qc_off = Vector{Int}(undef, nk)
    w_off = Vector{Int}(undef, nk)
    pos = 1
    for k in 1:nk
        qv_off[k] = pos; pos += nuv[k] * nrv[k]
    end
    for k in 1:nk
        qc_off[k] = pos; pos += nuc[k] * nrc[k]
    end
    for k in 1:nk
        w_off[k] = pos; pos += nw * nw
    end
    nc = length(k_chunks(nk))
    A_w = [Matrix{ComplexF64}(undef, nw, nw) for _ in 1:nc]
    B_w = [Matrix{ComplexF64}(undef, nw, nw) for _ in 1:nc]
    A_qv = [Matrix{ComplexF64}(undef, nrv[k], nrv[k]) for k in 1:nk]
    A_qc = [Matrix{ComplexF64}(undef, nrc[k], nrc[k]) for k in 1:nk]
    return SplitJointManifold(nk, nw, nuv, nrv, nuc, nrc, qv_off, qc_off, w_off, pos - 1, A_w, B_w, A_qv, A_qc)
end

@inline function _view_Qv(M::SplitJointManifold, x::AbstractVector{ComplexF64}, k::Int)
    len = M.nuv[k] * M.nrv[k]
    return reshape(@view(x[M.qv_off[k]:M.qv_off[k]+len-1]), M.nuv[k], M.nrv[k])
end

@inline function _view_Qc(M::SplitJointManifold, x::AbstractVector{ComplexF64}, k::Int)
    len = M.nuc[k] * M.nrc[k]
    return reshape(@view(x[M.qc_off[k]:M.qc_off[k]+len-1]), M.nuc[k], M.nrc[k])
end

@inline function _view_Ws(M::SplitJointManifold, x::AbstractVector{ComplexF64}, k::Int)
    len = M.nw * M.nw
    return reshape(@view(x[M.w_off[k]:M.w_off[k]+len-1]), M.nw, M.nw)
end

function Optim.project_tangent!(M::SplitJointManifold, g::AbstractVector{ComplexF64}, x::AbstractVector{ComplexF64})
    nw = M.nw
    foreach_k(M.nk) do k, c
        @inbounds begin
            if M.nrv[k] > 0
                Q = _view_Qv(M, x, k); G = _view_Qv(M, g, k); A = M.A_qv[k]
                mul!(A, Q', G)
                mul!(G, Q, A, -1.0, 1.0)
            end
            if M.nrc[k] > 0
                Q = _view_Qc(M, x, k); G = _view_Qc(M, g, k); A = M.A_qc[k]
                mul!(A, Q', G)
                mul!(G, Q, A, -1.0, 1.0)
            end
            Aw = M.A_w[c]; Bw = M.B_w[c]
            W = _view_Ws(M, x, k); GW = _view_Ws(M, g, k)
            mul!(Aw, W', GW)
            for j in 1:nw, i in 1:nw
                Bw[i, j] = 0.5 * (Aw[i, j] + conj(Aw[j, i]))
            end
            mul!(GW, W, Bw, -1.0, 1.0)
        end
    end
    return g
end

function Optim.retract!(M::SplitJointManifold, x::AbstractVector{ComplexF64})
    foreach_k(M.nk) do k, c
        M.nrv[k] > 0 && _retract_buf!(_view_Qv(M, x, k), M.A_qv[k])
        M.nrc[k] > 0 && _retract_buf!(_view_Qc(M, x, k), M.A_qc[k])
        _retract_buf!(_view_Ws(M, x, k), M.A_w[c])
    end
    return x
end

"""Partition unfrozen bands at each k into valence (< min frozen energy) and
conduction (> max frozen energy) pools. Returns `nothing` when split-side
partitioning is not applicable (e.g. non-contiguous targets with interior
unfrozen bands or missing energies)."""
function _partition_split_pools(frozen_ids::Vector{Vector{Int}}, energies::Vector{Vector{Float64}}, nw::Int;
                                target_ids::Union{Nothing, Vector{Vector{Int}}}=nothing,
                                split_nrv::Union{Nothing, AbstractVector{<:Integer}}=nothing,
                                split_nrc::Union{Nothing, AbstractVector{<:Integer}}=nothing)
    nk = length(frozen_ids)
    use_explicit = !isnothing(split_nrv) && !isnothing(split_nrc)
    if use_explicit && (length(split_nrv) != nk || length(split_nrc) != nk)
        return nothing
    end
    v_ids = Vector{Vector{Int}}(undef, nk)
    c_ids = Vector{Vector{Int}}(undef, nk)
    nrv = Vector{Int}(undef, nk)
    nrc = Vector{Int}(undef, nk)
    for k in 1:nk
        frz = frozen_ids[k]
        isempty(frz) && return nothing
        e = energies[k]
        nb = length(e)
        nf = length(frz)
        nr = nw - nf
        nr < 0 && return nothing
        frz_set = Set(frz)
        tgt_set = isnothing(target_ids) ? frz_set : Set(target_ids[k])
        f_min = minimum(e[b] for b in frz)
        f_max = maximum(e[b] for b in frz)
        vk = Int[]
        ck = Int[]
        n_ut_v = 0
        n_ut_c = 0
        for b in 1:nb
            b in frz_set && continue
            if e[b] <= f_min + 1e-12
                push!(vk, b)
                (b in tgt_set) && (n_ut_v += 1)
            elseif e[b] >= f_max - 1e-12
                push!(ck, b)
                (b in tgt_set) && (n_ut_c += 1)
            else
                return nothing
            end
        end
        length(vk) + length(ck) >= nr || return nothing
        n_ut_v + n_ut_c <= nr || return nothing
        if use_explicit
            nv_k = Int(split_nrv[k])
            nc_k = Int(split_nrc[k])
            (nv_k >= n_ut_v && nc_k >= n_ut_c && nv_k <= length(vk) && nc_k <= length(ck) && nv_k + nc_k == nr) || return nothing
        else
            rem_buf = nr - n_ut_v - n_ut_c
            rem_v_cap = length(vk) - n_ut_v
            rem_c_cap = length(ck) - n_ut_c
            add_v = min(rem_v_cap, rem_buf ÷ 2)
            add_c = min(rem_c_cap, rem_buf - add_v)
            if add_v + add_c < rem_buf
                rem2 = rem_buf - (add_v + add_c)
                extra_v = min(rem_v_cap - add_v, rem2)
                add_v += extra_v
                add_c += (rem2 - extra_v)
            end
            nv_k = n_ut_v + add_v
            nc_k = n_ut_c + add_c
        end
        v_ids[k] = vk; c_ids[k] = ck
        nrv[k] = nv_k; nrc[k] = nc_k
    end
    if use_explicit
        (any(>(0), nrv) || any(>(0), nrc)) || return nothing
    else
        (any(>(0), nrv) && any(>(0), nrc)) || return nothing
    end
    return v_ids, c_ids, nrv, nrc
end

"""Frozen-exact split-side joint manifold optimization: Q_v lies strictly in the
below-target valence pool and Q_c strictly in the above-target conduction pool,
preventing cross-gap mixing (mid-gap ghost states) while W_k in U(nw) freely
localizes the Wannier functions. Uses a short bounded standard-spread warm-start
before log-spread CG/L-BFGS to eliminate |M_nn| ~ 0 singularities."""
function optimize_split_joint_manifold(K::KPoints, U_init::Vector{Matrix{ComplexF64}},
                                       frozen_ids::Vector{Vector{Int}}, target_ids::Vector{Vector{Int}};
                                       energies::Union{Nothing, Vector{Vector{Float64}}}=nothing,
                                       outer_pad_eV::Float64=25.0,
                                       spread_form::String="log", lambda::Float64=10.0, prox::Float64=0.0,
                                       iters::Int=1500, seconds::Float64=180.0, g_tol::Float64=1e-6,
                                       optimizer::String="cg", lbfgs_m::Int=20,
                                       warmstart_iters::Int=50,
                                       warmstart_seconds::Float64=min(seconds * 0.25, 30.0),
                                       extra_weight=0.0, probe=nothing, check_extra=false,
                                       allow_freeze_fallback::Bool=true,
                                       fallback_frozen_ids::Union{Nothing, Vector{Vector{Int}}}=nothing,
                                       disable_early_stop::Bool=false,
                                       lambda_scale::String="auto",
                                       trs_partners::Union{Nothing, Vector{Int}}=nothing,
                                       trs_B_bloch::Union{Nothing, Vector{Matrix{ComplexF64}}}=nothing,
                                       split_nrv::Union{Nothing, AbstractVector{<:Integer}}=nothing,
                                       split_nrc::Union{Nothing, AbstractVector{<:Integer}}=nothing,
                                       dos_weight::Float64=0.0,
                                       dos_n_samples::Int=7,
                                       dos_tau_eV::Float64=0.03,
                                       proj_miss_weight::Float64=0.0,
                                       fermi_level_eV::Union{Nothing,Float64}=nothing,
                                       target_window_eV::Union{Nothing,Tuple{Float64,Float64}}=nothing)
    validate_spread_form(spread_form)
    optimizer in ("cg", "lbfgs") || throw(ArgumentError("Invalid split_joint_manifold optimizer: $optimizer"))
    if isnothing(energies)
        return optimize_joint_manifold(K, U_init, frozen_ids, target_ids;
            energies=energies, outer_pad_eV=outer_pad_eV, spread_form=spread_form,
            lambda=lambda, prox=prox, iters=iters, seconds=seconds, g_tol=g_tol,
            optimizer=optimizer, lbfgs_m=lbfgs_m, extra_weight=extra_weight,
            probe=probe, check_extra=check_extra,
            allow_freeze_fallback=allow_freeze_fallback, fallback_frozen_ids=fallback_frozen_ids,
            disable_early_stop=disable_early_stop, lambda_scale=lambda_scale,
            trs_partners=trs_partners, trs_B_bloch=trs_B_bloch)
    end
    nk = length(K); nb_orig, nw = size(U_init[1])
    K_c, U_c, frz_c, tgt_c, act_union, cstats = compress_active_problem(
        K, U_init, frozen_ids, target_ids; energies=energies, outer_pad_eV=outer_pad_eV
    )
    E_c = [e[act_union] for e in energies]
    part = _partition_split_pools(frz_c, E_c, nw; target_ids=tgt_c, split_nrv=split_nrv, split_nrc=split_nrc)
    if isnothing(part)
        return optimize_joint_manifold(K, U_init, frozen_ids, target_ids;
            energies=energies, outer_pad_eV=outer_pad_eV, spread_form=spread_form,
            lambda=lambda, prox=prox, iters=iters, seconds=seconds, g_tol=g_tol,
            optimizer=optimizer, lbfgs_m=lbfgs_m, extra_weight=extra_weight,
            probe=probe, check_extra=check_extra,
            allow_freeze_fallback=allow_freeze_fallback, fallback_frozen_ids=fallback_frozen_ids,
            disable_early_stop=disable_early_stop, lambda_scale=lambda_scale,
            trs_partners=trs_partners, trs_B_bloch=trs_B_bloch)
    end
    v_ids, c_ids, nrv, nrc = part
    nb_c = length(act_union)
    nuv = length.(v_ids)
    nuc = length.(c_ids)
    M = SplitJointManifold(nuv, nrv, nuc, nrc, nw)
    ws = build_spread_workspace(K_c, nb_c, nw)
    U_buf = Array{ComplexF64, 3}(undef, nb_c, nw, nk)
    GU_buf = Array{ComplexF64, 3}(undef, nb_c, nw, nk)
    Uv_buf = [Matrix{ComplexF64}(undef, nuv[k], nw) for k in 1:nk]
    Uc_buf = [Matrix{ComplexF64}(undef, nuc[k], nw) for k in 1:nk]
    GUv_buf = [Matrix{ComplexF64}(undef, nuv[k], nw) for k in 1:nk]
    GUc_buf = [Matrix{ComplexF64}(undef, nuc[k], nw) for k in 1:nk]
    W0 = sum(nb_j.weight for nb_j in K_c[1].neighbors)
    omega_init_est = get_Omega(K_c, U_c; spread_form=spread_form)
    omega_per_wf = omega_init_est / max(nw, 1)
    use_omega_scale = (lambda_scale == "omega") || (lambda_scale == "auto" && omega_per_wf > 2.0 * W0)
    scale_lam = use_omega_scale ? max(W0, omega_per_wf) / nk : (W0 / nk)

    ut_v_local = Vector{Vector{Int}}(undef, nk)
    ut_c_local = Vector{Vector{Int}}(undef, nk)
    x0 = zeros(ComplexF64, M.total_len)
    for k in 1:nk
        nf = length(frz_c[k]); nv = nrv[k]; nc = nrc[k]
        ord_v = sortperm(E_c[k][v_ids[k]])
        v_ids[k] = v_ids[k][ord_v]
        ord_c = sortperm(E_c[k][c_ids[k]])
        c_ids[k] = c_ids[k][ord_c]
        tgt_set = Set(tgt_c[k])
        ut_v_local[k] = [i for (i, b) in enumerate(v_ids[k]) if b in tgt_set]
        ut_c_local[k] = [i for (i, b) in enumerate(c_ids[k]) if b in tgt_set]
        function _init_pool_q(sub_U::AbstractMatrix{ComplexF64}, npool::Int, ntake::Int, side::Symbol)
            Q0 = zeros(ComplexF64, npool, ntake)
            ntake == 0 && return Q0
            f_sub = _robust_svd(Matrix{ComplexF64}(sub_U); full=true)
            thr = 1e-6 * max(1.0, isempty(f_sub.S) ? 0.0 : f_sub.S[1])
            nkeep = min(ntake, count(>(thr), f_sub.S))
            if nkeep > 0
                Q0[:, 1:nkeep] .= f_sub.U[:, 1:nkeep]
            end
            if nkeep < ntake
                # Complete rank-deficient directions from nearest-energy canonical bands
                cand = side == :top ? collect(npool:-1:1) : collect(1:npool)
                col = nkeep
                for r_idx in cand
                    col >= ntake && break
                    v = zeros(ComplexF64, npool)
                    v[r_idx] = 1.0
                    for j in 1:col
                        v .-= dot(@view(Q0[:, j]), v) .* @view(Q0[:, j])
                    end
                    nv_norm = norm(v)
                    if nv_norm > 1e-8
                        col += 1
                        Q0[:, col] .= v ./ nv_norm
                    end
                end
            end
            return Q0
        end
        Qv0 = _init_pool_q(@view(U_c[k][v_ids[k], :]), nuv[k], nv, :top)
        Qc0 = _init_pool_q(@view(U_c[k][c_ids[k], :]), nuc[k], nc, :bottom)
        if nv > 0; _view_Qv(M, x0, k) .= Qv0; end
        if nc > 0; _view_Qc(M, x0, k) .= Qc0; end
        V0 = zeros(ComplexF64, nb_c, nw)
        for (j, r) in enumerate(frz_c[k]); V0[r, j] = 1.0; end
        if nv > 0; V0[v_ids[k], nf+1:nf+nv] .= Qv0; end
        if nc > 0; V0[c_ids[k], nf+nv+1:nw] .= Qc0; end
        A_g = V0' * U_c[k]
        f_g = _robust_svd(A_g)
        _view_Ws(M, x0, k) .= f_g.U * f_g.Vt
    end
    has_ut = any(k -> !isempty(ut_v_local[k]) || !isempty(ut_c_local[k]), 1:nk)
    lam_buf = zeros(Float64, nk)
    use_dos_s = (dos_weight > 0.0) && !isnothing(target_window_eV)
    use_pmiss_s = (proj_miss_weight > 0.0) && !isnothing(target_window_eV)
    dos_buf_s = zeros(Float64, nk); pmiss_buf_s = zeros(Float64, nk)
    dos_es_s = Float64[]; dos_ws_s = Float64[]; dos_ao_s = Vector{Float64}[]
    if use_dos_s
        wlo_ds, whi_ds = target_window_eV
        ef_ds = isnothing(fermi_level_eV) ? 0.5 * (wlo_ds + whi_ds) : Float64(fermi_level_eV)
        dos_es_s, dos_ws_s = SpectralCoverage.build_dos_energy_samples(wlo_ds, whi_ds, ef_ds; n_pts=dos_n_samples)
        dos_ao_s = [SpectralCoverage.cumulative_dos_ao(E_c[k], dos_es_s, wlo_ds, dos_tau_eV) for k in 1:nk]
    end
    pmiss_rows_s = Vector{Int}[]; pmiss_wts_s = Vector{Float64}[]
    if use_pmiss_s
        wlo_pms, whi_pms = target_window_eV
        ef_pms = isnothing(fermi_level_eV) ? 0.5 * (wlo_pms + whi_pms) : Float64(fermi_level_eV)
        for k in 1:nk
            fset_k = Set(frz_c[k])
            rr = Int[i for i in eachindex(E_c[k]) if !(i in fset_k) && wlo_pms <= E_c[k][i] <= whi_pms]
            push!(pmiss_rows_s, rr)
            push!(pmiss_wts_s, OuterBufferPolicy.fermi_target_weights(E_c[k], rr, ef_pms))
        end
    end

    function make_fg(sform_stage::String)
        return function fg!(F, G, x::AbstractVector{ComplexF64})
            fill!(U_buf, zero(ComplexF64))
            foreach_k(nk) do k, _
                @inbounds begin
                    frz = frz_c[k]; nf = length(frz); nv = nrv[k]; nc = nrc[k]
                    Wk = _view_Ws(M, x, k)
                    for c in 1:nw, (j, r) in enumerate(frz)
                        U_buf[r, c, k] = Wk[j, c]
                    end
                    if nv > 0
                        Qv = _view_Qv(M, x, k)
                        Uv = Uv_buf[k]
                        mul!(Uv, Qv, @view(Wk[nf+1:nf+nv, :]))
                        vk = v_ids[k]
                        for c in 1:nw, (i, r) in enumerate(vk)
                            U_buf[r, c, k] = Uv[i, c]
                        end
                    end
                    if nc > 0
                        Qc = _view_Qc(M, x, k)
                        Uc = Uc_buf[k]
                        mul!(Uc, Qc, @view(Wk[nf+nv+1:nw, :]))
                        ck = c_ids[k]
                        for c in 1:nw, (i, r) in enumerate(ck)
                            U_buf[r, c, k] = Uc[i, c]
                        end
                    end
                end
            end
            val = omega_and_grad!(ws, F, isnothing(G) ? nothing : GU_buf, U_buf; spread_form=sform_stage)
            if !isnothing(F) && has_ut && lambda > 0.0
                foreach_k(nk) do k, _
                    @inbounds begin
                        lk = 0.0
                        utv = ut_v_local[k]
                        if nrv[k] > 0 && !isempty(utv)
                            Qv = _view_Qv(M, x, k)
                            s = 0.0
                            for j in 1:nrv[k], idx in utv
                                s += abs2(Qv[idx, j])
                            end
                            lk += lambda * scale_lam * (length(utv) - s)
                        end
                        utc = ut_c_local[k]
                        if nrc[k] > 0 && !isempty(utc)
                            Qc = _view_Qc(M, x, k)
                            s = 0.0
                            for j in 1:nrc[k], idx in utc
                                s += abs2(Qc[idx, j])
                            end
                            lk += lambda * scale_lam * (length(utc) - s)
                        end
                        lam_buf[k] = lk
                    end
                end
                @inbounds for k in 1:nk
                    val += lam_buf[k]
                end
            end
            if !isnothing(F) && (use_dos_s || use_pmiss_s)
                foreach_k(nk) do k, _
                    if use_dos_s
                        wlo_ds, _ = target_window_eV
                        dos_buf_s[k] = SpectralCoverage.cumulative_dos_penalty_and_grad!(
                            nothing, @view(U_buf[:, :, k]), E_c[k], dos_es_s, dos_ws_s,
                            dos_ao_s[k], wlo_ds, dos_tau_eV, dos_weight * scale_lam,
                        )
                    end
                    if use_pmiss_s && !isempty(pmiss_rows_s[k])
                        pmiss_buf_s[k] = SpectralCoverage.projection_miss_penalty_and_grad!(
                            nothing, @view(U_buf[:, :, k]), pmiss_rows_s[k], pmiss_wts_s[k],
                            proj_miss_weight * scale_lam,
                        )
                    end
                end
                @inbounds for k in 1:nk
                    use_dos_s && (val += dos_buf_s[k])
                    use_pmiss_s && !isempty(pmiss_rows_s[k]) && (val += pmiss_buf_s[k])
                end
            end
            if !isnothing(G)
                if use_dos_s || use_pmiss_s
                    foreach_k(nk) do k, _
                        if use_dos_s
                            wlo_ds, _ = target_window_eV
                            SpectralCoverage.cumulative_dos_penalty_and_grad!(
                                @view(GU_buf[:, :, k]), @view(U_buf[:, :, k]), E_c[k], dos_es_s, dos_ws_s,
                                dos_ao_s[k], wlo_ds, dos_tau_eV, dos_weight * scale_lam,
                            )
                        end
                        if use_pmiss_s && !isempty(pmiss_rows_s[k])
                            SpectralCoverage.projection_miss_penalty_and_grad!(
                                @view(GU_buf[:, :, k]), @view(U_buf[:, :, k]), pmiss_rows_s[k], pmiss_wts_s[k],
                                proj_miss_weight * scale_lam,
                            )
                        end
                    end
                end
                fill!(G, zero(ComplexF64))
                c_lam = -2.0 * lambda * scale_lam
                foreach_k(nk) do k, _
                    @inbounds begin
                        frz = frz_c[k]; nf = length(frz); nv = nrv[k]; nc = nrc[k]
                        GUk = @view(GU_buf[:, :, k])
                        Wk = _view_Ws(M, x, k); GWk = _view_Ws(M, G, k)
                        for c in 1:nw, (j, r) in enumerate(frz)
                            GWk[j, c] = GUk[r, c]
                        end
                        if nv > 0
                            Qv = _view_Qv(M, x, k); GQv = _view_Qv(M, G, k)
                            GUv = GUv_buf[k]; vk = v_ids[k]
                            for c in 1:nw, (i, r) in enumerate(vk)
                                GUv[i, c] = GUk[r, c]
                            end
                            Wqv = @view(Wk[nf+1:nf+nv, :])
                            mul!(@view(GWk[nf+1:nf+nv, :]), Qv', GUv)
                            mul!(GQv, GUv, Wqv')
                            if has_ut && lambda > 0.0 && !isempty(ut_v_local[k])
                                for j in 1:nv, idx in ut_v_local[k]
                                    GQv[idx, j] += c_lam * Qv[idx, j]
                                end
                            end
                        end
                        if nc > 0
                            Qc = _view_Qc(M, x, k); GQc = _view_Qc(M, G, k)
                            GUc = GUc_buf[k]; ck = c_ids[k]
                            for c in 1:nw, (i, r) in enumerate(ck)
                                GUc[i, c] = GUk[r, c]
                            end
                            Wqc = @view(Wk[nf+nv+1:nw, :])
                            mul!(@view(GWk[nf+nv+1:nw, :]), Qc', GUc)
                            mul!(GQc, GUc, Wqc')
                            if has_ut && lambda > 0.0 && !isempty(ut_c_local[k])
                                for j in 1:nc, idx in ut_c_local[k]
                                    GQc[idx, j] += c_lam * Qc[idx, j]
                                end
                            end
                        end
                    end
                end
            end
            return isnothing(F) ? nothing : val
        end
    end

    t0 = time()
    method = optimizer == "cg" ? Optim.ConjugateGradient(manifold=M) : Optim.LBFGS(manifold=M, m=lbfgs_m)
    # Compare SCDM-projected gauge (x0) against clean block-identity gauge (x_id) on bounded
    # standard spread, picking the lower-spread seed automatically before warm-starting.
    x_id = copy(x0)
    for k in 1:nk
        _view_Ws(M, x_id, k) .= Matrix{ComplexF64}(I, nw, nw)
    end
    fg_std = make_fg("standard")
    x_start = fg_std(1.0, nothing, x_id) < fg_std(1.0, nothing, x0) ? x_id : copy(x0)
    warm_iters_actual = 0
    warm_f_calls = 0
    warm_g_calls = 0
    warm_seconds_actual = 0.0
    warm_stop_reason = nothing
    if spread_form == "log" && warmstart_iters > 0
        tw0 = time()
        w_opts = if disable_early_stop
            Optim.Options(iterations=warmstart_iters, time_limit=warmstart_seconds,
                          g_abstol=-1.0, g_reltol=-1.0, f_abstol=-1.0, f_reltol=-1.0,
                          x_abstol=-1.0, x_reltol=-1.0, allow_f_increases=true)
        else
            Optim.Options(iterations=warmstart_iters, time_limit=warmstart_seconds,
                          g_tol=1e-4, f_tol=0.0, allow_f_increases=true)
        end
        res_w = Optim.optimize(Optim.only_fg!(fg_std), x_start, method, w_opts)
        warm_seconds_actual = time() - tw0
        x_start = copy(Optim.minimizer(res_w))
        warm_iters_actual = Optim.iterations(res_w)
        warm_f_calls = Optim.f_calls(res_w)
        warm_g_calls = Optim.g_calls(res_w)
        warm_conv = (!disable_early_stop && Optim.converged(res_w))
        warm_stop_reason = warm_conv ? "optimizer_criterion" : (warm_seconds_actual >= warmstart_seconds ? "time_limit" : (warm_iters_actual >= warmstart_iters ? "iteration_limit" : "early_stop"))
    end

    fg_main = make_fg(spread_form)
    init_obj = fg_main(1.0, nothing, x_start)
    rem_sec = isinf(seconds) ? Inf : max(1.0, seconds - (time() - t0))
    main_opts = if disable_early_stop
        Optim.Options(iterations=iters, time_limit=rem_sec,
                      g_abstol=-1.0, g_reltol=-1.0, f_abstol=-1.0, f_reltol=-1.0,
                      x_abstol=-1.0, x_reltol=-1.0, allow_f_increases=true)
    else
        Optim.Options(iterations=iters, time_limit=rem_sec, g_tol=g_tol, f_tol=0.0, allow_f_increases=true)
    end
    res = Optim.optimize(Optim.only_fg!(fg_main), x_start, method, main_opts)
    elapsed = time() - t0
    xmin = Optim.minimizer(res)
    final_obj = fg_main(1.0, nothing, xmin)

    g_final = similar(xmin)
    fg_main(nothing, g_final, xmin)
    Optim.project_tangent!(M, g_final, xmin)
    grad_q = maximum(max(nrv[k] > 0 ? maximum(abs, _view_Qv(M, g_final, k)) : 0.0,
                         nrc[k] > 0 ? maximum(abs, _view_Qc(M, g_final, k)) : 0.0) for k in 1:nk)
    grad_w = maximum(maximum(abs, _view_Ws(M, g_final, k)) for k in 1:nk)
    grad_inf = max(grad_q, grad_w)

    U_out = Vector{Matrix{ComplexF64}}(undef, nk)
    drift_max = 0.0
    for k in 1:nk
        Uf = zeros(ComplexF64, nb_orig, nw)
        Uf[act_union, :] .= @view(U_buf[:, :, k])
        U_out[k] = Uf
        drift_max = max(drift_max, norm(Uf * Uf' - U_init[k] * U_init[k]'))
    end

    jm_iters = Optim.iterations(res)
    jm_f_calls = warm_f_calls + Optim.f_calls(res)
    jm_g_calls = warm_g_calls + Optim.g_calls(res)
    jm_conv = (!disable_early_stop && grad_inf <= g_tol)
    jm_stop = jm_conv ? "optimizer_criterion" : (elapsed >= seconds ? "time_limit" : (jm_iters >= iters ? "iteration_limit" : "early_stop"))
    audit = Dict(
        "mode" => "split_joint_manifold",
        "optimizer" => optimizer,
        "manifold" => "split_grassmann_v_x_c_x_unitary",
        "nrv_min" => minimum(nrv),
        "nrv_max" => maximum(nrv),
        "nrc_min" => minimum(nrc),
        "nrc_max" => maximum(nrc),
        "warmstart_iterations" => warm_iters_actual,
        "warmstart_seconds" => warm_seconds_actual,
        "warmstart_stop_reason" => warm_stop_reason,
        "warmstart_f_calls" => warm_f_calls,
        "warmstart_g_calls" => warm_g_calls,
        "iterations" => jm_iters,
        "f_calls" => jm_f_calls,
        "g_calls" => jm_g_calls,
        "n_f_g_calls" => jm_f_calls + jm_g_calls,
        "converged" => jm_conv,
        "projected_gradient_inf" => grad_inf,
        "projected_gradient_Q_inf" => grad_q,
        "projected_gradient_W_inf" => grad_w,
        "g_tol" => g_tol,
        "stop_reason" => jm_stop,
        "seconds" => elapsed,
        "joint_iterations" => jm_iters,
        "joint_converged" => jm_conv,
        "joint_projected_gradient_inf" => grad_inf,
        "joint_stop_reason" => jm_stop,
        "joint_seconds" => elapsed,
        "initial_objective" => init_obj,
        "final_objective" => final_obj,
        "subspace_projector_drift_max" => drift_max,
        "target_fidelity_loss_final" => (has_ut ? sum(begin; lk = 0.0; if nrv[k] > 0 && !isempty(ut_v_local[k]); Qv = _view_Qv(M, xmin, k); lk += length(ut_v_local[k]) - sum(abs2, @view(Qv[ut_v_local[k], :])); end; if nrc[k] > 0 && !isempty(ut_c_local[k]); Qc = _view_Qc(M, xmin, k); lk += length(ut_c_local[k]) - sum(abs2, @view(Qc[ut_c_local[k], :])); end; lk; end for k in 1:nk) / max(1, sum(length(ut_v_local[k]) + length(ut_c_local[k]) for k in 1:nk)) : 0.0),
        "W0" => W0,
        "lambda" => 0.0,
        "prox" => 0.0,
        "contraction" => cstats,
    )
    if !isnothing(trs_partners) && !isnothing(trs_B_bloch)
        trs_symmetrize_subspace!(U_out, trs_partners, trs_B_bloch, frozen_ids; has_frozen=any(!isempty, frozen_ids))
        audit["trs_subspace_symmetrized"] = true
    end
    return U_out, audit
end

include("tail_objective.jl")
include(joinpath(@__DIR__, "workflow", "outer_buffer_policy.jl"))
include(joinpath(@__DIR__, "workflow", "spectral_coverage.jl"))
include(joinpath(@__DIR__, "workflow", "side_ghost.jl"))
using .OuterBufferPolicy
using .SpectralCoverage

end # module subspace_opt
