# Tasks 65 & 66: Divergence k-point finder and gauge-consistent local H0 / (H0+P)/2 / P probe.
module ShiftedProbe

using LinearAlgebra
using Random

include(joinpath(@__DIR__, "edge_match.jl"))
using .EdgeMatch

export separate_defect_counts, defect_rank_key,
       cluster_multiplicities, compare_cluster_multiplicities,
       is_build_mesh_point, select_probe_indices,
       compute_local_gauge_matrices, evaluate_probe_trigger, probe_local_projection,
       sample_ordinary_kpoints, select_divergent_from_spectra, find_divergent_kpoints

_gi(d::AbstractDict, k::AbstractString, def::Int=0) = Int(something(get(d, k, def), def))
_gf(d::AbstractDict, k::AbstractString, def::Float64=Inf) = Float64(something(get(d, k, def), def))

"""Separate defect counts from `edge_match`; keeps near-E_F spur & miss separate so they never cancel."""
function separate_defect_counts(em::AbstractDict)
    nsp = _gi(em, "near_ef_spurious"); nms = _gi(em, "near_ef_missing")
    dsp = _gi(em, "deep_spurious");    dms = _gi(em, "deep_missing")
    sp  = _gi(em, "true_spurious");    ms  = _gi(em, "true_missing")
    return (; near_sp=nsp, near_ms=nms, near_clean=(nsp == 0 && nms == 0), near_tot=nsp + nms,
              deep_sp=dsp, deep_ms=dms, deep_tot=dsp + dms, sp, ms, total=sp + ms, rms=_gf(em, "rms_meV"))
end

"""Lexicographic key: near-E_F clean (sp & ms separately) -> deep -> total -> RMS<=tol -> RMS."""
function defect_rank_key(em::AbstractDict; tol_meV::Float64=10.0)
    d = separate_defect_counts(em)
    return (d.near_clean ? 0 : 1, d.near_tot, d.near_sp, d.near_ms,
            d.deep_tot, d.total, d.rms > tol_meV ? 1 : 0, round(d.rms; digits=4))
end

"""Group sorted eigenvalues in `[lo, hi]` into tight near-degenerate clusters `(c_lo, c_hi, mult)`."""
function cluster_multiplicities(evals::AbstractVector{<:Real}, lo::Float64, hi::Float64; gap::Float64=0.002)
    vals = sort(Float64[x for x in evals if lo <= x <= hi])
    isempty(vals) && return Tuple{Float64,Float64,Int}[]
    out = Tuple{Float64,Float64,Int}[]
    c_lo = vals[1]; c_hi = vals[1]; cnt = 1
    for i in 2:length(vals)
        if vals[i] - c_hi <= gap
            c_hi = vals[i]; cnt += 1
        else
            push!(out, (c_lo, c_hi, cnt))
            c_lo = vals[i]; c_hi = vals[i]; cnt = 1
        end
    end
    push!(out, (c_lo, c_hi, cnt))
    return out
end

function _cl_diff_1way(ea::Vector{Float64}, eb::Vector{Float64}, ilo::Float64, ihi::Float64, gap::Float64, pad::Float64)
    diff = 0
    for (c_lo, c_hi, na) in cluster_multiplicities(ea, ilo, ihi; gap=gap)
        lo_b, hi_b = c_lo - pad, c_hi + pad
        count(x -> lo_b <= x <= hi_b, ea) == na || continue
        diff += abs(na - count(x -> lo_b <= x <= hi_b, eb))
    end
    return diff
end

"""Compare isolated near-degenerate cluster multiplicities strictly in interior `[wlo+edge, whi-edge]`."""
function compare_cluster_multiplicities(ref_e::AbstractVector{<:Real}, mod_e::AbstractVector{<:Real},
                                        wlo::Float64, whi::Float64; edge::Float64=0.015,
                                        gap::Float64=0.002, pad::Float64=0.006)
    ilo, ihi = wlo + edge, whi - edge
    ilo >= ihi && return 0
    ea = sort(Float64[x for x in ref_e if (ilo - 2 * pad) <= x <= (ihi + 2 * pad)])
    eb = sort(Float64[x for x in mod_e if (ilo - 2 * pad) <= x <= (ihi + 2 * pad)])
    return max(_cl_diff_1way(ea, eb, ilo, ihi, gap, pad), _cl_diff_1way(eb, ea, ilo, ihi, gap, pad))
end

"""Return true if fractional k-point lies on periodic build mesh `mesh`."""
function is_build_mesh_point(k::AbstractVector{<:Real}, mesh; tol::Float64=1e-6)
    return all(a -> Int(mesh[a]) <= 1 || abs(Float64(k[a]) * Int(mesh[a]) - round(Float64(k[a]) * Int(mesh[a]))) < tol, 1:3)
end

function _interp_weights(k::AbstractVector{<:Real}, m)
    nr = length(m.Rs); inv_nk = 1.0 / m.nk
    w = Vector{ComplexF64}(undef, m.nk)
    @inbounds for b in 1:m.nk
        d1 = Float64(k[1]) - Float64(m.kb[b][1])
        d2 = Float64(k[2]) - Float64(m.kb[b][2])
        d3 = Float64(k[3]) - Float64(m.kb[b][3])
        s = zero(ComplexF64)
        for i in 1:nr
            r = m.Rs[i]
            s += cis(2π * (d1 * r[1] + d2 * r[2] + d3 * r[3])) / Float64(m.degs[i])
        end
        w[b] = s * inv_nk
    end
    return w
end

function _eval_h0_only(m, ks::AbstractVector{<:AbstractVector{<:Real}})
    out = Vector{Vector{Float64}}(undef, length(ks))
    for (ik, k) in enumerate(ks)
        f = _interp_weights(k, m); HW = zeros(ComplexF64, m.nw, m.nw)
        for b in 1:m.nk
            abs(f[b]) < 1e-12 && continue
            @views HW .+= f[b] .* m.Hb[:, :, b]
        end
        out[ik] = eigvals(Hermitian(0.5 .* (HW .+ HW')))
    end
    return out
end

function _score_subset(ref_data::AbstractDict, evals_sub::AbstractVector, idxs::AbstractVector{Int};
                       edge::Float64=0.015, max_in::Float64=0.050, local_half::Float64=0.05)
    sub = Dict{String,Any}("window"=>ref_data["window"], "ef"=>ref_data["ef"],
                           "true_ef"=>get(ref_data, "true_ef", ref_data["ef"]),
                           "ref_full"=>[ref_data["ref_full"][i] for i in idxs])
    return EdgeMatch.score_reference(sub, evals_sub; edge=edge, max_in=max_in, local_half=local_half)
end

"""Select internal defect points + `n_normal` normal points (excluding build mesh points)."""
function select_probe_indices(ref_data::AbstractDict, base_evals::AbstractVector;
                              mesh=nothing, n_normal::Int=2, edge::Float64=0.015,
                              max_in::Float64=0.050, local_half::Float64=0.05)
    ks = [Float64.(k) for k in ref_data["points"]]
    wlo, whi = Float64(ref_data["window"][1]), Float64(ref_data["window"][2])
    def_idxs = Int[]; norm_rms = Tuple{Float64,Int}[]
    for ik in eachindex(ks)
        (!isnothing(mesh) && is_build_mesh_point(ks[ik], mesh)) && continue
        ao = Float64[Float64(x) for x in ref_data["ref_full"][ik]]
        (!isempty(ao) && minimum(ao) < wlo && maximum(ao) > whi) || (ao = filter(x -> wlo <= x <= whi, ao))
        pairs, a, w, ain, winm = EdgeMatch.match_with_edge(ao, Float64.(base_evals[ik]), wlo, whi; edge=edge, max_in=max_in)
        pa = Set(p[1] for p in pairs); pw = Set(p[2] for p in pairs)
        if any(i -> ain[i] && !(i in pa), eachindex(a)) || any(j -> winm[j] && !(j in pw), eachindex(w))
            push!(def_idxs, ik)
        else
            errs = Float64[(w[j] - a[i]) * 1000.0 for (i, j) in pairs if (ain[i] || winm[j])]
            push!(norm_rms, (isempty(errs) ? 0.0 : sqrt(sum(abs2, errs) / length(errs)), ik))
        end
    end
    sort!(norm_rms; by=first, rev=true)
    kn = isempty(def_idxs) ? max(n_normal, 3) : n_normal
    norm_idxs = [x[2] for x in norm_rms[1:min(kn, length(norm_rms))]]
    return (; probe_idxs=sort!(unique(vcat(def_idxs, norm_idxs))), defect_idxs=def_idxs, normal_idxs=norm_idxs)
end

"""Gauge-consistent `H0(k)`, `(H0(k)+P(k))/2`, `P(k)` in memory (matrix average, never sorted-energy average)."""
function compute_local_gauge_matrices(m, W::Array{ComplexF64,3}, d_solver, bloch_sparse_fn, k::AbstractVector{<:Real})
    f = _interp_weights(k, m)
    Q = zeros(ComplexF64, m.n_ao, m.nw); HW = zeros(ComplexF64, m.nw, m.nw)
    for b in 1:m.nk
        abs(f[b]) < 1e-12 && continue
        @views Q .+= f[b] .* W[:, :, b]
        @views HW .+= f[b] .* m.Hb[:, :, b]
    end
    H0 = 0.5 .* (HW .+ HW')
    Sk = bloch_sparse_fn(d_solver.S, k); Hk = bloch_sparse_fn(d_solver.H, k)
    Fg = eigen(Hermitian(Q' * (Sk * Q)))
    Qt = Q * (Fg.vectors * ((1.0 ./ sqrt.(max.(Fg.values, 1e-12))) .* Fg.vectors'))
    P_raw = Qt' * (Hk * Qt)
    P = 0.5 .* (P_raw .+ P_raw')
    H_half = 0.5 .* (H0 .+ P)
    return (; H0, H_half, P,
              e_H0=eigvals(Hermitian(H0)), e_half=eigvals(Hermitian(H_half)), e_P=eigvals(Hermitian(P)),
              gram_min=Float64(minimum(Fg.values)), gram_max=Float64(maximum(Fg.values)),
              delta_norm_eV=opnorm(P .- H0))
end

function _improves_defects(c, b, cl_c::Int, cl_b::Int, tol_meV::Float64)
    (c.near_sp > b.near_sp || c.near_ms > b.near_ms) && return false
    c.rms > max(tol_meV, b.rms + 1.5) && return false
    better = (c.near_tot < b.near_tot) || (c.deep_tot < b.deep_tot && c.total <= b.total) ||
             (c.ms < b.ms && c.sp <= b.sp) || (c.total < b.total) || (c.total == b.total && cl_c < cl_b)
    return better && (c.rms <= tol_meV || c.rms < b.rms)
end

"""Task 66 trigger & alpha-direction hint from gauge-consistent `H0`, `(H0+P)/2`, `P` metrics."""
function evaluate_probe_trigger(base_em_full::AbstractDict, em_H0::AbstractDict,
                                em_half::AbstractDict, em_P::AbstractDict;
                                tol_meV::Float64=10.0, cl_H0::Int=0, cl_half::Int=0, cl_P::Int=0,
                                corr_cost_s::Float64=NaN, refine_cost_s::Float64=NaN)
    bf = separate_defect_counts(base_em_full); b = separate_defect_counts(em_H0)
    h  = separate_defect_counts(em_half);      p = separate_defect_counts(em_P)
    _d(x, cl=nothing) = isnothing(cl) ?
        Dict("rms"=>x.rms,"sp"=>x.sp,"ms"=>x.ms,"near_sp"=>x.near_sp,"near_ms"=>x.near_ms,"deep_sp"=>x.deep_sp,"deep_ms"=>x.deep_ms) :
        Dict("rms"=>x.rms,"sp"=>x.sp,"ms"=>x.ms,"near_sp"=>x.near_sp,"near_ms"=>x.near_ms,"cl_diff"=>cl)
    _ret(act::Symbol, rsn::String, al::Vector{Float64}) = (;
        viable=(act == :run_correction), action=act, reason=rsn, suggested_alphas=al,
        summary=Dict{String,Any}("action"=>String(act), "viable"=>(act == :run_correction), "reason"=>rsn,
                                 "suggested_alphas"=>al, "base_full"=>_d(bf), "probe_H0"=>_d(b, cl_H0),
                                 "probe_half"=>_d(h, cl_half), "probe_P"=>_d(p, cl_P)))
    (bf.rms <= tol_meV && bf.total == 0) && return _ret(:deliver_base, "internal_clean_within_tol", Float64[])
    (bf.near_clean && bf.deep_tot == 0 && bf.total <= 2 && bf.rms <= tol_meV) &&
        return _ret(:keep_edge_residual, "edge_only_residual_ef_clean", Float64[])
    if bf.total == 0 && bf.rms > tol_meV
        hg, pg = b.rms - h.rms, b.rms - p.rms
        hok = h.total == 0 && hg > 0.25 && (h.rms <= tol_meV || (bf.rms - hg) <= tol_meV)
        pok = p.total == 0 && pg > 0.25 && (p.rms <= tol_meV || (bf.rms - pg) <= tol_meV)
        (!hok && !pok) && return _ret(:adjust_nw_nb_mesh, "projection_cannot_reduce_rms_within_tol", Float64[])
        (isfinite(corr_cost_s) && isfinite(refine_cost_s) && corr_cost_s > refine_cost_s) &&
            return _ret(:adjust_nw_nb_mesh, "mesh_refine_cheaper_than_correction", Float64[])
        hok && !pok && return _ret(:run_correction, "half_projection_reduces_rms_within_tol", [0.5, 1.0])
        !hok && pok && return _ret(:run_correction, "full_projection_reduces_rms_within_tol", [1.0, 0.5])
        return _ret(:run_correction, "projection_reduces_rms_within_tol", h.rms <= p.rms ? [0.5, 1.0] : [1.0, 0.5])
    end
    hok = _improves_defects(h, b, cl_half, cl_H0, tol_meV)
    pok = _improves_defects(p, b, cl_P, cl_H0, tol_meV)
    p_spur = (p.sp > b.sp) || (p.near_sp > b.near_sp) || (p.sp > h.sp)
    (!hok && !pok) && return _ret(:adjust_nw_nb_mesh, "local_projections_no_benefit", Float64[])
    (isfinite(corr_cost_s) && isfinite(refine_cost_s) && corr_cost_s > refine_cost_s) &&
        return _ret(:adjust_nw_nb_mesh, "mesh_refine_cheaper_than_correction", Float64[])
    if hok && (!pok || p_spur)
        return _ret(:run_correction, "half_projection_recovers_full_adds_spurious", [0.5, 0.75, 1.0])
    elseif !hok && pok
        return _ret(:run_correction, "full_projection_recovers_only", [1.0, 0.75, 0.5])
    elseif (p.total < h.total) || (p.ms < h.ms)
        return _ret(:run_correction, "both_recover_prefer_full", [1.0, 0.75, 0.5])
    elseif (h.total < p.total) || (h.sp < p.sp)
        return _ret(:run_correction, "both_recover_prefer_half", [0.5, 0.75, 1.0])
    else
        return _ret(:run_correction, "both_projections_recover", h.rms <= p.rms ? [0.5, 0.75, 1.0] : [1.0, 0.75, 0.5])
    end
end

"""Task 66 local probe on defect points + `n_normal` normal points; evaluates H0, (H0+P)/2, P in memory."""
function probe_local_projection(m, W::Array{ComplexF64,3}, d_solver, bloch_sparse_fn,
                                ref::AbstractDict, base_em::AbstractDict;
                                base_evals::Union{Nothing,AbstractVector}=nothing,
                                tol_meV::Float64=10.0, n_normal::Int=2,
                                edge::Float64=0.015, max_in::Float64=0.050, local_half::Float64=0.05,
                                corr_cost_s::Float64=NaN, refine_cost_s::Float64=NaN)
    t0 = time(); bf = separate_defect_counts(base_em)
    if (bf.rms <= tol_meV && bf.total == 0) || (bf.near_clean && bf.deep_tot == 0 && bf.total <= 2 && bf.rms <= tol_meV)
        dec = evaluate_probe_trigger(base_em, base_em, base_em, base_em; tol_meV, corr_cost_s, refine_cost_s)
        return (; dec.viable, dec.action, dec.reason, dec.suggested_alphas, probe_idxs=Int[],
                  em_H0=base_em, em_half=base_em, em_P=base_em,
                  cluster_diffs=(; H0=0, half=0, P=0), timing_s=round(time() - t0; digits=3), dec.summary)
    end
    ks = [Float64.(k) for k in ref["points"]]
    mesh = hasproperty(m, :mesh_L) ? m.mesh_L : nothing
    ev_b = isnothing(base_evals) ? _eval_h0_only(m, ks) : base_evals
    sel = select_probe_indices(ref, ev_b; mesh, n_normal, edge, max_in, local_half)
    pidxs = sel.probe_idxs; wlo, whi = Float64(ref["window"][1]), Float64(ref["window"][2])
    ev_H0 = Vector{Vector{Float64}}(undef, length(pidxs))
    ev_hf = Vector{Vector{Float64}}(undef, length(pidxs))
    ev_P  = Vector{Vector{Float64}}(undef, length(pidxs))
    cl_H0 = 0; cl_hf = 0; cl_P = 0
    for (j, ik) in enumerate(pidxs)
        g = compute_local_gauge_matrices(m, W, d_solver, bloch_sparse_fn, ks[ik])
        ev_H0[j] = g.e_H0; ev_hf[j] = g.e_half; ev_P[j] = g.e_P
        ao = Float64[Float64(x) for x in ref["ref_full"][ik]]
        cl_H0 += compare_cluster_multiplicities(ao, g.e_H0, wlo, whi; edge)
        cl_hf += compare_cluster_multiplicities(ao, g.e_half, wlo, whi; edge)
        cl_P  += compare_cluster_multiplicities(ao, g.e_P, wlo, whi; edge)
    end
    em_H0 = _score_subset(ref, ev_H0, pidxs; edge, max_in, local_half)
    em_hf = _score_subset(ref, ev_hf, pidxs; edge, max_in, local_half)
    em_P  = _score_subset(ref, ev_P,  pidxs; edge, max_in, local_half)
    dec = evaluate_probe_trigger(base_em, em_H0, em_hf, em_P;
                                 tol_meV, cl_H0, cl_half=cl_hf, cl_P, corr_cost_s, refine_cost_s)
    dt = round(time() - t0; digits=3)
    dec.summary["probe_idxs"] = pidxs; dec.summary["defect_idxs"] = sel.defect_idxs
    dec.summary["normal_idxs"] = sel.normal_idxs; dec.summary["timing_s"] = dt
    return (; dec.viable, dec.action, dec.reason, dec.suggested_alphas, probe_idxs=pidxs,
              em_H0, em_half=em_hf, em_P, cluster_diffs=(; H0=cl_H0, half=cl_hf, P=cl_P),
              timing_s=dt, dec.summary)
end

_dist1(x::Float64, y::Float64) = (d = abs(mod(x - y, 1.0)); min(d, 1.0 - d))
_equiv_k(k1, k2, thr::Float64) = all(a -> _dist1(Float64(k1[a]), Float64(k2[a])) < thr, 1:3) ||
                                 all(a -> _dist1(Float64(k1[a]), -Float64(k2[a])) < thr, 1:3)

"""Deterministic ordinary k-points strictly avoiding build mesh `mesh` and `exclude_ks`."""
function sample_ordinary_kpoints(mesh, n::Int, exclude_ks::AbstractVector=Vector{Float64}[];
                                 seed::Int=20261222, min_frac::Float64=0.15, min_sep::Float64=0.03)
    rng = MersenneTwister(seed); act = [Int(mesh[a]) > 1 for a in 1:3]
    pts = Vector{Vector{Float64}}(); tries = 0
    while length(pts) < n && tries < 200_000
        tries += 1
        k = [act[a] ? rand(rng) : 0.0 for a in 1:3]
        all(a -> !act[a] || abs(k[a] * Int(mesh[a]) - round(k[a] * Int(mesh[a]))) < min_frac, 1:3) && continue
        any(p -> _equiv_k(k, p, min_sep), exclude_ks) && continue
        any(p -> _equiv_k(k, p, min_sep), pts) && continue
        push!(pts, k)
    end
    return pts
end

"""Rank pre-evaluated ordinary k-points by divergence, filtering `edge`-buffer differences."""
function select_divergent_from_spectra(ks::AbstractVector, ev_a::AbstractVector, ev_b::AbstractVector,
                                       win::Tuple{Float64,Float64}, ef::Float64;
                                       n_pick::Int=4, edge::Float64=0.015, max_in::Float64=0.050,
                                       local_half::Float64=0.05, cluster_gap::Float64=0.002, min_sep::Float64=0.08)
    wlo, whi = win; rows = Dict{String,Any}[]; n_raw_count_diff = 0; n_edge_filtered = 0
    for ik in eachindex(ks)
        ea = Float64.(ev_a[ik]); eb = Float64.(ev_b[ik])
        ca = count(x -> wlo <= x <= whi, ea); cb = count(x -> wlo <= x <= whi, eb)
        raw_dc = abs(ca - cb); raw_dc > 0 && (n_raw_count_diff += 1)
        pairs, a, b, aina, inb = EdgeMatch.match_with_edge(ea, eb, wlo, whi; edge, max_in)
        pa = Set(p[1] for p in pairs); pb = Set(p[2] for p in pairs)
        ua = [i for i in eachindex(a) if aina[i] && !(i in pa)]
        ub = [j for j in eachindex(b) if inb[j] && !(j in pb)]
        unm_tot = length(ua) + length(ub)
        unm_near = count(i -> abs(a[i] - ef) <= local_half, ua) + count(j -> abs(b[j] - ef) <= local_half, ub)
        (raw_dc > 0 && unm_tot == 0) && (n_edge_filtered += 1)
        cl_diff = compare_cluster_multiplicities(ea, eb, wlo, whi; edge, gap=cluster_gap)
        near_d = 0.0; win_d = 0.0
        for (i, j) in pairs
            (aina[i] || inb[j]) || continue
            de = abs(b[j] - a[i]) * 1000.0
            de > win_d && (win_d = de)
            (abs(a[i] - ef) <= local_half || abs(b[j] - ef) <= local_half) && de > near_d && (near_d = de)
        end
        push!(rows, Dict{String,Any}("idx"=>ik, "k"=>Float64.(ks[ik]), "cnt_a"=>ca, "cnt_b"=>cb,
                                     "raw_dc"=>raw_dc, "unm_tot"=>unm_tot, "unm_near"=>unm_near,
                                     "cluster_mult_diff"=>cl_diff, "max_near_ef_diff_meV"=>round(near_d; digits=3),
                                     "max_win_diff_meV"=>round(win_d; digits=3)))
    end
    by_n = sort(rows; by=r -> (r["unm_near"], r["unm_tot"], r["cluster_mult_diff"], r["max_near_ef_diff_meV"], r["max_win_diff_meV"]), rev=true)
    by_w = sort(rows; by=r -> (r["unm_tot"], r["cluster_mult_diff"], r["max_win_diff_meV"], r["max_near_ef_diff_meV"]), rev=true)
    picked = Dict{String,Any}[]; ia = 1; ib = 1; take_near = true
    while length(picked) < n_pick && (ia <= length(by_n) || ib <= length(by_w))
        cand = nothing; list, idx = take_near ? (by_n, ia) : (by_w, ib)
        while idx <= length(list)
            r = list[idx]; idx += 1
            if !any(x -> _equiv_k(x["k"], r["k"], min_sep), picked)
                cand = r; break
            end
        end
        take_near ? (ia = idx) : (ib = idx)
        !isnothing(cand) && push!(picked, cand)
        take_near = !take_near
    end
    return (; kpoints=[r["k"] for r in picked], details=picked,
              n_scanned=length(ks), n_raw_count_diff, n_edge_filtered)
end

"""Task 65: compare two candidate operators on `n_scan` (~128) ordinary k-points avoiding build mesh."""
function find_divergent_kpoints(eval_fn_a, eval_fn_b, mesh, exclude_ks::AbstractVector,
                                win::Tuple{Float64,Float64}, ef::Float64;
                                n_scan::Int=128, n_pick::Int=4, seed::Int=20261222,
                                edge::Float64=0.015, max_in::Float64=0.050, local_half::Float64=0.05,
                                cluster_gap::Float64=0.002, min_frac::Float64=0.15, min_sep::Float64=0.08)
    ks = sample_ordinary_kpoints(mesh, n_scan, exclude_ks; seed, min_frac)
    return select_divergent_from_spectra(ks, eval_fn_a(ks), eval_fn_b(ks), win, ef;
                                         n_pick, edge, max_in, local_half, cluster_gap, min_sep)
end

end # module ShiftedProbe
