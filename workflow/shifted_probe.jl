# Tasks 65, 66 & 73: Divergence k-point finder, cost-aware staged tie-break, and gauge-consistent local probe.
module ShiftedProbe

using LinearAlgebra
using Random

include(joinpath(@__DIR__, "edge_match.jl"))
using .EdgeMatch

export separate_defect_counts, defect_rank_key, cluster_multiplicities, compare_cluster_multiplicities,
  is_build_mesh_point, filter_off_mesh_points, select_probe_indices,
  compute_local_gauge_matrices, evaluate_probe_trigger, probe_local_projection,
  sample_ordinary_kpoints, select_divergent_from_spectra, find_divergent_kpoints,
  plan_divergence_probe, run_staged_divergence_tiebreak

_gi(d::AbstractDict, k::AbstractString, def=0) = Int(something(get(d, k, def), def))
_gf(d::AbstractDict, k::AbstractString, def=Inf) = Float64(something(get(d, k, def), def))

"""Separate defect counts from `edge_match` (near-E_F spur & miss kept separate)."""
function separate_defect_counts(em::AbstractDict)
  nsp, nms = _gi(em, "near_ef_spurious"), _gi(em, "near_ef_missing")
  dsp, dms = _gi(em, "deep_spurious"), _gi(em, "deep_missing")
  sp, ms = _gi(em, "true_spurious"), _gi(em, "true_missing")
  (; near_sp=nsp, near_ms=nms, near_clean=(nsp == 0 && nms == 0), near_tot=nsp + nms,
     deep_sp=dsp, deep_ms=dms, deep_tot=dsp + dms, sp, ms, total=sp + ms, rms=_gf(em, "rms_meV"))
end

"""Lexicographic key: near-E_F clean (sp & ms separate) -> deep -> total -> RMS<=tol -> RMS."""
function defect_rank_key(em::AbstractDict; tol_meV=10.0)
  d = separate_defect_counts(em)
  (d.near_clean ? 0 : 1, d.near_tot, d.near_sp, d.near_ms, d.deep_tot, d.total, d.rms > tol_meV ? 1 : 0, round(d.rms; digits=4))
end

"""Group sorted eigenvalues in `[lo, hi]` into near-degenerate clusters `(c_lo, c_hi, mult)`."""
function cluster_multiplicities(evals::AbstractVector{<:Real}, lo::Real, hi::Real; gap=0.002)
  vals = sort(Float64[x for x in evals if lo <= x <= hi])
  isempty(vals) && return Tuple{Float64,Float64,Int}[]
  out = Tuple{Float64,Float64,Int}[]; c_lo = c_hi = vals[1]; cnt = 1
  for i in 2:length(vals)
    if vals[i] - c_hi <= gap; c_hi = vals[i]; cnt += 1
    else; push!(out, (c_lo, c_hi, cnt)); c_lo = c_hi = vals[i]; cnt = 1; end
  end
  push!(out, (c_lo, c_hi, cnt)); out
end

function _cl1(ea, eb, ilo, ihi, gap, pad)
  diff = 0
  for (c_lo, c_hi, na) in cluster_multiplicities(ea, ilo, ihi; gap)
    count(x -> (c_lo - 2pad) <= x <= (c_hi + 2pad), ea) == na || continue
    diff += abs(na - count(x -> (c_lo - pad) <= x <= (c_hi + pad), eb))
  end
  diff
end

"""Compare isolated interior cluster multiplicities in `[wlo+edge, whi-edge]`."""
function compare_cluster_multiplicities(ref_e, mod_e, wlo::Real, whi::Real; edge=0.015, gap=0.002, pad=0.006)
  ilo, ihi = Float64(wlo) + edge, Float64(whi) - edge
  ilo >= ihi && return 0
  ea = sort(Float64[x for x in ref_e if (ilo - 3pad) <= x <= (ihi + 3pad)])
  eb = sort(Float64[x for x in mod_e if (ilo - 3pad) <= x <= (ihi + 3pad)])
  max(_cl1(ea, eb, ilo, ihi, gap, pad), _cl1(eb, ea, ilo, ihi, gap, pad))
end

is_build_mesh_point(k::AbstractVector{<:Real}, mesh; tol=1e-6) =
  all(a -> Int(mesh[a]) <= 1 || abs(Float64(k[a]) * Int(mesh[a]) - round(Float64(k[a]) * Int(mesh[a]))) < tol, 1:3)

filter_off_mesh_points(ks::AbstractVector, mesh; tol=1e-6) =
  [i for i in eachindex(ks) if !is_build_mesh_point(ks[i], mesh; tol)]

function _interp_w(k, m)
  nr = length(m.Rs); inv_nk = 1.0 / m.nk; w = Vector{ComplexF64}(undef, m.nk)
  @inbounds for b in 1:m.nk
    d1, d2, d3 = Float64(k[1]) - Float64(m.kb[b][1]), Float64(k[2]) - Float64(m.kb[b][2]), Float64(k[3]) - Float64(m.kb[b][3])
    s = zero(ComplexF64)
    for i in 1:nr; r = m.Rs[i]; s += cis(2π * (d1 * r[1] + d2 * r[2] + d3 * r[3])) / Float64(m.degs[i]); end
    w[b] = s * inv_nk
  end
  w
end

function _eval_h0_only(m, ks)
  out = Vector{Vector{Float64}}(undef, length(ks))
  for (ik, k) in enumerate(ks)
    f = _interp_w(k, m); HW = zeros(ComplexF64, m.nw, m.nw)
    for b in 1:m.nk; abs(f[b]) < 1e-12 && continue; @views HW .+= f[b] .* m.Hb[:, :, b]; end
    out[ik] = eigvals(Hermitian(0.5 .* (HW .+ HW')))
  end
  out
end

_score_sub(ref, ev, idxs; edge=0.015, max_in=0.050, local_half=0.05) =
  EdgeMatch.score_reference(Dict{String,Any}("window"=>ref["window"], "ef"=>ref["ef"],
    "true_ef"=>get(ref, "true_ef", ref["ef"]), "ref_full"=>[ref["ref_full"][i] for i in idxs]), ev; edge, max_in, local_half)

"""Select internal defect points + `n_normal` normal points (excluding build mesh)."""
function select_probe_indices(ref::AbstractDict, base_evals::AbstractVector;
                              mesh=nothing, n_normal=2, edge=0.015, max_in=0.050, local_half=0.05)
  ks = [Float64.(k) for k in ref["points"]]; wlo, whi = Float64(ref["window"][1]), Float64(ref["window"][2])
  defs = Int[]; norms = Tuple{Float64,Int}[]
  for ik in eachindex(ks)
    (!isnothing(mesh) && is_build_mesh_point(ks[ik], mesh)) && continue
    ao = Float64[Float64(x) for x in ref["ref_full"][ik]]
    (!isempty(ao) && minimum(ao) < wlo && maximum(ao) > whi) || (ao = filter(x -> wlo <= x <= whi, ao))
    pairs, a, w, ain, winm = EdgeMatch.match_with_edge(ao, Float64.(base_evals[ik]), wlo, whi; edge, max_in)
    pa, pw = Set(p[1] for p in pairs), Set(p[2] for p in pairs)
    if any(i -> ain[i] && !(i in pa), eachindex(a)) || any(j -> winm[j] && !(j in pw), eachindex(w))
      push!(defs, ik)
    else
      er = Float64[(w[j] - a[i]) * 1e3 for (i, j) in pairs if (ain[i] || winm[j])]
      push!(norms, (isempty(er) ? 0.0 : sqrt(sum(abs2, er) / length(er)), ik))
    end
  end
  sort!(norms; by=first, rev=true)
  kn = isempty(defs) ? max(n_normal, 3) : n_normal
  ni = [x[2] for x in norms[1:min(kn, length(norms))]]
  (; probe_idxs=sort!(unique(vcat(defs, ni))), defect_idxs=defs, normal_idxs=ni)
end

"""Gauge-consistent `H0`, `(H0+P)/2`, `P` in memory (matrix average, never sorted-energy average)."""
function compute_local_gauge_matrices(m, W::Array{ComplexF64,3}, d_solver, bloch_sparse_fn, k)
  f = _interp_w(k, m); Q = zeros(ComplexF64, m.n_ao, m.nw); HW = zeros(ComplexF64, m.nw, m.nw)
  for b in 1:m.nk
    abs(f[b]) < 1e-12 && continue
    @views Q .+= f[b] .* W[:, :, b]; @views HW .+= f[b] .* m.Hb[:, :, b]
  end
  H0 = 0.5 .* (HW .+ HW'); Sk = bloch_sparse_fn(d_solver.S, k); Hk = bloch_sparse_fn(d_solver.H, k)
  Fg = eigen(Hermitian(Q' * (Sk * Q)))
  Qt = Q * (Fg.vectors * ((1.0 ./ sqrt.(max.(Fg.values, 1e-12))) .* Fg.vectors'))
  Pr = Qt' * (Hk * Qt); P = 0.5 .* (Pr .+ Pr'); H_half = 0.5 .* (H0 .+ P)
  (; H0, H_half, P, e_H0=eigvals(Hermitian(H0)), e_half=eigvals(Hermitian(H_half)), e_P=eigvals(Hermitian(P)),
     gram_min=Float64(minimum(Fg.values)), gram_max=Float64(maximum(Fg.values)), delta_norm_eV=opnorm(P .- H0))
end

function _imp(c, b, cl_c, cl_b, tol)
  (c.near_sp > b.near_sp || c.near_ms > b.near_ms || c.rms > max(tol, b.rms + 1.5)) && return false
  ok = (c.near_tot < b.near_tot) || (c.deep_tot < b.deep_tot && c.total <= b.total) ||
       (c.ms < b.ms && c.sp <= b.sp) || (c.total < b.total) || (c.total == b.total && cl_c < cl_b)
  ok && (c.rms <= tol || c.rms < b.rms)
end

"""Task 66 trigger & alpha hint from gauge-consistent `H0`, `(H0+P)/2`, `P` metrics."""
function evaluate_probe_trigger(base_em_full::AbstractDict, em_H0::AbstractDict, em_half::AbstractDict, em_P::AbstractDict;
                                tol_meV=10.0, cl_H0=0, cl_half=0, cl_P=0, corr_cost_s=NaN, refine_cost_s=NaN)
  bf, b = separate_defect_counts(base_em_full), separate_defect_counts(em_H0)
  h, p = separate_defect_counts(em_half), separate_defect_counts(em_P)
  _d(x, cl=nothing) = isnothing(cl) ?
    Dict("rms"=>x.rms,"sp"=>x.sp,"ms"=>x.ms,"near_sp"=>x.near_sp,"near_ms"=>x.near_ms,"deep_sp"=>x.deep_sp,"deep_ms"=>x.deep_ms) :
    Dict("rms"=>x.rms,"sp"=>x.sp,"ms"=>x.ms,"near_sp"=>x.near_sp,"near_ms"=>x.near_ms,"cl_diff"=>cl)
  _ret(a, r, al) = (; viable=(a == :run_correction), action=a, reason=r, suggested_alphas=al,
    summary=Dict{String,Any}("action"=>String(a),"viable"=>(a == :run_correction),"reason"=>r,"suggested_alphas"=>al,
      "base_full"=>_d(bf),"probe_H0"=>_d(b,cl_H0),"probe_half"=>_d(h,cl_half),"probe_P"=>_d(p,cl_P)))
  (bf.rms <= tol_meV && bf.total == 0) && return _ret(:deliver_base, "internal_clean_within_tol", Float64[])
  (bf.near_clean && bf.deep_tot == 0 && bf.total <= 2 && bf.rms <= tol_meV) &&
    return _ret(:keep_edge_residual, "edge_only_residual_ef_clean", Float64[])
  cbad = isfinite(corr_cost_s) && isfinite(refine_cost_s) && corr_cost_s > refine_cost_s
  if bf.total == 0 && bf.rms > tol_meV
    hg, pg = b.rms - h.rms, b.rms - p.rms
    hok = h.total == 0 && hg > 0.25 && (h.rms <= tol_meV || (bf.rms - hg) <= tol_meV)
    pok = p.total == 0 && pg > 0.25 && (p.rms <= tol_meV || (bf.rms - pg) <= tol_meV)
    (!hok && !pok) && return _ret(:adjust_nw_nb_mesh, "projection_cannot_reduce_rms_within_tol", Float64[])
    cbad && return _ret(:adjust_nw_nb_mesh, "mesh_refine_cheaper_than_correction", Float64[])
    hok && !pok && return _ret(:run_correction, "half_projection_reduces_rms_within_tol", [0.5, 1.0])
    !hok && pok && return _ret(:run_correction, "full_projection_reduces_rms_within_tol", [1.0, 0.5])
    return _ret(:run_correction, "projection_reduces_rms_within_tol", h.rms <= p.rms ? [0.5, 1.0] : [1.0, 0.5])
  end
  hok, pok = _imp(h, b, cl_half, cl_H0, tol_meV), _imp(p, b, cl_P, cl_H0, tol_meV)
  p_spur = (p.sp > b.sp) || (p.near_sp > b.near_sp) || (p.sp > h.sp)
  (!hok && !pok) && return _ret(:adjust_nw_nb_mesh, "local_projections_no_benefit", Float64[])
  cbad && return _ret(:adjust_nw_nb_mesh, "mesh_refine_cheaper_than_correction", Float64[])
  hok && (!pok || p_spur) && return _ret(:run_correction, "half_projection_recovers_full_adds_spurious", [0.5, 0.75, 1.0])
  !hok && pok && return _ret(:run_correction, "full_projection_recovers_only", [1.0, 0.75, 0.5])
  (p.total < h.total || p.ms < h.ms) && return _ret(:run_correction, "both_recover_prefer_full", [1.0, 0.75, 0.5])
  (h.total < p.total || h.sp < p.sp) && return _ret(:run_correction, "both_recover_prefer_half", [0.5, 0.75, 1.0])
  _ret(:run_correction, "both_projections_recover", h.rms <= p.rms ? [0.5, 0.75, 1.0] : [1.0, 0.75, 0.5])
end

"""Task 66 local probe on defect + `n_normal` normal points; evaluates H0, (H0+P)/2, P in memory."""
function probe_local_projection(m, W::Array{ComplexF64,3}, d_solver, bloch_sparse_fn, ref::AbstractDict, base_em::AbstractDict;
                                base_evals=nothing, tol_meV=10.0, n_normal=2, edge=0.015, max_in=0.050, local_half=0.05,
                                corr_cost_s=NaN, refine_cost_s=NaN)
  t0 = time(); bf = separate_defect_counts(base_em)
  if (bf.rms <= tol_meV && bf.total == 0) || (bf.near_clean && bf.deep_tot == 0 && bf.total <= 2 && bf.rms <= tol_meV)
    dec = evaluate_probe_trigger(base_em, base_em, base_em, base_em; tol_meV, corr_cost_s, refine_cost_s)
    return (; dec.viable, dec.action, dec.reason, dec.suggested_alphas, probe_idxs=Int[], em_H0=base_em, em_half=base_em,
              em_P=base_em, cluster_diffs=(; H0=0, half=0, P=0), timing_s=round(time() - t0; digits=3), dec.summary)
  end
  ks = [Float64.(k) for k in ref["points"]]; mesh = hasproperty(m, :mesh_L) ? m.mesh_L : nothing
  ev_b = isnothing(base_evals) ? _eval_h0_only(m, ks) : base_evals
  sel = select_probe_indices(ref, ev_b; mesh, n_normal, edge, max_in, local_half)
  pi = sel.probe_idxs; wlo, whi = Float64(ref["window"][1]), Float64(ref["window"][2])
  e0 = Vector{Vector{Float64}}(undef, length(pi)); eh = similar(e0); ep = similar(e0); c0 = ch = cp = 0
  for (j, ik) in enumerate(pi)
    g = compute_local_gauge_matrices(m, W, d_solver, bloch_sparse_fn, ks[ik])
    e0[j], eh[j], ep[j] = g.e_H0, g.e_half, g.e_P
    ao = Float64[Float64(x) for x in ref["ref_full"][ik]]
    c0 += compare_cluster_multiplicities(ao, g.e_H0, wlo, whi; edge)
    ch += compare_cluster_multiplicities(ao, g.e_half, wlo, whi; edge)
    cp += compare_cluster_multiplicities(ao, g.e_P, wlo, whi; edge)
  end
  em0, emh, emp = _score_sub(ref, e0, pi; edge, max_in, local_half), _score_sub(ref, eh, pi; edge, max_in, local_half), _score_sub(ref, ep, pi; edge, max_in, local_half)
  dec = evaluate_probe_trigger(base_em, em0, emh, emp; tol_meV, cl_H0=c0, cl_half=ch, cl_P=cp, corr_cost_s, refine_cost_s)
  dt = round(time() - t0; digits=3)
  dec.summary["probe_idxs"] = pi; dec.summary["defect_idxs"] = sel.defect_idxs
  dec.summary["normal_idxs"] = sel.normal_idxs; dec.summary["timing_s"] = dt
  (; dec.viable, dec.action, dec.reason, dec.suggested_alphas, probe_idxs=pi,
     em_H0=em0, em_half=emh, em_P=emp, cluster_diffs=(; H0=c0, half=ch, P=cp), timing_s=dt, dec.summary)
end

_d1(x, y) = (d = abs(mod(Float64(x) - Float64(y), 1.0)); min(d, 1.0 - d))
_eqk(k1, k2, t) = all(a -> _d1(k1[a], k2[a]) < t, 1:3) || all(a -> _d1(k1[a], -k2[a]) < t, 1:3)

"""Deterministic ordinary k-points strictly avoiding build mesh `mesh` and `exclude_ks`."""
function sample_ordinary_kpoints(mesh, n::Int, exclude_ks=Vector{Float64}[]; seed=20261222, min_frac=0.15, min_sep=0.03)
  rng = MersenneTwister(seed); act = [Int(mesh[a]) > 1 for a in 1:3]; pts = Vector{Vector{Float64}}(); tries = 0
  while length(pts) < n && tries < 200_000
    tries += 1; k = [act[a] ? rand(rng) : 0.0 for a in 1:3]
    all(a -> !act[a] || abs(k[a] * Int(mesh[a]) - round(k[a] * Int(mesh[a]))) < min_frac, 1:3) && continue
    (any(p -> _eqk(k, p, min_sep), exclude_ks) || any(p -> _eqk(k, p, min_sep), pts)) && continue
    push!(pts, k)
  end
  pts
end

"""Task 65/73: filter non-divergent points first (returns 0 when spectra agree), then pick up to `n_pick`."""
function select_divergent_from_spectra(ks, ev_a, ev_b, win::Tuple{Real,Real}, ef::Real;
                                       n_pick=4, edge=0.015, max_in=0.050, local_half=0.05,
                                       cluster_gap=0.002, min_sep=0.08, min_diff_meV=3.0, near_ef_diff_meV=10.0)
  wlo, whi = Float64(win[1]), Float64(win[2]); ef_f = Float64(ef)
  rows = Dict{String,Any}[]; n_raw = n_ef = n_tiny = 0
  for ik in eachindex(ks)
    ea, eb = Float64.(ev_a[ik]), Float64.(ev_b[ik])
    ca, cb = count(x -> wlo <= x <= whi, ea), count(x -> wlo <= x <= whi, eb)
    rdc = abs(ca - cb); rdc > 0 && (n_raw += 1)
    pairs, a, b, aina, inb = EdgeMatch.match_with_edge(ea, eb, wlo, whi; edge, max_in)
    pa, pb = Set(p[1] for p in pairs), Set(p[2] for p in pairs)
    ua = [i for i in eachindex(a) if aina[i] && !(i in pa)]; ub = [j for j in eachindex(b) if inb[j] && !(j in pb)]
    ut = length(ua) + length(ub)
    un = count(i -> abs(a[i] - ef_f) <= local_half, ua) + count(j -> abs(b[j] - ef_f) <= local_half, ub)
    (rdc > 0 && ut == 0) && (n_ef += 1)
    cl = compare_cluster_multiplicities(ea, eb, wlo, whi; edge, gap=cluster_gap)
    nd = wd = 0.0
    for (i, j) in pairs
      (aina[i] || inb[j]) || continue
      de = abs(b[j] - a[i]) * 1e3; de > wd && (wd = de)
      (abs(a[i] - ef_f) <= local_half || abs(b[j] - ef_f) <= local_half) && de > nd && (nd = de)
    end
    if ut == 0 && cl == 0 && wd < min_diff_meV; n_tiny += 1; continue; end
    push!(rows, Dict{String,Any}("idx"=>ik,"k"=>Float64.(ks[ik]),"cnt_a"=>ca,"cnt_b"=>cb,"raw_dc"=>rdc,
      "unm_tot"=>ut,"unm_near"=>un,"cluster_mult_diff"=>cl,"max_near_ef_diff_meV"=>round(nd;digits=3),"max_win_diff_meV"=>round(wd;digits=3)))
  end
  bn = sort(rows; by=r -> (r["unm_near"], r["unm_tot"], r["cluster_mult_diff"], r["max_near_ef_diff_meV"], r["max_win_diff_meV"]), rev=true)
  bw = sort(rows; by=r -> (r["unm_tot"], r["cluster_mult_diff"], r["max_win_diff_meV"], r["max_near_ef_diff_meV"]), rev=true)
  pk = Dict{String,Any}[]; ia = ib = 1; tn = true
  while length(pk) < n_pick && (ia <= length(bn) || ib <= length(bw))
    cand = nothing; ls, idx = tn ? (bn, ia) : (bw, ib)
    while idx <= length(ls)
      r = ls[idx]; idx += 1
      if !any(x -> _eqk(x["k"], r["k"], min_sep), pk); cand = r; break; end
    end
    tn ? (ia = idx) : (ib = idx); !isnothing(cand) && push!(pk, cand); tn = !tn
  end
  (; kpoints=[r["k"] for r in pk], details=pk, n_scanned=length(ks), n_raw_count_diff=n_raw, n_edge_filtered=n_ef,
     n_filtered_tiny=n_tiny, n_divergent=length(rows), has_unmatched=any(r -> r["unm_tot"] > 0, pk),
     has_cluster_diff=any(r -> r["cluster_mult_diff"] > 0, pk),
     has_real_near_ef=any(r -> r["unm_near"] > 0 || r["max_near_ef_diff_meV"] >= near_ef_diff_meV, pk))
end

"""Task 65/73: compare two operators (base or corrected) on `n_scan` ordinary off-mesh k-points."""
function find_divergent_kpoints(eval_fn_a, eval_fn_b, mesh, exclude_ks, win::Tuple{Real,Real}, ef::Real;
                                n_scan=128, seed=20261222, min_frac=0.15, kw...)
  ks = sample_ordinary_kpoints(mesh, n_scan, exclude_ks; seed, min_frac)
  select_divergent_from_spectra(ks, eval_fn_a(ks), eval_fn_b(ks), win, ef; kw...)
end

"""Task 73: cost-aware 2-stage AO planner (0 AO if no divergence or AO > saving w/o near-E_F/cluster risk; else 2->4)."""
function plan_divergence_probe(div_res; expected_query_k=1000.0, query_save_s_per_k=0.00106, extra_overhead_save_s=0.0,
                               ao_cost_per_pt_s=30.0, stage1_n=2, stage2_n=4, both_pass=true, near_ef_diff_meV=10.0)
  qs = max(0.0, Float64(query_save_s_per_k)) * max(0.0, Float64(expected_query_k)) + max(0.0, Float64(extra_overhead_save_s))
  ks = div_res.kpoints
  _pr(a, r, k1, k2, ao, hp) = (; action=a, reason=r, n_ao_stage1=length(k1), n_ao_max=length(k1)+length(k2),
    kpoints_stage1=k1, kpoints_stage2=k2, query_saving_s=round(qs;digits=3), est_ao_cost_s=round(ao;digits=3), has_priority_div=hp)
  isempty(ks) && return _pr(:no_divergence_keep_light, "no_real_divergence_zero_ao", Vector{Float64}[], Vector{Float64}[], 0.0, false)
  n1 = min(stage1_n, length(ks)); ao = n1 * max(0.0, Float64(ao_cost_per_pt_s))
  hp = div_res.has_unmatched || div_res.has_cluster_diff || div_res.has_real_near_ef
  both_pass && !hp && ao > qs && return _pr(:skip_ao_keep_fuller, "ao_cost_exceeds_query_saving_keep_fuller", Vector{Float64}[], Vector{Float64}[], ao, false)
  k1 = [Float64.(k) for k in ks[1:n1]]; n2 = min(stage2_n, length(ks))
  k2 = n2 > n1 ? [Float64.(r["k"]) for r in div_res.details[(n1 + 1):n2]
    if r["unm_near"] > 0 || r["cluster_mult_diff"] > 0 || r["max_near_ef_diff_meV"] >= near_ef_diff_meV] : Vector{Float64}[]
  _pr(:probe_ao_staged, hp ? "priority_divergence_ao_probe" : "query_saving_justifies_ao_probe", k1, k2, ao, hp)
end

"""Task 73: execute cost-aware 2-stage divergence tie-break, re-scoring ALL candidates on identical augmented set."""
function run_staged_divergence_tiebreak(div_res, ref::AbstractDict, ks, ao_ref_fn, rescore_fn, select_fn;
                                        light_id::AbstractString, full_id::AbstractString, kw...)
  plan = plan_divergence_probe(div_res; kw...)
  if plan.action != :probe_ao_staged
    return (; plan.action, plan.reason, n_ao_solved=0, stages_run=0, picked_kpoints=Vector{Float64}[],
              ref_aug=nothing, em_base_aug=nothing, cands_aug=nothing, sel_aug=nothing,
              promoted_full_id=(plan.action == :skip_ao_keep_fuller ? String(full_id) : nothing), ao_seconds=0.0, plan)
  end
  _dt(cs, id) = (d = separate_defect_counts(first(c[:edge_match] for c in cs if String(c[:id]) == String(id))); (d.near_sp, d.near_ms, d.deep_tot, d.total))
  t_ao = @elapsed ao1 = ao_ref_fn(plan.kpoints_stage1)
  ra = deepcopy(Dict{String,Any}(string(k) => v for (k, v) in ref))
  ra["points"] = vcat([Float64.(k) for k in ks], plan.kpoints_stage1); ra["ref_full"] = vcat(ref["ref_full"], ao1)
  emb, ca = rescore_fn(ra); sa = select_fn(emb, ca); pk = copy(plan.kpoints_stage1); st = 1
  sep = (String(sa.winner[:id]) != String(light_id)) || (_dt(ca, light_id) != _dt(ca, full_id))
  rsn = sep ? "stage1_separated" : "stage1_tied_no_stage2_priority"
  if !sep && !isempty(plan.kpoints_stage2)
    t_ao += @elapsed ao2 = ao_ref_fn(plan.kpoints_stage2)
    ra["points"] = vcat(ra["points"], plan.kpoints_stage2); ra["ref_full"] = vcat(ra["ref_full"], ao2)
    emb, ca = rescore_fn(ra); sa = select_fn(emb, ca); append!(pk, plan.kpoints_stage2); st = 2
    rsn = (String(sa.winner[:id]) != String(light_id) || _dt(ca, light_id) != _dt(ca, full_id)) ? "stage2_separated" : "stage2_tied_keep_winner"
  end
  (; action=:probe_ao_staged, reason=rsn, n_ao_solved=length(pk), stages_run=st, picked_kpoints=pk,
     ref_aug=ra, em_base_aug=emb, cands_aug=ca, sel_aug=sa, promoted_full_id=nothing, ao_seconds=round(t_ao; digits=2), plan)
end

end # module ShiftedProbe
