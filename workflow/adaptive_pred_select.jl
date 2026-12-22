"""
    AdaptivePreDSelect

Tasks 90 & 92: Pre-D multi-candidate base selection & defect-driven local Split upper-trim.
Compares top already-built same-mesh candidates using H0 64-pt ordinary divergence + shared
direct-projection P(k) & upper/lower intruder weights (solving AO once per shared probe point).
When explicit upper-window intruder evidence appears with intact deep-window coverage, builds
at most ONE local upper-trimmed Split candidate (pinning B_min to B_lo via b_min_shift_frac=-1.0),
evaluates its P(k) on the same cached AO probe points (zero extra AO cost), and selects the
winning base subspace BEFORE building a single shifted D operator.
"""
module AdaptivePreDSelect

using LinearAlgebra
using Printf

export select_base_before_d!

function _pmod(sym::Symbol)
    pm = parentmodule(@__MODULE__)
    isdefined(pm, sym) ? getfield(pm, sym) : (isdefined(Main, sym) ? getfield(Main, sym) : nothing)
end

function _eval_p_on_cached_probes(SC, DGS, m, W, probe_cache, win::Tuple{Float64,Float64}; wout_thr::Float64=0.25)
    n_p = length(probe_cache)
    eps = Vector{Vector{Float64}}(undef, n_p)
    P_mats = Vector{Matrix{ComplexF64}}(undef, n_p)
    max_whi = 0.0; max_wlo = 0.0; min_smin = 1.0; up_sp = 0; lo_sp = 0
    buf = Matrix{ComplexF64}(undef, m.n_ao, m.nw)
    for (i, pc) in enumerate(probe_cache)
        f = SC.interp_weights(pc.k, m)
        Q = zeros(ComplexF64, m.n_ao, m.nw)
        for b in 1:m.nk
            abs(f[b]) < 1e-12 && continue
            @views Q .+= f[b] .* W[:, :, b]
        end
        mul!(buf, pc.Sk, Q)
        G = Hermitian(Q' * buf)
        eg = eigen(G)
        inv_s = 1.0 ./ sqrt.(max.(eg.values, 1e-14))
        Gih = (eg.vectors .* inv_s') * eg.vectors'
        Qt = Q * Gih
        mul!(buf, pc.Hk, Q)
        B = Hermitian(Q' * buf)
        P = Hermitian(Gih * B * Gih)
        P_mats[i] = Matrix{ComplexF64}(P)
        ep, vp = eigen(P)
        eps[i] = Float64.(ep)
        dg = DGS.diagnose_projection_intruder(ep, vp, Qt, pc.Sk, pc.e_ao, pc.c_ao, win; wout_thr=wout_thr)
        dg.max_wout_upper > max_whi && (max_whi = dg.max_wout_upper)
        dg.max_wout_lower > max_wlo && (max_wlo = dg.max_wout_lower)
        dg.min_sigma_inwin < min_smin && (min_smin = dg.min_sigma_inwin)
        up_sp += dg.upper_spurious
        lo_sp += dg.lower_spurious
    end
    return (; eps, P_mats, min_sigma_inwin=min_smin, max_wout_upper=max_whi,
              max_wout_lower=max_wlo, upper_spurious=up_sp, lower_spurious=lo_sp)
end

function _pick_probe_kpoints(SP, SC, m1, m2, diag_mesh::Vector{Int}, ref::AbstractDict,
                             base_em::AbstractDict, win::Tuple{Float64,Float64}, ef::Float64;
                             max_int_pts::Int=2, max_div_pts::Int=3)
    ks_ref = [Float64.(k) for k in ref["points"]]
    prob = Int[]
    per_k = get(base_em, "per_k", Any[])
    for (ik, pk) in enumerate(per_k)
        (Int(get(pk, "true_spurious", 0)) > 0 || Int(get(pk, "true_missing", 0)) > 0) && push!(prob, ik)
    end
    if isempty(prob) && !isempty(per_k)
        # Fallback: pick worst-RMS internal point
        worst = argmax([Float64(something(get(pk, "rms_meV", 0.0), 0.0)) for pk in per_k])
        push!(prob, worst)
    end
    ks_out = Vector{Vector{Float64}}()
    for ik in prob[1:min(max_int_pts, length(prob))]
        (1 <= ik <= length(ks_ref)) && push!(ks_out, ks_ref[ik])
    end
    div_info = Dict{String,Any}("ran" => false, "n_divergent" => 0)
    if isnothing(m2) && !isnothing(SP) && isdefined(SP, :sample_ordinary_kpoints)
        ord_pts = SP.sample_ordinary_kpoints(diag_mesh, max_div_pts, ks_ref; seed=20261222, min_frac=0.15, min_sep=0.05)
        for kv in ord_pts[1:min(2, length(ord_pts))]
            push!(ks_out, Float64.(kv))
        end
        div_info = Dict{String,Any}("ran" => false, "mode" => "single_candidate_ordinary_probes", "n_added" => min(2, length(ord_pts)))
    elseif !isnothing(m2) && !isnothing(SP) && isdefined(SP, :find_divergent_kpoints)
        op1 = SC.prepare_factored_operator(m1, Any[]; keep_frac=1.0, win=win, compact=true)
        op2 = SC.prepare_factored_operator(m2, Any[]; keep_frac=1.0, win=win, compact=true)
        dv = SP.find_divergent_kpoints(
            kl -> SC.eval_corrected_kpoints(op1, kl; alphas=(0.0, 0.0, 0.0)),
            kl -> SC.eval_corrected_kpoints(op2, kl; alphas=(0.0, 0.0, 0.0)),
            diag_mesh, ks_ref, win, ef; n_scan=64, n_pick=max_div_pts,
        )
        has_prio = dv.has_unmatched || dv.has_cluster_diff || dv.has_real_near_ef
        div_info = Dict{String,Any}(
            "ran" => true, "n_scanned" => dv.n_scanned, "n_divergent" => dv.n_divergent,
            "has_unmatched" => dv.has_unmatched, "has_cluster_diff" => dv.has_cluster_diff,
            "has_real_near_ef" => dv.has_real_near_ef, "used" => has_prio,
        )
        if has_prio
            for kv in dv.kpoints[1:min(max_div_pts, length(dv.kpoints))]
                push!(ks_out, Float64.(kv))
            end
        end
    end
    return ks_out, div_info
end

function select_base_before_d!(;
    results::AbstractVector, cand_dirs::AbstractVector, cand_datas::AbstractVector,
    cand_meshes::AbstractVector, diag_idx::Int, diag_mesh::Vector{Int},
    d_solver, bloch_sparse_fn, solve_ao_vecs_fn, load_u_fn,
    ref::AbstractDict, Rs::AbstractVector{NTuple{3,Int}}, degs::AbstractVector{<:Real},
    win::Tuple{Float64,Float64}, ef::Float64, tol_meV::Float64=10.0,
    nw_range=nothing, construct_trim_fn=nothing, wout_thr::Float64=0.25,
)
    t0 = time()
    SC = _pmod(:ShiftedCorrection); SP = _pmod(:ShiftedProbe)
    DGS = _pmod(:DefectGuidedSelect); EM = _pmod(:EdgeMatch)
    if isnothing(EM)
        fl = _pmod(:FewbandLib)
        !isnothing(fl) && isdefined(fl, :EdgeMatch) && (EM = getfield(fl, :EdgeMatch))
    end
    if any(isnothing, (SC, DGS, EM))
        return (; winner_idx=diag_idx, switched=false, triggered_trim=false, probe_ks=Vector{Float64}[],
                  winner_P_mats=Matrix{ComplexF64}[], elapsed_s=0.0,
                  summary=Dict{String,Any}("ran" => false, "reason" => "missing_modules"))
    end

    # Identify top 2 already-built candidates on diag_mesh with distinct NW and U_optimized.h5
    same_idxs = Int[]
    for i in eachindex(results)
        (collect(Int.(cand_meshes[i])) == diag_mesh) || continue
        isfile(joinpath(cand_dirs[i], "U_optimized.h5")) || continue
        haskey(results[i], "edge_match") || continue
        push!(same_idxs, i)
    end
    if !(diag_idx in same_idxs)
        return (; winner_idx=diag_idx, switched=false, triggered_trim=false, probe_ks=Vector{Float64}[],
                  winner_P_mats=Matrix{ComplexF64}[], elapsed_s=0.0,
                  summary=Dict{String,Any}("ran" => false, "reason" => "diag_idx_unavailable"))
    end

    # Rank same-mesh candidates by int15 edge_match to pick top runner-up
    function _em_key(i)
        em = results[i]["edge_match"]
        return (Int(get(em, "near_ef_spurious", 0)) + Int(get(em, "near_ef_missing", 0)),
                Int(get(em, "true_spurious", 0)) + Int(get(em, "true_missing", 0)),
                Float64(something(get(em, "rms_meV", Inf), Inf)),
                -Int(get(results[i], "num_wann", 0)))
    end
    pool_idxs = Int[diag_idx]
    em_diag = results[diag_idx]["edge_match"]
    diag_tot = Int(get(em_diag, "true_spurious", 0)) + Int(get(em_diag, "true_missing", 0))
    diag_near = Int(get(em_diag, "near_ef_spurious", 0)) + Int(get(em_diag, "near_ef_missing", 0))
    diag_nw = Int(results[diag_idx]["num_wann"])
    others = sort(filter(i -> begin
        i == diag_idx && return false
        nw_i = Int(results[i]["num_wann"])
        nw_i == diag_nw && return false
        em_i = results[i]["edge_match"]
        tot_i = Int(get(em_i, "true_spurious", 0)) + Int(get(em_i, "true_missing", 0))
        near_i = Int(get(em_i, "near_ef_spurious", 0)) + Int(get(em_i, "near_ef_missing", 0))
        # Only compare genuinely competitive runner-ups on H0 int15 (never regress to under-sized screening rejects)
        return (tot_i <= diag_tot + 3) && (near_i <= diag_near + 1) && (nw_i >= diag_nw - 16)
    end, same_idxs); by=_em_key)
    !isempty(others) && push!(pool_idxs, first(others))

    # Build in-memory models for pool
    models = Dict{Int,Any}()
    for idx in pool_idxs
        U_i = load_u_fn(joinpath(cand_dirs[idx], "U_optimized.h5"))
        m_i = SC.build_base_model_in_memory(U_i, cand_datas[idx].E, cand_datas[idx].ks, diag_mesh,
                                            d_solver.n, Rs, degs; model_dir=cand_dirs[idx])
        W_i = SC.build_W_in_memory(U_i, cand_datas[idx].C)
        models[idx] = (m_i, W_i)
    end

    m1 = models[pool_idxs[1]][1]
    m2 = length(pool_idxs) >= 2 ? models[pool_idxs[2]][1] : nothing
    ks_probe, div_info = _pick_probe_kpoints(SP, SC, m1, m2, diag_mesh, ref, results[diag_idx]["edge_match"], win, ef)
    if isempty(ks_probe)
        return (; winner_idx=diag_idx, switched=false, triggered_trim=false, probe_ks=Vector{Float64}[],
                  winner_P_mats=Matrix{ComplexF64}[], elapsed_s=time() - t0,
                  summary=Dict{String,Any}("ran" => false, "reason" => "no_probe_kpoints"))
    end

    # Solve AO eigenvectors ONCE per shared probe point and cache (Sk, Hk, e_ao, c_ao)
    t_ao = @elapsed begin
        probe_cache = NamedTuple[]
        for kv in ks_probe
            Sk = bloch_sparse_fn(d_solver.S, kv)
            Hk = bloch_sparse_fn(d_solver.H, kv)
            e_ao, c_ao = solve_ao_vecs_fn(kv, Hk, Sk)
            push!(probe_cache, (; k=kv, Sk, Hk, e_ao=Float64.(e_ao), c_ao=Matrix{ComplexF64}(c_ao)))
        end
    end
    ref_probe = Dict{String,Any}(
        "points" => ks_probe,
        "ref_full" => [pc.e_ao for pc in probe_cache],
        "window" => [win[1], win[2]],
        "ef" => ef, "true_ef" => ef,
    )

    summaries = NamedTuple[]
    p_mats_by_idx = Dict{Int,Vector{Matrix{ComplexF64}}}()
    cand_logs = Dict{String,Any}[]
    function _eval_and_record!(idx::Int)
        m_i, W_i = models[idx]
        nw_i = Int(results[idx]["num_wann"])
        rp = _eval_p_on_cached_probes(SC, DGS, m_i, W_i, probe_cache, win; wout_thr=wout_thr)
        em_p = EM.score_reference(ref_probe, rp.eps)
        p_mats_by_idx[idx] = rp.P_mats
        push!(summaries, (; idx=idx, nw=nw_i, proj_em=em_p,
                            min_sigma_inwin=rp.min_sigma_inwin,
                            max_wout_upper=rp.max_wout_upper,
                            max_wout_lower=rp.max_wout_lower,
                            upper_spurious=rp.upper_spurious,
                            lower_spurious=rp.lower_spurious))
        push!(cand_logs, Dict{String,Any}(
            "idx" => idx, "nw" => nw_i, "candidate_id" => get(results[idx], "candidate_id", "idx_$(idx)"),
            "proj_rms_meV" => round(Float64(em_p["rms_meV"]); digits=2),
            "proj_sp" => Int(em_p["true_spurious"]), "proj_ms" => Int(em_p["true_missing"]),
            "proj_near_sp" => Int(em_p["near_ef_spurious"]), "proj_near_ms" => Int(em_p["near_ef_missing"]),
            "min_sigma_inwin" => round(rp.min_sigma_inwin; digits=4),
            "max_wout_upper" => round(rp.max_wout_upper; digits=4),
            "max_wout_lower" => round(rp.max_wout_lower; digits=4),
            "upper_spurious" => rp.upper_spurious, "lower_spurious" => rp.lower_spurious,
        ))
        @info @sprintf("AdaptivePreDSelect: cand nw=%d on %d shared probe pts -> P rms=%.2f sp/ms=%d/%d | sigma_min=%.4f w_hi=%.3f w_lo=%.3f up_sp=%d lo_sp=%d",
                       nw_i, length(ks_probe), Float64(em_p["rms_meV"]), Int(em_p["true_spurious"]), Int(em_p["true_missing"]),
                       rp.min_sigma_inwin, rp.max_wout_upper, rp.max_wout_lower, rp.upper_spurious, rp.lower_spurious)
    end

    for idx in pool_idxs
        _eval_and_record!(idx)
    end

    rk0 = DGS.select_best_base_for_d(summaries; tol_meV=tol_meV, wout_thr=wout_thr)
    w0 = rk0.winner
    triggered_trim = false
    trim_nw = nothing
    t_trim = 0.0

    # Check explicit upper-window intruder evidence -> at most ONE local upper-trimmed Split candidate (B_min pinned to B_lo)
    has_up = (w0.upper_spurious > 0 || (w0.max_wout_upper >= wout_thr && w0.max_wout_upper > w0.max_wout_lower)) &&
             w0.lower_spurious == 0 && w0.min_sigma_inwin >= 0.85
    if has_up && !isnothing(construct_trim_fn) && !isnothing(nw_range) && nw_range.ok
        tested_nws = Set{Int}(Int(results[i]["num_wann"]) for i in same_idxs)
        nw_try = 8 * fld(w0.nw - 1, 8)
        if (nw_try in tested_nws || nw_try < nw_range.nw_lo) && (w0.nw - 4 >= nw_range.nw_lo) && !((w0.nw - 4) in tested_nws)
            nw_try = w0.nw - 4
        end
        if nw_range.nw_lo <= nw_try < w0.nw && !(nw_try in tested_nws)
            triggered_trim = true
            trim_nw = nw_try
            @info "AdaptivePreDSelect: upper-window intruder detected on nw=$(w0.nw) (w_hi=$(round(w0.max_wout_upper; digits=3)), up_sp=$(w0.upper_spurious), sigma_min=$(round(w0.min_sigma_inwin; digits=4))); building ONE local upper-trimmed Split candidate nw=$(nw_try) (B_min pinned to B_lo)"
            t_trim = @elapsed new_idx = construct_trim_fn(nw_try, -1.0)
            if !isnothing(new_idx) && isfile(joinpath(cand_dirs[new_idx], "U_optimized.h5"))
                U_n = load_u_fn(joinpath(cand_dirs[new_idx], "U_optimized.h5"))
                m_n = SC.build_base_model_in_memory(U_n, cand_datas[new_idx].E, cand_datas[new_idx].ks, diag_mesh,
                                                    d_solver.n, Rs, degs; model_dir=cand_dirs[new_idx])
                W_n = SC.build_W_in_memory(U_n, cand_datas[new_idx].C)
                models[new_idx] = (m_n, W_n)
                _eval_and_record!(new_idx)
            end
        end
    end

    rk_fin = DGS.select_best_base_for_d(summaries; tol_meV=tol_meV, wout_thr=wout_thr)
    wf = rk_fin.winner
    switched = (wf.idx != diag_idx)
    t_tot = time() - t0
    summary = Dict{String,Any}(
        "ran" => true,
        "diag_idx_before" => diag_idx,
        "nw_before" => Int(results[diag_idx]["num_wann"]),
        "winner_idx" => wf.idx,
        "winner_nw" => wf.nw,
        "switched" => switched,
        "triggered_local_upper_trim" => triggered_trim,
        "trim_nw" => trim_nw,
        "n_probe_points" => length(ks_probe),
        "probe_kpoints" => ks_probe,
        "divergence_scan" => div_info,
        "candidates" => cand_logs,
        "ao_probe_seconds" => round(t_ao; digits=2),
        "trim_build_seconds" => round(t_trim; digits=2),
        "total_seconds" => round(t_tot; digits=2),
    )
    @info "AdaptivePreDSelect: selected base nw=$(wf.nw) (before=$(results[diag_idx]["num_wann"]), switched=$(switched), trim=$(triggered_trim)) in $(round(t_tot; digits=1))s"
    return (; winner_idx=wf.idx, switched, triggered_trim, trim_nw, probe_ks=ks_probe,
              winner_P_mats=get(p_mats_by_idx, wf.idx, Matrix{ComplexF64}[]),
              elapsed_s=t_tot, summary)
end

end # module AdaptivePreDSelect
