"""
    IncrementalNBExpand

Task 109 companion module wiring per-k local NB coverage and incremental midpoint overlap updates
(`IncrementalOverlap`) directly into `workflow/fewband.jl`.
"""
module IncrementalNBExpand

using LinearAlgebra, JSON

export expand_spectrum_incremental!, adaptive_initial_nb_from_probe,
       demand_driven_initial_nb, plan_nb_expansion_from_demand, choose_overlap_backend

function _trs_partner_map(ks::AbstractMatrix{<:Real}, mesh::Vector{Int})
    nk = size(ks, 2)
    kkey(kv) = ntuple(a -> mod(round(Int, Float64(kv[a]) * mesh[a]), mesh[a]), 3)
    kmap = Dict{NTuple{3,Int},Int}(kkey(view(ks, :, ik)) => ik for ik in 1:nk)
    partners = Dict{Int,Int}()
    for ik in 1:nk
        p = get(kmap, kkey(-view(ks, :, ik)), 0)
        p > 0 && (partners[ik] = p)
    end
    return partners
end

function choose_overlap_backend(
    n_changed_edges::Int, n_total_edges::Int,
    t_full_ov_s::Float64; t_inc_edge_s::Union{Nothing,Float64}=nothing,
)
    n_total_edges <= 0 && return (; backend=:full_vectorized, est_inc_s=0.0, est_full_s=max(0.1, t_full_ov_s), changed_frac=0.0)
    frac = clamp(Float64(n_changed_edges) / Float64(n_total_edges), 0.0, 1.0)
    est_full = max(0.1, Float64(t_full_ov_s))
    # Task 114.4: Compare actual affected-edge recompute cost vs full vectorized overlap cost.
    # Measured per-edge scalar recompute has ~1.85x overhead vs full batched matrix overlap when 100% change.
    est_inc = !isnothing(t_inc_edge_s) && isfinite(t_inc_edge_s) ?
        max(0.1, Float64(t_inc_edge_s) * Float64(n_changed_edges)) :
        max(0.1, est_full * (1.85 * frac + 0.05))
    be = (n_changed_edges >= n_total_edges || est_inc >= est_full) ? :full_vectorized : :incremental
    return (; backend=be, est_inc_s=est_inc, est_full_s=est_full, changed_frac=frac)
end

function expand_spectrum_incremental!(
    cur_data, cfg::AbstractDict, d, pre, nb_new::Int, mesh_exp::Vector{Int};
    job_mod, kmesh_mod, nw_feas_mod, inc_ov_mod=nothing,
    eff_ef::Float64, trs::Bool=true, directory=nothing,
    win=nothing, deg_tol_eV::Float64=1e-4,
    req_lo::Union{Nothing,Int}=nothing, req_hi::Union{Nothing,Int}=nothing,
    overlap_backend::Symbol=:auto,
    t_full_ov_s::Float64=60.0, t_inc_edge_s::Union{Nothing,Float64}=nothing,
)
    t0 = time()
    old_mesh = Int.(get(cfg, "kmesh", mesh_exp))
    can_inc = (!isnothing(cur_data) && hasproperty(cur_data, :K) && !isnothing(cur_data.K) &&
               hasproperty(cur_data, :E) && length(cur_data.E) == prod(mesh_exp) &&
               old_mesh == mesh_exp)
    if !can_inc
        data_full = job_mod.prepare(cfg, d.H, d.S, d.B, d.pos, pre)
        cov_full = (isnothing(req_lo) && isnothing(req_hi))
        return (; data=data_full, incremental_used=false, overlap_backend_used=:full_vectorized,
                  covered_requested=cov_full, reason="mesh_changed_or_no_old_K",
                  solve_s=Float64(get(data_full, :solve_seconds, 0.0)),
                  overlap_s=Float64(get(data_full, :overlap_seconds, 0.0)),
                  total_s=time() - t0, n_unchanged=0, n_rotated=0, n_recomputed=length(data_full.E))
    end
    inertia_dir = get(cfg, "inertia_cache_dir", directory)
    function _scan_inertia_map(idir)
        imap = Dict{NTuple{3,Int},Vector{Tuple{Float64,Int}}}()
        (isnothing(idir) || !isdir(idir)) && return imap
        kk(kv) = (mod(round(Int, kv[1]*1000), 1000), mod(round(Int, kv[2]*1000), 1000), mod(round(Int, kv[3]*1000), 1000))
        for (root, _, files) in walkdir(idir), fn in files
            (startswith(fn, "inertia_") && endswith(fn, ".json")) || continue
            j = try JSON.parsefile(joinpath(root, fn)) catch; continue end
            haskey(j, "k") || continue
            k = Float64.(j["k"]); ev = Float64(get(j, "ef", get(j, "shift", 0.0))); nb = Int(get(j, "below", 0))
            push!(get!(imap, kk(k), Tuple{Float64,Int}[]), (ev, nb))
            trs && push!(get!(imap, kk(-k), Tuple{Float64,Int}[]), (ev, nb))
        end
        return imap
    end
    imap_cache = nothing
    function _get_offs(E_v, ks_v)
        o_c = try nw_feas_mod.cached_offsets(E_v, eff_ef) catch; nothing end
        !isnothing(o_c) && length(o_c) == length(E_v) && return o_c
        kk(kv) = (mod(round(Int, kv[1]*1000), 1000), mod(round(Int, kv[2]*1000), 1000), mod(round(Int, kv[3]*1000), 1000))
        offs_out = Vector{Int}(undef, length(E_v))
        for ik in eachindex(E_v)
            kv = vec(Float64.(ks_v[:, ik]))
            n_c = try job_mod.cached_inertia(() -> error("miss"), inertia_dir, kv, eff_ef; trs=trs) catch; nothing end
            o_k = nw_feas_mod.offset_from_center(E_v[ik], eff_ef, n_c)
            if isnothing(o_k)
                isnothing(imap_cache) && (imap_cache = _scan_inertia_map(inertia_dir))
                for (sh_i, nb_i) in get(imap_cache, kk(kv), Tuple{Float64,Int}[])
                    o_try = nw_feas_mod.offset_from_center(E_v[ik], sh_i, nb_i)
                    if !isnothing(o_try); o_k = o_try; break; end
                end
            end
            isnothing(o_k) && return nothing
            offs_out[ik] = o_k
        end
        return offs_out
    end
    offs_old = _get_offs(cur_data.E, cur_data.ks)
    t_sol = @elapsed data_raw = job_mod.prepare(cfg, d.H, d.S, d.B, d.pos, pre; build_neighbors=false)
    offs_new = _get_offs(data_raw.E, data_raw.ks)
    if isnothing(offs_old) || isnothing(offs_new) || length(offs_old) != length(cur_data.E) ||
       length(offs_new) != length(data_raw.E)
        K_full = kmesh_mod.get_kpoints(Int64.(mesh_exp), d.B, data_raw.C, d.S, d.pos; config=cfg, deeph_dir=pre)
        data_out = merge(data_raw, (; K=K_full))
        return (; data=data_out, incremental_used=false, reason="offsets_unavailable",
                  solve_s=t_sol, overlap_s=time() - t0 - t_sol, total_s=time() - t0,
                  n_unchanged=0, n_rotated=0, n_recomputed=length(data_raw.E))
    end
    nk = length(data_raw.E)
    nb_old = length(cur_data.E[1]); nb_got = length(data_raw.E[1])
    lo_g = maximum(k -> Int(offs_new[k]) + 1, 1:nk)
    hi_g = minimum(k -> Int(offs_new[k]) + length(data_raw.E[k]), 1:nk)
    if lo_g > hi_g || (hi_g - lo_g + 1) < max(nb_old, div(3 * nb_got, 4))
        K_full = kmesh_mod.get_kpoints(Int64.(mesh_exp), d.B, data_raw.C, d.S, d.pos; config=cfg, deeph_dir=pre)
        data_out = merge(data_raw, (; K=K_full))
        return (; data=data_out, incremental_used=false, reason="staggered_global_offsets",
                  solve_s=t_sol, overlap_s=time() - t0 - t_sol, total_s=time() - t0,
                  n_unchanged=0, n_rotated=0, n_recomputed=nk)
    end
    W_common = hi_g - lo_g + 1
    E_sl = Vector{Vector{Float64}}(undef, nk)
    C_sl = Vector{Matrix{ComplexF64}}(undef, nk)
    unchanged_mask = falses(nk)
    for ik in 1:nk
        r_new = (lo_g - Int(offs_new[ik])):(hi_g - Int(offs_new[ik]))
        E_sl[ik] = Float64.(data_raw.E[ik][r_new])
        C_sl[ik] = Matrix{ComplexF64}(data_raw.C[ik][:, r_new])
        o_lo = Int(offs_old[ik]) + 1; o_hi = Int(offs_old[ik]) + length(cur_data.E[ik])
        if o_lo <= lo_g && hi_g <= o_hi
            r_old = (lo_g - Int(offs_old[ik])):(hi_g - Int(offs_old[ik]))
            if length(r_old) == W_common && maximum(abs.(cur_data.E[ik][r_old] .- E_sl[ik])) <= 1e-8
                if norm(cur_data.C[ik][:, r_old] .- C_sl[ik]) <= 1e-6 * max(1.0, norm(C_sl[ik]))
                    unchanged_mask[ik] = true
                end
            end
        end
    end
    n_unch_k = count(unchanged_mask)
    cov_req = (isnothing(req_lo) || lo_g <= Int(req_lo)) && (isnothing(req_hi) || hi_g >= Int(req_hi))
    # Task 121.4: Unify execution backend selection with choose_overlap_backend using actual changed-edge fraction
    n_chg_k = nk - n_unch_k
    n_tot_e_est = max(1, nk * 6)
    frac_k_act = nk > 0 ? Float64(n_chg_k) / Float64(nk) : 1.0
    n_chg_e_est = n_chg_k == 0 ? 0 : min(n_tot_e_est, round(Int, n_tot_e_est * min(1.0, 2.0 * frac_k_act - frac_k_act^2)))
    be_choice = choose_overlap_backend(n_chg_e_est, n_tot_e_est, t_full_ov_s; t_inc_edge_s=t_inc_edge_s)
    use_full_vec = isnothing(inc_ov_mod) || (overlap_backend == :full_vectorized) || (overlap_backend == :auto && be_choice.backend == :full_vectorized)
    if use_full_vec
        t_ov = @elapsed K_full = kmesh_mod.get_kpoints(Int64.(mesh_exp), d.B, C_sl, d.S, d.pos; config=cfg, deeph_dir=pre)
        data_out = merge(data_raw, (; E=E_sl, C=C_sl, K=K_full, overlap_seconds=t_ov))
        return (; data=data_out, incremental_used=false, overlap_backend_used=:full_vectorized,
                  covered_requested=cov_req, reason="all_k_changed_vectorized_full_faster",
                  lo_g, hi_g, width=W_common, solve_s=t_sol, overlap_s=t_ov, total_s=time() - t0,
                  n_unchanged=0, n_rotated=0, n_recomputed=nk,
                  n_edges_direct=0, n_edges_rot=0, n_edges_trs=0, rot_s=0.0, edge_s=t_ov)
    end
    partners = trs ? _trs_partner_map(data_raw.ks, mesh_exp) : Dict{Int,Int}()
    t_ov = @elapsed inc_res = inc_ov_mod.update_midpoint_overlaps_incremental(
        kmesh_mod, job_mod.bloch_sparse, mesh_exp, Matrix{Float64}(d.B), d.S, d.pos,
        cur_data.E, cur_data.C, offs_old, cur_data.K,
        C_sl, lo_g, hi_g, unchanged_mask;
        trs_partner_of=partners, deg_tol_eV=deg_tol_eV, use_trs_edges=trs,
    )
    data_out = merge(data_raw, (; E=E_sl, C=C_sl, K=inc_res.K, overlap_seconds=t_ov))
    st = inc_res.stats
    return (; data=data_out, incremental_used=true, overlap_backend_used=:incremental,
              covered_requested=cov_req, reason="incremental_overlap_updated",
              lo_g, hi_g, width=W_common, solve_s=t_sol, overlap_s=t_ov, total_s=time() - t0,
              n_unchanged=st.n_k_unchanged, n_rotated=st.n_k_rotated, n_recomputed=st.n_k_recompute,
              n_edges_direct=st.n_direct_slice, n_edges_rot=st.n_rotated_block,
              n_edges_trs=st.n_edges_trs_folded, rot_s=st.rot_s, edge_s=st.edge_s,
              measured_t_inc_edge_s=(st.n_rotated_block + st.n_direct_slice > 0 ? st.edge_s / Float64(max(1, st.n_rotated_block)) : nothing))
end

function adaptive_initial_nb_from_probe(
    inertia_fn::Function, kpts, win::Tuple{Real,Real}, sigma::Real,
    nf_est::Int, n_span_est::Int, n_ao::Int;
    quantum::Int=8, probe_margin_eV::Float64=0.40,
)
    wlo = Float64(win[1]) - 1e-4
    whi = Float64(win[2]) + 1e-4
    c = Int[Int(inertia_fn(kv, Float64(sigma))) for kv in kpts]
    nlo = Int[Int(inertia_fn(kv, wlo)) for kv in kpts]
    nhi = Int[Int(inertia_fn(kv, whi)) for kv in kpts]
    nlo_out = Int[Int(inertia_fn(kv, wlo - probe_margin_eV)) for kv in kpts]
    nhi_out = Int[Int(inertia_fn(kv, whi + probe_margin_eV)) for kv in kpts]
    B_frz = minimum(nlo) + 1
    C_frz = maximum(nhi)
    span_true = max(1, C_frz - B_frz + 1)
    lo_slab = maximum(i -> max(0, nlo[i] - nlo_out[i]), eachindex(kpts))
    hi_slab = maximum(i -> max(0, nhi_out[i] - nhi[i]), eachindex(kpts))
    A_req = max(1, B_frz - max(8, lo_slab))
    D_req = min(n_ao, C_frz + max(8, hi_slab))
    half_need = maximum(i -> max(c[i] - A_req + 1, D_req - c[i]), eachindex(kpts))
    nb_raw = 2 * max(half_need, cld(span_true, 2))
    nb = min(n_ao - 2, quantum * cld(max(nb_raw, span_true + 16), quantum))
    nw_target = min(nb - quantum, span_true + div(lo_slab + hi_slab, 2))
    return (; nb, nw_target, span_true, B_frz, C_frz, A_req, D_req, lo_slab, hi_slab, c, nlo, nhi)
end

"""Task 114.1: Demand-driven initial NB using exact same-radius inertia bracketing around `sigma`
(fixes asymmetric-DOS under-coverage where equal-count `2*max(c-A,D-c)` misses low/high slab)."""
function demand_driven_initial_nb(
    cov_mod, inertia_fn::Function, kpts, win::Tuple{Real,Real}, sigma::Real, n_ao::Int;
    quantum::Int=8, probe_margin_eV::Float64=0.40, min_side_bands::Int=8, tighten_steps::Int=2,
)
    wlo = Float64(win[1]) - 1e-4; whi = Float64(win[2]) + 1e-4
    sigma_f = Float64(sigma)
    nlo = Int[Int(inertia_fn(kv, wlo)) for kv in kpts]
    nhi = Int[Int(inertia_fn(kv, whi)) for kv in kpts]
    nlo_out = Int[Int(inertia_fn(kv, wlo - probe_margin_eV)) for kv in kpts]
    nhi_out = Int[Int(inertia_fn(kv, whi + probe_margin_eV)) for kv in kpts]
    B_frz = minimum(nlo) + 1
    C_frz = maximum(nhi)
    span_true = max(1, C_frz - B_frz + 1)
    lo_slab = maximum(i -> max(0, nlo[i] - nlo_out[i]), eachindex(kpts))
    hi_slab = maximum(i -> max(0, nhi_out[i] - nhi[i]), eachindex(kpts))
    req_lo = max(1, B_frz - max(min_side_bands, lo_slab))
    req_hi = min(n_ao, C_frz + max(min_side_bands, hi_slab))
    rho_hint = max(abs(wlo - probe_margin_eV - sigma_f), abs(whi + probe_margin_eV - sigma_f), 0.25)
    nb_cap = max(quantum, n_ao - 2)
    nb_max = span_true
    rho_max_used = rho_hint
    n_evals_tot = 4 * length(kpts)
    per_k_nb = Int[]
    all_ok = true
    for kv in kpts
        br = cov_mod.bracket_inertia_radius_for_slab(
            sh -> Int(inertia_fn(kv, sh)), sigma_f, req_lo, req_hi;
            rho0=rho_hint, tighten_steps=tighten_steps, align_block=quantum, nb_cap=nb_cap,
        )
        n_evals_tot += br.n_evals
        push!(per_k_nb, br.nb_need)
        nb_max = max(nb_max, br.nb_need)
        rho_max_used = max(rho_max_used, br.rho)
        all_ok &= br.ok
    end
    nb = min(nb_cap, max(quantum * cld(span_true + 2 * min_side_bands, quantum), nb_max))
    nw_target = min(nb - quantum, span_true + div(lo_slab + hi_slab, 2))
    return (; ok=all_ok, nb, nw_target, span_true, B_frz, C_frz, req_lo, req_hi,
              lo_slab, hi_slab, rho_final=rho_max_used, per_k_nb, n_inertia_evals=n_evals_tot)
end

"""Task 114.2/114.4: Plan per-k NB expansion from actual missing global bands and compare real
affected-edge incremental overlap cost against full vectorized overlap cost."""
function plan_nb_expansion_from_demand(
    cov_mod, E::AbstractVector{<:AbstractVector{<:Real}}, offs::AbstractVector{<:Integer},
    req_lo::Union{Int,AbstractVector{<:Integer}}, req_hi::Union{Int,AbstractVector{<:Integer}},
    sigma::Float64;
    trs_keys=nothing, inertia_fn_by_k=nothing, nb_cap::Union{Nothing,Int}=nothing,
    t_ao_per_k_s::Float64=25.0, t_ov_full_s::Float64=60.0, t_opt_s::Float64=180.0,
    t_inc_edge_s::Union{Nothing,Float64}=nothing,
    k_workers::Int=1, n_neighbors::Int=6,
)
    pl = cov_mod.plan_partial_nb_expansion(E, offs, req_lo, req_hi, sigma;
        trs_keys=trs_keys, inertia_fn_by_k=inertia_fn_by_k, nb_cap=nb_cap)
    nk = length(E)
    n_tot_edges = max(1, nk * max(1, n_neighbors))
    frac_k = nk > 0 ? Float64(pl.n_need) / Float64(nk) : 0.0
    n_chg_edges = pl.n_need == 0 ? 0 : min(n_tot_edges, round(Int, n_tot_edges * min(1.0, 2.0 * frac_k - frac_k^2)))
    ov_ch = choose_overlap_backend(n_chg_edges, n_tot_edges, t_ov_full_s; t_inc_edge_s=t_inc_edge_s)
    ov_cost_s = pl.n_need == 0 ? 0.0 : (ov_ch.backend == :incremental ? ov_ch.est_inc_s : ov_ch.est_full_s)
    solve_cost_s = (Float64(pl.n_irr_need) * max(0.0, t_ao_per_k_s)) / Float64(max(1, k_workers))
    total_cost_s = solve_cost_s + ov_cost_s + max(0.0, t_opt_s)
    # Task 121: Group truly missing k-points by their needed_nb and distinguish :covered / :needs_expand / :unknown
    width_groups = Dict{Int,Vector{Int}}()
    for ik in pl.need_pts
        push!(get!(width_groups, Int(pl.per_k_nb[ik]), Int[]), Int(ik))
    end
    gap_status = pl.n_need == 0 ? :covered : (pl.ok && !isnothing(inertia_fn_by_k) ? :needs_expand_certified : :needs_expand_est)
    return (; plan=pl, n_irr_need=pl.n_irr_need, n_need=pl.n_need, nb_new=pl.max_needed_nb,
              already_covered=(pl.n_need == 0), gap_status, width_groups,
              overlap_backend=ov_ch.backend, ov_cost_s, solve_cost_s, total_cost_s, n_chg_edges, n_tot_edges)
end

end # module IncrementalNBExpand
