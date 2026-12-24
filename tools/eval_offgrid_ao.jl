#!/usr/bin/env julia
# Direct sparse/dense AO generalized eigenvalue reference solver for off-grid evaluation.
#
# Solves H(k) c = e S(k) c on arbitrary off-grid fractional k-points directly from the
# DeepH-pack AO Hamiltonian using AutoWannier's exact sparse shift-invert (MKL Pardiso)
# or dense solver, verifies eigenpair residuals and S-orthonormality, and aligns global
# 1-based band indices via Sylvester inertia when evaluating band-index targets.
#
# Usage:
#   julia --project=. tools/eval_offgrid_ao.jl <spec.json> <out.json>

using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Printf

const ROOT = abspath(joinpath(@__DIR__, ".."))
include(joinpath(ROOT, "scdm_utils.jl"))
include(joinpath(ROOT, "kmesh.jl"))
include(joinpath(ROOT, "spread_functional.jl"))
include(joinpath(ROOT, "maximally_localized.jl"))
include(joinpath(ROOT, "scdm_entanglement.jl"))
include(joinpath(ROOT, "subspace_opt.jl"))
include(joinpath(ROOT, "jobs/job_scdm_entanglement.jl"))
include(joinpath(ROOT, "workflow/inertia.jl"))
include(joinpath(ROOT, "workflow/physical_predicates.jl"))
include(joinpath(ROOT, "workflow/window_bracket.jl"))
include(joinpath(ROOT, "workflow/spin_mode.jl"))
include(joinpath(ROOT, "workflow/solver_inputs.jl"))
import .PhysicalPredicates
Core.eval(job_scdm_entanglement, :(isdefined(@__MODULE__, :near_fermi_mixed_precision) || include(joinpath($(ROOT), "workflow", "mixed_precision_solver.jl"))))
const job = job_scdm_entanglement

function _read_vmhwm_gb()
    isfile("/proc/self/status") || return nothing
    for line in eachline("/proc/self/status")
        if startswith(line, "VmHWM:")
            toks = split(line)
            length(toks) >= 2 && return parse(Float64, toks[2]) / (1024.0 * 1024.0)
        end
    end
    return nothing
end

function _eig_diagnostics(Hk, Sk, e_vec::Vector{Float64}, C_mat::AbstractMatrix)
    size(C_mat, 2) == 0 && return 0.0, 0.0
    HC = Hk * C_mat
    SC = Sk * C_mat
    rmax = maximum(
        j -> norm(@view(HC[:, j]) .- e_vec[j] .* @view(SC[:, j])) / max(norm(@view(SC[:, j])), 1e-12),
        1:size(C_mat, 2),
    )
    omax = maximum(abs, C_mat' * SC - I)
    return Float64(rmax), Float64(omax)
end

function main()
    length(ARGS) == 2 || error("Usage: eval_offgrid_ao.jl <spec.json> <out.json>")
    spec = JSON.parsefile(ARGS[1])
    out_path = ARGS[2]

    ao_dir = String(spec["ao_dir"])
    kpoints = [Float64.(collect(k)) for k in spec["kpoints"]]
    ef = Float64(spec["ef"])
    has_win = haskey(spec, "target_window") && !isnothing(spec["target_window"])
    win = has_win ? (Float64(spec["target_window"][1]), Float64(spec["target_window"][2])) : nothing
    has_bands = haskey(spec, "target_bands") && !isnothing(spec["target_bands"])
    target_bands = has_bands ? Int.(collect(spec["target_bands"])) : nothing
    def_raw = get(spec, "defect_filter", nothing)
    has_def = !has_win && !has_bands && !isnothing(def_raw)
    def_center = has_def ? Float64.(collect(def_raw["defect_center_cart_A"])) : zeros(3)
    n_def_states = has_def ? max(1, Int(def_raw["n_defect_states"])) : 0
    def_env = has_def ? (Float64(def_raw["defect_energy_envelope_eV"][1]), Float64(def_raw["defect_energy_envelope_eV"][2])) : (0.0, 0.0)
    def_r_core = has_def ? Float64(get(def_raw, "core_radius_A", 6.0)) : 6.0
    def_gamma = has_def ? Float64.(collect(get(def_raw, "defect_energies_gamma_eV", Float64[]))) : Float64[]

    solve_ef = if haskey(spec, "solve_ef") && !isnothing(spec["solve_ef"])
        Float64(spec["solve_ef"])
    elseif has_win
        0.5 * (win[1] + win[2])
    elseif has_def
        0.5 * (def_env[1] + def_env[2])
    else
        ef
    end

    nb_req = Int(get(spec, "num_band", 40))
    nb_cap = Int(get(spec, "max_num_band", max(nb_req * 2, 160)))
    spin_ch = get(spec, "spin_channel", nothing)
    cache_root = get(spec, "cache_dir", nothing)
    verify_res = Bool(get(spec, "verify_residuals", true))
    solver_prec_req = lowercase(strip(String(get(spec, "solver_precision", "auto-ram-relief"))))

    t_load = @elapsed d = solver_inputs(ao_dir)
    spin_mode, _ = detect_spin_mode(d)
    if spin_mode == "collinear" && !isnothing(spin_ch) && !isempty(String(spin_ch))
        ch_norm = lowercase(strip(String(spin_ch)))
        ch_norm = (ch_norm == "down") ? "dn" : ch_norm
        d = channel_inputs(d, ch_norm)
    end

    n_ao = Int(d.n)
    n_atoms = length(d.counts)
    dense = (n_ao <= 256)
    trs = !(hasproperty(d, :spinful) && Bool(d.spinful)) && job.is_real_hs(d.H, d.S)
    lat_ao = Matrix{Float64}(2π * inv(d.B)')
    core_orbs = Int[]
    orb_shifts = Vector{NTuple{3,Int}}()
    if has_def
        A_inv = inv(lat_ao)
        if !isempty(def_gamma)
            resize!(orb_shifts, n_ao)
            @inbounds for a in 1:n_ao
                df_raw = A_inv * (@view(d.pos[:, a]) .- def_center)
                n0 = round.(Int, df_raw)
                df0 = df_raw .- n0
                best_n2 = Inf
                best_n = (-n0[1], -n0[2], -n0[3])
                for n1 in -1:1, n2 in -1:1, n3 in -1:1
                    v1 = lat_ao[1, 1] * (df0[1] + n1) + lat_ao[1, 2] * (df0[2] + n2) + lat_ao[1, 3] * (df0[3] + n3)
                    v2 = lat_ao[2, 1] * (df0[1] + n1) + lat_ao[2, 2] * (df0[2] + n2) + lat_ao[2, 3] * (df0[3] + n3)
                    v3 = lat_ao[3, 1] * (df0[1] + n1) + lat_ao[3, 2] * (df0[2] + n2) + lat_ao[3, 3] * (df0[3] + n3)
                    n2_val = v1 * v1 + v2 * v2 + v3 * v3
                    if n2_val < best_n2
                        best_n2 = n2_val
                        best_n = (-n0[1] + n1, -n0[2] + n2, -n0[3] + n3)
                    end
                end
                orb_shifts[a] = best_n
            end
        else
            r_c2 = def_r_core^2
            d2s = Vector{Float64}(undef, n_ao)
            for a in 1:n_ao
                df = A_inv * (@view(d.pos[:, a]) .- def_center)
                df .-= round.(df)
                d2s[a] = sum(abs2, lat_ao * df)
                d2s[a] <= r_c2 && push!(core_orbs, a)
            end
            isempty(core_orbs) && (core_orbs = partialsortperm(d2s, 1:min(64, n_ao)))
        end
    end
    p_axes_ao = PhysicalPredicates.detect_periodic_axes(lat_ao, collect(keys(d.H)); H_R=d.H, S_R=d.S, n=n_ao)
    lu_mem_gb = PhysicalPredicates.estimate_lu_memory_gb(n_ao, PhysicalPredicates.bloch_union_nnz(d.H, n_ao); is_real=false, dim=count(p_axes_ao))
    ram_budget_gb = parse(Float64, get(ENV, "AW_RAM_BUDGET_GB", string(round(Sys.total_memory() / (1024.0^3) * 0.80; digits=1))))
    use_fp32 = (!dense) && (
        solver_prec_req in ("fp32-ir", "fp32-ir-gmres") ||
        (solver_prec_req == "auto-ram-relief" && lu_mem_gb >= 0.45 * ram_budget_gb)
    )
    nb_cap = min(n_ao, max(nb_cap, nb_req))
    nb_init = dense ? n_ao : min(n_ao, nb_req)

    eff_cache = if !isnothing(cache_root) && !isempty(String(cache_root))
        job.eigen_cache_directory(String(cache_root), ao_dir; create=true)
    else
        nothing
    end

    nk = length(kpoints)
    ao_full = Vector{Vector{Float64}}(undef, nk)
    ao_target = Vector{Vector{Float64}}(undef, nk)
    ao_target_indices = Vector{Any}(fill(nothing, nk))
    defect_core_weights = Vector{Any}(fill(nothing, nk))
    defect_min_sv = fill(NaN, nk)
    defect_min_weight = fill(NaN, nk)
    per_k_seconds = zeros(Float64, nk)
    per_k_from_cache = falses(nk)
    res_list = zeros(Float64, nk)
    orth_list = zeros(Float64, nk)
    inertia_at_solve = fill(-1, nk)

    sym_pool = job.PardisoSymbolicPool()
    try
        function _solve_one(k::Vector{Float64}, nb::Int)
            Hk = job.bloch_sparse(d.H, k)
            Sk = job.bloch_sparse(d.S, k)
            inertia_ref = Ref(-1)
            from_cache = false
            t0 = time()
            function _solve_uncached()
                use_d = dense || (nb >= n_ao)
                use_real = !use_d && trs && job._nf_is_trim_k(k)
                H_use = use_real ? job.bloch_sparse_real(d.H, k) : Hk
                S_use = use_real ? job.bloch_sparse_real(d.S, k) : Sk
                if use_fp32 && !use_d && nb <= n_ao - 2
                    e_mp, c_mp, mp_info = job.near_fermi_mixed_precision(
                        H_use, S_use, solve_ef, nb;
                        mode=:fp32_ir_gmres, eig_tol=1e-8, allow_fallback=(lu_mem_gb <= 0.50 * ram_budget_gb),
                    )
                    if haskey(mp_info, "inertia") && !isnothing(mp_info["inertia"])
                        inertia_ref[] = Int(mp_info["inertia"])
                    end
                    return Vector{Float64}(e_mp), Matrix{ComplexF64}(c_mp)
                end
                return job.near_fermi(H_use, S_use, solve_ef, nb; dense=use_d, sym_pool=sym_pool, inertia_out=inertia_ref)
            end
            e_vec, C_mat = if !isnothing(eff_cache)
                hit = job.probe_eigenpair(eff_cache, k, solve_ef, nb, dense; trs=trs)
                from_cache = hit in (:exact, :trs, :superset, :superset_trs)
                job.cached_eigenpairs(eff_cache, k, solve_ef, nb, dense; trs=trs) do
                    _solve_uncached()
                end
            else
                _solve_uncached()
            end
            dt = time() - t0
            if inertia_ref[] >= 0 && !isnothing(eff_cache)
                job.cached_inertia(() -> inertia_ref[], eff_cache, k, solve_ef; trs=trs)
            end
            rmax, omax = verify_res ? _eig_diagnostics(Hk, Sk, collect(Float64, e_vec), C_mat) : (0.0, 0.0)
            return collect(Float64, e_vec), Matrix{ComplexF64}(C_mat), inertia_ref[], dt, from_cache, rmax, omax, Hk, Sk
        end

        function _window_bracketed(e::Vector{Float64}, Hk, Sk, wlo::Float64, whi::Float64, inert_at_solve::Int)
            inertia_fn = shift -> (inert_at_solve >= 0 && abs(shift - solve_ef) < 1e-12) ?
                inert_at_solve : occupied_below(Hk, Sk, shift; fp32=use_fp32)
            return WindowBracket.brackets_window(e, wlo, whi, n_ao, solve_ef, inertia_fn)
        end

        C_ref_gamma = nothing
        if has_def && !isempty(def_gamma)
            nb_g = nb_init
            g_wlo, g_whi = minimum(def_gamma) - 0.05, maximum(def_gamma) + 0.05
            e_g, C_g, inert_g, _, _, _, _, H_g, S_g = _solve_one([0.0, 0.0, 0.0], nb_g)
            br_g = _window_bracketed(e_g, H_g, S_g, g_wlo, g_whi, inert_g)
            while !br_g && nb_g < nb_cap
                nb_g = min(nb_cap, max(nb_g + 16, 2 * nb_g))
                e_g, C_g, inert_g, _, _, _, _, H_g, S_g = _solve_one([0.0, 0.0, 0.0], nb_g)
                br_g = _window_bracketed(e_g, H_g, S_g, g_wlo, g_whi, inert_g)
            end
            used = falses(length(e_g))
            sel_g = Int[]
            for etgt in sort(def_gamma)
                best_j, best_d = 0, Inf
                for j in eachindex(e_g)
                    used[j] && continue
                    d_e = abs(e_g[j] - etgt)
                    if d_e < best_d
                        best_d = d_e
                        best_j = j
                    end
                end
                best_j > 0 && (used[best_j] = true; push!(sel_g, best_j))
            end
            sort!(sel_g)
            !isempty(sel_g) && (C_ref_gamma = Matrix{ComplexF64}(C_g[:, sel_g]))
        end

        for idx in 1:nk
            k = kpoints[idx]
            nb = nb_init
            e_vec, C_mat, inert, dt, from_cache, rmax, omax, Hk, Sk = _solve_one(k, nb)

            if has_win
                wlo, whi = win
                is_bracketed = _window_bracketed(e_vec, Hk, Sk, wlo, whi, inert)
                while !is_bracketed && nb < nb_cap
                    nb = min(nb_cap, max(nb + 16, 2 * nb))
                    e_vec, C_mat, inert, dt, from_cache, rmax, omax, Hk, Sk = _solve_one(k, nb)
                    is_bracketed = _window_bracketed(e_vec, Hk, Sk, wlo, whi, inert)
                end
                if !is_bracketed
                    error("Off-grid AO spectrum did not bracket target_window=$(win) at k=$(k) (nb=$(length(e_vec))/$(nb_cap), range=($(first(e_vec)), $(last(e_vec))))")
                end
                ao_target[idx] = filter(x -> wlo <= x <= whi, e_vec)
            elseif has_def
                wlo_d, whi_d = def_env[1] - 0.05, def_env[2] + 0.05
                is_br_d = _window_bracketed(e_vec, Hk, Sk, wlo_d, whi_d, inert)
                while !is_br_d && nb < nb_cap
                    nb = min(nb_cap, max(nb + 16, 2 * nb))
                    e_vec, C_mat, inert, dt, from_cache, rmax, omax, Hk, Sk = _solve_one(k, nb)
                    is_br_d = _window_bracketed(e_vec, Hk, Sk, wlo_d, whi_d, inert)
                end
                SC_d = Sk * C_mat
                mid_d = 0.5 * (def_env[1] + def_env[2])
                w_core = Dict{Int,Float64}()
                if !isnothing(C_ref_gamma)
                    C_ref_k = Matrix{ComplexF64}(undef, size(C_ref_gamma))
                    n_ref = size(C_ref_gamma, 2)
                    @inbounds for a in 1:n_ao
                        nI = orb_shifts[a]
                        ph = cis(-2π * (k[1] * nI[1] + k[2] * nI[2] + k[3] * nI[3]))
                        for m in 1:n_ref
                            C_ref_k[a, m] = ph * C_ref_gamma[a, m]
                        end
                    end
                    O_mat = C_ref_k' * SC_d
                    ov = vec(sum(abs2, O_mat; dims=1))
                    pad_d = max(0.5, 2.0 * (def_env[2] - def_env[1]))
                    cand_js = [j for j in eachindex(e_vec) if (def_env[1] - pad_d <= e_vec[j] <= def_env[2] + pad_d)]
                    length(cand_js) < n_def_states && (cand_js = collect(eachindex(e_vec)))
                    for j in cand_js
                        w_core[j] = ov[j]
                    end
                else
                    cand_js = [j for j in eachindex(e_vec) if (def_env[1] - 0.35 <= e_vec[j] <= def_env[2] + 0.35)]
                    length(cand_js) < n_def_states && (cand_js = collect(eachindex(e_vec)))
                    for j in cand_js
                        wc = 0.0
                        @inbounds for a in core_orbs
                            wc += real(conj(C_mat[a, j]) * SC_d[a, j])
                        end
                        w_core[j] = wc
                    end
                end
                sort!(cand_js; by = j -> (-w_core[j], abs(e_vec[j] - mid_d)))
                top_js = sort!(cand_js[1:min(n_def_states, length(cand_js))]; by = j -> e_vec[j])
                ao_target[idx] = Float64[e_vec[j] for j in top_js]
                defect_core_weights[idx] = Float64[round(w_core[j]; digits=4) for j in top_js]
                if !isnothing(C_ref_gamma) && !isempty(top_js)
                    O_sel = Matrix{ComplexF64}(C_ref_k' * (SC_d[:, top_js]))
                    sv_k = svdvals(O_sel)
                    defect_min_sv[idx] = isempty(sv_k) ? 0.0 : Float64(minimum(sv_k))
                    defect_min_weight[idx] = Float64(minimum(w_core[j] for j in top_js))
                end
            elseif has_bands
                bmin = minimum(target_bands)
                bmax = maximum(target_bands)
                # Ensure target band indices are covered
                while true
                    below_cnt = if length(e_vec) == n_ao
                        count(<(solve_ef), e_vec)
                    elseif inert >= 0 && minimum(abs.(e_vec .- solve_ef)) > 1e-7
                        inert
                    else
                        piv = WindowBracket.interior_inertia_pivot(e_vec, solve_ef)
                        isnothing(piv) ? occupied_below(Hk, Sk, solve_ef; fp32=use_fp32) : occupied_below(Hk, Sk, piv; fp32=use_fp32)
                    end
                    ref_piv = if length(e_vec) == n_ao
                        solve_ef
                    elseif inert >= 0 && minimum(abs.(e_vec .- solve_ef)) > 1e-7
                        solve_ef
                    else
                        piv = WindowBracket.interior_inertia_pivot(e_vec, solve_ef)
                        isnothing(piv) ? solve_ef : piv
                    end
                    offset = below_cnt - count(<(ref_piv), e_vec)
                    if (offset + 1 <= bmin) && (offset + length(e_vec) >= bmax)
                        ao_target[idx] = [e_vec[b - offset] for b in target_bands]
                        ao_target_indices[idx] = target_bands
                        break
                    end
                    if nb >= nb_cap
                        error("Off-grid AO spectrum [$(offset+1)..$(offset+length(e_vec))] does not cover target_bands=[$(bmin)..$(bmax)] at k=$(k) (nb=$(nb)/$(nb_cap))")
                    end
                    nb = min(nb_cap, max(nb + 24, 2 * nb))
                    e_vec, C_mat, inert, dt, from_cache, rmax, omax, Hk, Sk = _solve_one(k, nb)
                end
            else
                ao_target[idx] = e_vec
            end

            ao_full[idx] = e_vec
            per_k_seconds[idx] = dt
            per_k_from_cache[idx] = from_cache
            res_list[idx] = rmax
            orth_list[idx] = omax
            inertia_at_solve[idx] = inert

            @printf("[eval_offgrid_ao] k %2d/%2d (%.5f, %.5f, %.5f) nb=%d n_tgt=%d t=%.2fs cache=%s res=%.2e orth=%.2e\n",
                    idx, nk, k[1], k[2], k[3], length(e_vec), length(ao_target[idx]), dt,
                    string(from_cache), rmax, omax)
            flush(stdout)
        end
    finally
        job.release!(sym_pool)
    end

    fresh_times = [per_k_seconds[i] for i in 1:nk if !per_k_from_cache[i]]
    ao_time_per_k = isempty(fresh_times) ? nothing : (sum(fresh_times) / length(fresh_times))

    def_cont = if has_def && any(isfinite, defect_min_sv)
        valid_i = [i for i in 1:nk if isfinite(defect_min_sv[i])]
        min_w = minimum(defect_min_weight[i] for i in valid_i)
        all_w = Float64[w for row in defect_core_weights if !isnothing(row) for w in row]
        mean_w = isempty(all_w) ? min_w : (sum(all_w) / length(all_w))
        min_sv = minimum(defect_min_sv[i] for i in valid_i)
        hyb_cnt = count(i -> defect_min_weight[i] < 0.35 || defect_min_sv[i] < 0.35, valid_i)
        isolated = (hyb_cnt == 0 && min_sv >= 0.35)
        if !isolated
            @printf("[eval_offgrid_ao] WARNING: defect subspace hybridized at %d/%d k-points (min_weight=%.4f, min_sv=%.4f)\n",
                    hyb_cnt, length(valid_i), min_w, min_sv)
        end
        Dict{String,Any}(
            "isolated" => isolated,
            "hybridized_k_count" => hyb_cnt,
            "min_state_weight" => round(min_w; digits=4),
            "mean_state_weight" => round(mean_w; digits=4),
            "min_subspace_sv" => round(min_sv; digits=4),
            "per_k_min_sv" => [round(defect_min_sv[i]; digits=4) for i in valid_i],
        )
    else
        nothing
    end

    result = Dict{String,Any}(
        "ao_dir" => ao_dir,
        "h_version" => basename(normpath(ao_dir)),
        "n_atoms" => n_atoms,
        "n_ao" => n_ao,
        "spinful" => Bool(hasproperty(d, :spinful) ? d.spinful : false),
        "spin_mode" => spin_mode,
        "spin_channel" => spin_ch,
        "orthogonal_basis" => Bool(hasproperty(d, :orthogonal_basis) ? d.orthogonal_basis : false),
        "solver_backend" => dense ? "dense_lapack" : "sparse_interior_pardiso",
        "solver_precision" => use_fp32 ? "fp32_ir_gmres" : "fp64",
        "lu_mem_est_gb" => lu_mem_gb,
        "load_seconds" => t_load,
        "ef_eV" => ef,
        "solve_ef_eV" => solve_ef,
        "kpoints" => kpoints,
        "ao_target_eV" => ao_target,
        "ao_full_eV" => ao_full,
        "ao_target_band_indices" => ao_target_indices,
        "defect_core_weights" => has_def ? defect_core_weights : nothing,
        "defect_subspace_continuity" => def_cont,
        "per_k_solve_seconds" => per_k_seconds,
        "per_k_from_cache" => collect(per_k_from_cache),
        "n_solved_fresh" => length(fresh_times),
        "n_from_cache" => nk - length(fresh_times),
        "ao_time_per_k_s" => ao_time_per_k,
        "eig_residual_max" => isempty(res_list) ? 0.0 : maximum(res_list),
        "s_orth_err_max" => isempty(orth_list) ? 0.0 : maximum(orth_list),
        "peak_rss_gb" => _read_vmhwm_gb(),
    )

    mkpath(dirname(abspath(out_path)))
    open(io -> JSON.print(io, result, 2), out_path, "w")
    println("[eval_offgrid_ao] Wrote $(out_path) (n_ao=$(n_ao), nk=$(nk), ao_time_per_k_s=$(ao_time_per_k))")
end

main()
