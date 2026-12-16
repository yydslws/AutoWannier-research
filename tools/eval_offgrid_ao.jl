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
include(joinpath(ROOT, "workflow/spin_mode.jl"))
include(joinpath(ROOT, "workflow/solver_inputs.jl"))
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

function _interior_pivot(e::Vector{Float64}, ref_shift::Float64)
    isempty(e) && return nothing
    if first(e) + 1e-6 < ref_shift < last(e) - 1e-6 && minimum(abs.(e .- ref_shift)) > 1e-6
        return ref_shift
    elseif length(e) >= 2
        j = argmax([e[i + 1] - e[i] for i in 1:(length(e) - 1)])
        return (e[j + 1] - e[j] > 2e-6) ? 0.5 * (e[j] + e[j + 1]) : nothing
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

    solve_ef = if haskey(spec, "solve_ef") && !isnothing(spec["solve_ef"])
        Float64(spec["solve_ef"])
    elseif has_win
        0.5 * (win[1] + win[2])
    else
        ef
    end

    nb_req = Int(get(spec, "num_band", 40))
    nb_cap = Int(get(spec, "max_num_band", max(nb_req * 2, 160)))
    spin_ch = get(spec, "spin_channel", nothing)
    cache_root = get(spec, "cache_dir", nothing)
    verify_res = Bool(get(spec, "verify_residuals", true))

    t_load = @elapsed d = solver_inputs(ao_dir)
    spin_mode, _ = detect_spin_mode(d)
    if spin_mode == "collinear" && !isnothing(spin_ch) && !isempty(String(spin_ch))
        d = channel_inputs(d, String(spin_ch))
    end

    n_ao = Int(d.n)
    n_atoms = length(d.counts)
    dense = (n_ao <= 256)
    trs = !(hasproperty(d, :spinful) && Bool(d.spinful)) && job.is_real_hs(d.H, d.S)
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
            e_vec, C_mat = if !isnothing(eff_cache)
                hit = job.probe_eigenpair(eff_cache, k, solve_ef, nb, dense; trs=trs)
                from_cache = hit in (:exact, :trs, :superset, :superset_trs)
                job.cached_eigenpairs(eff_cache, k, solve_ef, nb, dense; trs=trs) do
                    if !dense && trs && job._nf_is_trim_k(k)
                        H_r = job.bloch_sparse_real(d.H, k)
                        S_r = job.bloch_sparse_real(d.S, k)
                        job.near_fermi(H_r, S_r, solve_ef, nb; dense=false, sym_pool=sym_pool, inertia_out=inertia_ref)
                    else
                        job.near_fermi(Hk, Sk, solve_ef, nb; dense=dense, sym_pool=sym_pool, inertia_out=inertia_ref)
                    end
                end
            else
                if !dense && trs && job._nf_is_trim_k(k)
                    H_r = job.bloch_sparse_real(d.H, k)
                    S_r = job.bloch_sparse_real(d.S, k)
                    job.near_fermi(H_r, S_r, solve_ef, nb; dense=false, sym_pool=sym_pool, inertia_out=inertia_ref)
                else
                    job.near_fermi(Hk, Sk, solve_ef, nb; dense=dense, sym_pool=sym_pool, inertia_out=inertia_ref)
                end
            end
            dt = time() - t0
            if inertia_ref[] >= 0 && !isnothing(eff_cache)
                job.cached_inertia(() -> inertia_ref[], eff_cache, k, solve_ef; trs=trs)
            end
            rmax, omax = verify_res ? _eig_diagnostics(Hk, Sk, collect(Float64, e_vec), C_mat) : (0.0, 0.0)
            return collect(Float64, e_vec), inertia_ref[], dt, from_cache, rmax, omax, Hk, Sk
        end

        function _window_bracketed(e::Vector{Float64}, Hk, Sk, k::Vector{Float64}, wlo::Float64, whi::Float64)
            length(e) == n_ao && return true
            lo_ok = if first(e) < wlo
                true
            else
                n_wlo = occupied_below(Hk, Sk, wlo - 1e-9)
                piv = _interior_pivot(e, solve_ef)
                isnothing(piv) ? (n_wlo == 0) : (occupied_below(Hk, Sk, piv) - n_wlo == count(<(piv), e))
            end
            lo_ok || return false
            hi_ok = if last(e) > whi
                true
            else
                n_whi = occupied_below(Hk, Sk, whi + 1e-9)
                piv = _interior_pivot(e, solve_ef)
                isnothing(piv) ? (n_whi == n_ao) : (n_whi - occupied_below(Hk, Sk, piv) == count(>=(piv), e))
            end
            return hi_ok
        end

        for idx in 1:nk
            k = kpoints[idx]
            nb = nb_init
            e_vec, inert, dt, from_cache, rmax, omax, Hk, Sk = _solve_one(k, nb)

            if has_win
                wlo, whi = win
                while !_window_bracketed(e_vec, Hk, Sk, k, wlo, whi) && nb < nb_cap
                    nb = min(nb_cap, max(nb + 16, 2 * nb))
                    e_vec, inert, dt, from_cache, rmax, omax, Hk, Sk = _solve_one(k, nb)
                end
                if !_window_bracketed(e_vec, Hk, Sk, k, wlo, whi)
                    error("Off-grid AO spectrum did not bracket target_window=$(win) at k=$(k) (nb=$(length(e_vec))/$(nb_cap), range=($(first(e_vec)), $(last(e_vec))))")
                end
                ao_target[idx] = filter(x -> wlo <= x <= whi, e_vec)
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
                        piv = _interior_pivot(e_vec, solve_ef)
                        isnothing(piv) ? occupied_below(Hk, Sk, solve_ef) : occupied_below(Hk, Sk, piv)
                    end
                    ref_piv = if length(e_vec) == n_ao
                        solve_ef
                    elseif inert >= 0 && minimum(abs.(e_vec .- solve_ef)) > 1e-7
                        solve_ef
                    else
                        piv = _interior_pivot(e_vec, solve_ef)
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
                    e_vec, inert, dt, from_cache, rmax, omax, Hk, Sk = _solve_one(k, nb)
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
        "load_seconds" => t_load,
        "ef_eV" => ef,
        "solve_ef_eV" => solve_ef,
        "kpoints" => kpoints,
        "ao_target_eV" => ao_target,
        "ao_full_eV" => ao_full,
        "ao_target_band_indices" => ao_target_indices,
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
