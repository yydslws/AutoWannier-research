module FewbandScore

using LinearAlgebra
using JSON

include(joinpath(@__DIR__, "window_score.jl"))
using .WindowScore: match_in_window

export linear_sum_assignment,
       match_states,
       read_hr_dat,
       eval_hr_energies,
       score_energies,
       score_hr,
       score_directory

"""
    linear_sum_assignment(cost::AbstractMatrix{<:Real}) -> (Vector{Int}, Vector{Int})

Exact minimum-weight rectangular linear sum assignment solver (shortest-augmenting-path
Hungarian / Jonker-Volgenant algorithm) matching `scipy.optimize.linear_sum_assignment`.
Returns `(row_ind, col_ind)` (1-based) with `row_ind` sorted in ascending order.
"""
function linear_sum_assignment(cost::AbstractMatrix{<:Real})
    nrows, ncols = size(cost)
    if nrows == 0 || ncols == 0
        return Int[], Int[]
    end
    transposed = nrows > ncols
    C = transposed ? Matrix{Float64}(transpose(cost)) : Matrix{Float64}(cost)
    m, n = size(C) # m <= n

    # Check finiteness (matching scipy behavior)
    @inbounds for x in C
        isfinite(x) || throw(ArgumentError("cost matrix contains non-finite entries"))
    end

    # 1-based Hungarian with dummy column n+1 (index 0 in 0-based)
    # Using classic 0-indexed style shifted by +1: row 1..m, col 1..n, dummy col 0 stored at index n+1
    u = zeros(Float64, m + 1) # u[1..m] for rows, u[m+1] for dummy row 0
    v = zeros(Float64, n + 1) # v[1..n] for cols, v[n+1] for dummy col 0
    p = zeros(Int, n + 1)     # p[j] = matched row for col j (0 means unmatched)
    way = zeros(Int, n + 1)
    minv = Vector{Float64}(undef, n + 1)
    used = Vector{Bool}(undef, n + 1)
    dummy_col = n + 1

    @inbounds for i in 1:m
        p[dummy_col] = i
        j0 = dummy_col
        fill!(minv, Inf)
        fill!(used, false)
        while true
            used[j0] = true
            i0 = p[j0]
            delta = Inf
            j1 = dummy_col
            ui0 = u[i0]
            for j in 1:n
                if !used[j]
                    cur = C[i0, j] - ui0 - v[j]
                    if cur < minv[j]
                        minv[j] = cur
                        way[j] = j0
                    end
                    if minv[j] < delta
                        delta = minv[j]
                        j1 = j
                    end
                end
            end
            for j in 1:n
                if used[j]
                    u[p[j]] += delta
                    v[j] -= delta
                else
                    minv[j] -= delta
                end
            end
            if used[dummy_col]
                u[p[dummy_col]] += delta
                v[dummy_col] -= delta
            else
                minv[dummy_col] -= delta
            end
            j0 = j1
            if p[j0] == 0
                break
            end
        end
        while true
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == dummy_col
                break
            end
        end
    end

    row_match = zeros(Int, m)
    @inbounds for j in 1:n
        if p[j] > 0
            row_match[p[j]] = j
        end
    end

    if !transposed
        return collect(1:m), row_match
    else
        # row_match[c_orig] = r_orig; sort by r_orig ascending
        pairs = [(row_match[c], c) for c in 1:m]
        sort!(pairs; by=first)
        return [x[1] for x in pairs], [x[2] for x in pairs]
    end
end

"""
    match_states(delta::AbstractMatrix{<:Real}, limit::Union{Nothing,Real})

Maximize valid pair count within `limit` (in meV), then minimize squared energy differences,
matching `workflow/fewband_score.py:match_states` identically.
"""
function match_states(delta::AbstractMatrix{<:Real}, limit::Union{Nothing,Real})
    cost = abs.(Float64.(delta))
    if isnothing(limit)
        return linear_sum_assignment(cost)
    end
    lim = Float64(limit)
    if !isfinite(lim) || lim < 0.0
        throw(ArgumentError("max_match_delta_meV must be finite and nonnegative"))
    end
    cutoff = lim / 1000.0
    valid = if lim != 0.0
        tol = eps(Float64) * max(1.0, cutoff)
        cost .<= (cutoff + tol)
    else
        cost .== 0.0
    end
    denom = max(1.0, lim / 1000.0)
    penalty = Float64(min(size(cost, 1), size(cost, 2)) + 1)
    mat = Matrix{Float64}(undef, size(cost))
    @inbounds for idx in eachindex(cost)
        if valid[idx]
            x = cost[idx] / denom
            mat[idx] = x * x
        else
            mat[idx] = penalty
        end
    end
    i, j = linear_sum_assignment(mat)
    keep = [valid[i[k], j[k]] for k in eachindex(i)]
    return i[keep], j[keep]
end

function _match_summary(pairs::Vector{Float64}, n_ref::Int, n_wann::Int)
    n = length(pairs)
    return Dict{String,Any}(
        "matched_rms" => n > 0 ? sqrt(sum(abs2, pairs) / n) : nothing,
        "max_matched_error" => n > 0 ? maximum(abs, pairs) : nothing,
        "unmatched_wannier_count" => n_wann - n,
        "unmatched_wannier_ratio" => n_wann > 0 ? (n_wann - n) / n_wann : nothing,
        "missing_count" => n_ref - n,
        "missing_ratio" => n_ref > 0 ? (n_ref - n) / n_ref : nothing,
        "coverage" => n_ref > 0 ? n / n_ref : nothing,
    )
end

function _weighted_distance(delta::Vector{Float64}, log_weights::Vector{Float64})
    if isempty(delta) || !any(isfinite, log_weights)
        return nothing
    end
    m = maximum(log_weights)
    w_sum = 0.0
    num = 0.0
    @inbounds for k in eachindex(delta)
        wk = exp(log_weights[k] - m)
        w_sum += wk
        num += wk * delta[k] * delta[k]
    end
    return sqrt(num / w_sum)
end

@inline function _logaddexp0(x::Float64)
    return x > 0.0 ? x + log1p(exp(-x)) : log1p(exp(x))
end

function _np_percentile(sorted_vals::Vector{Float64}, q::Float64)
    n = length(sorted_vals)
    n == 0 && return NaN
    n == 1 && return sorted_vals[1]
    pos = (q / 100.0) * (n - 1)
    lo = floor(Int, pos)
    hi = ceil(Int, pos)
    frac = pos - lo
    return sorted_vals[lo + 1] + frac * (sorted_vals[hi + 1] - sorted_vals[lo + 1])
end

"""
    read_hr_dat(path::AbstractString)

Parse a Wannier90 `*_hr.dat` file into `(; nw, nr, cells, weights, H_R)` where:
- `cells` is `nr x 3` `Float64` matrix of lattice vectors `R`
- `weights` is length-`nr` `Float64` vector of Wigner-Seitz degeneracies
- `H_R` is `nw x nw x nr` `ComplexF64` array with `H_R[m, n, r] = <0m|H|Rn>`
"""
function read_hr_dat(path::AbstractString)
    open(path, "r") do io
        readline(io) # header comment
        nw = parse(Int, strip(readline(io)))
        nr = parse(Int, strip(readline(io)))
        n_weight_lines = cld(nr, 15)
        weights = Vector{Float64}(undef, nr)
        wpos = 0
        for _ in 1:n_weight_lines
            for tok in split(readline(io))
                wpos += 1
                weights[wpos] = parse(Float64, tok)
            end
        end
        wpos == nr || error("Malformed hr.dat: expected $nr weights, got $wpos")

        cells = Matrix{Float64}(undef, nr, 3)
        H_R = Array{ComplexF64,3}(undef, nw, nw, nr)
        block = nw * nw
        @inbounds for r in 1:nr
            for idx in 1:block
                line = readline(io)
                # Fast whitespace parsing of 7 fields: rx ry rz m n re im
                parts = split(line)
                if idx == 1
                    cells[r, 1] = parse(Float64, parts[1])
                    cells[r, 2] = parse(Float64, parts[2])
                    cells[r, 3] = parse(Float64, parts[3])
                end
                m = parse(Int, parts[4])
                n = parse(Int, parts[5])
                re = parse(Float64, parts[6])
                imv = parse(Float64, parts[7])
                H_R[m, n, r] = ComplexF64(re, imv)
            end
        end
        return (; nw, nr, cells, weights, H_R)
    end
end

"""
    eval_hr_energies(cells, weights, H_R, points) -> Vector{Vector{Float64}}

Evaluate Fourier-interpolated Wannier band eigenvalues at every fractional k-point in `points`.
Uses a single BLAS3 contraction `reshape(H_R, nw*nw, nr) * phases` followed by Hermitian eigensolve.
"""
function eval_hr_energies(
    cells::AbstractMatrix{<:Real},
    weights::AbstractVector{<:Real},
    H_R::Array{ComplexF64,3},
    points::AbstractVector,
)
    nw = size(H_R, 1)
    nr = size(H_R, 3)
    nk = length(points)
    nk == 0 && return Vector{Vector{Float64}}()

    K = Matrix{Float64}(undef, 3, nk)
    @inbounds for ik in 1:nk
        pt = points[ik]
        K[1, ik] = Float64(pt[1])
        K[2, ik] = Float64(pt[2])
        K[3, ik] = Float64(pt[3])
    end

    # phases[r, ik] = exp(2πi * dot(R_r, k_ik)) / weights[r]
    RK = Matrix{Float64}(cells) * K
    inv_w = 1.0 ./ Float64.(weights)
    phases = Matrix{ComplexF64}(undef, nr, nk)
    twopi = 2.0 * Float64(pi)
    @inbounds for ik in 1:nk
        for r in 1:nr
            phases[r, ik] = cis(twopi * RK[r, ik]) * inv_w[r]
        end
    end

    # Single BLAS3 contraction: (nw*nw, nr) * (nr, nk) -> (nw*nw, nk)
    H_flat = reshape(H_R, nw * nw, nr)
    Hk_all = H_flat * phases

    wann_all = Vector{Vector{Float64}}(undef, nk)
    @inbounds for ik in 1:nk
        Hk = reshape(@view(Hk_all[:, ik]), nw, nw)
        # Match numpy.linalg.eigvalsh default UPLO=L
        wann_all[ik] = eigvals(Hermitian(Hk, :L))
    end
    return wann_all
end

"""
    score_energies(wann_all, nw::Int, data::AbstractDict) -> Dict{String,Any}

Compute the complete few-band evaluation metrics dictionary strictly matching
`workflow/fewband_score.py` directly in memory.
"""
function score_energies(
    wann_all::AbstractVector{<:AbstractVector{<:Real}},
    nw::Int,
    data::AbstractDict,
)
    points = data["points"]
    ref_list = data["ref"]
    length(points) == length(ref_list) ||
        throw(ArgumentError("Each validation point needs its own target spectrum"))
    length(wann_all) == length(points) ||
        throw(ArgumentError("wann_all length must match points length"))

    true_ef = (!isnothing(get(data, "true_ef", nothing))) ? Float64(data["true_ef"]) : Float64(data["ef"])
    ref_ef2_list = get(data, "ref_ef2", nothing)
    ref_full_list = get(data, "ref_full", nothing)

    policy = get(data, "evaluation", Dict{String,Any}())
    if isnothing(policy)
        policy = Dict{String,Any}()
    end
    raw_bands = get(policy, "energy_weights", Any[])
    bands = Vector{NTuple{3,Float64}}()
    for b in raw_bands
        lo, hi, wt = Float64(b[1]), Float64(b[2]), Float64(b[3])
        if !isfinite(lo) || !isfinite(hi) || !isfinite(wt) || lo >= hi || wt < 0.0
            throw(ArgumentError("energy_weights requires [lower_eV, upper_eV, nonnegative weight]"))
        end
        push!(bands, (lo, hi, wt))
    end
    mode = String(get(policy, "weighting", isempty(bands) ? "uniform" : "windows"))
    if !(mode in ("windows", "uniform", "gaussian")) || ((mode == "windows") != !isempty(bands))
        throw(ArgumentError("Use uniform, gaussian, or windows with energy_weights"))
    end
    ordered = sort(bands)
    for k in 1:(length(ordered) - 1)
        if ordered[k][2] > ordered[k + 1][1]
            throw(ArgumentError("energy_weights windows overlap"))
        end
    end

    sigma = Float64(get(policy, "sigma_eV", 1.0))
    nu = Float64(get(policy, "nu_eV", 2.0))
    tau = Float64(get(policy, "tau_eV", 0.1))
    if !isfinite(sigma) || !isfinite(nu) || !isfinite(tau) || min(sigma, tau) <= 0.0
        throw(ArgumentError("sigma_eV and tau_eV must be positive and finite; nu_eV must be finite"))
    end
    origin = String(get(policy, "eta_reference", "fermi"))
    if !(origin in ("fermi", "cbm"))
        throw(ArgumentError("eta_reference must be fermi or cbm"))
    end
    eta_ref = origin == "fermi" ? true_ef : Float64(policy["cbm_eV"])
    if !isfinite(eta_ref)
        throw(ArgumentError("A finite fixed reference energy is required"))
    end

    limit_raw = get(policy, "max_match_delta_meV", nothing)
    limit = isnothing(limit_raw) ? nothing : Float64(limit_raw)

    sens_keys = get(policy, "sensitivity_meV", Any[])
    sweep = Dict{Any,Vector{Float64}}(v => Float64[] for v in sens_keys)

    errors = Float64[]
    raw_errors = Float64[]
    raw_ref = Float64[]
    raw_wan = Float64[]
    error_records = Tuple{Float64,Int,Vector{Float64},Float64,Float64,Float64}[]
    ghost_records = Tuple{Int,Vector{Float64},Float64}[]
    ef2_errors = Float64[]

    ghosts = 0
    missing = 0
    index_ghosts = 0
    boundary_crossings = 0
    ref_vbm = -Inf
    ref_cbm = Inf

    win_raw = get(data, "window", nothing)
    hw_raw = get(data, "hw", nothing)
    has_win = !isnothing(win_raw) || !isnothing(hw_raw)
    win_global = if !isnothing(win_raw)
        (Float64(win_raw[1]), Float64(win_raw[2]))
    elseif !isnothing(hw_raw)
        ef_v = Float64(data["ef"])
        hw_v = Float64(hw_raw)
        (ef_v - hw_v, ef_v + hw_v)
    else
        nothing
    end

    nk = length(points)
    for idx in 1:nk
        k_vec = Float64[Float64(x) for x in points[idx]]
        target = Float64[Float64(x) for x in ref_list[idx]]
        energies = Float64[Float64(x) for x in wann_all[idx]]

        nt = length(target)
        ne = length(energies)
        mres = match_in_window(target, energies, win_global, limit, match_states; sweep_thresholds=sens_keys)
        diff = mres.diff_full
        a, b = mres.a, mres.b
        @inbounds for m in eachindex(a)
            ii, jj = a[m], b[m]
            push!(raw_errors, diff[ii, jj] * 1000.0)
            push!(raw_ref, target[ii])
            push!(raw_wan, energies[jj])
        end

        i_m, j_m = mres.i_m, mres.j_m
        for threshold in sens_keys
            x, y = mres.sweep_pairs[threshold]
            vals = sweep[threshold]
            @inbounds for m in eachindex(x)
                push!(vals, diff[x[m], y[m]] * 1000.0)
            end
        end

        @inbounds for m in eachindex(i_m)
            ii, jj = i_m[m], j_m[m]
            err_meV = diff[ii, jj] * 1000.0
            push!(errors, err_meV)
            push!(error_records, (abs(err_meV), idx - 1, k_vec, target[ii], energies[jj], err_meV))
        end
        missing += nt - length(i_m)

        # Track reference VBM / CBM around true_ef for fundamental band gap
        ref_src = nothing
        if !isnothing(ref_full_list) && idx <= length(ref_full_list) && !isnothing(ref_full_list[idx]) && !isempty(ref_full_list[idx])
            ref_src = Float64[Float64(x) for x in ref_full_list[idx]]
        elseif !isnothing(ref_ef2_list) && idx <= length(ref_ef2_list) && !isnothing(ref_ef2_list[idx]) && !isempty(ref_ef2_list[idx])
            ref_src = Float64[Float64(x) for x in ref_ef2_list[idx]]
        end
        if !isnothing(ref_src) && !isempty(ref_src)
            for rv in ref_src
                if rv <= true_ef
                    rv > ref_vbm && (ref_vbm = rv)
                else
                    rv < ref_cbm && (ref_cbm = rv)
                end
            end
        end

        unmatched = trues(ne)
        @inbounds for jj in j_m
            unmatched[jj] = false
        end

        if isnothing(win_global)
            if !isempty(target)
                tmin, tmax = extrema(target)
                @inbounds for jj in 1:ne
                    if unmatched[jj] && energies[jj] >= tmin && energies[jj] <= tmax
                        index_ghosts += 1
                    end
                end
            end
            continue
        end

        wlo, whi = win_global
        unmatched_in_win = Float64[]
        @inbounds for jj in 1:ne
            if unmatched[jj] && energies[jj] >= wlo && energies[jj] <= whi
                push!(unmatched_in_win, energies[jj])
            end
        end
        if !isempty(unmatched_in_win)
            out_dft = Float64[]
            if !isnothing(ref_full_list) && idx <= length(ref_full_list) && !isnothing(ref_full_list[idx]) && !isempty(ref_full_list[idx])
                for rf in ref_full_list[idx]
                    rf_v = Float64(rf)
                    if rf_v < wlo || rf_v > whi
                        push!(out_dft, rf_v)
                    end
                end
            end
            for e in unmatched_in_win
                near_edge = min(abs(e - wlo), abs(e - whi)) <= 0.05
                matched_boundary = false
                if near_edge && !isempty(out_dft)
                    best_k = 1
                    best_d = abs(out_dft[1] - e)
                    for u in 2:length(out_dft)
                        du = abs(out_dft[u] - e)
                        if du < best_d
                            best_d = du
                            best_k = u
                        end
                    end
                    if best_d <= 0.05
                        deleteat!(out_dft, best_k)
                        boundary_crossings += 1
                        matched_boundary = true
                    end
                end
                if !matched_boundary
                    ghosts += 1
                    push!(ghost_records, (idx - 1, k_vec, e))
                end
            end
        end
    end

    ref_gap = nothing
    wann_gap = nothing
    gap_err_meV = nothing
    gap_note = nothing
    ef2_note = nothing
    ref_split = true_ef
    if isfinite(ref_vbm) && isfinite(ref_cbm)
        ref_gap = max(0.0, ref_cbm - ref_vbm)
        if ref_gap > 0.05
            ref_split = 0.5 * (ref_vbm + ref_cbm)
        end
    end

    target_has_below = false
    target_has_above = false
    for t in ref_list
        for e in t
            ev = Float64(e)
            if ev <= ref_split
                target_has_below = true
            else
                target_has_above = true
            end
        end
    end

    if target_has_below && !target_has_above
        gap_note = "valence_only_model"
        ef2_note = "valence_only_model"
    elseif target_has_above && !target_has_below
        gap_note = "conduction_only_model"
        ef2_note = "conduction_only_model"
    else
        if !isnothing(ref_ef2_list)
            for idx in 1:nk
                if idx <= length(ref_ef2_list) && !isnothing(ref_ef2_list[idx]) && !isempty(ref_ef2_list[idx])
                    t2 = Float64[Float64(x) for x in ref_ef2_list[idx]]
                    energies = Float64[Float64(x) for x in wann_all[idx]]
                    if length(energies) >= length(t2)
                        d2 = Matrix{Float64}(undef, length(t2), length(energies))
                        @inbounds for j in eachindex(energies), i in eachindex(t2)
                            d2[i, j] = t2[i] - energies[j]
                        end
                        i2, j2 = linear_sum_assignment(abs.(d2))
                        if length(i2) == length(t2)
                            @inbounds for m in eachindex(i2)
                                push!(ef2_errors, d2[i2[m], j2[m]] * 1000.0)
                            end
                        end
                    end
                end
            end
        end
        if !isnothing(ref_gap)
            wann_vbm = -Inf
            wann_cbm = Inf
            has_wann_below = false
            has_wann_above = false
            for energies in wann_all
                for ev_raw in energies
                    ev = Float64(ev_raw)
                    if ev <= ref_split
                        has_wann_below = true
                        ev > wann_vbm && (wann_vbm = ev)
                    else
                        has_wann_above = true
                        ev < wann_cbm && (wann_cbm = ev)
                    end
                end
            end
            if has_wann_below && has_wann_above
                wann_gap = max(0.0, wann_cbm - wann_vbm)
                gap_err_meV = abs(wann_gap - ref_gap) * 1000.0
            elseif has_wann_below
                gap_note = "valence_only_model"
            elseif has_wann_above
                gap_note = "conduction_only_model"
            end
        end
    end

    # Sort error_records descending by abs error (stable sort preserves original order on ties like Python)
    sort!(error_records; by=t -> t[1], rev=true)
    worst_states = [
        Dict{String,Any}(
            "k_index" => r[2],
            "k_frac" => [round(x; digits=6) for x in r[3]],
            "ref_eV" => round(r[4]; digits=6),
            "wann_eV" => round(r[5]; digits=6),
            "err_meV" => round(r[6]; digits=3),
        )
        for r in error_records[1:min(5, length(error_records))]
    ]
    worst_ghosts = [
        Dict{String,Any}(
            "k_index" => g[1],
            "k_frac" => [round(x; digits=6) for x in g[2]],
            "wann_eV" => round(g[3]; digits=6),
        )
        for g in ghost_records[1:min(5, length(ghost_records))]
    ]

    pcts = if !isempty(errors)
        abs_sorted = sort(abs.(errors))
        Dict{String,Any}(
            "p50" => round(_np_percentile(abs_sorted, 50.0); digits=3),
            "p90" => round(_np_percentile(abs_sorted, 90.0); digits=3),
            "p95" => round(_np_percentile(abs_sorted, 95.0); digits=3),
            "p99" => round(_np_percentile(abs_sorted, 99.0); digits=3),
        )
    else
        nothing
    end

    n_ref = sum(length, ref_list; init=0)
    n_wann = nw * nk
    raw_complete = n_ref > 0 && length(raw_errors) == n_ref
    raw_rmse = raw_complete ? sqrt(sum(abs2, raw_errors) / length(raw_errors)) : nothing
    maximum_err = raw_complete ? maximum(abs, raw_errors) : nothing
    weighted = nothing
    eta = nothing
    if raw_complete
        offset = raw_ref .- true_ef
        if mode == "gaussian"
            lw = [-0.5 * (o / sigma)^2 for o in offset]
            weighted = _weighted_distance(raw_errors, lw)
        elseif mode == "windows"
            w = ones(Float64, length(offset))
            for (lo, hi, weight) in bands
                @inbounds for k in eachindex(offset)
                    if lo <= offset[k] && offset[k] < hi
                        w[k] = weight
                    end
                end
            end
            wsum = sum(w)
            if wsum > 0.0
                weighted = sqrt(sum(w[k] * raw_errors[k]^2 for k in eachindex(raw_errors)) / wsum)
            end
        else
            weighted = raw_rmse
        end
        cut = eta_ref + nu
        lw_eta = Vector{Float64}(undef, length(raw_errors))
        @inbounds for k in eachindex(raw_errors)
            l0 = -_logaddexp0((raw_ref[k] - cut) / tau)
            l1 = -_logaddexp0((raw_wan[k] - cut) / tau)
            lw_eta[k] = 0.5 * (l0 + l1)
        end
        eta = _weighted_distance(raw_errors, lw_eta)
    end

    spurious = has_win ? ghosts : index_ghosts
    match_sens = Dict{String,Any}(
        string(t) => _match_summary(sweep[t], n_ref, n_wann) for t in sens_keys
    )

    metrics = _match_summary(errors, n_ref, n_wann)
    eval_set = String(get(data, "evaluation_set", "unspecified"))
    metrics["evaluation_set"] = eval_set
    metrics["holdout_rmse"] = eval_set == "holdout" ? raw_rmse : nothing
    metrics["raw_rmse"] = raw_rmse
    metrics["unweighted_rmse"] = raw_rmse
    metrics["weighted_rmse"] = weighted
    metrics["weighting"] = mode
    metrics["eta2_meV"] = eta
    metrics["eta_reference"] = origin
    metrics["eta_reference_eV"] = eta_ref
    metrics["nu_eV"] = nu
    metrics["tau_eV"] = tau
    metrics["sigma_eV"] = sigma
    metrics["energy_weights"] = [[b[1], b[2], b[3]] for b in bands]
    metrics["max_match_delta_meV"] = limit
    metrics["max_error"] = maximum_err
    metrics["match_sensitivity"] = match_sens
    metrics["spurious_count"] = spurious
    metrics["spurious_ratio"] = n_wann > 0 ? spurious / n_wann : nothing
    metrics["validation_points"] = nk
    metrics["matched_targets"] = length(errors)
    metrics["unmatched_targets"] = missing
    metrics["target_rms_meV"] = !isnothing(metrics["matched_rms"]) ? metrics["matched_rms"] : raw_rmse
    metrics["target_max_meV"] = !isnothing(metrics["max_matched_error"]) ? metrics["max_matched_error"] : maximum_err
    metrics["error_percentiles_meV"] = pcts
    metrics["worst_target_states"] = worst_states
    metrics["worst_ghost_states"] = worst_ghosts
    metrics["ef2_rms_meV"] = !isempty(ef2_errors) ? sqrt(sum(abs2, ef2_errors) / length(ef2_errors)) : nothing
    metrics["ef2_max_meV"] = !isempty(ef2_errors) ? maximum(abs, ef2_errors) : nothing
    metrics["ef2_matched_targets"] = (!isnothing(ref_ef2_list) && isnothing(ef2_note)) ? length(ef2_errors) : nothing
    metrics["ef2_note"] = ef2_note
    metrics["ref_band_gap_eV"] = isnothing(ref_gap) ? nothing : round(ref_gap; digits=6)
    metrics["wann_band_gap_eV"] = isnothing(wann_gap) ? nothing : round(wann_gap; digits=6)
    metrics["band_gap_error_meV"] = isnothing(gap_err_meV) ? nothing : round(gap_err_meV; digits=4)
    metrics["band_gap_note"] = gap_note
    metrics["unmatched_inside_target_span"] = !has_win ? index_ghosts : nothing
    metrics["excess_window_states"] = has_win ? ghosts : nothing
    metrics["boundary_crossing_states"] = has_win ? boundary_crossings : nothing
    metrics["ghosts_total"] = spurious
    return metrics
end

"""
    score_hr(cells, weights, H_R, data::AbstractDict) -> Dict{String,Any}

Evaluate HR Hamiltonian in memory against `data` and return the complete metrics dictionary.
"""
function score_hr(
    cells::AbstractMatrix{<:Real},
    weights::AbstractVector{<:Real},
    H_R::Array{ComplexF64,3},
    data::AbstractDict,
)
    wann_all = eval_hr_energies(cells, weights, H_R, data["points"])
    return score_energies(wann_all, size(H_R, 1), data)
end

"""
    score_directory(out_dir::AbstractString, hr_name::AbstractString="wannier90_hr.dat";
                    write_metrics::Bool=false) -> Dict{String,Any}

In-memory Julia drop-in replacement for `python3 workflow/fewband_score.py <out_dir> [hr_name]`.
"""
function score_directory(
    out_dir::AbstractString,
    hr_name::AbstractString="wannier90_hr.dat";
    write_metrics::Bool=false,
)
    data = JSON.parsefile(joinpath(out_dir, "reference.json"))
    hr = read_hr_dat(joinpath(out_dir, hr_name))
    metrics = score_hr(hr.cells, hr.weights, hr.H_R, data)
    if write_metrics
        open(joinpath(out_dir, "metrics.json"), "w") do io
            JSON.print(io, metrics)
        end
    end
    return metrics
end

end # module FewbandScore
