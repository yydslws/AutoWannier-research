using LinearAlgebra, SparseArrays, DelimitedFiles, JSON, HDF5, Random, TOML
const ROOT = dirname(@__DIR__)
for file in ("scdm_utils.jl","kmesh.jl","spread_functional.jl","maximally_localized.jl",
             "scdm_entanglement.jl","subspace_opt.jl","jobs/job_scdm_entanglement.jl",
             "workflow/solver_inputs.jl")
    include(joinpath(ROOT,file))
end
include("inertia.jl")
include("fewband_lib.jl")
include("w90_bridge.jl")
include("spin_mode.jl")
include("input_validate.jl")
include(joinpath(@__DIR__, "solver_backend.jl"))
include(joinpath(@__DIR__, "dock_bridge.jl"))
using .FewbandLib
const job = job_scdm_entanglement

function _bloch_pos_sparse(blocks::Dict{Vector{Int}, SparseMatrixCSC{ComplexF64, Int}}, k)
    first_val = first(values(blocks))
    n = size(first_val, 1)
    acc = spzeros(ComplexF64, n, n)
    for (r, v) in blocks
        acc = acc + cis(2π * dot(k, r)) * v
    end
    return acc
end

# Write wannier90_tb.dat using exact AO position_matrix.h5 when provided, else finite-difference overlap connection.
function write_tb(out, lattice, data, frames, mesh; R_pos=nothing)
    _, nw, nk = size(frames)
    lines = readlines(joinpath(out, "wannier90_hr.dat"))
    nr = parse(Int, strip(lines[3]))
    nw_lines = cld(nr, 15)
    weights = parse.(Int, split(join(lines[4:3+nw_lines], " ")))
    cells = NTuple{3,Int}[]
    hr = zeros(ComplexF64, nw, nw, nr)
    idx = 4 + nw_lines
    for r in 1:nr
        for _ in 1:nw^2
            p = split(lines[idx]); idx += 1
            length(cells) < r && push!(cells, (parse(Int, p[1]), parse(Int, p[2]), parse(Int, p[3])))
            hr[parse(Int, p[4]), parse(Int, p[5]), r] = complex(parse(Float64, p[6]), parse(Float64, p[7]))
        end
    end
    connection = zeros(ComplexF64, nw, nw, 3, nk)
    if !isnothing(R_pos)
        # Exact AO position operator: A^a(k) = 1/2 * [(W_k' r^a(k)' W_k + i W_k' S(k) d_a W_k) + h.c.]
        # Use spectral Wigner-Seitz derivative d_a W(k) = sum_R (i R_a / N_R) e^{ik.R} W(R) for
        # exponential k-mesh convergence (eliminates O(b^2) finite-difference error in Berry curvature).
        n_ao = size(data.C[1], 1)
        W_arr = Array{ComplexF64,3}(undef, n_ao, nw, nk)
        for k in 1:nk
            W_arr[:, :, k] .= data.C[k] * frames[:, :, k]
        end
        use_spectral = (Int64(n_ao) * Int64(nw) * Int64(nr) <= 50_000_000)
        dW_spec = nothing
        if use_spectral
            phase_inv = [cis(-2π * (cells[r][1] * data.ks[1, k] + cells[r][2] * data.ks[2, k] + cells[r][3] * data.ks[3, k])) / nk
                         for k in 1:nk, r in 1:nr]
            W_R = reshape(W_arr, n_ao * nw, nk) * phase_inv
            dW_spec = Vector{Array{ComplexF64,3}}(undef, 3)
            for axis in 1:3
                R_a = [(lattice[axis, 1] * cells[r][1] + lattice[axis, 2] * cells[r][2] + lattice[axis, 3] * cells[r][3]) for r in 1:nr]
                phase_da = [(im * R_a[r] / weights[r]) * cis(2π * (cells[r][1] * data.ks[1, k] + cells[r][2] * data.ks[2, k] + cells[r][3] * data.ks[3, k]))
                            for r in 1:nr, k in 1:nk]
                dW_spec[axis] = reshape(W_R * phase_da, n_ao, nw, nk)
            end
        end
        for k in 1:nk
            Wk = @view W_arr[:, :, k]
            Sk = data.S[k]
            kv = data.ks[:, k]
            SWk = Sk * Wk
            grad_term = if use_spectral
                [im .* (SWk' * @view(dW_spec[axis][:, :, k])) for axis in 1:3]
            else
                gt = [zeros(ComplexF64, nw, nw) for _ in 1:3]
                for b in data.K[k].neighbors
                    O_kb = SWk' * @view(W_arr[:, :, b.k_index])
                    for axis in eachindex(b.b_vector)
                        gt[axis] .+= (im * b.weight * b.b_vector[axis]) .* O_kb
                    end
                end
                gt
            end
            for axis in 1:3
                rk = _bloch_pos_sparse(R_pos[axis], kv)
                A_raw = Wk' * (rk' * Wk) .+ grad_term[axis]
                connection[:, :, axis, k] .= 0.5 .* (A_raw .+ A_raw')
            end
        end
        header = "AutoWannier Wannier90 tb (exact AO position_matrix.h5, spectral WS derivative)"
    else
        for k in 1:nk, b in data.K[k].neighbors
            M = frames[:, :, k]' * b.overlap * frames[:, :, b.k_index]
            A = (M - M') / (2im)
            A[diagind(A)] .= angle.(diag(M))
            for axis in eachindex(b.b_vector)
                connection[:, :, axis, k] .-= b.weight * b.b_vector[axis] * A
            end
        end
        header = "AutoWannier Wannier90 tb (finite-difference overlap approx; spectra/DOS only)"
    end
    open(joinpath(out, "wannier90_tb.dat"), "w") do io
        println(io, header)
        for col in eachcol(lattice)
            println(io, join(col, " "))
        end
        println(io, nw)
        println(io, nr)
        for g in Iterators.partition(weights, 15)
            println(io, join(g, " "))
        end
        for (r, cell) in enumerate(cells)
            println(io)
            println(io, join(cell, " "))
            for n in 1:nw, m in 1:nw
                v = hr[m, n, r]
                println(io, "$m $n $(real(v)) $(imag(v))")
            end
        end
        for cell in cells
            println(io)
            println(io, join(cell, " "))
            rr = [sum(cis(-2π * sum(cell[a] * data.ks[a, k] for a in 1:3)) * connection[:, :, axis, k] for k in 1:nk) / nk for axis in 1:3]
            for n in 1:nw, m in 1:nw
                v = (rr[1][m, n], rr[2][m, n], rr[3][m, n])
                println(io, "$m $n $(real(v[1])) $(imag(v[1])) $(real(v[2])) $(imag(v[2])) $(real(v[3])) $(imag(v[3]))")
            end
        end
    end
end

"""Write Wannier function centres in XYZ format (Angstrom), derived from AO orbital weights."""
function write_centres_xyz(path, data, frames, pos)
    _, nw, nk = size(frames)
    centres = zeros(Float64, 3, nw)
    for k in 1:nk
        W = data.C[k] * frames[:, :, k]
        SW = data.S[k] * W
        weights = real.(conj.(W) .* SW)
        for m in 1:nw
            w = @view weights[:, m]
            denom = sum(w)
            scale = abs(denom) > 1e-12 ? inv(denom) : inv(Float64(size(W, 1)))
            for a in 1:3
                centres[a, m] += dot(@view(pos[a, :]), w) * scale
            end
        end
    end
    centres ./= nk
    open(path, "w") do io
        println(io, nw)
        println(io, "AutoWannier Wannier centres (Angstrom)")
        for m in 1:nw
            println(io, "X $(centres[1, m]) $(centres[2, m]) $(centres[3, m])")
        end
    end
    return centres
end

"""Read back wannier90_hr.dat and verify on-grid eigenvalues match the in-memory Wannier H(k)."""
function verify_hr_roundtrip(hr_path, data, frames)
    lines = readlines(hr_path)
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    n_w = cld(nr, 15)
    weights = parse.(Float64, split(join(lines[4:3+n_w], " ")))
    cells = Matrix{Int}(undef, 3, nr)
    hr = zeros(ComplexF64, nw, nw, nr)
    idx = 4 + n_w
    for r in 1:nr
        for _ in 1:nw^2
            p = split(lines[idx]); idx += 1
            cells[1, r] = parse(Int, p[1]); cells[2, r] = parse(Int, p[2]); cells[3, r] = parse(Int, p[3])
            hr[parse(Int, p[4]), parse(Int, p[5]), r] = complex(parse(Float64, p[6]), parse(Float64, p[7]))
        end
    end
    nk = size(frames, 3)
    max_diff = 0.0
    for ik in 1:nk
        k = @view data.ks[:, ik]
        Hk_rt = zeros(ComplexF64, nw, nw)
        for r in 1:nr
            phase = cis(2π * (cells[1, r] * k[1] + cells[2, r] * k[2] + cells[3, r] * k[3])) / weights[r]
            Hk_rt .+= phase .* @view(hr[:, :, r])
        end
        ev_rt = eigvals(Hermitian(0.5 .* (Hk_rt .+ Hk_rt')))
        Hk_mem = frames[:, :, ik]' * Diagonal(data.E[ik]) * frames[:, :, ik]
        ev_mem = eigvals(Hermitian(0.5 .* (Hk_mem .+ Hk_mem')))
        max_diff = max(max_diff, maximum(abs.(ev_rt .- ev_mem)))
    end
    return max_diff
end

"""Count globally disconnected deep semi-core / sub-valence bands separated by a global indirect gap
> gap_eV below win_lo - margin_eV across all sampled k-points."""
function _count_deep_semicore(E::Vector{Vector{Float64}}, win_lo::Float64;
                              gap_eV::Union{Nothing,Float64}=nothing, margin_eV::Float64=2.5, spinful::Bool=false)
    isempty(E) && return 0
    g_thr = isnothing(gap_eV) ? (spinful ? 2.8 : 4.5) : gap_eV
    nb = minimum(length, E)
    cut = 0
    for b in 1:(nb - 1)
        top_b = maximum(e -> e[b], E)
        bot_next = minimum(e -> e[b + 1], E)
        if top_b < win_lo - margin_eV && (bot_next - top_b) > g_thr
            cut = b
        end
    end
    spinful && (cut = (cut ÷ 2) * 2)
    return max(0, cut)
end

"""Drop `n_drop` lowest bands consistently across data.E, data.full_E, data.C, and data.K neighbor overlaps."""
function _slice_prepared_drop_low(data, n_drop::Int)
    n_drop <= 0 && return data
    new_E = [e[(n_drop + 1):end] for e in data.E]
    new_full_E = [e[(n_drop + 1):end] for e in data.full_E]
    new_C = [c[:, (n_drop + 1):end] for c in data.C]
    new_K = map(data.K) do kp
        new_nb = [kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, nb.overlap[(n_drop + 1):end, (n_drop + 1):end]) for nb in kp.neighbors]
        kmesh.KPoint(kp.k_index, kp.n_neighbors, new_nb)
    end
    return merge(data, (; E=new_E, full_E=new_full_E, C=new_C, K=new_K))
end

"""Keep only the first `n_keep` bands (used for exact globally isolated prefix manifolds)."""
function _slice_prepared_take_first(data, n_keep::Int)
    n_keep >= length(data.E[1]) && return data
    new_E = [e[1:n_keep] for e in data.E]
    new_full_E = [e[1:n_keep] for e in data.full_E]
    new_C = [c[:, 1:n_keep] for c in data.C]
    new_K = map(data.K) do kp
        new_nb = [kmesh.Neighbor(nb.k_index, nb.b_vector, nb.weight, nb.overlap[1:n_keep, 1:n_keep]) for nb in kp.neighbors]
        kmesh.KPoint(kp.k_index, kp.n_neighbors, new_nb)
    end
    return merge(data, (; E=new_E, full_E=new_full_E, C=new_C, K=new_K))
end

"""Find prefix band counts `w` in [min_nw, max_nw] separated from band w+1 by a global gap >= gap_eV."""
function _isolated_prefix_counts(E::Vector{Vector{Float64}}, min_nw::Int, max_nw::Int;
                                 gap_eV::Float64=0.25, spinful::Bool=false)
    isempty(E) && return Int[]
    nb = minimum(length, E)
    hi = min(max_nw, nb - 1)
    out = Int[]
    for w in max(1, min_nw):hi
        spinful && !iseven(w) && continue
        top_w = maximum(e -> e[w], E)
        bot_next = minimum(e -> e[w + 1], E)
        if bot_next - top_w >= gap_eV
            push!(out, w)
        end
    end
    return out
end

"""Reference spectra at the validation points, through the shared solve & inertia cache.
Skips sparse Bloch assembly completely whenever eigenpairs and inertia hit cache/TRS/superset."""
function reference_spectra(d, points, ef, hw, cfg, directory; trs::Bool=false, dense::Bool=false, win=nothing)
    wlo = isnothing(win) ? (isnothing(hw) ? nothing : ef - hw) : win[1]
    whi = isnothing(win) ? (isnothing(hw) ? nothing : ef + hw) : win[2]
    r_br = isnothing(wlo) ? nothing : max(abs(wlo - ef), abs(whi - ef))
    lo_ok(e, k, get_hs) = (first(e) < wlo) || (job.cached_inertia(directory, k, wlo; trs) do
        H, S = get_hs(); occupied_below(H, S, wlo)
    end == 0)
    hi_ok(e, k, get_hs) = (last(e) > whi) || (job.cached_inertia(directory, k, whi; trs) do
        H, S = get_hs(); occupied_below(H, S, whi)
    end == d.n)
    brackets(e, k, get_hs) = length(e) == d.n || (lo_ok(e, k, get_hs) && hi_ok(e, k, get_hs))
    return map(points) do k
        H_box = Ref{Any}(nothing)
        S_box = Ref{Any}(nothing)
        function get_hs()
            if isnothing(H_box[])
                H_box[] = job.bloch_sparse(d.H, k)
                S_box[] = job.bloch_sparse(d.S, k)
            end
            return H_box[], S_box[]
        end
        solve(nb) = job.cached_eigenpairs(directory, k, ef, nb, dense; trs) do
            H, S = get_hs()
            job.near_fermi(H, S, ef, nb; dense)
        end
        if !isnothing(wlo)
            hit = job.find_bracketing_eigenpairs(directory, k, ef, r_br, dense; trs)
            if !isnothing(hit)
                e = hit[1]
            else
                nb = min(32, cfg["num_band"])
                e, _ = solve(nb)
                while !brackets(e, k, get_hs) && nb < cfg["num_band"]
                    nb = min(2nb, cfg["num_band"])
                    e, _ = solve(nb)
                end
            end
            brackets(e, k, get_hs) || error("Validation spectrum does not bracket target")
            return filter(x -> wlo <= x <= whi, e)
        end
        e, _ = solve(cfg["num_band"])
        below_k = job.cached_inertia(directory, k, ef; trs) do
            H, S = get_hs()
            occupied_below(H, S, ef)
        end
        offset = below_k - count(<(ef), e)
        ids = cfg["selection"]["bands"] .- offset
        gaps = get!(cfg, "reference_gaps", Any[])
        push!(gaps, first(ids)>1 && last(ids)<length(e) ?
              [e[first(ids)]-e[first(ids)-1], e[last(ids)+1]-e[last(ids)]] : nothing)
        return e[ids]
    end
end

"""Run one Wannier construction with nw functions into dir and score it."""
function construct(dir, pre, d, cfg, data, nw, mesh, points, ref, ef, hw;
                   win=nothing, isspinful::Bool=false, opts::Dict{String,Any}=Dict{String,Any}(),
                   auto_erfc_mu::Bool=false)
    mkpath(dir)
    c = deepcopy(cfg)
    c["num_wann"] = nw
    use_data = data
    if !isnothing(win) && c["scdm_entanglement"] == "erfc" && !haskey(opts, "scdm_mu")
        # Fast exact path if bands 1..nw form a globally isolated manifold covering all window targets
        nb_cur = length(data.E[1])
        is_iso = nw < nb_cur &&
            (minimum(e -> e[nw + 1], data.E) - maximum(e -> e[nw], data.E) >= 0.25) &&
            all(e -> count(x -> win[1] <= x <= win[2], e[1:nw]) == count(x -> win[1] <= x <= win[2], e), data.E)
        if is_iso && !haskey(opts, "subspace_opt_mode")
            use_data = _slice_prepared_take_first(data, nw)
            c["num_band"] = nw
            c["scdm_entanglement"] = "isolated"
            c["scdm_frozen"] = false
            c["subspace_opt_mode"] = "none"
            c["use_MLWF"] = true
            c["mlwf_iterations"] = max(1500, Int(get(c, "mlwf_iterations", 1500)))
            c["mlwf_seconds"] = max(180.0, Float64(get(c, "mlwf_seconds", 180.0)))
        elseif auto_erfc_mu
            # Vitale (2020) automated SCDM-k center/width anchored to the nw-th band
            e_nw = sort([e[min(nw, length(e))] for e in data.E])
            med_nw = e_nw[cld(length(e_nw), 2)]
            c["scdm_mu"] = max(win[2], med_nw)
            if !haskey(opts, "scdm_sigma")
                span = max(1.0, maximum(e_nw) - minimum(first.(data.E)))
                c["scdm_sigma"] = clamp(0.35 * span, 2.5, 6.0)
            end
        end
    end
    # Rank complete radial shells in the symmetric orthogonal AO basis.
    if d.n <= 512 && !isspinful && !isnothing(win) && use_data === data &&
       !haskey(opts, "subspace_opt_mode") && !haskey(opts, "scdm_mu")
        if isfile(joinpath(pre, "orbital_types.dat"))
            types = [parse.(Int, split(line)) for line in readlines(joinpath(pre, "orbital_types.dat"))]
        else
            info = JSON.parsefile(joinpath(pre, "info.json"))
            lines = readlines(joinpath(pre, "POSCAR"))
            types = [Int.(info["elements_orbital_map"][el]) for (el, amount) in
                     zip(split(lines[6]), parse.(Int, split(lines[7]))) for _ in 1:amount]
        end
        shells = Vector{Int}[]
        start = 1
        for atom in types, l in atom
            push!(shells, collect(start:start + 2l))
            start += 2l + 1
        end
        start == d.n + 1 || error("Projector shells disagree with AO dimension")
        weights = zeros(d.n)
        for k in eachindex(data.E)
            ids = findall(e -> win[1] <= e <= win[2], data.E[k])
            isempty(ids) && continue
            f = eigen(Hermitian(Matrix(data.S[k])))
            minimum(f.values) > 0 || error("Projector overlap is not positive definite")
            lowdin = f.vectors * Diagonal(sqrt.(f.values)) * f.vectors' * data.C[k][:, ids]
            weights .+= vec(sum(abs2, lowdin; dims=2))
        end
        order = sortperm([sum(weights[ids]) / length(ids) for ids in shells]; rev=true)
        projectors = Int[]
        for i in order
            append!(projectors, shells[i])
            length(projectors) >= nw && break
        end
        c["init_method"] = "pdwf"
        c["pdwf_projector_ids"] = sort(projectors)
        c["pdwf_pmin"] = 0.01
        c["pdwf_pmax"] = 0.95
        c["pdwf_frozen_window_eV"] = collect(win)
        c["pdwf_froz_max_eV"] = -Inf
        c["scdm_frozen"] = false
        c["subspace_opt_mode"] = "damped_smv"
        c["use_MLWF"] = true
    end
    args = Dict("deeph_dir" => pre, "scdm_dir" => dir)
    stats = job.run(c, args, d.H, d.S, d.B, d.pos, d.counts, d.n, isspinful; prepared=use_data)
    mv(joinpath(dir, "wannier_hr.dat"), joinpath(dir, "wannier90_hr.dat"))
    U = h5read(joinpath(dir, "U_optimized.h5"), "U_optimized")
    R_pos = hasproperty(d, :R_pos) ? d.R_pos : nothing
    write_tb(dir, 2π * inv(d.B)', use_data, U, mesh; R_pos)
    write_centres_xyz(joinpath(dir, "wannier90_centres.xyz"), use_data, U, d.pos)
    hr_rt_diff = verify_hr_roundtrip(joinpath(dir, "wannier90_hr.dat"), use_data, U)
    win_json = isnothing(win) ? nothing : [win[1], win[2]]
    open(io -> JSON.print(io, (; points=vec(points), ref, ef, hw, mesh, window=win_json, reference_gaps=get(cfg, "reference_gaps", nothing))), joinpath(dir, "reference.json"), "w")
    run(`$(get(ENV, "AW_PYTHON", "python3")) $(joinpath(@__DIR__, "fewband_score.py")) $dir`)
    metrics = JSON.parsefile(joinpath(dir, "metrics.json"))
    metrics["num_wann"] = nw
    metrics["convergence_stages"] = stats["convergence_stages"]
    metrics["Omega"] = stats["Omega"]
    metrics["hr_roundtrip_max_diff_eV"] = hr_rt_diff
    if isspinful
        for k in ("kramers_trim_max_splitting_meV", "trs_k_minus_k_ongrid_max_diff_meV",
                  "trs_k_minus_k_offgrid_max_diff_meV", "frozen_counts_all_even")
            haskey(stats, k) && (metrics[k] = stats[k])
        end
    end
    return metrics, U, use_data
end

function build(pre_in, out, cli, report, state)
    start = time()
    pre = pre_in
    dock_tmp = nothing
    if !isnothing(cli.from_dft)
        dock_tmp = mktempdir()
        pre = dock_convert_to_deeph(pre_in, joinpath(dock_tmp, "deeph"), cli.from_dft)
        report["dock_convert"] = Dict("format" => cli.from_dft, "source" => pre_in, "converted_dir" => pre, "status" => "ok")
    end
    try
        d = solver_inputs(pre)
        report["input_validation"] = validate_ao_inputs(d)
        opts, path, source = load_options(pre; config_path=cli.config_path)
        if !isempty(cli.overrides)
            # Clear conflicting target keys from TOML if user supplied --target on CLI
            target_keys = ("target_count", "target_halfwidth_eV", "target_window_eV", "target_window_relative_eV", "auto_target")
            if any(k -> haskey(cli.overrides, k), target_keys)
                for k in target_keys
                    delete!(opts, k)
                end
            end
            merge!(opts, cli.overrides)
            report["cli_overrides"] = sort!(collect(keys(cli.overrides)))
        end
        report["config"] = Dict("path" => path, "source" => source)
        spin, coupling = detect_spin_mode(d)
        report["spin_mode"] = spin
        report["spin_coupling_max_eV"] = coupling
        isspinful = (spin == "noncollinear")
        if spin == "collinear"
            haskey(opts, "spin_channel") || error("Collinear magnetic input: set spin_channel = \"up\" or \"dn\" and run once per channel")
            haskey(opts, "target_halfwidth_eV") || haskey(opts, "target_window_eV") || haskey(opts, "target_window_relative_eV") || haskey(opts, "n_valence") ||
                error("Collinear index targets need n_valence = electrons in the chosen channel")
            d = channel_inputs(d, opts["spin_channel"])
            report["spin_channel"] = opts["spin_channel"]
        end
        spec = target_spec(opts; auto_target=cli.auto_target)
        ef = get(opts, "fermi_energy_eV", d.fermi_energy_eV)
        isnothing(ef) && error("Set fermi_energy_eV in wannier.toml")
        win = !isnothing(spec.rel_window) ? (ef + spec.rel_window[1], ef + spec.rel_window[2]) : spec.window
        if !isnothing(win)
            report["target_window_eV"] = [win[1], win[2]]
            mid = 0.5 * (win[1] + win[2])
            eff_ef = abs(mid - ef) <= 0.5 ? ef : mid
            hw = 0.5 * (win[2] - win[1])
        else
            eff_ef = ef
            hw = spec.halfwidth
            win = isnothing(hw) ? nothing : (ef - hw, ef + hw)
        end
        params, sources, manual = resolve_parameters(opts, d.n; target_hint=get(opts, "target_count", nothing), spinful=isspinful)
        state[:params] = params
        report["parameters"] = params
        report["parameter_sources"] = sources
        report["manual_parameters"] = manual
        report["manual_parameter_count"] = length(manual)
        mesh = params["kmesh"]
        adaptive = !haskey(opts, "kmesh") && d.n <= 512
        if adaptive
            active = report["input_validation"]["periodic_axes"]
            lengths = [norm(d.B[:, i]) for i in 1:3]
            base = minimum(lengths[Bool.(active)])
            initial = [active[i] ? 2 * max(2, ceil(Int, 2lengths[i] / base)) : 1 for i in 1:3]
            state[:initial_mesh] = get(state, :initial_mesh, initial)
            mesh = params["kmesh"] = get(state, :mesh, initial)
        end
        budget = parse(Int, get(ENV, "AW_MEMORY_LIMIT_BYTES", "0"))
        # Dense eigenvectors, overlaps, neighbour links and work arrays coexist.
        stored_columns = d.n <= 512 ? d.n : params["num_band"]
        minimum_bytes = 16.0 * prod(mesh) * (4d.n*stored_columns + 8d.n*params["num_band"])
        if budget > 0 && minimum_bytes > 0.7budget
            error("Initial mesh estimated storage exceeds PBS memory allocation")
        end
        state[:adaptive] = adaptive
        backend = resolve_eigensolver_backend(opts, d.n)
        cfg = Dict{String,Any}("kmesh" => mesh, "num_band" => params["num_band"], "fermi_level" => eff_ef, "eigensolver" => backend,
            "scdm_entanglement" => params["scdm_entanglement_kernel"], "scdm_basis" => "lowdin", "scdm_anchor" => "optimal",
            "scdm_mu" => eff_ef, "scdm_sigma" => params["scdm_sigma"], "scdm_frozen" => true, "scdm_allow_rank_deficient_init" => (params["subspace_opt_mode"] != "none"),
            "target_policy" => "frozen_window", "scdm_frozen_policy" => "window",
            "subspace_opt_mode" => params["subspace_opt_mode"], "subspace_opt_optimizer" => params["subspace_opt_optimizer"], "subspace_opt_prox" => params["subspace_opt_prox"],
            "spread_form" => "log", "subspace_opt_iters" => params["subspace_opt_iters"], "subspace_opt_seconds" => params["subspace_opt_seconds"],
            "subspace_opt_post_mlwf_iters" => params["subspace_opt_post_mlwf_iters"], "subspace_opt_post_mlwf_seconds" => params["subspace_opt_post_mlwf_seconds"],
            "methods" => Dict("scdm_entanglement" => true), "write_hr" => true)
        if isspinful
            cfg["soc_degeneracy_tol_eV"] = Float64(get(opts, "soc_degeneracy_tol_eV", 0.005))
            # Non-magnetic SOC: unconstrained split_joint_manifold can break Kramers pairs and
            # inflate spread; default to Kramers-safe paired-QR SCDM + MLWF unless user pinned mode.
            if !haskey(opts, "subspace_opt_mode")
                cfg["subspace_opt_mode"] = "none"
                cfg["use_MLWF"] = true
                cfg["mlwf_iterations"] = Int(get(opts, "mlwf_iterations", 1500))
                cfg["mlwf_seconds"] = Float64(get(opts, "mlwf_seconds", 180.0))
                cfg["scdm_allow_rank_deficient_init"] = true
            end
            if !haskey(opts, "scdm_entanglement_kernel")
                cfg["scdm_entanglement"] = "erfc"
            end
            if !haskey(opts, "scdm_sigma")
                cfg["scdm_sigma"] = 3.5
            end
        end
        if cfg["subspace_opt_mode"] == "none" && !haskey(cfg, "use_MLWF")
            cfg["use_MLWF"] = true
            cfg["mlwf_iterations"] = Int(get(opts, "mlwf_iterations", 1500))
            cfg["mlwf_seconds"] = Float64(get(opts, "mlwf_seconds", 180.0))
            cfg["scdm_allow_rank_deficient_init"] = Bool(get(opts, "scdm_allow_rank_deficient_init", true))
        end
        if haskey(opts, "fixed_orbital_columns")
            cols = opts["fixed_orbital_columns"]
            allunique(cols) && all(i -> 1 <= i <= d.n, cols) || error("Invalid fixed orbital columns")
            cfg["scdm_fixed_columns"] = cols
            cfg["scdm_fixed_anchor_index"] = 1
        end
        for key in ("mlwf_g_tol", "eigen_cache_dir", "node_cpus", "max_k_workers", "single_k_peak_bytes", "node_memory_bytes")
            haskey(opts, key) && (cfg[key] = opts[key])
        end
        channel = spin == "collinear" ? opts["spin_channel"] : nothing
        isnothing(channel) || (cfg["spin_channel"] = channel)
        trs = job.is_real_hs(d.H, d.S)
        report["trs_cache_folding"] = trs
        cache_root = get(cfg, "eigen_cache_dir", get(ENV, "AW_EIGEN_CACHE", nothing))
        directory = job.eigen_cache_directory(cache_root, pre; channel)
        report["cache"] = isnothing(directory) ? nothing : directory
        Random.seed!(1206)
        data = job.prepare(cfg, d.H, d.S, d.B, d.pos, pre)
        function brackets_train(ik)
            e = data.E[ik]
            length(e) == d.n && return true
            k = data.ks[:, ik]
            lo_ok = (first(e) < win[1]) || (job.cached_inertia(directory, k, win[1]; trs) do
                occupied_below(job.bloch_sparse(d.H, k), data.S[ik], win[1])
            end == 0)
            hi_ok = (last(e) > win[2]) || (job.cached_inertia(directory, k, win[2]; trs) do
                occupied_below(job.bloch_sparse(d.H, k), data.S[ik], win[2])
            end == d.n)
            return lo_ok && hi_ok
        end
        inertia_seconds = 0.0
        semicore_dropped = 0
        if isnothing(hw)
            inertia_seconds = @elapsed begin
                below = [job.cached_inertia(directory, data.ks[:, ik], ef; trs) do
                    occupied_below(job.bloch_sparse(d.H, data.ks[:, ik]), data.S[ik], ef)
                end for ik in 1:size(data.ks, 2)]
            end
            offsets = below .- [count(<(ef), e) for e in data.E]
            infofile = joinpath(pre, "info.json")
            info = isfile(infofile) ? JSON.parsefile(infofile) : Dict()
            electrons = get(opts, "n_valence", get(info, "n_valence", get(info, "occupation", nothing)))
            if isnothing(electrons)
                votes = [below[i] for (i, e) in enumerate(data.E) if minimum(abs.(e .- ef)) > 1e-8]
                isempty(votes) && error("Set n_valence: all sampled spectra touch Ef")
                modes = unique(votes)
                freq = [count(==(v), votes) for v in modes]
                count(==(maximum(freq)), freq) == 1 || error("Set n_valence: tied Ef counts")
                occ = modes[argmax(freq)]
                source = "Ef count mode"
            else
                # Spin-degenerate inputs hold two electrons per band; spinful/collinear one.
                occ = (spin == "collinear" || isspinful) ? Int(electrons) : Int(electrons / 2)
                source = haskey(opts, "n_valence") ? "config" : "DeepH"
            end
            gaps = Union{Float64,Nothing}[]
            for m in 1:8
                ok = all(((e, off),) -> 1 <= occ - off - m && occ - off + m < length(e), zip(data.E, offsets))
                ok || break
                push!(gaps, minimum(min(e[occ - off - m + 1] - e[occ - off - m], e[occ - off + m + 1] - e[occ - off + m]) for (e, off) in zip(data.E, offsets)))
            end
            if spec.auto
                isempty(gaps) && error("Increase num_band to resolve boundary gaps")
                nf = 2argmax(gaps)
            else
                nf = opts["target_count"]
            end
            bands = occ - nf ÷ 2 + 1:occ + nf ÷ 2
            ids = [collect(bands .- off) for off in offsets]
            all(all(i -> 1 <= i <= length(e), v) for (e, v) in zip(data.E, ids)) || error("Increase num_band")
            cfg["target_local_ids"] = ids
            cfg["target_policy"] = cfg["scdm_frozen_policy"] = "global_band_indices"
            cfg["selection"] = Dict("n_occ" => occ, "n_occ_source" => source, "bands" => collect(bands),
                                    "target_source" => spec.auto ? "auto (largest boundary gap)" : "config",
                                    "min_gap_eV_m1_to_8" => gaps, "occupied_below_Ef" => below)
        else
            all(brackets_train, 1:length(data.E)) || error("Increase num_band to bracket target window")
            cfg["scdm_frozen_bounds"] = [win[1] - eff_ef, win[2] - eff_ef]
            nf = maximum(e -> count(x -> win[1] <= x <= win[2], e), data.E)
            if nf == 0
                mid_w = 0.5 * (win[1] + win[2])
                distances = [minimum(abs.(e .- mid_w)) for e in data.E]
                k = argmin(distances)
                error("Empty target window. Closest k=$(data.ks[:, k]), |E-Ef|=$(distances[k]) eV. Refine kmesh, widen target_halfwidth_eV, or set target_count instead.")
            end
            # Automatically drop globally disconnected deep semi-core bands (e.g. As 3d at -41 eV, W 5p at -43 eV)
            # that otherwise hijack spread minimization at empty-frozen k-points.
            if d.n <= 2048
                n_drop = _count_deep_semicore(data.E, win[1]; spinful=isspinful)
                min_keep = max(2 * nf, isspinful ? 8 : 6)
                if n_drop > 0 && length(data.E[1]) - n_drop >= min_keep
                    data = _slice_prepared_drop_low(data, n_drop)
                    cfg["num_band"] = length(data.E[1])
                    params["num_band"] = length(data.E[1])
                    semicore_dropped = n_drop
                end
            end
        end
        report["semicore_excluded_bands"] = semicore_dropped
        # Detect sparse-frozen window (empty frozen states at some k-points, typical of 3D wide-band
        # semiconductors/oxides/metals under narrow Ef windows). Unanchored joint_manifold drifts at
        # empty-frozen k-points, so switch to smooth erfc SCDM + MLWF unless user explicitly pinned mode.
        sparse_frozen = false
        min_nw_auto = nf
        isolated_nws = Int[]
        if !isnothing(win)
            empty_frozen_k = count(e -> count(x -> win[1] <= x <= win[2], e) == 0, data.E)
            sparse_frozen = empty_frozen_k > 0
            if sparse_frozen && !haskey(opts, "subspace_opt_mode")
                cfg["subspace_opt_mode"] = "none"
                cfg["use_MLWF"] = true
                cfg["mlwf_iterations"] = Int(get(opts, "mlwf_iterations", 1500))
                cfg["mlwf_seconds"] = Float64(get(opts, "mlwf_seconds", 180.0))
                cfg["scdm_allow_rank_deficient_init"] = true
                if !haskey(opts, "scdm_entanglement_kernel")
                    cfg["scdm_entanglement"] = "erfc"
                end
            end
            if cfg["scdm_entanglement"] == "erfc"
                n_below_hi = maximum(e -> count(<=(win[2]), e), data.E)
                min_nw_auto = max(nf, n_below_hi)
                isolated_nws = _isolated_prefix_counts(data.E, min_nw_auto, cfg["num_band"]; spinful=isspinful)
            end
        end
        report["sparse_frozen_fallback"] = sparse_frozen
        auto_esc = !haskey(opts, "num_wann") && !haskey(params, "num_wann_candidates") && (d.n <= 512 || mesh[3] > 1)
        candidates = num_wann_candidates(opts, params, nf; auto_escalate=auto_esc, spinful=isspinful,
                                         min_nw=min_nw_auto, isolated_nws=isolated_nws)
        all(w -> nf <= w <= cfg["num_band"], candidates) && !isempty(candidates) || error("Invalid num_wann for target and outer dimensions")
        points = [(collect(I.I) .- 0.5) ./ mesh for I in CartesianIndices(Tuple(mesh))]
        for k in points
            k[mesh .== 1] .= 0
        end
        if haskey(opts, "validation_points_file")
            points = JSON.parsefile(joinpath(pre, opts["validation_points_file"]))
        end
        if adaptive
            points = get!(state, :development_points) do
                # Irrational shift keeps development points off every refined mesh.
                [ifelse.(mesh .> 1, mod.(k .+ sqrt(2) / 100, 1), 0.0) for k in points]
            end
        end
        dense_backend = cfg["eigensolver"] == "dense_interior"
        report["eigensolver_backend"] = cfg["eigensolver"]
        reference_seconds = @elapsed ref = reference_spectra(d, vec(points), eff_ef, hw, cfg, directory; trs, dense=dense_backend, win)
        empty_points = count(isempty, ref)
        report["empty_target_validation_points"] = empty_points
        empty_points == length(ref) && error("Empty target window at all validation points")
        if empty_points > 0
            report["warnings"] = ["Target window is empty at $empty_points of $(length(ref)) validation points"]
        end
        results = Dict{String,Any}[]
        data_by_nw = Dict{Int,Any}()
        for nw in candidates
            dir = length(candidates) == 1 ? out : joinpath(out, "candidates", "nw-$nw")
            metrics, U, used_data = construct(dir, pre, d, cfg, data, nw, mesh, points, ref, eff_ef, hw;
                                              win, isspinful, opts, auto_erfc_mu=sparse_frozen)
            push!(results, metrics)
            data_by_nw[nw] = used_data
            if auto_esc && judge_quality(metrics, params)[1] == "passed"
                break
            end
        end
        chosen = choose_candidate(results)
        isnothing(chosen) && (chosen = first(results))
        if length(candidates) > 1
            src = joinpath(out, "candidates", "nw-$(chosen["num_wann"])")
            for f in readdir(src)
                cp(joinpath(src, f), joinpath(out, f); force=true)
            end
        end
        nw = chosen["num_wann"]
        chosen_data = get(data_by_nw, nw, data)
        merge!(report, chosen)
        haskey(cfg, "selection") && merge!(report, cfg["selection"])
        if get(opts, "export_wannier90", true)
            report["external"] = try
                export_and_crosscheck(out, d, chosen_data, h5read(joinpath(out, "U_optimized.h5"), "U_optimized"), mesh, cfg, opts)
            catch err
                Dict("status" => "error", "reason" => sprint(showerror, err))
            end
        end
        has_exact_pos = hasproperty(d, :R_pos) && !isnothing(d.R_pos)
        pos_op = has_exact_pos ? "exact_ao_position_matrix" : "finite-difference overlap connection"
        pos_qual = has_exact_pos ? "exact" : "finite_difference_approx_only"
        pos_note = has_exact_pos ? "Computed from position_matrix.h5" :
            "No position_matrix.h5 provided; suitable for bands/DOS/Fermi surface only, not validated for Berry curvature or optical properties"
        merge!(report, Dict("fermi_energy_eV" => ef, "input_dimension" => d.n, "model_dimension" => nw, "target_policy" => cfg["target_policy"], "max_target_count" => nf,
            "dimension_ratio" => d.n / nw, "elapsed_seconds" => time() - start, "peak_julia_rss_bytes" => Sys.maxrss(),
            "solve_seconds" => data.solve_seconds, "overlap_seconds" => data.overlap_seconds, "inertia_seconds" => inertia_seconds, "reference_seconds" => reference_seconds,
            "cache_stats" => copy(job.CACHE_STATS), "controller" => Dict("num_wann_candidates" => candidates, "results" => results, "chosen_num_wann" => nw, "auto_escalate" => auto_esc),
            "position_operator" => pos_op, "position_operator_quality" => pos_qual, "position_operator_note" => pos_note))
        return report
    finally
        isnothing(dock_tmp) || rm(dock_tmp; recursive=true, force=true)
    end
end

function main(args)
    cli = try
        parse_cli(args)
    catch err
        println(stderr, sprint(showerror, err))
        return FewbandLib.EXIT_USAGE
    end
    out = cli.out
    if ispath(out) && !isempty(readdir(out))
        println(stderr, "Output directory must be empty: $out")
        return FewbandLib.EXIT_USAGE
    end
    mkpath(dirname(out))
    stage = mktempdir(dirname(out))
    report = Dict{String,Any}("input" => cli.pre)
    state = Dict{Symbol,Any}(:params => nothing)
    try
        failure = try
            history = Any[]
            previous = nothing
            while true
                build(cli.pre, stage, cli, report, state)
                get(state, :adaptive, false) || break
                metrics = JSON.parsefile(joinpath(stage, "metrics.json"))
                mesh = report["parameters"]["kmesh"]
                rms = metrics["target_rms_meV"]
                tail = metrics["boundary_hopping_meV"]
                push!(history, (; mesh, rms, tail))
                report["mesh_history"] = history
                tol = report["parameters"]["tolerance_meV"]
                if !isnothing(previous) && !isnothing(rms) && abs(previous - rms) <= tol/2 && tail <= tol
                    break
                end
                if length(history) >= 4
                    report["mesh_stop_reason"] = "maximum_refinement_levels"
                    break
                end
                initial = state[:initial_mesh]
                nextmesh = [x > 1 ? 2ceil(Int, initial[i] * (1 + length(history)/2) / 2) : 1 for (i, x) in enumerate(mesh)]
                nextmesh == mesh && break
                estimate = Sys.maxrss() * prod(nextmesh) / prod(mesh)
                # The batch script provides its PBS per-process allocation explicitly.
                budget = parse(Int, get(ENV, "AW_MEMORY_LIMIT_BYTES", "0"))
                if budget <= 0 || estimate > min(Sys.free_memory(), 0.7budget)
                    report["mesh_stop_reason"] = budget <= 0 ? "memory_budget_unspecified" : "memory_budget"
                    report["next_mesh_estimated_bytes"] = estimate
                    break
                end
                previous = rms
                state[:mesh] = nextmesh
                for name in readdir(stage; join=true)
                    rm(name; recursive=true)
                end
            end
            nothing
        catch err
            showerror(stderr, err, catch_backtrace())
            println(stderr)
            sprint(showerror, err)
        end
        rc = FewbandLib.finalize!(report, stage, state[:params]; error=failure)
        mkpath(out)
        for name in readdir(stage)
            mv(joinpath(stage, name), joinpath(out, name); force=true)
        end
        return rc
    finally
        rm(stage; recursive=true, force=true)
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && exit(main(ARGS))
