#!/usr/bin/env julia
# Fast 1-2 k-point preflight diagnostic & safe TOML config generator for new DeepH systems.
# Usage:
#   ./autowannier preflight <deeph_dir> [--ef <eV>] [--window <lo,hi> | --rel-window <dlo,dhi>]
#       [--nb <N>] [--spin <up|dn>] [--electron-count <N>] [--kmesh <nx,ny,nz>]
#       [--cache-dir <dir>] [--write-toml <path>] [--json <path>]

using JSON, LinearAlgebra, Printf, TOML

const ROOT = dirname(@__DIR__)

module _PreflightHost
    include(joinpath(dirname(@__DIR__), "workflow", "fewband.jl"))
end
const FB = _PreflightHost

function _preflight_usage()
    println(stderr, """
Usage:
  autowannier preflight <deeph_dir> [options]

Options:
  --ef <eV>                Explicit Fermi energy in eV (defaults to info.json)
  --window <lo,hi>         Absolute target energy window in eV (e.g. 8.34,8.46)
  --rel-window <dlo,dhi>   Target window relative to Ef in eV (e.g. -0.5,0.5)
  --nb <N>                 Number of bands to probe per k-point (default: auto)
  --spin <up|dn>           Spin channel for collinear magnetic inputs
  --electron-count <N>     Total valence electron count override
  --kmesh <nx,ny,nz>       Override recommended kmesh (e.g. 3,3,1)
  --cache-dir <dir>        Shared eigen cache dir (reused by subsequent full build!)
  --write-toml <path>      Write a conflict-free TOML config ready for fewband.jl
  --json <path>            Write full preflight diagnostics JSON report
  -h, --help               Show this help
""")
end

function _parse_pair(s::AbstractString, flag::AbstractString)
    parts = split(strip(s), ",")
    length(parts) == 2 || error("$flag expects lo,hi (got '$s')")
    a, b = parse(Float64, strip(parts[1])), parse(Float64, strip(parts[2]))
    a < b || error("$flag requires lo < hi (got $a >= $b)")
    return (a, b)
end

function _parse_preflight_args(args)
    pre = nothing
    ef_override = nothing
    abs_win = nothing
    rel_win = nothing
    nb_override = nothing
    spin_ch = nothing
    n_val_override = nothing
    kmesh_override = nothing
    cache_dir = nothing
    write_toml = nothing
    json_out = nothing
    i = 1
    while i <= length(args)
        a = args[i]
        if a in ("-h", "--help")
            _preflight_usage()
            exit(0)
        elseif a in ("--ef", "--fermi-energy")
            ef_override = parse(Float64, args[i + 1]); i += 2
        elseif startswith(a, "--ef=") || startswith(a, "--fermi-energy=")
            ef_override = parse(Float64, split(a, "=", limit=2)[2]); i += 1
        elseif a == "--window"
            abs_win = _parse_pair(args[i + 1], "--window"); i += 2
        elseif startswith(a, "--window=")
            abs_win = _parse_pair(split(a, "=", limit=2)[2], "--window"); i += 1
        elseif a == "--rel-window"
            rel_win = _parse_pair(args[i + 1], "--rel-window"); i += 2
        elseif startswith(a, "--rel-window=")
            rel_win = _parse_pair(split(a, "=", limit=2)[2], "--rel-window"); i += 1
        elseif a == "--nb"
            nb_override = parse(Int, args[i + 1]); i += 2
        elseif startswith(a, "--nb=")
            nb_override = parse(Int, split(a, "=", limit=2)[2]); i += 1
        elseif a in ("--spin", "--spin-channel")
            v = lowercase(strip(args[i + 1]))
            v == "down" && (v = "dn")
            spin_ch = v; i += 2
        elseif startswith(a, "--spin=") || startswith(a, "--spin-channel=")
            v = lowercase(strip(split(a, "=", limit=2)[2]))
            v == "down" && (v = "dn")
            spin_ch = v; i += 1
        elseif a in ("--electron-count", "--n-valence")
            n_val_override = parse(Float64, args[i + 1]); i += 2
        elseif startswith(a, "--electron-count=") || startswith(a, "--n-valence=")
            n_val_override = parse(Float64, split(a, "=", limit=2)[2]); i += 1
        elseif a == "--kmesh"
            parts = split(args[i + 1], ",")
            length(parts) == 3 || error("--kmesh expects nx,ny,nz")
            kmesh_override = [parse(Int, strip(x)) for x in parts]; i += 2
        elseif startswith(a, "--kmesh=")
            parts = split(split(a, "=", limit=2)[2], ",")
            length(parts) == 3 || error("--kmesh expects nx,ny,nz")
            kmesh_override = [parse(Int, strip(x)) for x in parts]; i += 1
        elseif a == "--cache-dir"
            cache_dir = args[i + 1]; i += 2
        elseif startswith(a, "--cache-dir=")
            cache_dir = split(a, "=", limit=2)[2]; i += 1
        elseif a == "--write-toml"
            write_toml = args[i + 1]; i += 2
        elseif startswith(a, "--write-toml=")
            write_toml = split(a, "=", limit=2)[2]; i += 1
        elseif a == "--json"
            json_out = args[i + 1]; i += 2
        elseif startswith(a, "--json=")
            json_out = split(a, "=", limit=2)[2]; i += 1
        elseif startswith(a, "-")
            error("Unknown option: $a")
        else
            isnothing(pre) || error("Unexpected extra positional argument: $a")
            pre = a; i += 1
        end
    end
    isnothing(pre) && (_preflight_usage(); exit(2))
    return (; pre, ef_override, abs_win, rel_win, nb_override, spin_ch,
              n_val_override, kmesh_override, cache_dir, write_toml, json_out)
end

function _probe_kpoints(p_axes)
    dim = count(p_axes)
    if dim == 0
        return [("Gamma", [0.0, 0.0, 0.0])]
    elseif dim == 3
        return [("Gamma", [0.0, 0.0, 0.0]), ("R", [0.5, 0.5, 0.5])]
    else
        corner = [p_axes[d] ? 0.5 : 0.0 for d in 1:3]
        lbl = dim == 2 ? "M" : "X"
        return [("Gamma", [0.0, 0.0, 0.0]), (lbl, corner)]
    end
end

function run_preflight(args)
    t0 = time()
    opt = _parse_preflight_args(args)
    pre = abspath(opt.pre)
    d = FB.solver_inputs(pre)
    spin = hasproperty(d, :spin_mode) ? String(d.spin_mode) : (d.spinful ? "soc_noncollinear" : "spinless")
    isspinful = d.spinful
    if spin == "collinear"
        ch = isnothing(opt.spin_ch) ? "up" : opt.spin_ch
        d = FB.channel_inputs(d, ch)
    end

    info_path = joinpath(pre, "info.json")
    info = isfile(info_path) ? JSON.parsefile(info_path) : Dict{String,Any}()
    ef = if !isnothing(opt.ef_override)
        opt.ef_override
    elseif isfinite(d.fermi_energy_eV)
        Float64(d.fermi_energy_eV)
    else
        0.0
    end
    ef_source = !isnothing(opt.ef_override) ? "cli" : (isfinite(d.fermi_energy_eV) ? "info.json" : "fallback_zero")

    win = if !isnothing(opt.abs_win)
        opt.abs_win
    elseif !isnothing(opt.rel_win)
        (ef + opt.rel_win[1], ef + opt.rel_win[2])
    else
        (ef - 0.5, ef + 0.5)
    end
    win_mid = 0.5 * (win[1] + win[2])
    win_half = 0.5 * (win[2] - win[1])
    solve_ef = abs(ef - win_mid) > max(0.05, 0.5 * win_half) ? win_mid : ef

    lat_phys = Matrix{Float64}(2π * inv(d.B)')
    nnz_H = FB.PhysicalPredicates.bloch_union_nnz(d.H, d.n)
    nnz_S = FB.PhysicalPredicates.bloch_union_nnz(d.S, d.n)
    p_axes = FB.PhysicalPredicates.detect_periodic_axes(lat_phys, collect(keys(d.H)); H_R=d.H, S_R=d.S, n=d.n)
    dim = count(p_axes)
    trs = FB.job.is_real_hs(d.H, d.S)
    use_dense = FB.PhysicalPredicates.use_dense_eigensolver(
        d.n, nnz_H; min_dense_n=512, max_dense_n=FB.DEFAULT_MAX_DENSE_N,
        density_threshold=FB.DEFAULT_DENSE_DENSITY_THRESHOLD)
    lu_mem_gb = FB.PhysicalPredicates.estimate_lu_memory_gb(d.n, nnz_H; is_real=false, dim=dim)
    ram_budget_gb = max(8.0, Sys.total_memory() / (1024.0^3))

    el_raw = !isnothing(opt.n_val_override) ? opt.n_val_override :
        get(info, "n_valence", get(info, "occupation", nothing))
    occ_diag = isnothing(el_raw) ? nothing : FB.resolve_electron_occupation(el_raw, spin, isspinful)

    nb_probe = if !isnothing(opt.nb_override)
        min(d.n, max(4, opt.nb_override))
    elseif use_dense && d.n <= 256
        d.n
    else
        min(d.n, 48)
    end

    cdir = isnothing(opt.cache_dir) ? nothing : FB.job.eigen_cache_directory(opt.cache_dir, pre; channel=opt.spin_ch)
    probes = _probe_kpoints(p_axes)
    sym_pool = FB.job.PardisoSymbolicPool()
    probe_rows = Dict{String,Any}[]
    warnings = String[]
    peak_lu_bytes = 0
    vbm = -Inf
    cbm = Inf
    nf_probe = 0
    gap_edge_lo = false
    gap_edge_hi = false

    try
        for (lbl, k) in probes
            t_k = time()
            lu_ref = Ref(0)
            in_ref = Ref(-1)
            e, _ = FB.job.cached_eigenpairs(cdir, k, solve_ef, nb_probe, use_dense; trs=trs) do
                if !use_dense && trs && FB.job._nf_is_trim_k(k)
                    Hr = FB.job.bloch_sparse_real(d.H, k)
                    Sr = FB.job.bloch_sparse_real(d.S, k)
                    FB.job.near_fermi(Hr, Sr, solve_ef, nb_probe; dense=false, sym_pool=sym_pool,
                                      inertia_out=in_ref, peak_lu_out=lu_ref)
                else
                    Hk = FB.job.bloch_sparse(d.H, k)
                    Sk = FB.job.bloch_sparse(d.S, k)
                    FB.job.near_fermi(Hk, Sk, solve_ef, nb_probe; dense=use_dense, sym_pool=sym_pool,
                                      inertia_out=in_ref, peak_lu_out=lu_ref)
                end
            end
            if in_ref[] >= 0 && !isnothing(cdir)
                FB.job.cached_inertia(() -> in_ref[], cdir, k, solve_ef; trs=trs)
            end
            dt_k = time() - t_k
            peak_lu_bytes = max(peak_lu_bytes, lu_ref[])
            n_win = count(x -> win[1] <= x <= win[2], e)
            nf_probe = max(nf_probe, n_win)
            any(<(ef), e) && (vbm = max(vbm, maximum(filter(<(ef), e))))
            any(>=(ef), e) && (cbm = min(cbm, minimum(filter(>=(ef), e))))
            lo_in_gap = first(e) >= win[1]
            hi_in_gap = last(e) <= win[2]
            lo_in_gap && (gap_edge_lo = true)
            hi_in_gap && (gap_edge_hi = true)
            push!(probe_rows, Dict{String,Any}(
                "label" => lbl,
                "k" => k,
                "nb_probed" => length(e),
                "e_min_eV" => first(e),
                "e_max_eV" => last(e),
                "n_in_window" => n_win,
                "lower_edge_in_gap_or_unbracketed" => lo_in_gap,
                "upper_edge_in_gap_or_unbracketed" => hi_in_gap,
                "solve_seconds" => round(dt_k; digits=2),
                "measured_lu_gb" => round(lu_ref[] / (1024.0^3); digits=3),
            ))
        end
    finally
        FB.job.release!(sym_pool)
    end

    gap_eV = (isfinite(vbm) && isfinite(cbm)) ? max(0.0, cbm - vbm) : nothing
    is_3d_metal = (dim == 3 && d.n > 512 && !isnothing(gap_eV) && gap_eV < 0.05)

    ef_source == "fallback_zero" && push!(warnings, "FERMI_MISSING: info.json has no fermi_energy_eV and --ef was not passed (defaulted to 0.0 eV).")
    nf_probe == 0 && push!(warnings, "WINDOW_EMPTY: 0 bands found inside target window [$(round(win[1]; digits=4)), $(round(win[2]; digits=4))] eV at probe k-points (VBM=$(isfinite(vbm) ? round(vbm; digits=4) : "N/A"), CBM=$(isfinite(cbm) ? round(cbm; digits=4) : "N/A")).")
    (gap_edge_lo || gap_edge_hi) && push!(warnings, "GAP_EDGE_WINDOW: target window edge falls outside probed spectrum (likely inside a band gap); Sylvester inertia gap certification will be used in reference_spectra.")
    is_3d_metal && push!(warnings, "ENTANGLED_3D_METAL: 3D gapless supercell (n_ao=$(d.n)) requires dense kmesh (>= [3,3,3] or [4,4,4]) and expanded Wannier headroom.")
    if !isnothing(occ_diag) && occ_diag.open_shell_unpolarized
        push!(warnings, "OPEN_SHELL_UNPOLARIZED: $(occ_diag.warning)")
    end
    if lu_mem_gb > 0.65 * ram_budget_gb
        push!(warnings, "HIGH_LU_MEMORY: estimated complex LU $(round(lu_mem_gb; digits=1)) GiB > 65% of $(round(ram_budget_gb; digits=1)) GiB RAM; recommend AW_DISABLE_K_PACKING=1 or --solver-precision auto-ram-relief.")
    end

    rec_kmesh = !isnothing(opt.kmesh_override) ? opt.kmesh_override : FB.recommend_kmesh(collect(Bool, p_axes), d.B, d.n)
    if is_3d_metal && prod(rec_kmesh) < 27 && isnothing(opt.kmesh_override)
        rec_kmesh = [3, 3, 3]
    end
    eff_nf = max(1, nf_probe)
    if isspinful && isodd(eff_nf)
        eff_nf += 1
    end
    raw_nw_hi = is_3d_metal ? max(48, 2 * eff_nf) : max(eff_nf + 8, ceil(Int, 1.75 * eff_nf))
    rec_nb = if use_dense && d.n <= 256
        d.n
    else
        min(d.n, max(nb_probe, 48, 2 * eff_nf + 16, raw_nw_hi + 16))
    end
    rec_nw, _ = FB.auto_adapt_num_wann_candidates(Int[], eff_nf, rec_nb; spinful=isspinful)
    isempty(rec_nw) && (rec_nw = [min(eff_nf, rec_nb)])
    rec_tol = d.n >= 5000 ? 2.0 : 1.5

    sc_guard = FB.SupercellGuard.inspect_supercell_guard(pre, rec_nw)
    sc_guard_dict = FB.SupercellGuard.guard_to_dict(sc_guard)
    if sc_guard.checked && (sc_guard.is_pristine || sc_guard.is_near_pristine) && !isnothing(sc_guard.warning)
        push!(warnings, sc_guard.warning)
    end
    rec_mode = sc_guard.recommended_mode

    summary = Dict{String,Any}(
        "input" => pre,
        "n_ao" => d.n,
        "dimension" => dim,
        "periodic_axes" => collect(p_axes),
        "spin_mode" => spin,
        "spinful" => isspinful,
        "trs" => trs,
        "bloch_nnz_H" => nnz_H,
        "bloch_nnz_S" => nnz_S,
        "use_dense_eigensolver" => use_dense,
        "estimated_complex_lu_gb" => round(lu_mem_gb; digits=2),
        "measured_trim_lu_gb" => round(peak_lu_bytes / (1024.0^3); digits=3),
        "ram_budget_gb" => round(ram_budget_gb; digits=1),
        "fermi_energy_eV" => ef,
        "fermi_source" => ef_source,
        "target_window_eV" => [win[1], win[2]],
        "probe_shift_eV" => solve_ef,
        "vbm_eV" => isfinite(vbm) ? vbm : nothing,
        "cbm_eV" => isfinite(cbm) ? cbm : nothing,
        "apparent_gap_eV" => gap_eV,
        "nf_probe" => nf_probe,
        "probes" => probe_rows,
        "occupation_diagnostics" => isnothing(occ_diag) ? nothing : Dict{String,Any}(
            "electrons" => occ_diag.electrons,
            "open_shell_unpolarized" => occ_diag.open_shell_unpolarized,
            "warning" => occ_diag.warning,
        ),
        "supercell_guard" => sc_guard_dict,
        "warnings" => warnings,
        "recommended" => Dict{String,Any}(
            "mode" => rec_mode,
            "min_safe_num_wann_if_wannier" => sc_guard.min_safe_nw,
            "target_window_eV" => [win[1], win[2]],
            "fermi_energy_eV" => ef,
            "kmesh" => rec_kmesh,
            "num_band" => rec_nb,
            "num_wann_candidates" => rec_nw,
            "tolerance_meV" => rec_tol,
            "auto_adapt" => true,
            "export_wannier90" => true,
            "disable_k_packing" => lu_mem_gb > 0.65 * ram_budget_gb,
        ),
        "elapsed_seconds" => round(time() - t0; digits=2),
    )

    println("=== AutoWannier Preflight Summary ===")
    @printf("Input      : %s\n", pre)
    @printf("System     : n_ao=%d  dim=%dD  spin=%s  trs=%s  dense=%s\n", d.n, dim, spin, trs, use_dense)
    @printf("Memory     : est_complex_LU=%.2f GiB  measured_LU=%.3f GiB  node_RAM=%.1f GiB\n",
            lu_mem_gb, peak_lu_bytes / (1024.0^3), ram_budget_gb)
    @printf("Window     : [%.4f, %.4f] eV  (Ef=%.4f [%s], probe_shift=%.4f)\n",
            win[1], win[2], ef, ef_source, solve_ef)
    @printf("Spectrum   : VBM=%s  CBM=%s  gap=%s  nf_probe=%d\n",
            isfinite(vbm) ? @sprintf("%.4f eV", vbm) : "N/A",
            isfinite(cbm) ? @sprintf("%.4f eV", cbm) : "N/A",
            isnothing(gap_eV) ? "N/A" : @sprintf("%.4f eV", gap_eV),
            nf_probe)
    for r in probe_rows
        @printf("  probe %-5s k=%-18s nb=%d  E=[%.4f, %.4f]  in_win=%d  (%.2fs)\n",
                r["label"], string(round.(r["k"]; digits=3)), r["nb_probed"],
                r["e_min_eV"], r["e_max_eV"], r["n_in_window"], r["solve_seconds"])
    end
    if !isempty(warnings)
        println("Warnings:")
        for w in warnings
            println("  [!] ", w)
        end
    else
        println("Warnings   : none")
    end
    if sc_guard.checked && (sc_guard.is_pristine || sc_guard.is_near_pristine)
        @printf("Supercell  : %s periodic supercell N_cells=%d (%d atoms / %d AO per primitive cell, max|dH|=%.2e eV) -> recommend --mode %s\n",
                sc_guard.is_pristine ? "pristine" : "near-pristine",
                sc_guard.n_cells, sc_guard.n_atoms_pc, sc_guard.n_ao_pc,
                sc_guard.max_H_err_eV, rec_mode)
    end
    println("Recommended safe parameters:")
    println("  mode                = ", rec_mode)
    println("  kmesh               = ", rec_kmesh)
    println("  num_band            = ", rec_nb)
    println("  num_wann_candidates = ", rec_nw)
    println("  tolerance_meV       = ", rec_tol)
    println("  auto_adapt          = true")

    if !isnothing(opt.write_toml)
        toml_dict = Dict{String,Any}(
            "target_window_eV" => [win[1], win[2]],
            "kmesh" => rec_kmesh,
            "num_band" => rec_nb,
            "fermi_energy_eV" => ef,
            "tolerance_meV" => rec_tol,
            "subspace_opt_mode" => "split_joint_manifold",
            "subspace_opt_optimizer" => "lbfgs",
            "subspace_opt_iters" => 1500,
            "subspace_opt_seconds" => 300.0,
            "num_wann_candidates" => rec_nw,
            "auto_adapt" => true,
            "export_wannier90" => true,
        )
        !isnothing(el_raw) && (toml_dict["n_valence"] = el_raw)
        !isnothing(opt.spin_ch) && (toml_dict["spin_channel"] = opt.spin_ch)
        !isnothing(opt.cache_dir) && (toml_dict["eigen_cache_dir"] = abspath(opt.cache_dir))
        if rec_mode == "primitive-unfold"
            toml_dict["mode"] = "primitive-unfold"
        end
        mkpath(dirname(abspath(opt.write_toml)))
        open(opt.write_toml, "w") do io
            println(io, "# Auto-generated by: autowannier preflight")
            TOML.print(io, toml_dict)
        end
        println("Wrote TOML : ", abspath(opt.write_toml))
    end
    if !isnothing(opt.json_out)
        mkpath(dirname(abspath(opt.json_out)))
        open(f -> JSON.print(f, summary, 2), opt.json_out, "w")
        println("Wrote JSON : ", abspath(opt.json_out))
    end
    return summary
end

abspath(PROGRAM_FILE) == (@__FILE__) && run_preflight(ARGS)
