# Execution mode routing & runners: primitive-unfold and defect-extract.

function _read_hr_dat_dict(path::AbstractString)
    lines = readlines(path)
    length(lines) >= 4 || error("Invalid wannier90_hr.dat: $path")
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    degen = Int[]
    li = 4
    while length(degen) < nr && li <= length(lines)
        for tok in split(lines[li])
            push!(degen, parse(Int, tok))
        end
        li += 1
    end
    length(degen) == nr || error("Could not parse $nr degeneracies from $path")
    HR = Dict{NTuple{3,Int},Matrix{ComplexF64}}()
    r_order = NTuple{3,Int}[]
    r_idx = Dict{NTuple{3,Int},Int}()
    while li <= length(lines)
        ln = strip(lines[li])
        li += 1
        isempty(ln) && continue
        toks = split(ln)
        length(toks) >= 7 || continue
        r = (parse(Int, toks[1]), parse(Int, toks[2]), parse(Int, toks[3]))
        m = parse(Int, toks[4])
        n = parse(Int, toks[5])
        re = parse(Float64, toks[6])
        imv = parse(Float64, toks[7])
        if !haskey(HR, r)
            HR[r] = zeros(ComplexF64, nw, nw)
            push!(r_order, r)
            r_idx[r] = length(r_order)
        end
        HR[r][m, n] = complex(re, imv)
    end
    for (idx, r) in enumerate(r_order)
        deg = idx <= length(degen) ? max(1, degen[idx]) : 1
        if deg > 1
            HR[r] ./= Float64(deg)
        end
    end
    return HR
end

"""Write Dict{NTuple{3,Int},Matrix{ComplexF64}} to standard wannier90_hr.dat (ndegen=1)."""
function _write_hr_dict_dat(path::AbstractString,
                            HR::AbstractDict{NTuple{3,Int},Matrix{ComplexF64}};
                            header::AbstractString="AutoWannier Wannier Hamiltonian")
    r_keys = sort!(collect(keys(HR)))
    nr = length(r_keys)
    nw = size(first(values(HR)), 1)
    open(path, "w") do io
        println(io, header)
        println(io, lpad(string(nw), 12))
        println(io, lpad(string(nr), 12))
        for i in 1:nr
            print(io, lpad("1", 5))
            if i % 15 == 0 || i == nr
                println(io)
            end
        end
        for r in r_keys
            blk = HR[r]
            for n in 1:nw, m in 1:nw
                v = blk[m, n]
                println(io, lpad(r[1], 5), lpad(r[2], 5), lpad(r[3], 5),
                        lpad(m, 5), lpad(n, 5),
                        lpad(string(round(real(v); digits=12)), 18),
                        lpad(string(round(imag(v); digits=12)), 18))
            end
        end
    end
    return path
end

function _sym_report_to_dict(sr::PrimitiveUnfold.SymmetryReport)
    return Dict{String,Any}(
        "is_pristine" => sr.is_pristine,
        "status" => String(sr.status),
        "reason" => sr.reason,
        "n_cells" => sr.n_cells,
        "supercell_matrix" => [collect(sr.M[r, :]) for r in 1:3],
        "n_atoms_pc" => sr.n_atoms_pc,
        "n_ao_pc" => sr.n_ao_pc,
        "max_pos_err_A" => isfinite(sr.max_pos_err_A) ? sr.max_pos_err_A : nothing,
        "max_H_err_eV" => isfinite(sr.max_H_err_eV) ? sr.max_H_err_eV : nothing,
        "rms_H_err_eV" => isfinite(sr.rms_H_err_eV) ? sr.rms_H_err_eV : nothing,
        "max_S_err" => isfinite(sr.max_S_err) ? sr.max_S_err : nothing,
        "rms_S_err" => isfinite(sr.rms_S_err) ? sr.rms_S_err : nothing,
        "tol_pos_A" => sr.tol_pos_A,
        "tol_H_eV" => sr.tol_H_eV,
        "tol_S" => sr.tol_S,
    )
end

function _resolve_mode_routing(pre::AbstractString, cli, opts::AbstractDict, d; tol_H::Float64=1e-4, solver_precision::Symbol=:fp64)
    req_mode = something(
        hasproperty(cli, :mode) ? cli.mode : nothing,
        String(get(opts, "mode", DEFAULT_EXECUTION_MODE)),
    )
    target_defect = Bool(get(opts, "target_defect", false))
    has_explicit_target = any(k -> haskey(cli.overrides, k),
        ("target_count", "target_bands", "target_halfwidth_eV", "target_window_eV", "target_window_relative_eV"))

    routing = Dict{String,Any}(
        "requested_mode" => req_mode,
        "tol_H_eV" => tol_H,
        "has_explicit_target" => has_explicit_target,
        "target_defect" => target_defect,
    )

    req_nw_list = SupercellGuard.extract_requested_nw(opts)
    allow_sc_fold = Bool(get(opts, "allow_supercell_folding", false))

    if req_mode == "wannier"
        routing["selected_mode"] = "wannier"
        routing["reason"] = "explicit_or_default_wannier_mode"
        if !allow_sc_fold && !isempty(req_nw_list)
            guard = SupercellGuard.inspect_supercell_guard(pre, req_nw_list; tol_H=tol_H)
            if guard.checked && (guard.is_pristine || guard.is_near_pristine)
                routing["supercell_guard"] = SupercellGuard.guard_to_dict(guard)
                if guard.folding_trap_any && !isnothing(guard.warning)
                    @warn guard.warning
                end
            end
        end
        return "wannier", routing, nothing, nothing
    elseif req_mode == "primitive-unfold"
        routing["selected_mode"] = "primitive-unfold"
        routing["reason"] = "explicit_primitive_unfold_mode"
        return "primitive-unfold", routing, nothing, nothing
    elseif req_mode == "defect-extract"
        routing["selected_mode"] = "defect-extract"
        routing["reason"] = "explicit_defect_extract_mode"
        return "defect-extract", routing, nothing, nothing
    end

    # req_mode == "auto": inspect translational symmetry & mid-gap defect physics
    # NEVER silently alter an explicit user physical target or incremental Wannierization!
    if target_defect
        routing["selected_mode"] = "defect-extract"
        routing["reason"] = "explicit_target_defect_routed_to_defect_extract"
        return "defect-extract", routing, nothing, nothing
    end
    if has_inc
        routing["selected_mode"] = "wannier"
        routing["reason"] = "incremental_from_requires_wannier_mode"
        return "wannier", routing, nothing, nothing
    end

    loaded = try
        meta_pu = PrimitiveUnfold.load_structure_meta(pre)
        (meta_pu, d.H, d.S)
    catch err
        routing["selected_mode"] = "wannier"
        routing["reason"] = "symmetry_inspection_unavailable_fallback_wannier"
        routing["inspection_note"] = first(sprint(showerror, err), 200)
        return "wannier", routing, nothing, nothing
    end
    meta, H_R_pu, S_R_pu = loaded
    sym_rep = PrimitiveUnfold.analyze_translational_symmetry(meta, H_R_pu, S_R_pu; tol_H=tol_H)
    routing["symmetry_audit"] = _sym_report_to_dict(sym_rep)

    guard = SupercellGuard.assess_supercell_folding_trap(sym_rep, req_nw_list)
    routing["supercell_guard"] = SupercellGuard.guard_to_dict(guard)

    if has_explicit_target
        if guard.is_pristine && guard.folding_trap_all && !allow_sc_fold
            !isnothing(guard.warning) && @warn guard.warning
            routing["selected_mode"] = "primitive-unfold"
            routing["reason"] = "pristine_supercell_folding_trap_nw_lt_ncells_routed_to_primitive_unfold"
            return "primitive-unfold", routing, loaded, sym_rep
        end
        if guard.folding_trap_any && !isnothing(guard.warning)
            @warn guard.warning
        end
        routing["selected_mode"] = "wannier"
        routing["reason"] = "explicit_user_target_preserved_in_wannier_mode"
        return "wannier", routing, loaded, sym_rep
    end

    if sym_rep.is_pristine && sym_rep.n_cells >= 2
        routing["selected_mode"] = "primitive-unfold"
        routing["reason"] = "pristine_periodic_supercell_N_cells_$(sym_rep.n_cells)_routed_to_primitive_unfold"
        return "primitive-unfold", routing, loaded, sym_rep
    end

    if !sym_rep.is_pristine && length(meta.elements) >= 16
        audit = DefectExtract.detect_defect_and_host_sublattice(meta, H_R_pu, S_R_pu; tol_H=tol_H)
        routing["defect_audit"] = Dict{String,Any}(
            "defect_type" => String(audit.defect_type),
            "has_host_lattice" => audit.has_host_lattice,
            "host_n_cells" => audit.n_cells,
            "host_match_frac" => audit.host_match_fraction,
            "n_defects" => length(audit.defect_sites),
        )
        if audit.has_host_lattice && !isempty(audit.defect_sites) && audit.host_match_fraction >= 0.85
            ef_probe = something(get(opts, "fermi_energy_eV", meta.fermi_energy_eV), 0.0)
            man = try
                DefectExtract.extract_defect_manifold(meta, H_R_pu, S_R_pu, audit; ef=ef_probe, n_probe=min(24, sum(meta.counts)), solver_precision=solver_precision)
            catch
                nothing
            end
            if !isnothing(man) && !isempty(man.defect_probe_positions)
                routing["selected_mode"] = "defect-extract"
                routing["reason"] = "localized_midgap_defect_detected_$(length(man.defect_probe_positions))_states"
                return "defect-extract", routing, loaded, (sym_rep, audit, man)
            end
        end
    end

    routing["selected_mode"] = "wannier"
    routing["reason"] = sym_rep.status == :already_primitive ?
        "already_primitive_cell_routed_to_wannier" :
        "general_non_periodic_or_moire_system_routed_to_wannier"
    return "wannier", routing, loaded, sym_rep
end

function _run_primitive_unfold_mode(pre::AbstractString, out::AbstractString, cli, opts::AbstractDict,
                                    d, report::Dict{String,Any}, state::Dict{Symbol,Any};
                                    tol_H::Float64=1e-4, loaded=nothing, sym_rep_in=nothing, start::Float64=time())
    t0 = time()
    meta, H_R, S_R = isnothing(loaded) ? PrimitiveUnfold.load_deeph_pack_system(pre) : loaded
    sym_rep = isnothing(sym_rep_in) ? PrimitiveUnfold.analyze_translational_symmetry(meta, H_R, S_R; tol_H=tol_H) : sym_rep_in
    sym_dict = _sym_report_to_dict(sym_rep)
    report["execution_mode"] = "primitive-unfold"
    report["primitive_unfold"] = sym_dict
    if !sym_rep.is_pristine
        open(f -> JSON.print(f, sym_dict, 2), joinpath(out, "primitive_symmetry.json"), "w")
        error("[ERR_SYMMETRY_BROKEN] Primitive unfolding strictly refused: $(sym_rep.reason) " *
              "(status=$(sym_rep.status), max_H_err=$(sym_rep.max_H_err_eV) eV, max_S_err=$(sym_rep.max_S_err)). " *
              "Use --mode defect-extract for localized defect supercells or --mode wannier for general/moire cells.")
    end

    pm = PrimitiveUnfold.collapse_to_primitive(meta, H_R, S_R; tol_H=tol_H)
    p_axes = report["input_validation"]["periodic_axes"]
    nb_pc = sum(pm.meta_pc.counts)
    kpath = high_symmetry_kpath(pm.meta_pc.B, p_axes; n_ao=nb_pc)
    n_kp = length(kpath.kpoints)
    E_pc_path = Matrix{Float64}(undef, nb_pc, n_kp)
    for (ik, kp) in enumerate(kpath.kpoints)
        H_p = PrimitiveUnfold.assemble_bloch(pm.H_pc, kp; dense=true)
        S_p = PrimitiveUnfold.assemble_bloch(pm.S_pc, kp; dense=true)
        E_pc_path[:, ik] .= Float64.(eigvals(Hermitian(H_p), Hermitian(S_p)))
    end

    # Spot-check exact supercell vs primitive band parity at 2 representative k-points near Ef
    ef_chk = something(get(opts, "fermi_energy_eV", meta.fermi_energy_eV), 0.0)
    spot_kps = [Float64[0.0, 0.0, 0.0], Float64[0.25, 0.125, 0.0]]
    diffs_meV = Float64[]
    ku_sum_err = 0.0
    for kp in spot_kps
        k_sc = PrimitiveUnfold.fold_kpoint(pm.M, kp)
        H_p = PrimitiveUnfold.assemble_bloch(pm.H_pc, kp; dense=true)
        S_p = PrimitiveUnfold.assemble_bloch(pm.S_pc, kp; dense=true)
        e_p = Float64.(eigvals(Hermitian(H_p), Hermitian(S_p)))

        dense_sc = PhysicalPredicates.use_dense_eigensolver(d.n, PhysicalPredicates.bloch_union_nnz(H_R, d.n))
        H_sc = PrimitiveUnfold.assemble_bloch(H_R, k_sc; dense=dense_sc)
        S_sc = PrimitiveUnfold.assemble_bloch(S_R, k_sc; dense=dense_sc)
        if dense_sc
            F_sc = eigen(Hermitian(Matrix(H_sc)), Hermitian(Matrix(S_sc)))
            e_sc = Float64.(F_sc.values)
            C_sc = Matrix{ComplexF64}(F_sc.vectors)
            w_ku = PrimitiveUnfold.unfold_spectral_weights(C_sc, S_sc, pm, kp; method=:projector)
            ku_sum_err = max(ku_sum_err, abs(sum(w_ku) - nb_pc))
            # Compare every primitive eigenvalue to nearest folded supercell eigenvalue
            for ev in e_p
                push!(diffs_meV, 1000.0 * minimum(abs.(e_sc .- ev)))
            end
        else
            nb_chk = min(24, d.n - 2)
            e_sc, _ = job.near_fermi(H_sc, S_sc, ef_chk, nb_chk; dense=false)
            # Compare primitive eigenvalues strictly inside the solved supercell energy bracket
            e_lo, e_hi = minimum(e_sc) + 0.05, maximum(e_sc) - 0.05
            e_p_in = filter(x -> e_lo <= x <= e_hi, e_p)
            for ev in e_p_in
                push!(diffs_meV, 1000.0 * minimum(abs.(e_sc .- ev)))
            end
        end
    end
    parity_rms_meV = isempty(diffs_meV) ? 0.0 : sqrt(sum(abs2, diffs_meV) / length(diffs_meV))
    parity_max_meV = isempty(diffs_meV) ? 0.0 : maximum(diffs_meV)
    tol_meV = Float64(get(opts, "tolerance_meV", 5.0))

    # Write deliverables
    open(f -> JSON.print(f, sym_dict, 2), joinpath(out, "primitive_symmetry.json"), "w")
    open(joinpath(out, "primitive_bands.csv"), "w") do io
        println(io, "k_index,s_dist,kx,ky,kz," * join(["band_$b" for b in 1:nb_pc], ","))
        for (ik, kp) in enumerate(kpath.kpoints)
            println(io, "$ik,$(kpath.s_dist[ik]),$(kp[1]),$(kp[2]),$(kp[3])," *
                    join([string(E_pc_path[b, ik]) for b in 1:nb_pc], ","))
        end
    end
    pu_rep = Dict{String,Any}(
        "mode" => "primitive-unfold",
        "symmetry" => sym_dict,
        "n_ao_supercell" => d.n,
        "n_ao_primitive" => nb_pc,
        "compression_ratio" => Float64(sym_rep.n_cells),
        "n_kpath_points" => n_kp,
        "kpath_name" => kpath.path_name,
        "parity_rms_meV" => parity_rms_meV,
        "parity_max_meV" => parity_max_meV,
        "ku_sum_rule_err" => ku_sum_err,
        "elapsed_seconds" => time() - t0,
    )
    open(f -> JSON.print(f, pu_rep, 2), joinpath(out, "primitive_unfold_report.json"), "w")

    passed = parity_rms_meV <= tol_meV
    reasons = passed ? String[] : ["Primitive vs supercell parity RMS $(round(parity_rms_meV; digits=4)) meV > $(tol_meV) meV"]
    report["primitive_unfold"] = pu_rep
    report["input_dimension"] = d.n
    report["model_dimension"] = nb_pc
    report["dimension_ratio"] = d.n / nb_pc
    report["fermi_energy_eV"] = ef_chk
    report["elapsed_seconds"] = time() - start
    report["required_files"] = ["primitive_unfold_report.json", "primitive_symmetry.json", "primitive_bands.csv"]
    report["mode_quality"] = Dict{String,Any}(
        "status" => passed ? "passed" : "failed",
        "tolerance_meV" => tol_meV,
        "parity_rms_meV" => parity_rms_meV,
        "parity_max_meV" => parity_max_meV,
        "compression_ratio" => Float64(sym_rep.n_cells),
        "reasons" => reasons,
    )
    return report
end

function _run_defect_extract_mode(pre::AbstractString, out::AbstractString, cli, opts::AbstractDict,
                                  d, report::Dict{String,Any}, state::Dict{Symbol,Any};
                                  tol_H::Float64=1e-4, loaded=nothing, cached_defect=nothing, start::Float64=time(), solver_precision::Symbol=:fp64)
    t0 = time()
    meta, H_R, S_R = isnothing(loaded) ? PrimitiveUnfold.load_deeph_pack_system(pre) : loaded
    audit = if !isnothing(cached_defect) && cached_defect isa Tuple && length(cached_defect) >= 2
        cached_defect[2]
    else
        DefectExtract.detect_defect_and_host_sublattice(meta, H_R, S_R; tol_H=tol_H)
    end
    report["execution_mode"] = "defect-extract"
    if audit.is_pristine
        error("[ERR_NO_DEFECT_STATES] System is a pristine periodic supercell (N_cells=$(audit.n_cells)); " *
              "use --mode primitive-unfold or --mode auto instead of --mode defect-extract.")
    end
    ef_use = something(get(opts, "fermi_energy_eV", meta.fermi_energy_eV), 0.0)
    n_probe = Int(get(opts, "defect_n_probe", min(24, d.n)))
    manifold = if !isnothing(cached_defect) && cached_defect isa Tuple && length(cached_defect) >= 3
        cached_defect[3]
    else
        DefectExtract.extract_defect_manifold(meta, H_R, S_R, audit; ef=ef_use, n_probe=n_probe, solver_precision=solver_precision)
    end
    if isempty(manifold.defect_probe_positions)
        error("[ERR_NO_DEFECT_STATES] No localized mid-gap defect states detected around Ef=$ef_use eV (defect_type=$(audit.defect_type)).")
    end

    p_axes = report["input_validation"]["periodic_axes"]
    def_mesh = haskey(opts, "kmesh") ? Int.(opts["kmesh"]) : (count(p_axes) >= 3 ? [3, 3, 3] : [3, 3, 1])
    tb = DefectExtract.build_defect_tb_model(meta, H_R, S_R, audit, manifold; kmesh=def_mesh, solver_precision=solver_precision)
    DefectExtract.write_defect_hr(joinpath(out, "defect_hr.dat"), tb)
    cp(joinpath(out, "defect_hr.dat"), joinpath(out, "wannier90_hr.dat"); force=true)

    kp_sc = high_symmetry_kpath(meta.B, p_axes; n_ao=d.n)
    step_sc = max(1, length(kp_sc.kpoints) ÷ 12)
    sel_sc = unique(vcat(collect(1:step_sc:length(kp_sc.kpoints)), [length(kp_sc.kpoints)]))
    kpath_sc_frac = reduce(hcat, [Float64.(kp_sc.kpoints[i]) for i in sel_sc])
    kpath_sc_dist = Float64[kp_sc.s_dist[i] for i in sel_sc]
    ov = DefectExtract.verify_defect_tb_overlay(meta, H_R, S_R, manifold, tb, kpath_sc_frac, kpath_sc_dist; audit=audit, solver_precision=solver_precision)
    open(joinpath(out, "defect_overlay.csv"), "w") do io
        println(io, "k_index,s_dist,kx,ky,kz,band_idx,E_ao_eV,E_tb_eV,err_meV")
        for ik in 1:size(ov.kpath_frac, 2)
            kv = ov.kpath_frac[:, ik]
            for b in 1:size(ov.E_tb_eV, 1)
                e_ao = ov.E_ao_eV[b, ik]
                e_tb = ov.E_tb_eV[b, ik]
                println(io, "$ik,$(ov.kpath_dist[ik]),$(kv[1]),$(kv[2]),$(kv[3]),$b,$e_ao,$e_tb,$(1000.0 * abs(e_tb - e_ao))")
            end
        end
    end

    req_files = ["defect_hr.dat", "wannier90_hr.dat", "defect_overlay.csv", "defect_extract_report.json"]
    unfold_info = Dict{String,Any}("performed" => false)
    if audit.has_host_lattice
        try
            kp_p = high_symmetry_kpath(audit.B_pc, p_axes; n_ao=sum(audit.host_counts))
            # Subsample host k-path to keep CLI latency crisp while covering full BZ segments
            step_k = max(1, length(kp_p.kpoints) ÷ 16)
            sel_k = unique(vcat(collect(1:step_k:length(kp_p.kpoints)), [length(kp_p.kpoints)]))
            kpath_p_frac = reduce(hcat, [Float64.(kp_p.kpoints[i]) for i in sel_k])
            kpath_p_dist = Float64[kp_p.s_dist[i] for i in sel_k]
            unf = DefectExtract.compute_defect_unfolded_spectrum(
                meta, H_R, S_R, audit, kpath_p_frac, kpath_p_dist;
                ef=ef_use, n_bands=min(24, d.n), solver_precision=solver_precision,
            )
            open(joinpath(out, "defect_unfolded.csv"), "w") do io
                println(io, "k_index,s_dist,kp_x,kp_y,kp_z,band_idx,E_eV,weight_W")
                for ik in 1:size(unf.kpath_p_frac, 2)
                    kp = unf.kpath_p_frac[:, ik]
                    for b in eachindex(unf.energies[ik])
                        println(io, "$ik,$(unf.kpath_p_dist[ik]),$(kp[1]),$(kp[2]),$(kp[3]),$b,$(unf.energies[ik][b]),$(unf.weights[ik][b])")
                    end
                end
            end
            push!(req_files, "defect_unfolded.csv")
            unfold_info = Dict{String,Any}(
                "performed" => true,
                "n_kpath_points" => size(unf.kpath_p_frac, 2),
                "mean_defect_weight" => unf.mean_defect_weight,
                "max_host_weight" => unf.max_host_weight,
            )
        catch err
            unfold_info = Dict{String,Any}("performed" => false, "warning" => first(sprint(showerror, err), 200))
        end
    end

    nw_def = length(manifold.defect_probe_positions)
    tol_meV = Float64(get(opts, "tolerance_meV", 10.0))
    passed = ov.rms_meV <= tol_meV
    reasons = passed ? String[] : ["Defect TB overlay RMS $(round(ov.rms_meV; digits=4)) meV > $(tol_meV) meV"]

    def_env = isempty(ov.E_ao_eV) ? Float64[minimum(manifold.defect_energies_gamma_eV), maximum(manifold.defect_energies_gamma_eV)] : Float64[minimum(ov.E_ao_eV), maximum(ov.E_ao_eV)]
    def_rep = Dict{String,Any}(
        "mode" => "defect-extract",
        "defect_type" => String(audit.defect_type),
        "has_host_lattice" => audit.has_host_lattice,
        "host_n_cells" => audit.n_cells,
        "host_match_frac" => audit.host_match_fraction,
        "n_defects" => length(audit.defect_sites),
        "defect_center_cart_A" => collect(audit.defect_center_cart),
        "n_defect_states" => nw_def,
        "defect_energies_gamma_eV" => collect(manifold.defect_energies_gamma_eV),
        "defect_energy_envelope_eV" => def_env,
        "host_vbm_eV" => isfinite(manifold.host_vbm_eV) ? manifold.host_vbm_eV : nothing,
        "host_cbm_eV" => isfinite(manifold.host_cbm_eV) ? manifold.host_cbm_eV : nothing,
        "host_gap_eV" => isfinite(manifold.host_gap_eV) ? manifold.host_gap_eV : nothing,
        "kmesh" => def_mesh,
        "min_subspace_sv" => tb.sigma_min_gauge,
        "overlay_rms_meV" => ov.rms_meV,
        "overlay_max_meV" => ov.max_meV,
        "compression_ratio" => d.n / nw_def,
        "host_bz_unfolding" => unfold_info,
        "elapsed_seconds" => time() - t0,
    )
    open(f -> JSON.print(f, def_rep, 2), joinpath(out, "defect_extract_report.json"), "w")

    report["defect_extract"] = def_rep
    report["input_dimension"] = d.n
    report["model_dimension"] = nw_def
    report["dimension_ratio"] = d.n / nw_def
    report["fermi_energy_eV"] = ef_use
    report["elapsed_seconds"] = time() - start
    report["required_files"] = req_files
    report["mode_quality"] = Dict{String,Any}(
        "status" => passed ? "passed" : "failed",
        "tolerance_meV" => tol_meV,
        "overlay_rms_meV" => ov.rms_meV,
        "overlay_max_meV" => ov.max_meV,
        "n_defect_states" => nw_def,
        "reasons" => reasons,
    )
    return report
end

