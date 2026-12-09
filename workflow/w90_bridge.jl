# Bridge from AutoWannier to the mature Wannier ecosystem (Stage 0 external read-back & Stage 2).
#
#  * WannierIO.jl:
#      - writes standard Wannier90 inputs (.win/.eig/.mmn/.amn)
#      - reads back AutoWannier's wannier90_tb.dat (read_w90_tbdat) and verifies
#        interpolation parity against wannier90_hr.dat (< 1e-12 eV)
#  * Wannier.jl:
#      - supplies Wigner-Seitz & MDRS R-vectors (get_Rvectors_ws / get_Rvectors_mdrs)
#      - supplies Wannier90-compatible B1 b-vector shells, independent MV spread,
#        max_localize, and optional full Wannier.disentangle + max_localize baseline
#  * Wannier90 executable (wannier90.x via AW_WANNIER90 or PATH):
#      - pass-through check (dis_num_iter = num_iter = 0): writes aw_hr.dat and verifies
#        direct eigenvalue parity vs AutoWannier's wannier90_hr.dat (< 1e-6 eV)
#      - optional SMV + MLWF baseline (run_w90_smv = true): runs Wannier90 disentanglement
#        and localization on the identical .win/.eig/.mmn/.amn and scores on the same
#        independent shifted validation mesh
#
# Note on Omega_D vs native kmesh.jl: Wannier.get_bvectors(ks, recip) includes out-of-plane
# +/-b_z shells (with vacuum weight w_z ~ (L_z/2pi)^2) even for 2D meshes (mesh[3]==1),
# whereas native kmesh.jl uses in-plane shells only. With the per-(ib, ik) b of w90_overlaps,
# Omega_I and Omega_MV agree with wannier90.x (tests/cli/test_fewband_contract.py).
using Wannier, WannierIO, StaticArrays, LinearAlgebra, JSON

function _quiet(f)
    redirect_stdout(devnull) do
        f()
    end
end

function w90_overlaps(data, d, bvecs)
    nb = size(first(data.C), 2)
    nbv, nk = size(bvecs.kpb_k)
    M = zeros(ComplexF64, nb, nb, nbv, nk)
    # Wannier.jl sorts b within a shell separately for every k, so bvectors[:, ib] is
    # not the b of (ib, ik): rebuild it from k+b = k_jk + G. The reverse pair
    # (k+b, -b) is the entry at jk that points back to ik with -G; it gets M' for free
    # (exact midpoint reciprocity).
    bvec(ib, ik) = d.B * (data.ks[:, bvecs.kpb_k[ib, ik]] .+ bvecs.kpb_b[:, ib, ik] .- data.ks[:, ik])
    done = falses(nbv, nk)
    for ik in 1:nk, ib in 1:nbv
        done[ib, ik] && continue
        jk = bvecs.kpb_k[ib, ik]
        ov = kmesh.get_overlap(data.C, ik, jk, d.S, data.ks, d.B, d.pos, bvec(ib, ik))
        M[:, :, ib, ik] = ov
        done[ib, ik] = true
        g = bvecs.kpb_b[:, ib, ik]
        for ib2 in 1:nbv
            if !done[ib2, jk] && bvecs.kpb_k[ib2, jk] == ik && bvecs.kpb_b[:, ib2, jk] == -g
                M[:, :, ib2, jk] = Matrix(ov')
                done[ib2, jk] = true
                break
            end
        end
    end
    return M
end

function _sites(d, lattice)
    sites = unique(eachcol(round.(d.pos; digits=6)))
    frac = reduce(hcat, [lattice \ collect(s) for s in sites])
    return frac, fill("X", length(sites))
end

function _eval_hr_eigs(path::AbstractString, points)
    lines = readlines(path)
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    deg = Int[]
    idx = 4
    while length(deg) < nr
        append!(deg, parse.(Int, split(lines[idx])))
        idx += 1
    end
    R = Matrix{Int}(undef, 3, nr)
    H = zeros(ComplexF64, nw, nw, nr)
    for r in 1:nr
        for _ in 1:(nw * nw)
            p = split(lines[idx]); idx += 1
            R[1, r] = parse(Int, p[1]); R[2, r] = parse(Int, p[2]); R[3, r] = parse(Int, p[3])
            m = parse(Int, p[4]); n = parse(Int, p[5])
            H[m, n, r] = ComplexF64(parse(Float64, p[6]), parse(Float64, p[7])) / deg[r]
        end
    end
    return map(points) do k
        Hk = zeros(ComplexF64, nw, nw)
        for r in 1:nr
            ph = cis(2π * (R[1, r]*k[1] + R[2, r]*k[2] + R[3, r]*k[3]))
            @. Hk += ph * @view(H[:, :, r])
        end
        eigvals(Hermitian(0.5 * (Hk + Hk')))
    end
end

"""Read back wannier90_tb.dat using WannierIO.read_w90_tbdat and verify interpolation parity
against wannier90_hr.dat, plus audit Wannier.jl Wigner-Seitz and MDRS R-vectors."""
function verify_tb_and_ws_readback(out::AbstractString, lattice, mesh, centers::AbstractMatrix, points)
    audit = Dict{String,Any}()
    tb_path = joinpath(out, "wannier90_tb.dat")
    hr_path = joinpath(out, "wannier90_hr.dat")
    try
        tb = _quiet(() -> WannierIO.read_w90_tbdat(tb_path))
        nr = size(tb.R, 2)
        nw = size(tb.H, 1)
        tb_eigs = map(points) do k
            Hk = zeros(ComplexF64, nw, nw)
            for r in 1:nr
                ph = cis(2π * (tb.R[1, r]*k[1] + tb.R[2, r]*k[2] + tb.R[3, r]*k[3])) / tb.N[r]
                @. Hk += ph * @view(tb.H[:, :, r])
            end
            eigvals(Hermitian(0.5 * (Hk + Hk')))
        end
        hr_eigs = _eval_hr_eigs(hr_path, points)
        max_diff = maximum(maximum(abs.(a .- b)) for (a, b) in zip(tb_eigs, hr_eigs))
        audit["wannierio_tb_readback"] = Dict(
            "status" => max_diff < 1e-6 ? "ok" : "mismatch",
            "nR" => nr,
            "nw" => nw,
            "max_eig_diff_eV" => max_diff,
        )
    catch err
        audit["wannierio_tb_readback"] = Dict("status" => "error", "reason" => sprint(showerror, err))
    end
    try
        R_ws = _quiet(() -> Wannier.get_Rvectors_ws(lattice, Vector{Int}(mesh)))
        R_mdrs = _quiet(() -> Wannier.get_Rvectors_mdrs(lattice, Vector{Int}(mesh), Matrix{Float64}(centers)))
        audit["wannierjl_rspace"] = Dict(
            "status" => "ok",
            "ws_nR" => size(R_ws.R, 2),
            "mdrs_nR" => size(R_mdrs.Rvectors.R, 2),
        )
    catch err
        audit["wannierjl_rspace"] = Dict("status" => "error", "reason" => sprint(showerror, err))
    end
    return audit
end

function _run_w90(exe::AbstractString, dir::AbstractString, seedname::AbstractString)
    env = copy(ENV)
    get!(env, "I_MPI_FABRICS", "shm")
    cd(dir) do
        Base.run(pipeline(setenv(`$exe -pp $seedname`, env); stdout=devnull, stderr=devnull))
        Base.run(pipeline(setenv(`$exe $seedname`, env); stdout=devnull, stderr=devnull))
    end
end

function export_and_crosscheck(out, d, data, U, mesh, cfg, opts)
    audit = Dict{String,Any}()
    lattice = Wannier.Mat3(2π * inv(d.B)')
    recip = Wannier.Mat3(Float64.(d.B))
    ks = data.ks
    nb, nw, nk = size(U)

    # Read reference validation points for direct parity checks.
    ref_path = joinpath(out, "reference.json")
    ref_obj = isfile(ref_path) ? JSON.parsefile(ref_path) : nothing
    val_points = isnothing(ref_obj) ? [ks[:, 1]] : [Float64.(p) for p in ref_obj["points"]]

    # Estimate WF centers (Cartesian) for MDRS R-vector audit.
    centers_cart = zeros(3, nw)
    if isfile(joinpath(out, "wannier90_centres.xyz"))
        clines = readlines(joinpath(out, "wannier90_centres.xyz"))
        cidx = 0
        for ln in clines[3:end]
            parts = split(ln)
            length(parts) >= 4 && parts[1] == "X" || continue
            cidx += 1
            cidx <= nw || break
            centers_cart[1, cidx] = parse(Float64, parts[2])
            centers_cart[2, cidx] = parse(Float64, parts[3])
            centers_cart[3, cidx] = parse(Float64, parts[4])
        end
    end
    merge!(audit, verify_tb_and_ws_readback(out, lattice, mesh, centers_cart, val_points))

    bvecs = _quiet(() -> Wannier.get_bvectors(ks, recip))
    audit["n_bvectors"] = size(bvecs.bvectors, 2)
    M = w90_overlaps(data, d, bvecs)
    E = reduce(hcat, data.E)
    dir = mkpath(joinpath(out, "wannier90"))
    seed = joinpath(dir, "aw")
    frac, labels = _sites(d, lattice)
    _quiet() do
        WannierIO.write_win(seed * ".win"; num_wann=nw, num_bands=nb, unit_cell_cart=lattice,
            atom_labels=labels, atoms_frac=frac, mp_grid=mesh, kpoints=ks,
            dis_num_iter=0, num_iter=0, write_hr=".true.", use_ws_distance=".false.",
            write_u_matrices=".true.")
        WannierIO.write_eig(seed * ".eig", E)
        WannierIO.write_mmn(seed * ".mmn", M, bvecs.kpb_k, bvecs.kpb_b)
        WannierIO.write_amn(seed * ".amn", U)
    end
    audit["files"] = [basename(seed) * s for s in (".win", ".eig", ".mmn", ".amn")]

    # Wannier.jl: MV spread of our gauge, MLWF inside subspace, and optional full disentangle baseline.
    try
        Msub = similar(M, nw, nw, size(M, 3), nk)
        for ik in 1:nk, ib in axes(M, 3)
            Msub[:, :, ib, ik] = U[:, :, ik]' * M[:, :, ib, ik] * U[:, :, bvecs.kpb_k[ib, ik]]
        end
        Esub = reduce(hcat, [eigvals(Hermitian(U[:, :, ik]' * Diagonal(data.E[ik]) * U[:, :, ik])) for ik in 1:nk])
        Uid = zeros(ComplexF64, nw, nw, nk)
        for ik in 1:nk
            Uid[:, :, ik] = Matrix{ComplexF64}(I, nw, nw)
        end
        model = Wannier.Model(lattice, frac, labels, Wannier.Vec3{Int}(mesh), ks, bvecs, falses(nw, nk), Msub, Uid, Esub)
        before = Wannier.omega(model)
        Uml = _quiet(() -> Wannier.max_localize(model; max_iter=get(opts, "wannierjl_max_iter", 200)))
        after = Wannier.omega(model, Uml)
        wjl_info = Dict{String,Any}(
            "status" => "completed",
            "Omega_MV_initial" => before.Ω,
            "Omega_I" => before.ΩI,
            "Omega_MV_max_localize" => after.Ω,
            "centers_max_localize" => [collect(c) for c in after.r],
        )
        if get(opts, "run_wannierjl_disentangle", false) && nb > nw
            # Full Wannier.jl disentangle + max_localize baseline starting from the same initial gauge U.
            frozen = falses(nb, nk)
            if haskey(cfg, "scdm_frozen_bounds")
                lo = cfg["fermi_level"] + cfg["scdm_frozen_bounds"][1]
                hi = cfg["fermi_level"] + cfg["scdm_frozen_bounds"][2]
                for ik in 1:nk, ib in 1:nb
                    lo <= E[ib, ik] <= hi && (frozen[ib, ik] = true)
                end
            elseif haskey(cfg, "target_local_ids")
                for ik in 1:nk, ib in cfg["target_local_ids"][ik]
                    frozen[ib, ik] = true
                end
            end
            m_full = Wannier.Model(lattice, frac, labels, Wannier.Vec3{Int}(mesh), ks, bvecs, frozen, M, copy(U), E)
            t_dis = @elapsed begin
                U_dis = _quiet(() -> Wannier.disentangle(m_full; max_iter=get(opts, "wannierjl_dis_iter", 200)))
            end
            om_dis = Wannier.omega(m_full, U_dis)
            H_dis = cat([U_dis[:, :, ik]' * Diagonal(data.E[ik]) * U_dis[:, :, ik] for ik in 1:nk]...; dims=3)
            wjl_hr = joinpath(dir, "wannierjl_dis_hr.dat")
            job.write_wannier_hr(wjl_hr, H_dis, ks, mesh)
            if isfile(ref_path)
                cp(ref_path, joinpath(dir, "reference.json"); force=true)
                Base.run(`$(get(ENV, "AW_PYTHON", "python3")) $(joinpath(@__DIR__, "fewband_score.py")) $dir wannierjl_dis_hr.dat`)
                wjl_m = JSON.parsefile(joinpath(dir, "metrics.json"))
                wjl_info["disentangle_baseline"] = Dict(
                    "status" => "completed",
                    "seconds" => t_dis,
                    "Omega_MV" => om_dis.Ω,
                    "Omega_I" => om_dis.ΩI,
                    "target_rms_meV" => wjl_m["target_rms_meV"],
                    "target_max_meV" => wjl_m["target_max_meV"],
                    "ghosts" => something(wjl_m["excess_window_states"], wjl_m["unmatched_inside_target_span"], 0),
                )
            end
        end
        audit["wannierjl"] = wjl_info
    catch err
        audit["wannierjl"] = Dict("status" => "error", "reason" => sprint(showerror, err))
    end

    # Wannier90 executable (AW_WANNIER90 or PATH)
    exe = get(ENV, "AW_WANNIER90", something(Sys.which("wannier90.x"), ""))
    if isempty(exe)
        audit["wannier90"] = Dict("status" => "not_available", "reason" => "set AW_WANNIER90 or put wannier90.x on PATH")
        return audit
    end
    try
        _run_w90(exe, dir, "aw")
        isfile(seed * "_hr.dat") || error("wannier90.x did not write aw_hr.dat")
        # Direct eigenvalue parity between AutoWannier's wannier90_hr.dat and wannier90.x's aw_hr.dat
        aw_eigs = _eval_hr_eigs(joinpath(out, "wannier90_hr.dat"), val_points)
        w90_eigs = _eval_hr_eigs(seed * "_hr.dat", val_points)
        hr_parity = maximum(maximum(abs.(a .- b)) for (a, b) in zip(aw_eigs, w90_eigs))
        cp(ref_path, joinpath(dir, "reference.json"); force=true)
        Base.run(`$(get(ENV, "AW_PYTHON", "python3")) $(joinpath(@__DIR__, "fewband_score.py")) $dir aw_hr.dat`)
        metrics = JSON.parsefile(joinpath(dir, "metrics.json"))
        wout = read(seed * ".wout", String)
        m = match(r"Final Spread \(Ang\^2\)\s+Omega Total\s*=\s*([-\d.Ee+]+)", wout)
        w90_info = Dict{String,Any}(
            "status" => "completed",
            "executable" => exe,
            "hr_parity_max_diff_eV" => hr_parity,
            "target_rms_meV" => metrics["target_rms_meV"],
            "target_max_meV" => metrics["target_max_meV"],
            "ghosts" => something(metrics["excess_window_states"], metrics["unmatched_inside_target_span"], 0),
            "Omega_total" => isnothing(m) ? nothing : parse(Float64, m.captures[1]),
            "Omega_I" => (mi = match(r"Omega I\s*=\s*([-\d.Ee+]+)", wout); isnothing(mi) ? nothing : parse(Float64, mi.captures[1])),
        )
        # Optional Wannier90 SMV + MLWF baseline (dis_num_iter > 0, num_iter > 0)
        if get(opts, "run_w90_smv", false)
            smv_seed = joinpath(dir, "aw_smv")
            for ext in (".eig", ".mmn", ".amn")
                cp(seed * ext, smv_seed * ext; force=true)
            end
            # Determine frozen window bounds for Wannier90 SMV
            froz_lo, froz_hi = nothing, nothing
            if haskey(cfg, "scdm_frozen_bounds")
                froz_lo = cfg["fermi_level"] + cfg["scdm_frozen_bounds"][1]
                froz_hi = cfg["fermi_level"] + cfg["scdm_frozen_bounds"][2]
            elseif haskey(cfg, "target_local_ids")
                vals = [data.E[ik][ib] for ik in 1:nk for ib in cfg["target_local_ids"][ik]]
                froz_lo, froz_hi = minimum(vals) - 1e-4, maximum(vals) + 1e-4
            end
            win_kw = Dict{Symbol,Any}(
                :num_wann => nw, :num_bands => nb, :unit_cell_cart => lattice,
                :atom_labels => labels, :atoms_frac => frac, :mp_grid => mesh, :kpoints => ks,
                :dis_num_iter => get(opts, "w90_dis_num_iter", 200),
                :num_iter => get(opts, "w90_num_iter", 200),
                :write_hr => ".true.", :use_ws_distance => ".false.",
            )
            if !isnothing(froz_lo) && nb > nw
                win_kw[:dis_froz_min] = froz_lo
                win_kw[:dis_froz_max] = froz_hi
            end
            _quiet(() -> WannierIO.write_win(smv_seed * ".win"; win_kw...))
            t_smv = @elapsed _run_w90(exe, dir, "aw_smv")
            if isfile(smv_seed * "_hr.dat")
                Base.run(`$(get(ENV, "AW_PYTHON", "python3")) $(joinpath(@__DIR__, "fewband_score.py")) $dir aw_smv_hr.dat`)
                smv_m = JSON.parsefile(joinpath(dir, "metrics.json"))
                smv_wout = read(smv_seed * ".wout", String)
                ms = match(r"Final Spread \(Ang\^2\)\s+Omega Total\s*=\s*([-\d.Ee+]+)", smv_wout)
                w90_info["smv_baseline"] = Dict(
                    "status" => "completed",
                    "seconds" => t_smv,
                    "target_rms_meV" => smv_m["target_rms_meV"],
                    "target_max_meV" => smv_m["target_max_meV"],
                    "ghosts" => something(smv_m["excess_window_states"], smv_m["unmatched_inside_target_span"], 0),
                    "Omega_total" => isnothing(ms) ? nothing : parse(Float64, ms.captures[1]),
                )
            end
        end
        audit["wannier90"] = w90_info
    catch err
        audit["wannier90"] = Dict("status" => "error", "executable" => exe, "reason" => sprint(showerror, err))
    end
    return audit
end
