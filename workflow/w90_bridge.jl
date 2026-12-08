# Note on Omega_D vs native kmesh.jl: Wannier.get_bvectors(ks, recip) includes out-of-plane
# +/-b_z shells (with vacuum weight w_z ~ (L_z/2pi)^2) even for 2D meshes (mesh[3]==1),
# whereas native kmesh.jl uses in-plane shells only; hence Omega_I matches on 3D/matching
# shells while 2D Omega_D / Omega_MV differs by the z-axis vacuum spread contribution.
# Bridge from the AutoWannier few-band model to the mature Wannier ecosystem.
#
#  * WannierIO.jl writes the standard Wannier90 inputs (.win/.eig/.mmn/.amn).
#  * Wannier.jl supplies the Wannier90-compatible B1 b-vector shells and an
#    independent MV spread / max_localize inside the chosen subspace.
#  * wannier90.x (AW_WANNIER90 or PATH) is run on those files with
#    dis_num_iter = num_iter = 0, so it reproduces our gauge and writes its own
#    _hr.dat; that file is scored against the same reference spectra.
#
# M(k,b) for the Wannier90 b-vectors comes from the same midpoint AO overlap as
# the internal spread (kmesh.get_overlap), so the files are consistent with it.
using Wannier, WannierIO, StaticArrays

function _quiet(f)
    # Wannier.jl prints shell tables; keep stdout for the CLI summary.
    redirect_stdout(devnull) do
        f()
    end
end

function w90_overlaps(data, d, bvecs)
    nb = size(first(data.C), 2)
    nbv, nk = size(bvecs.kpb_k)
    M = zeros(ComplexF64, nb, nb, nbv, nk)
    for ik in 1:nk, ib in 1:nbv
        jk = bvecs.kpb_k[ib, ik]
        M[:, :, ib, ik] = kmesh.get_overlap(data.C, ik, jk, d.S, data.ks, d.B, d.pos, Vector(bvecs.bvectors[:, ib]))
    end
    return M
end

function _sites(d, lattice)
    sites = unique(eachcol(round.(d.pos; digits=6)))
    frac = reduce(hcat, [lattice \ collect(s) for s in sites])
    return frac, fill("X", length(sites))
end

function export_and_crosscheck(out, d, data, U, mesh, cfg, opts)
    audit = Dict{String,Any}()
    lattice = Wannier.Mat3(2π * inv(d.B)')
    recip = Wannier.Mat3(Float64.(d.B))
    ks = data.ks
    nb, nw, nk = size(U)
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

    # Wannier.jl: MV spread of our gauge and MLWF inside the same subspace.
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
        audit["wannierjl"] = Dict("status" => "completed", "Omega_MV_initial" => before.Ω, "Omega_I" => before.ΩI,
            "Omega_MV_max_localize" => after.Ω, "centers_max_localize" => [collect(c) for c in after.r])
    catch err
        audit["wannierjl"] = Dict("status" => "error", "reason" => sprint(showerror, err))
    end

    # Wannier90 executable, if available.
    exe = get(ENV, "AW_WANNIER90", something(Sys.which("wannier90.x"), ""))
    if isempty(exe)
        audit["wannier90"] = Dict("status" => "not_available", "reason" => "set AW_WANNIER90 or put wannier90.x on PATH")
        return audit
    end
    try
        cd(dir) do
            Base.run(pipeline(`$exe -pp aw`; stdout=devnull, stderr=devnull))
            Base.run(pipeline(`$exe aw`; stdout=devnull, stderr=devnull))
        end
        isfile(seed * "_hr.dat") || error("wannier90.x did not write aw_hr.dat")
        cp(joinpath(out, "reference.json"), joinpath(dir, "reference.json"); force=true)
        Base.run(`$(get(ENV, "AW_PYTHON", "python3")) $(joinpath(@__DIR__, "fewband_score.py")) $dir aw_hr.dat`)
        metrics = JSON.parsefile(joinpath(dir, "metrics.json"))
        wout = read(seed * ".wout", String)
        m = match(r"Final Spread \(Ang\^2\)\s+Omega Total\s*=\s*([-\d.Ee+]+)", wout)
        audit["wannier90"] = Dict("status" => "completed", "executable" => exe,
            "target_rms_meV" => metrics["target_rms_meV"], "target_max_meV" => metrics["target_max_meV"],
            "Omega_total" => isnothing(m) ? nothing : parse(Float64, m.captures[1]),
            "Omega_I" => (mi = match(r"Omega I\s*=\s*([-\d.Ee+]+)", wout); isnothing(mi) ? nothing : parse(Float64, mi.captures[1])))
    catch err
        audit["wannier90"] = Dict("status" => "error", "executable" => exe, "reason" => sprint(showerror, err))
    end
    return audit
end
