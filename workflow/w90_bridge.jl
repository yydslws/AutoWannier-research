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
if !isdefined(@__MODULE__, :FewbandScore)
    include(joinpath(@__DIR__, "fewband_score.jl"))
end
if !isdefined(@__MODULE__, :ChkExport)
    include(joinpath(@__DIR__, "chk_export.jl"))
end

function _score_hr_in_dir(dir::AbstractString, hr_name::AbstractString="wannier90_hr.dat")
    return FewbandScore.score_directory(dir, hr_name; write_metrics=true)
end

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
function verify_tb_and_ws_readback(out::AbstractString, lattice, mesh, centers::AbstractMatrix, points;
                                   run_mdrs::Union{Nothing,Bool}=nothing)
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
        nw_c = size(centers, 2)
        do_mdrs = isnothing(run_mdrs) ? (size(R_ws.R, 2) * nw_c * nw_c <= 5_000) : run_mdrs
        rspace_info = Dict{String,Any}(
            "status" => "ok",
            "ws_nR" => size(R_ws.R, 2),
        )
        if do_mdrs
            R_mdrs = _quiet(() -> Wannier.get_Rvectors_mdrs(lattice, Vector{Int}(mesh), Matrix{Float64}(centers)))
            rspace_info["mdrs_nR"] = size(R_mdrs.Rvectors.R, 2)
        else
            rspace_info["mdrs_skipped"] = true
        end
        audit["wannierjl_rspace"] = rspace_info
    catch err
        audit["wannierjl_rspace"] = Dict("status" => "error", "reason" => sprint(showerror, err))
    end
    return audit
end

function _run_w90(exe::AbstractString, dir::AbstractString, seedname::AbstractString; run_pp::Bool=true)
    env = copy(ENV)
    get!(env, "I_MPI_FABRICS", "shm")
    mpi_n = tryparse(Int, get(ENV, "AW_W90_MPI_RANKS", ""))
    cd(dir) do
        if run_pp
            Base.run(pipeline(setenv(`$exe -pp $seedname`, env); stdout=devnull, stderr=devnull))
        end
        if !isnothing(mpi_n) && mpi_n > 1 && !isnothing(Sys.which("mpirun"))
            Base.run(pipeline(setenv(`mpirun -np $mpi_n $exe $seedname`, env); stdout=devnull, stderr=devnull))
        else
            Base.run(pipeline(setenv(`$exe $seedname`, env); stdout=devnull, stderr=devnull))
        end
    end
end

"""Build Wannier90-fair overlaps for SMV + MLWF:
  1) Apply a pure rigid origin shift along non-periodic vacuum axes (`mesh[a] == 1`) so
     slab/chain atoms sit near fractional 0.0 instead of 0.5 (avoids the Im ln(-1) branch
     cut on vacuum +/-b_z shells that otherwise blows up MLWF spread to >1000 Ang^2).
  2) Project each reciprocal overlap pair onto the physical Cauchy-Schwarz contraction ball
     ||M(k,b)||_2 <= 1 via polar-clipped SVD while preserving exact reciprocity M(k+b,-b)=M(k,b)',
     preventing non-orthogonal LCAO virtual bands (sigma > 1) from driving Omega_I < 0."""
function _fair_smv_overlaps(M::Array{ComplexF64,4}, ks, bvecs, shift_frac::Vector{Float64})
    nb, _, nbv, nk = size(M)
    M_fair = similar(M)
    done = falses(nbv, nk)
    max_raw_sv = 0.0
    n_clamped = 0
    for ik in 1:nk, ib in 1:nbv
        done[ib, ik] && continue
        jk = bvecs.kpb_k[ib, ik]
        g = bvecs.kpb_b[:, ib, ik]
        b_frac = ks[:, jk] .+ g .- ks[:, ik]
        ph = cis(2π * (b_frac[1] * shift_frac[1] + b_frac[2] * shift_frac[2] + b_frac[3] * shift_frac[3]))
        blk = ph .* @view(M[:, :, ib, ik])
        F = svd(blk)
        smax = isempty(F.S) ? 0.0 : F.S[1]
        smax > max_raw_sv && (max_raw_sv = smax)
        if smax > 1.0
            n_clamped += 1
            blk = F.U * Diagonal(min.(F.S, 1.0)) * F.Vt
        end
        M_fair[:, :, ib, ik] = blk
        done[ib, ik] = true
        for ib2 in 1:nbv
            if !done[ib2, jk] && bvecs.kpb_k[ib2, jk] == ik && bvecs.kpb_b[:, ib2, jk] == -g
                M_fair[:, :, ib2, jk] = Matrix(blk')
                done[ib2, jk] = true
                break
            end
        end
    end
    return M_fair, max_raw_sv, n_clamped
end

function export_and_crosscheck(out, d, data, U, mesh, cfg, opts;
                               win=nothing, A_init=nothing, A_init_source::String="U_optimized",
                               benchmark_external::Bool=false,
                               cli_benchmark_external::Union{Nothing,Bool}=nothing)
    audit = Dict{String,Any}()
    lattice = Wannier.Mat3(2π * inv(d.B)')
    recip = Wannier.Mat3(Float64.(d.B))
    ks = data.ks
    nb, nw, nk = size(U)
    is_spinful = hasproperty(d, :spinful) && Bool(d.spinful)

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
    pass_kw = Dict{Symbol,Any}(
        :num_wann => nw, :num_bands => nb, :unit_cell_cart => lattice,
        :atom_labels => labels, :atoms_frac => frac, :mp_grid => mesh, :kpoints => ks,
        :dis_num_iter => 0, :num_iter => 0, :write_hr => ".true.", :use_ws_distance => ".false.",
        :write_u_matrices => ".true.",
    )
    is_spinful && (pass_kw[:spinors] = ".true.")
    _quiet() do
        WannierIO.write_win(seed * ".win"; pass_kw...)
        WannierIO.write_eig(seed * ".eig", E)
        WannierIO.write_mmn(seed * ".mmn", M, bvecs.kpb_k, bvecs.kpb_b)
        WannierIO.write_amn(seed * ".amn", U)
    end
    audit["files"] = [basename(seed) * s for s in (".win", ".eig", ".mmn", ".amn")]
    # Native WannierIO.write_chk generation (postw90.x-ready without launching wannier90.x)
    try
        t_chk = time()
        chk, mv_chk = ChkExport.build_w90_chk(;
            lattice=Matrix{Float64}(lattice),
            recip_lattice=Matrix{Float64}(recip),
            kgrid=Int.(mesh),
            kpoints=Matrix{Float64}(ks),
            M_bloch=M,
            bvecs=bvecs,
            U_total=ComplexF64.(U),
        )
        chk_path = seed * ".chk"
        _quiet(() -> WannierIO.write_chk(chk_path, chk; binary=true))
        push!(audit["files"], basename(chk_path))
        audit["native_chk"] = Dict{String,Any}(
            "status" => "completed",
            "file" => basename(chk_path),
            "Omega_I" => mv_chk.Omega_I,
            "Omega_total" => sum(mv_chk.spreads),
            "have_disentangled" => chk.have_disentangled,
            "seconds" => time() - t_chk,
        )
    catch err
        audit["native_chk"] = Dict{String,Any}(
            "status" => "error",
            "reason" => sprint(showerror, err),
        )
    end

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
        run_wjl_ml = (cli_benchmark_external === false) ? false : (benchmark_external || Bool(get(opts, "run_wannierjl_max_localize", false)))
        wjl_info = Dict{String,Any}(
            "status" => "completed",
            "Omega_MV_initial" => before.Ω,
            "Omega_I" => before.ΩI,
            "centers_initial" => [collect(c) for c in before.r],
            "benchmark_external" => benchmark_external,
            "max_localize_skipped" => !run_wjl_ml,
        )
        if run_wjl_ml
            Uml = _quiet(() -> Wannier.max_localize(model; max_iter=get(opts, "wannierjl_max_iter", 200)))
            after = Wannier.omega(model, Uml)
            wjl_info["Omega_MV_max_localize"] = after.Ω
            wjl_info["centers_max_localize"] = [collect(c) for c in after.r]
        end
        run_wjl_dis = (cli_benchmark_external === false) ? false : Bool(get(opts, "run_wannierjl_disentangle", false))
        if run_wjl_dis && nb > nw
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
                wjl_m = _score_hr_in_dir(dir, "wannierjl_dis_hr.dat")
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
    # Native .chk is already generated via WannierIO.write_chk above; only launch wannier90.x
    # when external benchmark/crosscheck is explicitly requested (--benchmark-external or config).
    exe = get(ENV, "AW_WANNIER90", something(Sys.which("wannier90.x"), ""))
    run_w90_ext = (cli_benchmark_external === false) ? false :
        (benchmark_external || Bool(get(opts, "run_w90_crosscheck", false)) || Bool(get(opts, "run_w90_smv", false)))
    if isempty(exe)
        audit["wannier90"] = Dict("status" => "not_available", "reason" => "set AW_WANNIER90 or put wannier90.x on PATH (native aw.chk generated directly)")
        return audit
    end
    if !run_w90_ext
        audit["wannier90"] = Dict("status" => "skipped_native_chk", "reason" => "native WannierIO.write_chk generated aw.chk directly without launching wannier90.x; pass --benchmark-external to run wannier90.x comparison")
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
        metrics = _score_hr_in_dir(dir, "aw_hr.dat")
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
        # Optional fair Wannier90 SMV + MLWF benchmark baseline (opt-in via --benchmark-external or run_w90_smv = true)
        run_smv = (cli_benchmark_external === false) ? false : (benchmark_external || Bool(get(opts, "run_w90_smv", false)))
        w90_info["smv_baseline_skipped"] = !run_smv
        if run_smv
            smv_seed = joinpath(dir, "aw_smv")
            cp(seed * ".eig", smv_seed * ".eig"; force=true)
            # 1) Rigid vacuum-axis centering + Cauchy-Schwarz contraction clamp (sigma <= 1)
            shift_frac = Float64[mesh[a] == 1 ? (sum(@view(frac[a, :])) / size(frac, 2)) : 0.0 for a in 1:3]
            frac_smv = frac .- shift_frac
            M_smv, max_raw_sv, n_clamped = _fair_smv_overlaps(M, ks, bvecs, shift_frac)
            # 2) Shared neutral initial projections (same A_init used by AutoWannier before optimization)
            A_smv = isnothing(A_init) ? U : A_init
            init_src = isnothing(A_init) ? "U_optimized_fallback" : A_init_source
            _quiet() do
                WannierIO.write_mmn(smv_seed * ".mmn", M_smv, bvecs.kpb_k, bvecs.kpb_b)
                WannierIO.write_amn(smv_seed * ".amn", A_smv)
            end
            # 3) Exact, physically fair outer and frozen windows
            e_min_all = minimum(E)
            e_max_all = maximum(E)
            froz_lo, froz_hi = nothing, nothing
            froz_mode = "none"
            if !isnothing(win)
                n_below_hi = maximum(e -> count(<=(win[2]), e), data.E)
                if n_below_hi <= nw
                    # Standard SMV practice for metals & cross-gap semiconductors: freeze all states up to win[2]
                    froz_lo = min(Float64(win[1]), e_min_all - 0.1)
                    froz_hi = Float64(win[2])
                    froz_mode = "below_upper_target"
                else
                    froz_lo = Float64(win[1])
                    froz_hi = Float64(win[2])
                    froz_mode = "exact_target_window"
                end
            elseif haskey(cfg, "scdm_frozen_bounds")
                wlo = Float64(cfg["fermi_level"]) + Float64(cfg["scdm_frozen_bounds"][1])
                whi = Float64(cfg["fermi_level"]) + Float64(cfg["scdm_frozen_bounds"][2])
                n_below_hi = maximum(e -> count(<=(whi), e), data.E)
                froz_lo = n_below_hi <= nw ? min(wlo, e_min_all - 0.1) : wlo
                froz_hi = whi
                froz_mode = n_below_hi <= nw ? "below_upper_target" : "exact_scdm_bounds"
            elseif haskey(cfg, "target_local_ids")
                vals = [data.E[ik][ib] for ik in 1:nk for ib in cfg["target_local_ids"][ik]]
                cand_lo, cand_hi = minimum(vals) - 1e-4, maximum(vals) + 1e-4
                max_in = maximum(e -> count(x -> cand_lo <= x <= cand_hi, e), data.E)
                if max_in <= nw
                    froz_lo, froz_hi = cand_lo, cand_hi
                    froz_mode = "target_band_span"
                else
                    froz_mode = "skipped_exceeds_nw"
                end
            end
            # Safety guard: never write a frozen window containing > nw states at any k-point
            if !isnothing(froz_lo)
                max_froz_k = maximum(e -> count(x -> froz_lo <= x <= froz_hi, e), data.E)
                if max_froz_k > nw
                    froz_lo, froz_hi = nothing, nothing
                    froz_mode = "skipped_exceeds_nw"
                end
            end
            win_kw = Dict{Symbol,Any}(
                :num_wann => nw, :num_bands => nb, :unit_cell_cart => lattice,
                :atom_labels => labels, :atoms_frac => frac_smv, :mp_grid => mesh, :kpoints => ks,
                :dis_num_iter => get(opts, "w90_dis_num_iter", 1000),
                :num_iter => get(opts, "w90_num_iter", 1000),
                :dis_mix_ratio => 0.5,
                :dis_conv_tol => 1e-9,
                :conv_tol => 1e-9,
                :dis_win_min => e_min_all - 0.1,
                :dis_win_max => e_max_all + 0.1,
                :write_hr => ".true.", :use_ws_distance => ".false.",
            )
            is_spinful && (win_kw[:spinors] = ".true.")
            if !isnothing(froz_lo) && nb > nw
                win_kw[:dis_froz_min] = froz_lo
                win_kw[:dis_froz_max] = froz_hi
            end
            _quiet(() -> WannierIO.write_win(smv_seed * ".win"; win_kw...))
            t_smv = @elapsed _run_w90(exe, dir, "aw_smv")
            if isfile(smv_seed * "_hr.dat")
                smv_m = _score_hr_in_dir(dir, "aw_smv_hr.dat")
                smv_wout = read(smv_seed * ".wout", String)
                ms = match(r"Final Spread \(Ang\^2\)\s+Omega Total\s*=\s*([-\d.Ee+]+)", smv_wout)
                mi_s = match(r"Spreads \(Ang\^2\)\s+Omega I\s*=\s*([-\d.Ee+]+)", smv_wout)
                w90_info["smv_baseline"] = Dict(
                    "status" => "completed",
                    "seconds" => t_smv,
                    "init_source" => init_src,
                    "frozen_window_mode" => froz_mode,
                    "dis_froz_eV" => isnothing(froz_lo) ? nothing : [froz_lo, froz_hi],
                    "vacuum_shift_frac" => shift_frac,
                    "raw_mmn_max_sv" => max_raw_sv,
                    "mmn_blocks_clamped" => n_clamped,
                    "spinors" => is_spinful,
                    "target_rms_meV" => smv_m["target_rms_meV"],
                    "target_max_meV" => smv_m["target_max_meV"],
                    "ghosts" => something(smv_m["ghosts_total"], smv_m["excess_window_states"], smv_m["unmatched_inside_target_span"], 0),
                    "boundary_crossing_states" => get(smv_m, "boundary_crossing_states", 0),
                    "Omega_I" => isnothing(mi_s) ? nothing : parse(Float64, mi_s.captures[1]),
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
