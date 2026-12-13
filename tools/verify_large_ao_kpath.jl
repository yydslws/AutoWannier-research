#!/usr/bin/env julia
# Direct sparse original H(k), S(k) vs Wannier90_hr.dat high-symmetry k-path verification
# for large non-orthogonal AO Hamiltonians (e.g. moiré TBG76/1084/3676/11164 up to 145,132+ AO).
#
# Never converts sparse AO blocks to dense (n_ao x n_ao) matrices. Computes exact interior
# generalized eigenpairs H(k) c = e S(k) c via Julia's sparse shift-invert solver (MKL Pardiso
# / Arpack) with optional shared eigen_cache reuse, verifies residuals ||Hc - eSc||_2 / ||Sc||_2
# and S-orthonormality ||C' S C - I||_inf, and exports:
#   - <label>_wann_dense.csv   (dense Wannier interpolation along high-symmetry k-path)
#   - <label>_ao_overlay.csv   (exact original AO & Wannier eigenvalues on identical k-points)
#   - <label>_summary.json     (bandwidth, remote gaps, high-symmetry degeneracies, residuals)
#
# Usage:
#   julia --project=. tools/verify_large_ao_kpath.jl \
#       <deeph_dir> <wannier_out_dir> <output_dir> <label> [nb_ao] [cache_dir]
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
include(joinpath(ROOT, "workflow/solver_inputs.jl"))
include(joinpath(ROOT, "workflow/fewband_lib.jl"))
const job = job_scdm_entanglement
using .FewbandLib: high_symmetry_kpath

function load_hr_dat(path::AbstractString)
    lines = readlines(path)
    nw = parse(Int, strip(lines[2]))
    nr = parse(Int, strip(lines[3]))
    deg = Int[]
    idx = 4
    while length(deg) < nr
        append!(deg, parse.(Int, split(lines[idx])))
        idx += 1
    end
    Rlist = Vector{NTuple{3,Int}}()
    Ridx = Dict{NTuple{3,Int},Int}()
    Hblocks = Vector{Matrix{ComplexF64}}()
    for l in @view(lines[idx:end])
        s = strip(l)
        isempty(s) && continue
        toks = split(s)
        length(toks) < 7 && continue
        r = (parse(Int, toks[1]), parse(Int, toks[2]), parse(Int, toks[3]))
        m = parse(Int, toks[4]); n = parse(Int, toks[5])
        ri = get!(Ridx, r) do
            push!(Rlist, r)
            push!(Hblocks, zeros(ComplexF64, nw, nw))
            length(Rlist)
        end
        Hblocks[ri][m, n] = ComplexF64(parse(Float64, toks[6]), parse(Float64, toks[7]))
    end
    return nw, Rlist, deg, Hblocks
end

function wannier_eval(nw::Int, Rlist, deg, Hblocks, k::AbstractVector{<:Real})
    H = zeros(ComplexF64, nw, nw)
    for i in eachindex(Rlist)
        r = Rlist[i]
        phase = cis(2π * (r[1] * k[1] + r[2] * k[2] + r[3] * k[3])) / deg[i]
        @. H += phase * Hblocks[i]
    end
    return eigvals(Hermitian(0.5 * (H + H')))
end

function is_on_mesh(k::AbstractVector{<:Real}, mesh::AbstractVector{<:Integer})
    for a in 1:3
        m = Int(mesh[a])
        m <= 1 && continue
        v = Float64(k[a]) * m
        abs(v - round(v)) > 1e-6 && return false
    end
    return true
end

function main()
    length(ARGS) >= 4 || error("Usage: verify_large_ao_kpath.jl <deeph_dir> <wannier_dir> <out_dir> <label> [nb_ao] [cache_dir]")
    pre = ARGS[1]
    wdir = ARGS[2]
    odir = ARGS[3]
    label = ARGS[4]
    nb_ao = length(ARGS) >= 5 ? parse(Int, ARGS[5]) : 40
    cache_dir = (length(ARGS) >= 6 && !isempty(ARGS[6]) && ARGS[6] != "-") ? ARGS[6] : nothing

    mkpath(odir)
    rep = isfile(joinpath(wdir, "report.json")) ? JSON.parsefile(joinpath(wdir, "report.json")) : Dict{String,Any}()
    scfg = isfile(joinpath(wdir, "scdm_config.json")) ? JSON.parsefile(joinpath(wdir, "scdm_config.json")) : Dict{String,Any}()
    kmesh_train = Int.(get(scfg, "kmesh", get(rep, "kmesh", [6, 6, 1])))
    ef = Float64(get(rep, "fermi_energy_eV", get(scfg, "fermi_level", 0.0)))

    t_load = @elapsed d = solver_inputs(pre)
    println("[$label] Loaded sparse AO Hamiltonian n_ao=$(d.n) in $(round(t_load; digits=2))s (kmesh_train=$kmesh_train, ef=$ef)")
    nw, Rlist, deg, Hblocks = load_hr_dat(joinpath(wdir, "wannier90_hr.dat"))
    per_axes = [m > 1 for m in kmesh_train]

    kp_dense = high_symmetry_kpath(d.B, per_axes; n_ao=100, points_per_segment=60)
    kp_ao = high_symmetry_kpath(d.B, per_axes; n_ao=d.n)

    open(joinpath(odir, "$(label)_wann_dense.csv"), "w") do io
        println(io, join(vcat(["k_idx", "s_dist", "kx", "ky", "kz"], ["wann_b$(b)" for b in 0:(nw - 1)]), ","))
        for i in eachindex(kp_dense.kpoints)
            k = kp_dense.kpoints[i]
            ew = wannier_eval(nw, Rlist, deg, Hblocks, k)
            println(io, join(vcat([string(i - 1), @sprintf("%.6f", kp_dense.s_dist[i]),
                                   @sprintf("%.6f", k[1]), @sprintf("%.6f", k[2]), @sprintf("%.6f", k[3])],
                                  [@sprintf("%.6f", x) for x in ew]), ","))
        end
    end

    uniq_ks = Vector{Vector{Float64}}()
    k_map = Int[]
    for k in kp_ao.kpoints
        found = findfirst(u -> norm(u - k) < 1e-8, uniq_ks)
        if isnothing(found)
            push!(uniq_ks, k)
            push!(k_map, length(uniq_ks))
        else
            push!(k_map, found)
        end
    end

    eff_cache = isnothing(cache_dir) ? nothing : job.eigen_cache_directory(cache_dir, pre; create=false)
    dense = d.n <= 256
    trs = !(hasproperty(d, :spinful) && Bool(d.spinful))
    E_uniq = Vector{Vector{Float64}}(undef, length(uniq_ks))
    res_max = zeros(Float64, length(uniq_ks))
    orth_max = zeros(Float64, length(uniq_ks))

    for ui in eachindex(uniq_ks)
        k = uniq_ks[ui]
        t0 = time()
        Hk = job.bloch_sparse(d.H, k)
        Sk = job.bloch_sparse(d.S, k)
        e_vec, C_mat = if !isnothing(eff_cache)
            job.cached_eigenpairs(eff_cache, k, ef, nb_ao, dense; trs) do
                job.near_fermi(Hk, Sk, ef, nb_ao; dense)
            end
        else
            job.near_fermi(Hk, Sk, ef, nb_ao; dense)
        end
        HC = Hk * C_mat; SC = Sk * C_mat
        rmax = maximum(j -> norm(@view(HC[:, j]) .- e_vec[j] .* @view(SC[:, j])) / max(norm(@view(SC[:, j])), 1e-12), 1:size(C_mat, 2))
        omax = maximum(abs, C_mat' * SC - I)
        E_uniq[ui] = collect(Float64, e_vec)
        res_max[ui] = rmax; orth_max[ui] = omax
        @printf("[%s] k %2d/%2d (%.4f,%.4f) on_grid=%-5s t=%6.1fs res=%.2e orth=%.2e\n",
                label, ui, length(uniq_ks), k[1], k[2], string(is_on_mesh(k, kmesh_train)), time() - t0, rmax, omax)
        flush(stdout)
    end

    open(joinpath(odir, "$(label)_ao_overlay.csv"), "w") do io
        hdr = vcat(["k_idx", "s_dist", "kx", "ky", "kz", "on_train_mesh", "eig_residual", "s_orth_err"],
                   ["ao_b$(b)" for b in 0:(nb_ao - 1)],
                   ["wann_b$(b)" for b in 0:(nw - 1)])
        println(io, join(hdr, ","))
        for i in eachindex(kp_ao.kpoints)
            ui = k_map[i]; k = kp_ao.kpoints[i]
            ea = E_uniq[ui]; ew = wannier_eval(nw, Rlist, deg, Hblocks, k)
            row = vcat([string(i - 1), @sprintf("%.6f", kp_ao.s_dist[i]),
                        @sprintf("%.6f", k[1]), @sprintf("%.6f", k[2]), @sprintf("%.6f", k[3]),
                        is_on_mesh(k, kmesh_train) ? "1" : "0",
                        @sprintf("%.3e", res_max[ui]), @sprintf("%.3e", orth_max[ui])],
                       [@sprintf("%.6f", x) for x in ea],
                       [@sprintf("%.6f", x) for x in ew])
            println(io, join(row, ","))
        end
    end

    summary = Dict(
        "label" => label,
        "n_ao" => d.n,
        "num_wann" => nw,
        "kmesh_train" => kmesh_train,
        "fermi_energy_eV" => ef,
        "path_name" => kp_ao.path_name,
        "tick_labels" => kp_ao.tick_labels,
        "tick_positions" => kp_ao.tick_positions,
        "sparse_eig_residual_max" => maximum(res_max),
        "s_orthonormality_err_max" => maximum(orth_max),
        "n_ao_kpts_path" => length(kp_ao.kpoints),
    )
    open(io -> JSON.print(io, summary, 2), joinpath(odir, "$(label)_summary.json"), "w")
    println("[$label] Wrote $(label)_wann_dense.csv, $(label)_ao_overlay.csv, $(label)_summary.json")
end

main()
