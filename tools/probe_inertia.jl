# Tasks 26/27: single-k probes for the FP32 inertia failures and the empty validation spectrum.
#
#   julia --project=. tools/probe_inertia.jl inertia  <deeph_dir> kx,ky,kz s1,s2,... <expected_2N|-1> [fp64]
#   julia --project=. tools/probe_inertia.jl spectrum <deeph_dir> kx,ky,kz wlo,whi <ef> <nb> [fp64]
#
# inertia : 2N real-block inertia of H(k) - s S(k) with MKL Pardiso, variants
#           fp32 default | fp32 scaling+matching (iparm 11/13) | fp32 diag-scaled D A D | both | [fp64]
#           -> neg, pos, parity, perturbed pivots (iparm 14), time, memory (iparm 15-17).
# spectrum: the five checks of task 27 at one validation k: E_F, states in the window (inertia),
#           shift-invert centre, converged pairs returned by the FP32-IR solver (several centres),
#           how many survive the window filter; optional FP64 shift-invert.
include(joinpath(@__DIR__, "..", "workflow", "fewband.jl"))     # defines everything; main() not run
using Pardiso, SparseArrays, LinearAlgebra, Statistics

function block2n(a::SparseMatrixCSC, ::Type{T}) where {T}
    r = SparseMatrixCSC{T,Int}(a.m, a.n, copy(a.colptr), copy(a.rowval), T.(real.(a.nzval)))
    im_a = SparseMatrixCSC{T,Int}(a.m, a.n, copy(a.colptr), copy(a.rowval), T.(imag.(a.nzval)))
    r = SparseMatrixCSC{T,Int}(T(0.5) .* (r + transpose(r)))
    im_a = SparseMatrixCSC{T,Int}(T(0.5) .* (im_a - transpose(im_a)))
    return SparseMatrixCSC{T,Int}([r -im_a; im_a r])
end

function inertia2n(a; fp32=true, scale_match=false, diagscale=false)
    T = fp32 ? Float32 : Float64
    m = block2n(a, T)
    if diagscale
        dg = abs.(Vector{T}(diag(m)))
        fl = max(T(1e-3) * T(median(dg)), eps(T))
        dd = T(1) ./ sqrt.(max.(dg, fl))
        m = SparseMatrixCSC{T,Int}(Diagonal(dd) * m * Diagonal(dd))        # congruence: inertia unchanged
    end
    ps = MKLPardisoSolver()
    set_matrixtype!(ps, Pardiso.REAL_SYM_INDEF)
    pardisoinit(ps)
    fix_iparm!(ps, :N)
    set_iparm!(ps, 2, _pardiso_iparm2_default())
    set_iparm!(ps, 8, 0)
    fp32 && set_iparm!(ps, 28, 1)
    if scale_match
        set_iparm!(ps, 11, 1)
        set_iparm!(ps, 13, 1)
    end
    Au = get_matrix(ps, m, :N)
    b0 = zeros(T, size(m, 1))
    t = @elapsed begin
        set_phase!(ps, Pardiso.ANALYSIS_NUM_FACT)
        pardiso(ps, Au, b0)
    end
    res = (neg=Int(get_iparm(ps, 23)), pos=Int(get_iparm(ps, 22)), npert=Int(get_iparm(ps, 14)), t=round(t; digits=1),
           memGB=round(max(Int(get_iparm(ps, 15)), Int(get_iparm(ps, 16)) + Int(get_iparm(ps, 17))) / 1024^2; digits=2))
    set_phase!(ps, Pardiso.RELEASE_ALL)
    pardiso(ps)
    m = nothing; Au = nothing; GC.gc()
    return res
end

mode, pre = ARGS[1], ARGS[2]
k = parse.(Float64, split(ARGS[3], ","))
t_load = @elapsed d = solver_inputs(pre)
H = job.bloch_sparse(d.H, k)
S = job.bloch_sparse(d.S, k)
println("loaded n_ao=$(d.n) in $(round(t_load; digits=1)) s; info E_F=$(d.fermi_energy_eV); k=$k; nnz(H)=$(nnz(H))")
flush(stdout)

if mode == "inertia"
    shifts = parse.(Float64, split(ARGS[4], ","))
    expected = parse(Int, ARGS[5])
    do64 = length(ARGS) >= 6 && ARGS[6] == "fp64"
    variants = [("fp32_default", (fp32=true,)), ("fp32_scale_match", (fp32=true, scale_match=true)),
                ("fp32_diagscale", (fp32=true, diagscale=true)), ("fp32_diag+scale_match", (fp32=true, diagscale=true, scale_match=true))]
    do64 && push!(variants, ("fp64_default", (fp32=false,)))
    for s in shifts
        A = H - s * S
        for (name, kw) in variants
            r = try
                inertia2n(A; kw...)
            catch err
                (neg=-1, pos=-1, npert=-1, t=NaN, memGB=NaN, err=sprint(showerror, err))
            end
            ok = r.neg >= 0 && iseven(r.neg) && r.neg + r.pos == 2 * d.n
            println("shift=$s  $(rpad(name, 22)) neg=$(r.neg) pos=$(r.pos) parity_ok=$ok",
                    expected >= 0 ? " correct=$(r.neg == expected)" : "", " perturbed_pivots=$(r.npert) t=$(r.t)s mem=$(r.memGB)GB")
            flush(stdout)
        end
    end
elseif mode == "spectrum"
    wlo, whi = parse.(Float64, split(ARGS[4], ","))
    ef = parse(Float64, ARGS[5]); nb = parse(Int, ARGS[6])
    do64 = "fp64" in ARGS[7:end]
    println("1) E_F given=$ef  info.json=$(d.fermi_energy_eV)")
    for (name, kw) in (("fp32_default", (fp32=true,)), ("fp32_scale_match", (fp32=true, scale_match=true)))
        lo = try inertia2n(H - (wlo - 1e-4) * S; kw...) catch err; (neg=-1, pos=-1, npert=-1) end
        hi = try inertia2n(H - (whi + 1e-4) * S; kw...) catch err; (neg=-1, pos=-1, npert=-1) end
        println("2) states in window via $name: ", (hi.neg - lo.neg) / 2, "  (neg lo=$(lo.neg) hi=$(hi.neg), perturbed=$(lo.npert),$(hi.npert))")
    end
    mid = 0.5 * (wlo + whi)
    centres = (("window centre (code)", mid), ("E_F", ef), ("above window +0.05", whi + 0.05), ("below window -0.05", wlo - 0.05))
    "centre_only" in ARGS && (centres = centres[1:1])          # validates the StallRetry fix at the failing centre
    for (lab, c) in centres
        println("3) shift-invert centre = $c  [$lab]")
        t = @elapsed out = try
            job.near_fermi_mixed_precision(H, S, c, nb; mode=:fp32_ir_gmres, eig_tol=1e-8, allow_fallback=false)
        catch err
            (Float64[], nothing, Dict("error" => sprint(showerror, err)))
        end
        e = out[1]; info = out[3]
        println("4)   returned $(length(e)) pairs in $(round(t; digits=1)) s; info=", first(string(info), 400))
        haskey(info, "stall_retry") && println("4b)  stall retry: ", info["stall_retry"], "  sigma_eff=", get(info, "sigma_eff", NaN))
        println("5)   in window [$wlo,$whi]: $(count(x -> wlo <= x <= whi, e))", isempty(e) ? "" : "  range=($(round(first(e); digits=4)), $(round(last(e); digits=4)))")
        flush(stdout)
    end
    if do64
        t = @elapsed out = try job.near_fermi(H, S, mid, nb; dense=false) catch err; (Float64[], sprint(showerror, err)) end
        e = out[1]
        println("FP64 shift-invert at window centre: $(length(e)) pairs, $(count(x -> wlo <= x <= whi, e)) in window, $(round(t; digits=1)) s")
    end
end
