# Downstream-physics check: the same observable from the Wannier model and directly from the AO
# Hamiltonian (DFT reference within the AO basis).
#
#   julia --project=. tools/downstream_check.jl berry2d OUT_DIR AO_DIR [N]        (2D, nonmagnetic)
#   julia --project=. tools/downstream_check.jl metal   OUT_DIR AO_DIR [N] [up|dn]
#
# berry2d: Berry curvature of the occupied bands contained in the model.
#   AO reference  - Fukui-Hatsugai-Suzuki lattice method with EXACT finite-b PAO overlaps
#                   (kmesh.exact_pao_blocks); needs the OpenMX input next to AO_DIR. No Wannier input.
#   Wannier model - Wang-Yates-Souza-Vanderbilt (PRB 74, 195118) interpolation from wannier90_tb.dat
#                   (H(R) and position matrix A(R)), i.e. what WannierBerri computes from the same file.
#   Reports Omega_z at K, K', valley Chern numbers and the relative L2 difference on the N x N grid.
# metal: density of states at Ef and Drude plasma frequency (Gaussian 50 meV) on an N^3 grid; AO band
#   velocities from Hellmann-Feynman for H C = S C E, Wannier velocities from dH/dk.
const AW_ROOT = get(ENV, "AW_ROOT", normpath(joinpath(@__DIR__, "..")))
include(joinpath(AW_ROOT, "workflow", "fewband.jl"))
using LinearAlgebra, JSON, Printf

# ---------------- Wannier tb.dat ----------------
function read_tb(path)
    L = readlines(path)
    lat = hcat([parse.(Float64, split(L[i])) for i in 2:4]...)       # columns = lattice vectors (Angstrom)
    nw = parse(Int, strip(L[5])); nr = parse(Int, strip(L[6]))
    i = 7; deg = Int[]
    while length(deg) < nr
        append!(deg, parse.(Int, split(L[i]))); i += 1
    end
    R = zeros(Int, 3, nr); H = zeros(ComplexF64, nw, nw, nr); A = zeros(ComplexF64, nw, nw, 3, nr)
    for r in 1:nr
        while isempty(strip(L[i])); i += 1; end
        R[:, r] = parse.(Int, split(L[i])); i += 1
        for _ in 1:nw^2
            p = split(L[i]); i += 1
            H[parse(Int, p[1]), parse(Int, p[2]), r] = complex(parse(Float64, p[3]), parse(Float64, p[4]))
        end
    end
    for r in 1:nr
        while isempty(strip(L[i])); i += 1; end
        i += 1
        for _ in 1:nw^2
            p = split(L[i]); i += 1
            m, n = parse(Int, p[1]), parse(Int, p[2]); v = parse.(Float64, p[3:8])
            for a in 1:3
                A[m, n, a, r] = complex(v[2a-1], v[2a])
            end
        end
    end
    return (; lat, nw, R, deg, H, A, Rc=lat * R)
end

herm(X) = 0.5 .* (X .+ X')

"""Tight-binding approximation of the same model: keep only the Wannier centres (diagonal of A(R=0))."""
function tb_centres_only(tb)
    A = zeros(ComplexF64, size(tb.A))
    r0 = findfirst(r -> tb.R[:, r] == [0, 0, 0], 1:size(tb.R, 2))
    for m in 1:tb.nw, a in 1:3
        A[m, m, a, r0] = real(tb.A[m, m, a, r0])
    end
    return merge(tb, (; A))
end

function wann_kernel(tb, k)
    ph = cis.(2π .* (tb.R' * k)) ./ tb.deg
    Hk = herm(sum(ph[r] .* @view(tb.H[:, :, r]) for r in eachindex(ph)))
    dH = [herm(sum((im * tb.Rc[a, r] * ph[r]) .* @view(tb.H[:, :, r]) for r in eachindex(ph))) for a in 1:3]
    Ak = [herm(sum(ph[r] .* @view(tb.A[:, :, a, r]) for r in eachindex(ph))) for a in 1:3]
    # Omega_bar_xy = sum_R e^{ikR} i (R_x A_y(R) - R_y A_x(R))
    Ob = sum((im * ph[r]) .* (tb.Rc[1, r] .* @view(tb.A[:, :, 2, r]) .- tb.Rc[2, r] .* @view(tb.A[:, :, 1, r])) for r in eachindex(ph))
    return Hk, dH, Ak, herm(Ob)
end

"""WYSV eq. (32): Omega_xy of the n_occ lowest model bands (T = 0)."""
function wann_berry_xy(tb, k, n_occ)
    Hk, dH, Ak, Ob = wann_kernel(tb, k)
    F = eigen(Hermitian(Hk)); E = F.values; U = F.vectors
    f = [n <= n_occ ? 1.0 : 0.0 for n in eachindex(E)]
    dHH = [U' * X * U for X in dH]; AH = [U' * X * U for X in Ak]; ObH = U' * Ob * U
    nwm = length(E)
    D = [zeros(ComplexF64, nwm, nwm) for _ in 1:2]
    for a in 1:2, n in 1:nwm, m in 1:nwm
        n == m && continue
        abs(E[m] - E[n]) > 1e-9 && (D[a][n, m] = dHH[a][n, m] / (E[m] - E[n]))
    end
    Om = sum(f[n] * real(ObH[n, n]) for n in 1:nwm)
    for n in 1:nwm, m in 1:nwm
        df = f[m] - f[n]
        df == 0 && continue
        Om += real(df * (D[1][n, m] * AH[2][m, n] - D[2][n, m] * AH[1][m, n]))
        Om += real(im * df * D[1][n, m] * D[2][m, n])
    end
    return Om, E
end

# ---------------- AO side ----------------
bloch(blocks, k) = sum(cis(2π * dot(k, R)) * Matrix(v) for (R, v) in blocks)
function ao_eig(d, k)
    Hk = Hermitian(herm(bloch(d.H, k))); Sk = Hermitian(herm(bloch(d.S, k)))
    F = eigen(Hk, Sk)
    return F.values, F.vectors
end

function berry2d(out, pre, N)
    tb = read_tb(joinpath(out, "wannier90_tb.dat"))
    rep = JSON.parsefile(joinpath(out, "report.json"))
    d = solver_inputs(pre)
    ef = Float64(rep["fermi_energy_eV"])
    B = d.B
    ox = _openmx_input_for(pre); isnothing(ox) && error("OpenMX input not found next to $pre (needed for exact overlaps)")
    b1 = B[:, 1] ./ N; b2 = B[:, 2] ./ N
    I = kmesh.exact_pao_blocks(pre, ox, [b1, b2]; cache_dir=joinpath(out, "exact_pao_check"))
    # model occupied count, AO occupied subset = the top n_occ_model occupied AO bands
    _, E0w = wann_berry_xy(tb, [0.13, 0.27, 0.0], 0)
    n_occ_w = count(<(ef), E0w)
    ks = [[(i - 1) / N, (j - 1) / N, 0.0] for i in 1:N, j in 1:N]
    Cs = Matrix{Matrix{ComplexF64}}(undef, N, N)
    for i in 1:N, j in 1:N
        E, C = ao_eig(d, ks[i, j])
        nocc = count(<(ef), E)
        Cs[i, j] = C[:, (nocc - n_occ_w + 1):nocc]
    end
    function link(i, j, q)            # det M(k, k + b_q) over the occupied subset (unwrapped k + b)
        kf = ks[i, j] .+ (q == 1 ? [1 / N, 0, 0] : [0, 1 / N, 0])
        O = sum(cis(2π * dot(kf, R)) .* blk for (R, blk) in I[q])
        i2, j2 = q == 1 ? (mod1(i + 1, N), j) : (i, mod1(j + 1, N))
        z = det(Cs[i, j]' * O * Cs[i2, j2])
        return z / abs(z)
    end
    area = norm(cross(b1, b2))
    tbc = tb_centres_only(tb)
    Om_ao = zeros(N, N); Om_w = zeros(N, N); Om_c = zeros(N, N)
    Threads.@threads :static for idx in 1:N^2
        i = (idx - 1) % N + 1; j = (idx - 1) ÷ N + 1
        loop = link(i, j, 1) * link(mod1(i + 1, N), j, 2) * conj(link(i, mod1(j + 1, N), 1)) * conj(link(i, j, 2))
        Om_ao[i, j] = -angle(loop) / area                       # Berry phase of the plaquette / area
        kc = ks[i, j] .+ [0.5 / N, 0.5 / N, 0.0]               # plaquette centre for the Wannier formula
        Om_w[i, j], = wann_berry_xy(tb, kc, n_occ_w)
        Om_c[i, j], = wann_berry_xy(tbc, kc, n_occ_w)
    end
    # valley integrals: plaquettes nearer K = (1/3,1/3) or (2/3,2/3)... use the two K-type corners of the cell
    Kc = [B * [1/3, 1/3, 0], B * [2/3, 2/3, 0]]
    function valley(Om)
        s = zeros(2)
        for i in 1:N, j in 1:N
            kc = B * (ks[i, j] .+ [0.5 / N, 0.5 / N, 0.0])
            dmin = [minimum(norm(kc - K - B * [g1, g2, 0]) for g1 in -1:1, g2 in -1:1) for K in Kc]
            s[argmin(dmin)] += Om[i, j] * area / (2π)
        end
        return s
    end
    vA = valley(Om_ao); vW = valley(Om_w); vC = valley(Om_c)
    kidx(f) = (round(Int, f[1] * N - 0.5) + 1, round(Int, f[2] * N - 0.5) + 1)
    iK = kidx([1/3, 1/3]); iKp = kidx([2/3, 2/3])
    rel = norm(Om_w - Om_ao) / norm(Om_ao)
    res = Dict("observable" => "berry_curvature_2d", "N" => N, "n_occ_model" => n_occ_w,
               "overlap_mode_of_model" => get(rep, "overlap_mode", "midpoint"), "position_operator" => get(rep, "position_operator", nothing),
               "Omega_K_A2" => Dict("ao" => Om_ao[iK...], "wannier" => Om_w[iK...], "wannier_centres_only" => Om_c[iK...]),
               "Omega_Kprime_A2" => Dict("ao" => Om_ao[iKp...], "wannier" => Om_w[iKp...], "wannier_centres_only" => Om_c[iKp...]),
               "valley_chern" => Dict("ao" => vA, "wannier" => vW, "wannier_centres_only" => vC),
               "relative_L2_difference_centres_only" => norm(Om_c - Om_ao) / norm(Om_ao),
               "total_chern" => Dict("ao" => sum(Om_ao) * area / 2π, "wannier" => sum(Om_w) * area / 2π),
               "relative_L2_difference" => rel)
    return res
end

function metal(out, pre, N, ch)
    tb = read_tb(joinpath(out, "wannier90_tb.dat"))
    rep = JSON.parsefile(joinpath(out, "report.json"))
    d = solver_inputs(pre)
    sp, _ = detect_spin_mode(d); sp == "collinear" && (d = channel_inputs(d, ch))
    ef = Float64(rep["fermi_energy_eV"]); sig = 0.05
    lat = 2π * inv(d.B)'; vol = abs(det(lat))
    per = [ax for ax in 1:3 if get(rep, "input_validation", Dict("periodic_axes" => [true, true, true]))["periodic_axes"][ax]]
    grid = vec([[(i - 0.5) / N, (j - 0.5) / N, (l - 0.5) / N] .* [ax in per ? 1 : 0 for ax in 1:3]
                for i in 1:N, j in 1:N, l in 1:N])
    grid = unique(grid)
    g(x) = exp(-(x / sig)^2 / 2) / (sig * sqrt(2π))
    accA = zeros(Threads.nthreads(), 2); accW = zeros(Threads.nthreads(), 2)
    Rao = collect(keys(d.H)); Rc = [lat * R for R in Rao]
    Threads.@threads :static for k in grid
        t = Threads.threadid()
        # AO: H C = S C E, v_n = C_n' (dH - E_n dS) C_n
        Hk = Hermitian(herm(bloch(d.H, k))); Sk = Hermitian(herm(bloch(d.S, k)))
        F = eigen(Hk, Sk)
        dH = [sum((im * Rc[r][a] * cis(2π * dot(k, Rao[r]))) .* Matrix(d.H[Rao[r]]) for r in eachindex(Rao)) for a in 1:3]
        dS = [sum((im * Rc[r][a] * cis(2π * dot(k, Rao[r]))) .* Matrix(d.S[Rao[r]]) for r in eachindex(Rao) if haskey(d.S, Rao[r])) for a in 1:3]
        for (n, e) in enumerate(F.values)
            abs(e - ef) > 6sig && continue
            c = @view F.vectors[:, n]
            v2 = sum(abs2(real(c' * (herm(dH[a]) - e .* herm(dS[a])) * c)) for a in 1:3)
            accA[t, 1] += g(e - ef); accA[t, 2] += g(e - ef) * v2
        end
        Hw, dHw, _, _ = wann_kernel(tb, k)
        Fw = eigen(Hermitian(Hw))
        for (n, e) in enumerate(Fw.values)
            abs(e - ef) > 6sig && continue
            u = @view Fw.vectors[:, n]
            v2 = sum(abs2(real(u' * dHw[a] * u)) for a in 1:3)
            accW[t, 1] += g(e - ef); accW[t, 2] += g(e - ef) * v2
        end
    end
    nk = length(grid)
    dosA = sum(accA[:, 1]) / nk; dosW = sum(accW[:, 1]) / nk          # states / eV / cell (one spin channel)
    # hbar*omega_p (eV) = sqrt( e^2/(eps0 V) * sum v^2 delta / 3 ), v in eV*Angstrom (hbar = 1)
    wpA = sqrt(180.95128169876497 / (4π) * 4π * sum(accA[:, 2]) / nk / vol / 3)
    wpW = sqrt(180.95128169876497 / (4π) * 4π * sum(accW[:, 2]) / nk / vol / 3)
    return Dict("observable" => "metal_fermi_surface", "N" => N, "spin_channel" => ch, "sigma_eV" => sig,
                "overlap_mode_of_model" => get(rep, "overlap_mode", "midpoint"),
                "dos_Ef_per_eV_cell" => Dict("ao" => dosA, "wannier" => dosW, "rel_diff" => (dosW - dosA) / dosA),
                "hbar_omega_p_eV" => Dict("ao" => wpA, "wannier" => wpW, "rel_diff" => (wpW - wpA) / wpA))
end

mode = ARGS[1]; out = ARGS[2]; pre = ARGS[3]
res = mode == "berry2d" ? berry2d(out, pre, parse(Int, get(ARGS, 4, "60"))) :
      metal(out, pre, parse(Int, get(ARGS, 4, "20")), get(ARGS, 5, "up"))
println(JSON.json(res))
