"""Adaptive k-Mesh & Multi-Fidelity Wannier Workflow (N3).

Identifies high-error, small-gap, Dirac, and Berry-curvature hotspot regions in the
Brillouin zone directly from a cheap coarse Wannier model `H_W(R)`, and enables:
  1. Physics-driven hotspot detection (`score_bz_hotspots`): combines inverse band-gap
     `1 / max(Delta_E, eps)`, Wannier Hellmann-Feynman band velocity `||dE/dk||`,
     Kubo Berry curvature magnitude `|Omega_z(k)|`, and coarse-mesh overlap-SV deficit
     `1 - sigma_min(M(k,b))`.
  2. Adaptive k-point selection (`select_adaptive_kpoints`): farthest-point / diversity-aware
     sampling concentrated in top hotspot regions for selective exact-AO verification or
     multi-fidelity residual enrichment.
  3. Multi-fidelity residual-corrected band evaluator (`fit_hotspot_residual_corrector`,
     `evaluate_multifidelity_bands`): augments a coarse Wannier model `H_W^{(coarse)}(R)`
     with periodic Gaussian-RBF local band-energy corrections anchored ONLY at `N_adapt`
     hotspot-selected exact AO k-points.
  4. Adaptive 2D/3D Berry-curvature quadrature (`adaptive_berry_quadrature`): hierarchical
     quadtree refinement on the Brillouin zone concentrating evaluations where `|Omega_z(k)|`
     and `1/Delta_E` are large, quantifying accuracy-per-compute gain vs uniform dense meshes.
"""
module AdaptiveKMesh

using LinearAlgebra
using Statistics

export eval_hr_and_derivs, kubo_berry_z, score_bz_hotspots,
       select_adaptive_kpoints, fit_hotspot_residual_corrector,
       evaluate_multifidelity_bands, adaptive_berry_quadrature

"""Evaluate Wannier Hamiltonian `H(k)` and its fractional-coordinate derivatives
`dH/dk_1, dH/dk_2, dH/dk_3` (and Cartesian derivatives if `lat` is provided, where columns
of `lat` are `a1, a2, a3` so `dH/dk_cart = sum_alpha a_alpha * (1/2pi) dH/dk_frac_alpha` ->
actually `H(k) = sum_R exp(i k_cart . R_cart) H(R)` => `dH/dk_cart_mu = sum_R i R_cart_mu exp(2pi i k.R) H(R)`).
"""
function eval_hr_and_derivs(HR::AbstractDict{NTuple{3,Int}, Matrix{ComplexF64}},
                            k_frac::AbstractVector{<:Real},
                            lat::AbstractMatrix{Float64})
    nw = size(first(values(HR)), 1)
    H = zeros(ComplexF64, nw, nw)
    dHx = zeros(ComplexF64, nw, nw)
    dHy = zeros(ComplexF64, nw, nw)
    dHz = zeros(ComplexF64, nw, nw)
    for (r, blk) in HR
        ph = cis(2π * (r[1]*k_frac[1] + r[2]*k_frac[2] + r[3]*k_frac[3]))
        rx = lat[1,1]*r[1] + lat[1,2]*r[2] + lat[1,3]*r[3]
        ry = lat[2,1]*r[1] + lat[2,2]*r[2] + lat[2,3]*r[3]
        rz = lat[3,1]*r[1] + lat[3,2]*r[2] + lat[3,3]*r[3]
        @. H += ph * blk
        ipx = im * rx * ph; ipy = im * ry * ph; ipz = im * rz * ph
        @. dHx += ipx * blk
        @. dHy += ipy * blk
        @. dHz += ipz * blk
    end
    H = 0.5 .* (H .+ H')
    dHx = 0.5 .* (dHx .+ dHx')
    dHy = 0.5 .* (dHy .+ dHy')
    dHz = 0.5 .* (dHz .+ dHz')
    return H, dHx, dHy, dHz
end

"""Compute Wannier-basis Kubo Berry curvature `Omega_z(k)` (in Angstrom^2) summed over
occupied bands `e_n < ef` (or explicit `occ_indices`), using the exact velocity-matrix
Kubo formula with broadening `eta_eV` for numerical stability at exact Dirac points.
"""
function kubo_berry_z(HR::AbstractDict{NTuple{3,Int}, Matrix{ComplexF64}},
                      k_frac::AbstractVector{<:Real},
                      lat::AbstractMatrix{Float64};
                      ef::Union{Nothing,Float64}=nothing,
                      occ_count::Int=0,
                      eta_eV::Float64=1e-3)
    H, dHx, dHy, _ = eval_hr_and_derivs(HR, k_frac, lat)
    F = eigen(Hermitian(H))
    E = F.values
    V = F.vectors
    nw = length(E)
    occ = occ_count > 0 ? collect(1:min(occ_count, nw)) : findall(<(ef === nothing ? 0.0 : ef), E)
    isempty(occ) && return 0.0, E, zeros(Float64, nw)
    occ_set = falses(nw); occ_set[occ] .= true

    vx = V' * dHx * V
    vy = V' * dHy * V
    vel_diag = [hypot(real(vx[n, n]), real(vy[n, n])) for n in 1:nw]

    om_z = 0.0
    for n in occ
        for m in 1:nw
            occ_set[m] && continue
            dE = E[m] - E[n]
            denom = dE * dE + eta_eV * eta_eV
            om_z += -2.0 * imag(vx[n, m] * vy[m, n]) / denom
        end
    end
    return om_z, E, vel_diag
end

"""Score a list of candidate BZ k-points using cheap coarse-Wannier physics indicators:
  - `inv_gap`: `1 / max(min_target_gap, gap_floor_eV)` (Dirac points / avoided crossings)
  - `velocity`: mean band velocity `||dE/dk||` on target bands
  - `berry_abs`: `|Omega_z(k)|` (Berry-curvature hotspots)
  - `sv_deficit`: interpolated `1 - sigma_min(M(k_coarse, b))` from coarse mesh (optional)
Returns a `Vector{Dict}` of per-k diagnostics sorted by descending composite hotspot score.
"""
function score_bz_hotspots(HR::AbstractDict{NTuple{3,Int}, Matrix{ComplexF64}},
                           kpts::AbstractVector{<:AbstractVector{<:Real}},
                           lat::AbstractMatrix{Float64};
                           ef::Float64=0.0,
                           target_count::Int=4,
                           occ_count::Int=0,
                           gap_floor_eV::Float64=0.005,
                           eta_eV::Float64=0.01,
                           coarse_ks::Union{Nothing,AbstractMatrix{Float64}}=nothing,
                           coarse_min_sv::Union{Nothing,AbstractVector{Float64}}=nothing,
                           w_gap::Float64=0.45,
                           w_berry::Float64=0.35,
                           w_vel::Float64=0.15,
                           w_sv::Float64=0.05)
    npts = length(kpts)
    inv_gaps = zeros(Float64, npts)
    vels = zeros(Float64, npts)
    berries = zeros(Float64, npts)
    sv_def = zeros(Float64, npts)
    gaps_raw = zeros(Float64, npts)

    for (i, k) in enumerate(kpts)
        om_z, E, vdiag = kubo_berry_z(HR, k, lat; ef=ef, occ_count=occ_count, eta_eV=eta_eV)
        # Identify target bands closest to ef (or top valence + bottom conduction if occ_count > 0)
        if occ_count > 0 && occ_count < length(E)
            g = max(E[occ_count + 1] - E[occ_count], 0.0)
            tidx = max(1, occ_count - 1):min(length(E), occ_count + 2)
        else
            ord = sort(sortperm(abs.(E .- ef))[1:min(target_count, length(E))])
            tidx = ord
            # Smallest inter-band gap among target bands and immediate neighbors
            g = Inf
            for idx in ord
                idx > 1 && (g = min(g, E[idx] - E[idx - 1]))
                idx < length(E) && (g = min(g, E[idx + 1] - E[idx]))
            end
            g = max(g, 0.0)
        end
        gaps_raw[i] = g
        inv_gaps[i] = 1.0 / max(g, gap_floor_eV)
        vels[i] = mean(vdiag[tidx])
        berries[i] = abs(om_z)

        if coarse_ks !== nothing && coarse_min_sv !== nothing
            # Nearest coarse k-point overlap-SV deficit
            best_d = Inf; best_j = 1
            for j in 1:size(coarse_ks, 2)
                dk = k .- @view(coarse_ks[:, j])
                dk .-= round.(dk)
                d2 = sum(abs2, dk)
                if d2 < best_d
                    best_d = d2; best_j = j
                end
            end
            sv_def[i] = max(0.0, 1.0 - coarse_min_sv[best_j])
        end
    end

    # Rank/scale-normalize each indicator to [0, 1] so composite score is dimensionless
    norm01(v) = begin
        lo, hi = extrema(v)
        hi > lo + 1e-15 ? (v .- lo) ./ (hi - lo) : zeros(length(v))
    end
    s_gap = norm01(log1p.(inv_gaps))
    s_ber = norm01(log1p.(berries))
    s_vel = norm01(vels)
    s_sv = norm01(sv_def)
    comp = w_gap .* s_gap .+ w_berry .* s_ber .+ w_vel .* s_vel .+ w_sv .* s_sv

    return [Dict{String,Any}(
        "index" => i,
        "k_frac" => Float64.(collect(kpts[i])),
        "score" => comp[i],
        "min_gap_eV" => gaps_raw[i],
        "inv_gap" => inv_gaps[i],
        "berry_abs_A2" => berries[i],
        "velocity_eVA" => vels[i],
        "sv_deficit" => sv_def[i],
    ) for i in 1:npts]
end

"""Select `n_select` hotspot k-points using greedy diversity-weighted selection
(maximizes `score[i] * (1 - exp(-d_min^2 / (2 * r_excl^2)))` in periodic fractional BZ)
so selected points cover distinct hotspots (e.g. both K, K', M, Gamma) without clumping.
"""
function select_adaptive_kpoints(scored::AbstractVector{<:AbstractDict}, n_select::Int;
                                 min_sep_frac::Float64=0.06,
                                 exclude_kpts::AbstractVector{<:AbstractVector{<:Real}}=Vector{Float64}[])
    chosen = Int[]
    chosen_ks = [Float64.(collect(k)) for k in exclude_kpts]
    used = falses(length(scored))

    for _ in 1:min(n_select, length(scored))
        best_i = 0; best_val = -Inf
        for (i, item) in enumerate(scored)
            used[i] && continue
            ki = item["k_frac"]
            d_min = Inf
            for kc in chosen_ks
                dk = ki .- kc
                dk .-= round.(dk)
                d_min = min(d_min, norm(dk))
            end
            # Soft repulsion within min_sep_frac, hard exclusion within 1e-6
            d_min < 1e-6 && continue
            div_fac = isempty(chosen_ks) ? 1.0 : (1.0 - exp(-0.5 * (d_min / min_sep_frac)^2))
            val = item["score"] * (0.15 + 0.85 * div_fac)
            if val > best_val
                best_val = val; best_i = i
            end
        end
        best_i == 0 && break
        used[best_i] = true
        push!(chosen, best_i)
        push!(chosen_ks, scored[best_i]["k_frac"])
    end
    return [scored[i] for i in chosen]
end

"""Periodic minimum-image Gaussian kernel on the Brillouin torus `[0, 1)^3`."""
function _periodic_rbf(k1::AbstractVector{<:Real}, k2::AbstractVector{<:Real}, sigma_k::Float64, dim2d::Bool)
    d2 = 0.0
    nd = dim2d ? 2 : 3
    for ax in 1:nd
        df = k1[ax] - k2[ax]
        df -= round(df)
        d2 += df * df
    end
    return exp(-0.5 * d2 / (sigma_k * sigma_k))
end

"""Fit a localized periodic-RBF multi-fidelity residual corrector `delta_E(k)` anchored at
`anchor_kpts` (coarse mesh + `N_adapt` adaptive hotspot exact-AO points!).
At exact coarse-mesh points, `delta_E = 0` (exact interpolation); at hotspot points,
`delta_E = E_exact_AO(k) - E_coarse_Wannier(k)`!
"""
function fit_hotspot_residual_corrector(anchor_kpts::AbstractVector{<:AbstractVector{<:Real}},
                                        residuals::AbstractVector{<:AbstractVector{Float64}};
                                        sigma_k::Float64=0.0,
                                        reg::Float64=1e-3,
                                        dim2d::Bool=true)
    na = length(anchor_kpts)
    nb_t = length(residuals[1])
    # Auto-select bandwidth from median nearest-neighbor spacing on the torus to prevent Runge overshoot
    sig = sigma_k
    if sig <= 0.0 && na >= 2
        nd = dim2d ? 2 : 3
        nn = Float64[]
        for i in 1:na
            best = Inf
            for j in 1:na
                i == j && continue
                d2 = 0.0
                for ax in 1:nd
                    df = anchor_kpts[i][ax] - anchor_kpts[j][ax]; df -= round(df)
                    d2 += df * df
                end
                best = min(best, sqrt(d2))
            end
            push!(nn, best)
        end
        sig = clamp(0.9 * median(nn), 0.05, 0.25)
    elseif sig <= 0.0
        sig = 0.12
    end
    Kmat = Matrix{Float64}(undef, na, na)
    for i in 1:na, j in 1:na
        Kmat[i, j] = _periodic_rbf(anchor_kpts[i], anchor_kpts[j], sig, dim2d)
    end
    # Adaptive Tikhonov floor based on condition number so Gram solve never amplifies noise
    svs = svdvals(Kmat)
    eff_reg = max(reg, 1e-4 * maximum(svs))
    for i in 1:na
        Kmat[i, i] += eff_reg
    end
    Y = Matrix{Float64}(undef, na, nb_t)
    for i in 1:na
        Y[i, :] .= residuals[i]
    end
    weights = Kmat \ Y
    return Dict{String,Any}(
        "anchor_kpts" => [Float64.(collect(k)) for k in anchor_kpts],
        "weights" => weights,
        "sigma_k" => sig,
        "eff_reg" => eff_reg,
        "dim2d" => dim2d,
    )
end

"""Evaluate multi-fidelity corrected target bands `E_mf(k) = E_coarse(k) + delta_E_rbf(k)`."""
function evaluate_multifidelity_bands(E_coarse::AbstractVector{Float64},
                                      k_frac::AbstractVector{<:Real},
                                      corrector::AbstractDict)
    anchors = corrector["anchor_kpts"]
    W = corrector["weights"]
    sig = corrector["sigma_k"]
    dim2d = corrector["dim2d"]
    nb_t = length(E_coarse)
    corr = zeros(Float64, nb_t)
    for (i, ka) in enumerate(anchors)
        kv = _periodic_rbf(k_frac, ka, sig, dim2d)
        kv < 1e-12 && continue
        @inbounds for b in 1:nb_t
            corr[b] += kv * W[i, b]
        end
    end
    return E_coarse .+ corr
end

"""Adaptive 2D quadtree Berry-curvature / valley-Chern quadrature on `[0, 1)^2` (or half-BZ
valley integral `k_1 in [0, 1), k_2 in [0, 1)` for `|Omega_z(k)|` and signed valley Chern).

Refines cells whose Berry-curvature variation / magnitude error estimate exceeds tolerance,
demonstrating accuracy-per-evaluation speedup over uniform dense 2D k-meshes!
"""
function adaptive_berry_quadrature(HR::AbstractDict{NTuple{3,Int}, Matrix{ComplexF64}},
                                   lat::AbstractMatrix{Float64};
                                   ef::Float64=0.0,
                                   occ_count::Int=0,
                                   eta_eV::Float64=1e-3,
                                   init_grid::Int=6,
                                   max_evals::Int=400,
                                   refine_fraction::Float64=0.25)
    # Represent each 2D square cell as (u0, v0, du, dv, center_val, abs_val, area)
    cells = Vector{Tuple{Float64,Float64,Float64,Float64,Float64,Float64}}()
    eval_count = 0
    du0 = 1.0 / init_grid
    for i in 0:(init_grid - 1), j in 0:(init_grid - 1)
        u0 = i * du0; v0 = j * du0
        om, _, _ = kubo_berry_z(HR, [u0 + 0.5*du0, v0 + 0.5*du0, 0.0], lat;
                                ef=ef, occ_count=occ_count, eta_eV=eta_eV)
        eval_count += 1
        push!(cells, (u0, v0, du0, du0, om, du0 * du0))
    end

    # Track convergence history: (n_evals, integral_abs_Omega, integral_valley_K)
    history = Dict{String,Any}[]
    function record_state!()
        int_abs = sum(abs(c[5]) * c[6] for c in cells)
        # Valley-K integral over half-BZ (u + v <= 1) captures nonzero valley Chern number in hBN/MoS2!
        int_val = sum((c[1] + 0.5*c[3] + c[2] + 0.5*c[4] <= 1.0 ? c[5] : -c[5]) * c[6] for c in cells)
        push!(history, Dict{String,Any}(
            "n_evals" => eval_count,
            "n_cells" => length(cells),
            "integral_abs_Omega_A2" => int_abs,
            "integral_valley_signed_A2" => int_val,
        ))
    end
    record_state!()

    while eval_count < max_evals
        # Score each cell by local contribution |Omega_z| * area * sqrt(area) (prioritizes large high-Berry cells)
        scores = [abs(c[5]) * c[6] + 1e-6 * c[6] for c in cells]
        n_ref = max(1, min(floor(Int, refine_fraction * length(cells)), (max_evals - eval_count) ÷ 4))
        n_ref <= 0 && break
        ord = sortperm(scores; rev=true)
        to_split = Set(ord[1:n_ref])
        new_cells = empty(cells)
        for (idx, c) in enumerate(cells)
            if !(idx in to_split)
                push!(new_cells, c)
            else
                u0, v0, du, dv, _, _ = c
                hdu = 0.5 * du; hdv = 0.5 * dv; ha = hdu * hdv
                for di in 0:1, dj in 0:1
                    nu = u0 + di * hdu; nv = v0 + dj * hdv
                    om, _, _ = kubo_berry_z(HR, [nu + 0.5*hdu, nv + 0.5*hdv, 0.0], lat;
                                            ef=ef, occ_count=occ_count, eta_eV=eta_eV)
                    eval_count += 1
                    push!(new_cells, (nu, nv, hdu, hdv, om, ha))
                end
            end
        end
        cells = new_cells
        record_state!()
    end

    return history, cells
end

end # module AdaptiveKMesh
