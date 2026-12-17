module PhysicalPredicates

using LinearAlgebra
using SparseArrays

export DEFAULT_DENSE_DENSITY_THRESHOLD,
       DEFAULT_MAX_DENSE_N,
       DEFAULT_MIN_DENSE_N,
       bloch_union_nnz,
       use_dense_eigensolver,
       dense_eigensolver_decision,
       estimate_lu_memory_gb,
       max_concurrent_k_workers,
       k_worker_concurrency_plan,
       detect_periodic_axes,
       periodic_axes_report,
       select_position_operator_mode,
       estimate_localization_radius,
       position_operator_decision

# Aligned with Phase A2 `workflow/solver_backend.jl`
const DEFAULT_DENSE_DENSITY_THRESHOLD = 0.15
const DEFAULT_MAX_DENSE_N = 2048
const DEFAULT_MIN_DENSE_N = 128

"""
    bloch_union_nnz(H_R::AbstractDict, n::Int; max_check_n::Int=typemax(Int)) -> Int

Count exact unique `(row, col)` structural nonzeros of `H(k) = sum_R exp(i k.R) H(R)`.
For ultra-large matrices where `n > max_check_n`, returns the sum of per-cell `nnz` as a
fast conservative upper bound without allocating a union bitset.
"""
function bloch_union_nnz(H_R::AbstractDict, n::Int; max_check_n::Int=DEFAULT_MAX_DENSE_N)
    n > 0 || return 0
    if n > max_check_n
        return sum(nnz, values(H_R); init=0)
    end
    seen = falses(n)
    touched = Int[]
    uniq_nnz = 0
    for j in 1:n
        empty!(touched)
        for mat in values(H_R)
            for p in nzrange(mat, j)
                i = rowvals(mat)[p]
                if !seen[i]
                    seen[i] = true
                    push!(touched, i)
                end
            end
        end
        uniq_nnz += length(touched)
        for i in touched
            seen[i] = false
        end
    end
    return uniq_nnz
end

"""
    dense_eigensolver_decision(n::Int, nnz_H::Int;
        density_threshold=0.15, max_dense_n=2048, min_dense_n=128, ram_budget_gb=Inf)

Principled physical/algebraic predicate replacing arbitrary `n <= 256` / `n <= 512` cutoffs.
Decides between dense LAPACK (`dense_interior`) and sparse shift-invert (`sparse_interior`)
based on actual Bloch matrix density `rho = nnz_H / n^2`, cubic dense crossover `max_dense_n`,
and dense workspace memory `~64 * n^2` bytes against `ram_budget_gb`.
Aligned with Phase A2 `workflow/solver_backend.jl`.
"""
function dense_eigensolver_decision(
    n::Int,
    nnz_H::Int;
    density_threshold::Float64=DEFAULT_DENSE_DENSITY_THRESHOLD,
    max_dense_n::Int=DEFAULT_MAX_DENSE_N,
    min_dense_n::Int=DEFAULT_MIN_DENSE_N,
    ram_budget_gb::Float64=Inf,
)
    n > 0 || throw(ArgumentError("n must be positive (got $n)"))
    nnz_H >= 0 || throw(ArgumentError("nnz_H must be nonnegative (got $nnz_H)"))
    density = clamp(Float64(nnz_H) / Float64(n)^2, 0.0, 1.0)
    # Dense generalized Hermitian solve requires H(k), S(k), Cholesky/eigenvectors + LAPACK work (~4 ComplexF64 n x n matrices)
    dense_mem_gb = (64.0 * Float64(n)^2) / (1024.0^3)

    if n > max_dense_n
        return (; use_dense=false, density, dense_mem_gb,
                reason="n=$n exceeds dense crossover max_dense_n=$max_dense_n")
    elseif isfinite(ram_budget_gb) && dense_mem_gb > 0.5 * ram_budget_gb
        return (; use_dense=false, density, dense_mem_gb,
                reason="dense workspace ($(round(dense_mem_gb; sigdigits=3)) GiB) exceeds 50% of RAM budget ($(ram_budget_gb) GiB)")
    elseif min_dense_n > 0 && n <= min_dense_n
        return (; use_dense=true, density, dense_mem_gb,
                reason="n=$n <= min_dense_n=$min_dense_n (dense LAPACK latency < sparse symbolic overhead)")
    elseif density >= density_threshold
        return (; use_dense=true, density, dense_mem_gb,
                reason="Bloch density rho=$(round(density; sigdigits=3)) >= density_threshold=$density_threshold")
    else
        return (; use_dense=false, density, dense_mem_gb,
                reason="Bloch density rho=$(round(density; sigdigits=3)) < density_threshold=$density_threshold (sparse graph)")
    end
end

"""
    use_dense_eigensolver(n::Int, nnz_H::Int;
        density_threshold=0.15, max_dense_n=2048, min_dense_n=128, ram_budget_gb=Inf) -> Bool

Boolean predicate aligned with Phase A2 `workflow/solver_backend.jl`.
"""
function use_dense_eigensolver(
    n::Int,
    nnz_H::Int;
    density_threshold::Float64=DEFAULT_DENSE_DENSITY_THRESHOLD,
    max_dense_n::Int=DEFAULT_MAX_DENSE_N,
    min_dense_n::Int=DEFAULT_MIN_DENSE_N,
    ram_budget_gb::Float64=Inf,
)
    return dense_eigensolver_decision(n, nnz_H; density_threshold, max_dense_n, min_dense_n, ram_budget_gb).use_dense
end

function use_dense_eigensolver(
    H_R::AbstractDict,
    n::Int;
    density_threshold::Float64=DEFAULT_DENSE_DENSITY_THRESHOLD,
    max_dense_n::Int=DEFAULT_MAX_DENSE_N,
    min_dense_n::Int=DEFAULT_MIN_DENSE_N,
    ram_budget_gb::Float64=Inf,
)
    nnz_H = bloch_union_nnz(H_R, n; max_check_n=max_dense_n)
    return use_dense_eigensolver(n, nnz_H; density_threshold, max_dense_n, min_dense_n, ram_budget_gb)
end

"""
    estimate_lu_memory_gb(n::Int, nnz_H::Int; is_real::Bool=false, dim::Int=2,
        mode::Symbol=:auto, fill_factor::Union{Nothing,Float64}=nothing) -> Float64

Physics- and graph-separator-based memory estimate (in GiB) for a single sparse direct
LU / LDL^T factorization (MKL PARDISO / SuperLU / MUMPS) of an `n x n` Bloch matrix with
`nnz_H` structural nonzeros.

- `is_real = true` corresponds to real-symmetric TRIM k-points (`8` bytes/value, upper triangle).
- `is_real = false` corresponds to general complex Hermitian k-points (`16` bytes/value;
  when `mode == :pardiso_2n_inertia`, accounts for the `2n x 2n` real symmetric doubling).
- `dim` (`1`, `2`, or `3`) selects the nested-dissection graph fill-in scaling:
  - 1D chain: O(1) banded fill (~4x)
  - 2D slab/moire: O(log n) planar separator fill (~6 + 1.5 log2(max(2, n/100)))
  - 3D bulk: O(n^(1/3)) 3D separator fill (~8 * max(1, n/500)^(1/3))
"""
function estimate_lu_memory_gb(
    n::Int,
    nnz_H::Int;
    is_real::Bool=false,
    dim::Int=2,
    mode::Symbol=:auto,
    fill_factor::Union{Nothing,Float64}=nothing,
)
    n > 0 || throw(ArgumentError("n must be positive (got $n)"))
    nnz_H >= 0 || throw(ArgumentError("nnz_H must be nonnegative (got $nnz_H)"))
    dim in (0, 1, 2, 3) || throw(ArgumentError("dim must be in 0..3 (got $dim)"))

    eff_nnz = max(Float64(nnz_H), Float64(n))
    fill = if !isnothing(fill_factor)
        Float64(fill_factor)
    elseif dim <= 1
        4.0
    elseif dim == 2
        3.5 + 0.75 * log2(max(2.0, Float64(n) / 100.0))
    else
        8.0 * cbrt(max(1.0, Float64(n) / 500.0))
    end

    # Bytes per factor entry: value (8B real or 16B complex) + 64-bit index/supernode metadata (~8B)
    # Plus symbolic graph, permutation vectors, and working buffers (~1.35x).
    effective_mode = mode == :auto ? (is_real ? :real_sym : :complex_lu) : mode
    bytes_per_factor_nz, nnz_mult = if effective_mode == :real_sym
        # Symmetric upper triangle only (~0.55 * nnz), 8B value + 8B index
        (16.0, 0.55)
    elseif effective_mode == :complex_lu
        # Complex LU (L and U), 16B value + 8B index
        (24.0, 1.0)
    elseif effective_mode == :pardiso_2n_inertia
        # 2N x 2N real symmetric block matrix has ~2x structural nonzeros in upper triangle
        (16.0, 2.0)
    else
        throw(ArgumentError("Unsupported LU mode=$mode; use :auto, :real_sym, :complex_lu, or :pardiso_2n_inertia"))
    end

    factor_bytes = 1.35 * nnz_mult * eff_nnz * fill * bytes_per_factor_nz
    # Base matrix storage (H(k), S(k), CSC arrays) + O(n) solver vectors
    base_bytes = eff_nnz * (is_real ? 24.0 : 40.0) + Float64(n) * 256.0
    return (factor_bytes + base_bytes) / (1024.0^3)
end

"""
    k_worker_concurrency_plan(lu_gb::Real, ram_budget_gb::Real, nthreads::Int;
        reserve_gb=2.0, safety_factor=0.80, max_workers=typemax(Int))

Compute memory-safe concurrent k-point worker count and threads-per-worker from estimated
per-worker LU memory `lu_gb`, available RAM budget `ram_budget_gb`, and CPU thread count.
"""
function k_worker_concurrency_plan(
    lu_gb::Real,
    ram_budget_gb::Real,
    nthreads::Int;
    reserve_gb::Float64=2.0,
    safety_factor::Float64=0.80,
    max_workers::Int=typemax(Int),
)
    nt = max(1, nthreads)
    mw = max(1, min(nt, max_workers))
    lu_f = Float64(lu_gb)
    ram_f = Float64(ram_budget_gb)
    lu_f >= 0.0 || throw(ArgumentError("lu_gb must be nonnegative (got $lu_gb)"))
    ram_f > 0.0 || throw(ArgumentError("ram_budget_gb must be positive (got $ram_budget_gb)"))

    usable_gb = max(0.0, safety_factor * ram_f - reserve_gb)
    if lu_f <= 1e-12
        return (; workers=mw, threads_per_worker=max(1, nt ÷ mw),
                usable_ram_gb=usable_gb, estimated_peak_gb=0.0, oversubscribed=false)
    end
    raw_workers = floor(Int, usable_gb / lu_f)
    oversubscribed = raw_workers < 1
    workers = clamp(raw_workers, 1, mw)
    threads_per_worker = max(1, nt ÷ workers)
    return (; workers, threads_per_worker, usable_ram_gb=usable_gb,
            estimated_peak_gb=workers * lu_f + reserve_gb, oversubscribed)
end

"""
    max_concurrent_k_workers(lu_gb::Real, ram_budget_gb::Real, nthreads::Int;
        reserve_gb=2.0, safety_factor=0.80, max_workers=typemax(Int)) -> Int

Return the maximum safe number of concurrent k-point LU workers that fit within
`safety_factor * ram_budget_gb - reserve_gb` and `nthreads`. Always returns >= 1.
"""
function max_concurrent_k_workers(
    lu_gb::Real,
    ram_budget_gb::Real,
    nthreads::Int;
    reserve_gb::Float64=2.0,
    safety_factor::Float64=0.80,
    max_workers::Int=typemax(Int),
)
    return k_worker_concurrency_plan(lu_gb, ram_budget_gb, nthreads; reserve_gb, safety_factor, max_workers).workers
end

"""
    periodic_axes_report(lattice, R_vectors; hopping_norms=nothing, H_R=nothing, S_R=nothing,
        n=nothing, tol=1e-4, dispersion_check_max_n=512)

Determine physical periodic axes strictly from real-space inter-cell hopping norms
(never from `kmesh` or arbitrary lattice-length cutoffs such as `|a_3| > 15 A`).

When `H_R` and `S_R` are both provided and dense Bloch diagonalization is inexpensive
(`use_dense_eigensolver(H_R, n)`), also performs an origin-invariant Bloch dispersion check
`max |E(0.5 e_ax) - E(0)| > tol` to reject false periodicity caused by a slab or chain
straddling a unit-cell boundary.
"""
function periodic_axes_report(
    lattice::AbstractMatrix{<:Real},
    R_vectors::AbstractVector;
    hopping_norms::Union{Nothing,AbstractVector{<:Real}}=nothing,
    H_R::Union{Nothing,AbstractDict}=nothing,
    S_R::Union{Nothing,AbstractDict}=nothing,
    n::Union{Nothing,Int}=nothing,
    tol::Float64=1e-4,
    dispersion_check_max_n::Int=DEFAULT_MAX_DENSE_N,
)
    size(lattice) == (3, 3) || throw(ArgumentError("lattice must be 3x3 (got $(size(lattice)))"))
    lat_lengths = [norm(@view(lattice[:, ax])) for ax in 1:3]

    max_hop = [0.0, 0.0, 0.0]
    periodic = [false, false, false]
    has_norms = !isnothing(hopping_norms)
    if has_norms && length(hopping_norms) != length(R_vectors)
        throw(ArgumentError("hopping_norms length ($(length(hopping_norms))) != R_vectors length ($(length(R_vectors)))"))
    end

    for (idx, r) in enumerate(R_vectors)
        length(r) == 3 || throw(ArgumentError("Each R vector must have length 3"))
        r1, r2, r3 = Int(r[1]), Int(r[2]), Int(r[3])
        (r1 == 0 && r2 == 0 && r3 == 0) && continue
        hnorm = if has_norms
            Float64(hopping_norms[idx])
        elseif !isnothing(H_R) && haskey(H_R, collect(Int, r))
            mat = H_R[collect(Int, r)]
            isempty(nonzeros(mat)) ? 0.0 : maximum(abs, nonzeros(mat))
        else
            # R_vectors explicitly filtered to nonzero hopping cells by caller
            1.0
        end
        for (ax, rv) in ((1, r1), (2, r2), (3, r3))
            if rv != 0
                hnorm > max_hop[ax] && (max_hop[ax] = hnorm)
                hnorm > tol && (periodic[ax] = true)
            end
        end
    end

    dispersion_checked = false
    boundary_straddle_cleared = [false, false, false]
    if !isnothing(H_R) && !isnothing(S_R) && any(periodic)
        n_eff = isnothing(n) ? size(first(values(H_R)), 1) : n
        if use_dense_eigensolver(H_R, n_eff; max_dense_n=dispersion_check_max_n)
            dispersion_checked = true
            eval_k(k) = begin
                Hk = Matrix(sum(cis(2.0 * Float64(pi) * dot(k, r)) * v for (r, v) in H_R))
                Sk = Matrix(sum(cis(2.0 * Float64(pi) * dot(k, r)) * v for (r, v) in S_R))
                real.(eigvals(Hermitian(0.5 * (Hk + Hk')), Hermitian(0.5 * (Sk + Sk'))))
            end
            e0 = eval_k([0.0, 0.0, 0.0])
            for ax in 1:3
                periodic[ax] || continue
                kh = [ax == j ? 0.5 : 0.0 for j in 1:3]
                eh = eval_k(kh)
                if maximum(abs.(eh .- e0)) <= tol
                    periodic[ax] = false
                    boundary_straddle_cleared[ax] = true
                end
            end
        end
    end

    axes_tuple = (periodic[1], periodic[2], periodic[3])
    return (;
        periodic_axes=axes_tuple,
        dimension=count(periodic),
        max_hopping_by_axis=Tuple(max_hop),
        lattice_lengths_A=Tuple(lat_lengths),
        dispersion_checked,
        boundary_straddle_cleared=Tuple(boundary_straddle_cleared),
    )
end

"""
    detect_periodic_axes(lattice, R_vectors; hopping_norms=nothing, H_R=nothing, S_R=nothing,
        n=nothing, tol=1e-4) -> NTuple{3,Bool}

Physical periodicity predicate: returns `(px, py, pz)` purely from real-space hopping
structure (and optional dispersion invariance check), independent of `kmesh` and lattice
vector lengths.
"""
function detect_periodic_axes(
    lattice::AbstractMatrix{<:Real},
    R_vectors::AbstractVector;
    hopping_norms::Union{Nothing,AbstractVector{<:Real}}=nothing,
    H_R::Union{Nothing,AbstractDict}=nothing,
    S_R::Union{Nothing,AbstractDict}=nothing,
    n::Union{Nothing,Int}=nothing,
    tol::Float64=1e-4,
)
    return periodic_axes_report(lattice, R_vectors; hopping_norms, H_R, S_R, n, tol).periodic_axes
end

"""
    position_operator_decision(has_pao_r::Bool, n::Int, nnz_S::Int;
        exact_pao_max_memory_gb=8.0, ram_budget_gb=Inf)

Principled physical predicate for position-operator mode selection, removing the legacy
`d.n <= 256` size threshold.

- If exact PAO position matrices `position_matrix.h5` are available (`has_pao_r == true`):
  - Uses `:exact_pao_r` whenever the 3 sparse Cartesian operator blocks (`~72 * nnz_S` bytes)
    fit comfortably within `min(exact_pao_max_memory_gb, 0.25 * ram_budget_gb)` — regardless of `n`!
  - Uses `:exact_pao_r_streaming` (axis-by-axis streaming) when sparse `R_pos` exceeds the
    in-core threshold so exact PAO matrix elements remain available at arbitrary supercell scale.
- If `has_pao_r == false`:
  - Uses `:berry_phase_mv` (Marzari-Vanderbilt Berry-phase centers + overlap-free vacuum projection)
    at every system size `n` (never Mulliken and never switching behavior at `n == 256`).
"""
function position_operator_decision(
    has_pao_r::Bool,
    n::Int,
    nnz_S::Int;
    exact_pao_max_memory_gb::Float64=8.0,
    ram_budget_gb::Float64=Inf,
)
    n > 0 || throw(ArgumentError("n must be positive (got $n)"))
    nnz_S >= 0 || throw(ArgumentError("nnz_S must be nonnegative (got $nnz_S)"))

    # 3 Cartesian sparse matrices (Rx, Ry, Rz) in ComplexF64 CSC (~16B val + 8B rowval = 24B/nnz each -> 72B/nnz)
    # plus 3*n*8B colptr
    rpos_mem_gb = (72.0 * Float64(max(nnz_S, n)) + 24.0 * Float64(n)) / (1024.0^3)
    mem_cap = isfinite(ram_budget_gb) ? min(exact_pao_max_memory_gb, 0.25 * ram_budget_gb) : exact_pao_max_memory_gb

    if has_pao_r
        if rpos_mem_gb <= mem_cap
            return (;
                mode=:exact_pao_r,
                estimated_rpos_mem_gb=rpos_mem_gb,
                has_pao_r,
                n,
                nnz_S,
                reason="Exact PAO position_matrix.h5 available and sparse footprint ($(round(rpos_mem_gb; sigdigits=3)) GiB <= $(round(mem_cap; sigdigits=3)) GiB)",
            )
        else
            return (;
                mode=:exact_pao_r_streaming,
                estimated_rpos_mem_gb=rpos_mem_gb,
                has_pao_r,
                n,
                nnz_S,
                reason="Exact PAO position_matrix.h5 available; streaming per Cartesian axis to cap RAM ($(round(rpos_mem_gb; sigdigits=3)) GiB > $(round(mem_cap; sigdigits=3)) GiB)",
            )
        end
    else
        return (;
            mode=:berry_phase_mv,
            estimated_rpos_mem_gb=0.0,
            has_pao_r,
            n,
            nnz_S,
            reason="No PAO position_matrix.h5; using exact Marzari-Vanderbilt Berry-phase centers independent of n",
        )
    end
end

"""
    select_position_operator_mode(has_pao_r::Bool, n::Int, nnz_S::Int;
        exact_pao_max_memory_gb=8.0, ram_budget_gb=Inf) -> Symbol

Return `:exact_pao_r`, `:exact_pao_r_streaming`, or `:berry_phase_mv`.
"""
function select_position_operator_mode(
    has_pao_r::Bool,
    n::Int,
    nnz_S::Int;
    exact_pao_max_memory_gb::Float64=8.0,
    ram_budget_gb::Float64=Inf,
)
    return position_operator_decision(has_pao_r, n, nnz_S; exact_pao_max_memory_gb, ram_budget_gb).mode
end


"""
    estimate_localization_radius(H_R, lattice; tol_eV=0.005, default_xi=3.5) -> Float64

Estimate effective orbital hopping decay length xi (Angstrom) from real-space H(R) blocks:
fits exponential tail |H(R)| ~ h_ref * exp(-||R|| / xi) across non-zero R vectors so the
continuous Nyquist k-mesh law N_{k,a} = ceil(c(tol, W) * xi / L_a) adapts smoothly to
both localized insulators/defects and dispersive metals without any AO-size cutoffs.
"""
function estimate_localization_radius(H_R::AbstractDict, lattice::AbstractMatrix{<:Real};
    orb_pos::Union{Nothing,AbstractMatrix{<:Real}}=nothing, tol_eV::Float64=0.005, default_xi::Float64=3.5)::Float64
  isempty(H_R) && return default_xi
  lat_f = Matrix{Float64}(lattice)
  if !isnothing(orb_pos) && size(orb_pos, 1) == 3
    n_orb = size(orb_pos, 2); h_ref = 0.0; r_sig = 0.0; r_any = 0.0; h_any = 0.0
    for (R, M) in H_R
      M isa SparseMatrixCSC || continue
      dR = lat_f * Float64[R[1], R[2], R[3]]
      rows = rowvals(M); vals = nonzeros(M); step = max(1, cld(nnz(M), 4000)); k = 0
      @inbounds for j in 1:min(size(M, 2), n_orb)
        xj = Float64(orb_pos[1, j]) + dR[1]; yj = Float64(orb_pos[2, j]) + dR[2]; zj = Float64(orb_pos[3, j]) + dR[3]
        for ptr in nzrange(M, j)
          (k += 1) % step == 0 || continue
          i = rows[ptr]; i <= n_orb || continue
          d2 = (xj - Float64(orb_pos[1, i]))^2 + (yj - Float64(orb_pos[2, i]))^2 + (zj - Float64(orb_pos[3, i]))^2
          d2 <= 1e-6 && continue
          av = abs(vals[ptr]); av > h_ref && (h_ref = av)
          dist = sqrt(d2)
          av >= tol_eV && dist > r_sig && (r_sig = dist)
          dist > r_any && (r_any = dist; h_any = av)
        end
      end
    end
    h_ref <= 1e-9 && return default_xi
    # Green's-function-dressed Wannier decay length scales as ~0.48 * bare PAO interaction radius R_AO(tol)
    r_sig > 0.0 && return clamp(0.48 * r_sig, 2.5, 8.0)
    r_any > 0.0 && return clamp(0.48 * r_any, 2.5, 8.0)
    return default_xi
  end
  h0 = 0.0; rv = Float64[]; hv = Float64[]
  for (R, M) in H_R
    mv = M isa SparseMatrixCSC ? maximum(abs, nonzeros(M); init=0.0) : maximum(abs, M; init=0.0)
    if R[1] == 0 && R[2] == 0 && R[3] == 0; h0 = mv
    else
      rn = norm(lat_f * Float64[R[1], R[2], R[3]])
      rn > 1e-6 && mv > 1e-9 && (push!(rv, rn); push!(hv, mv))
    end
  end
  isempty(rv) && return default_xi
  h_ref = max(h0, maximum(hv)); h_ref <= 1e-9 && return default_xi
  sig = [rv[i] for i in eachindex(rv) if hv[i] >= tol_eV]
  xi = !isempty(sig) ? maximum(sig) / max(log(max(h_ref / max(tol_eV, 1e-5), exp(1.0))), 1.0) :
    let im = argmax(hv); rv[im] / max(log(max(h_ref / max(hv[im], 1e-9), exp(1.0))), 1.0) end
  return clamp(xi, 1.0, 12.0)
end
end # module PhysicalPredicates
