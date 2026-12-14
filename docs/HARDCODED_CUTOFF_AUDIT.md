# Hardcoded AO Size Cutoff Audit (`workflow/physical_predicates.jl`)

This document audits every hardcoded AO dimension cutoff (`256`, `512`, `1024`, `2048`, `4096`, `50_000`, `200_000`) currently present in the Julia codebase and maps each occurrence to a principled physical/algebraic predicate in `workflow/physical_predicates.jl` (`module PhysicalPredicates`) for clean Wave 2 integration into `workflow/fewband.jl` and `workflow/fewband_lib.jl`.

## The 4 Core Physical Predicates

1. **`use_dense_eigensolver(n, nnz_H; density_threshold=0.15, max_dense_n=2048, min_dense_n=128, ram_budget_gb=Inf)`**
   - Aligned with Phase A2 `workflow/solver_backend.jl`.
   - Uses actual Bloch structural density $\rho = \mathrm{nnz}(H(k)) / n^2$, cubic LAPACK crossover `max_dense_n`, and dense workspace memory `~64 n^2` bytes against `ram_budget_gb`.
2. **`estimate_lu_memory_gb(n, nnz_H; is_real=false, dim=2, mode=:auto)` & `max_concurrent_k_workers(lu_gb, ram_budget_gb, nthreads)`**
   - Replaces arbitrary `n > 2048` / `n > 50_000` concurrency and OOM guards with nested-dissection graph fill-in estimates (1D $O(1)$, 2D $O(\log n)$, 3D $O(n^{1/3})$) against the real RAM budget and thread pool.
3. **`detect_periodic_axes(lattice, R_vectors; hopping_norms, H_R, S_R, tol=1e-4)`**
   - Determines `(px, py, pz)` purely from real-space inter-cell hopping norms (with optional origin-invariant Bloch dispersion check when dense is cheap), never relying on `kmesh` or arbitrary lattice-length cutoffs.
4. **`select_position_operator_mode(has_pao_r, n, nnz_S; exact_pao_max_memory_gb=8.0, ram_budget_gb=Inf)`**
   - Eliminates the `d.n <= 256` mindset: chooses `:exact_pao_r` (or `:exact_pao_r_streaming` when sparse `3 * 24B * nnz_S` exceeds memory cap) whenever `position_matrix.h5` is present regardless of `n`, and `:berry_phase_mv` otherwise.

## Complete Audit Table

| File | Line(s) | Current Cutoff | Current Role | Principled Replacement |
| :--- | :--- | :--- | :--- | :--- |
| `workflow/fewband.jl` | `365` | `d.n > 512` | Skip worst-state localized-diagnostic check | `use_dense_eigensolver(d.H, d.n)` |
| `workflow/fewband.jl` | `502, 507, 517` | `dense && d.n <= 256` | Full-spectrum vs interior reference band count | `use_dense_eigensolver(d.H, d.n)` |
| `workflow/fewband.jl` | `1067, 1072, 1084` | `d.n > 2048` | Moire flat-manifold direct-gap detection | Spectral flatness & Brillouin-zone volume predicate (`width`, `direct_gap`, `V_BZ`), not `d.n > 2048` |
| `workflow/fewband.jl` | `1100, 1147` | `d.n > 256` | Smart auto-target isolated-cluster trigger | Spectral gap/bandwidth ratio (`gap / width`) + `detect_periodic_axes` |
| `workflow/fewband.jl` | `1170` | `d.n > 2048` | Cap target window band count to avoid OOM | `estimate_lu_memory_gb` + `nb` subspace memory estimate against `ram_budget_gb` |
| `workflow/fewband.jl` | `1357, 1363, 1367` | `d.n <= 256`, `256 < d.n <= 2048`, `d.n > 2048` | Default `num_band` outer window size | `use_dense_eigensolver(d.H, d.n)` + `estimate_lu_memory_gb` |
| `workflow/fewband.jl` | `1389` | `d.n > 4096` | Choose `mulliken` vs `lowdin` SCDM basis | `use_dense_eigensolver(d.S, d.n)` / matrix-free $S(k)$-metric Cholesky feasibility (`estimate_lu_memory_gb`) |
| `workflow/fewband.jl` | `1455` | `d.n <= 256` | Exact PAO / position operator diagnostics | `select_position_operator_mode(has_pao_r, d.n, nnz_S)` |
| `workflow/fewband.jl` | `1625, 1668` | `d.n <= 2048` | Enable full candidate validation / diagnostics | `use_dense_eigensolver` / `estimate_lu_memory_gb` budget check |
| `workflow/fewband.jl` | `1720` | `d.n <= 512` | Auto-erfc trigger | `use_dense_eigensolver(d.H, d.n)` (or spectral entanglement ratio) |
| `workflow/fewband.jl` | `1766, 1776` | `d.n <= 256` | Dense selection & k-mesh selection | `use_dense_eigensolver(d.H, d.n)` + reciprocal-space $\Delta k$ |
| `workflow/fewband.jl` | `1820, 1910` | `d.n <= 256` | Multi-threaded candidate parallelism | `max_concurrent_k_workers(lu_gb, ram_budget_gb, Threads.nthreads()) > 1` |
| `workflow/fewband.jl` | `1993` | `d.n <= 512` | Recovery pre-check | `use_dense_eigensolver(d.H, d.n)` |
| `workflow/fewband.jl` | `2089, 2101, 2138, 2159, 2179, 2205, 2224, 2364, 2375, 2464` | `d.n <= 512` | PDWF-first, fast-screen, multi-cut, auto-erfc, polishing recovery gates | `use_dense_eigensolver(d.H, d.n)` + `detect_periodic_axes` + wall-clock / RAM budget |
| `workflow/fewband.jl` | `2162, 2164, 2216, 2358, 2359` | `d.n > 256`, `d.n > 2048` | `nw` cap and subspace-opt iteration/time limits | `estimate_lu_memory_gb` + `k_worker_concurrency_plan` + measured iteration time `budget_t_iter` |
| `workflow/fewband.jl` | `2484, 2485, 2492, 2503` | `256 < d.n <= 200_000`, `256 < d.n <= 2048`, `d.n <= 256` | K-mesh refinement & multi-seed refinement gates | `detect_periodic_axes` + `use_dense_eigensolver` + `estimate_lu_memory_gb` |
| `workflow/fewband.jl` | `2594` | `d_dft.n <= 512` | Dense vs sparse DFT verification solve | `use_dense_eigensolver(d_dft.H, d_dft.n)` |
| `workflow/fewband.jl` | `2660` | `d.n <= 256` | Cache directory reuse policy | `use_dense_eigensolver(d.H, d.n)` |
| `workflow/fewband_lib.jl` | `363, 774` | `n > 50_000` | Ultra-large supercell solver defaults | `estimate_lu_memory_gb(n, nnz_H; dim) > 1.0` |
| `workflow/fewband_lib.jl` | `408, 409, 413, 420, 423, 430, 434` | `n <= 256`, `n <= 2048` | `recommend_kmesh` $\Delta k$ and mesh bounds | `detect_periodic_axes` + reciprocal lattice length $|b_i|$ + `estimate_lu_memory_gb` |
| `workflow/fewband_lib.jl` | `619, 676, 679` | `n_ao > 256`, `n_ao > 50_000` | Validation k-path and hold-out mesh capping | `use_dense_eigensolver` + `estimate_lu_memory_gb` |
| `workflow/fewband_lib.jl` | `1105, 1141, 1226` | `n_ao <= 2048` | Deterministic iteration budget default | `use_dense_eigensolver` + measured per-iteration cost |
| `workflow/input_validate.jl` | `36, 68, 74` | `n <= 512`, `n <= 1024`, `n <= 50_000` | Dispersion check & $S(\Gamma)$ PD check | `detect_periodic_axes` + `use_dense_eigensolver` + `estimate_lu_memory_gb` |
| `workflow/solver_backend.jl` | `54` | `dense_threshold = 512` | `auto` dense fallback | `use_dense_eigensolver(n, nnz_H; density_threshold, max_dense_n)` |
| `workflow/incremental_wannier.jl` | `59, 82, 100` | `n < 2048`, `n < 4096` | Threading threshold for Gram / orthogonalization | Cost-model threshold on `n * k` FLOPs (`n * k >= 65536`) |
| `workflow/w90_bridge.jl` | `127` | `nR * nw^2 <= 5_000` | Gate MDRS R-vector audit | `GatedMDR.evaluate_gated_mdr` physical localization + accuracy gate |

Total audited hardcoded AO size cutoffs: **52 sites** across 6 files, cleanly reducible to the 4 core predicates in `workflow/physical_predicates.jl` (plus reciprocal-space / spectral-gap quantities).
