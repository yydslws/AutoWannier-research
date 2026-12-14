# Full-Pipeline Integrated Bottleneck Profile on `dev-lws @ 52a1ffa` & Wave 3 S1 Cleanups

## 1. Integrated End-to-End Baseline Profiles (`dev-lws @ 52a1ffa`)

All five production benchmarks were timed end-to-end on dedicated `w003` 24-core / 88 GiB PBS compute nodes using `/usr/bin/time -v` (wall clock, user/sys CPU, CPU%, peak RSS) plus exact per-stage breakdown from `report.json` and all candidate `disentangle-report.json` files.

### 1.1 Stage-by-Stage Breakdown on `52a1ffa`

| System | AO / $k$-mesh / $n_w$ | Wall (`/time`) | Pipeline `elapsed` | CPU% | Peak RSS | `solve` | `overlap` | `inertia` | `ref` | `scdm` (sum / wall) | `subopt` (sum) | `mlwf` (sum) | `post_mlwf` | `materialize` | `holdout` | `external` | `gated_mdr` | Status (`rms` meV) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`TBG11164_snap12`** (warm) | 145,132 / 6×6×1 / 32 | `537.6 s` | `479.4 s` | 126% | `13.78 GiB` | `58.0 s` | `1.0 s` | `0.4 s` | `49.8 s` | **`132.2 s`** | `60.7 s` | `0.0 s` | `9.0 s` | `14.6 s` | `14.2 s` | `1.1 s` | Accepted (`0.102→0.099`) | `passed` (`0.1020`) |
| **`TBG3676_6x6`** (warm, 3 cands) | 47,788 / 6×6×1 / 40 | `534.9 s` | `478.0 s` | 248% | `9.66 GiB` | `15.7 s` | `1.4 s` | `0.8 s` | `16.9 s` | `22.8 s` | **`275.8 s`** | `0.0 s` | `10.0 s` | `10.4 s` | `2.9 s` | `1.4 s` | Rejected (`ws`) | `passed` (`0.0527`) |
| **`MoS2_8x8_Vs`** (cold, 3 cands) | 2,867 / 4×4×1 / 16 | `654.6 s` | `597.5 s` | 320% | `7.66 GiB` | `99.0 s` | `2.9 s` | `0.1 s` | `288.7 s` | **`401.7 s` / `150.2 s`** | `17.0 s` | `0.0 s` | `15.0 s` | `5.8 s` | `2.6 s` | `5.2 s` | — | `passed` (`0.9736`) |
| **`MoS2_8x8_Vs`** (warm, 3 cands) | 2,867 / 4×4×1 / 16 | `225.0 s` | `193.3 s` | 267% | `7.81 GiB` | `3.2 s` | `0.8 s` | `0.4 s` | `4.9 s` | **`369.9 s` / `141.0 s`** | `14.0 s` | `0.0 s` | `12.3 s` | `5.4 s` | `2.5 s` | `5.3 s` | — | `passed` (`0.9736`) |
| **`Bi2Se3_SOC`** (warm, 4 cands) | 190 / 10×10×1 / 28 | `1259.5 s` | `1226.3 s` | 214% | `5.32 GiB` | `3.6 s` | `4.3 s` | `0.0 s` | `3.7 s` | `28.5 s` | **`498.8 s`** | **`724.6 s`** | `56.1 s` | `9.7 s` | `4.2 s` | `1.5 s` | — | `quality_failed` (`5.37`) |
| **`Fe --spin both`** (`6×6×6`, up+dn) | 36 / 6×6×6 / 18+18 | `434.2 s` | `403.2 s` | 301% | `3.75 GiB` | `3.9 s` | `1.6 s` | `0.0 s` | `1.5 s` | `19.3 s` | **`223.8 s`** | **`152.1 s`** | `23.3 s` | `15.9 s` | `4.7 s` | `2.6 s` | Rejected (`ws`) | up `passed` (`5.79`), dn `13.80` |

*Note on wall vs `elapsed` and unaccounted pipeline overhead:*
- Julia startup + module loading + JIT pre-`start=time()` accounts for `~32–58 s` per invocation.
- Inside `elapsed_seconds`, `deeph_v1_inputs` (`load_deeph`) accounts for `37.2 s` on `TBG11164` (`114.8M` nonzeros in `S_R`) and `4.6 s` on `MoS2_8x8_Vs`, with remaining overhead from input validation, HDF5 cache readback (`solve` + `ref` on warm `TBG11164` read ~9.6 GB), candidate staging/scoring, and `gated_mdr` (`~2–3.5 s`).
- On `MoS2_8x8_Vs`, `scdm` sum (`369.9 s`) exceeds `elapsed` (`193.3 s`) because 3 parallel candidate tasks (`nw = 12, 16, 24`) simultaneously executed duplicate SCDM basis builds!

---

## 2. New #1, #2, #3 Remaining Bottlenecks & Duplicate Computations on `52a1ffa`

After Wave 1/2 optimizations eliminated materialization (`712 s -> 14.6 s`), disk-based `FewbandScore`, and external `wannier90.x` overhead, the **NEW top bottlenecks** on `52a1ffa` are:

### Bottleneck #1 — `scdm_entanglement.jl` (Owned: FIXED in Wave 3 S1!)
Three distinct duplicate-compute and memory-bandwidth bottlenecks dominated large-AO and parallel-candidate SCDM:
1. **3× Parallel-Candidate Cache Stampede (`_get_or_build_basis_cache`, `_QR_CACHE`, `select_columns_paired`):** `_BASIS_CACHE` had only 1 slot and zero in-flight locking. When `workflow/fewband.jl` spawned 3 `nw` candidates concurrently (`MoS2_8x8_Vs` `nw=12,16,24`; `Bi2Se3_SOC` `nw=28,32,36`), all 3 threads missed simultaneously and recomputed the full Lowdin `sqrt(S)` basis and QRCP pivots 3× (`369.9 s` CPU / `141.0 s` wall on `MoS2_8x8_Vs` warm, consuming **73% of wall time** and inflating peak RSS by `+2.6 GiB`!).
2. **Dense $O(N^3)$ Lowdin `sqrt(Hermitian(Matrix((S+S')/2))) * Ck` (`scdm_entanglement.jl:460`):** Materialized 3 dense `N×N` copies (`393 MB` per $k$-point on `MoS2_8x8_Vs`) and formed the full dense `N×N` square-root matrix (`8.94 s/k`) instead of a single in-place Hermitian buffer + `eigen!` + $O(N^2 n_b)$ `V * (sqrt.(λ) .* (V' * Ck))` (`6.45 s/k`, **`1.39×` faster**, `1.1e-15` parity).
3. **60× Redundant `S_R` DRAM Streaming + Full `zgeqp3` on 145k-AO `TBG11164` (`132.2 s` = #1 single stage on `TBG11164`!):**
   - Julia's generic `SparseArrays.mul!(Y, S_R, C, ph, 1.0)` loops over `col = 1:nb` on the **outside**, re-reading the entire `1.4 GB` (`114.8M` nnz) `S_R` matrix **60 separate times per $k$-point** (`9.03 s/k`, `59.3 s` for 20 irreducible $k$-points!).
   - LAPACK `qr!(buf, ColumnNorm())` (`zgeqp3`) mutates and streams a `133 MB` (`60 × 145,132`) matrix 60 times (8 GB DRAM traffic/anchor) and triggers heavy `dznrm2` cancellation recomputations on localized PAO columns even when only `nw = 32` pivots are needed.

### Bottleneck #2 — `subspace_opt.jl` Manifold Optimization & Retraction Overhead (Sibling-Owned: `@ops-soc-s23`)
- Dominates **`TBG3676_6x6`** (`275.8 s` across 3 candidates = **57.7%** of pipeline), **`Bi2Se3_SOC`** recovery (`498.8 s`), and **`Fe` spin-down** recovery (`194.6 s`).
- Micro-profiling proved that `spread_functional.omega_and_grad!` takes only **`2.61–2.86 ms/call`** (`~13.5 s` for 4,913 calls on `TBG11164`), meaning **~75–85%** of `subspace_opt_seconds` is spent inside `subspace_opt.jl` manifold retractions (`_retract_buf!`), tangent projections, `U_buf` scatter/gather, and Optim L-BFGS inner products—and on `TBG3676` caused `3.74M` voluntary context switches from `foreach_k` spawning 8 tasks 4–6× per `fg!` call.
- Also noted: running with `OPENBLAS_NUM_THREADS=1` instead of `4` when `JULIA_NUM_THREADS >= 4` immediately cut `TBG11164` `subspace_opt` from `152.2 s` (`perf_wave1`) to `60.7 s` (`2.51×`) by eliminating nested BLAS thread oversubscription.

### Bottleneck #3 — `FastTRSSymplecticPowerManifold` in `maximally_localized.jl` (`Bi2Se3_SOC` `724.6 s`) & Startup / `load_deeph` (`37–58 s`)
- On `Bi2Se3_SOC` (`10×10×1`, `nk=100, nw=28–36`), `mlwf` took **`724.6 s`** (59% of wall clock; `~68 ms/iter`) because `FastTRSSymplecticPowerManifold` runs `_polar_unitary` (dense `eigen(Hermitian(X'*X))` with 4 matrix allocations per $k$-point) serially across 100 $k$-points.
- On `TBG11164` (after S1 SCDM speedup), remaining top wall-clock items are: HDF5 eigen-cache + reference readback (`92.3 s`), `subspace_opt` (`58.2 s`), Julia startup/JIT (`46.6 s`), `scdm` (`43.5 s`), and `deeph_v1_inputs` (`37.2 s`).

---

## 3. Implemented Wave 3 S1 Cleanups (Owned Files Only)

All edits are strictly confined to owned files (`kmesh.jl`, `scdm_entanglement.jl`, `spread_functional.jl`, `mlwf_backend.jl`, plus new test `tests/release/s1_perf_parity.jl`):

1. **`kmesh.jl`**:
   - **Zero-allocation `foreach_k`:** Replaced per-call `k_chunks(nk)` `Vector{UnitRange{Int}}` allocation with direct arithmetic chunk bounds (eliminates `~230,000` heap allocations during `TBG3676` optimization).
   - **Pure-real-FMA cache-friendly adjoint CSC SpMM (`mul_adjoint_csc_sum!`):** Computes $Y_T = X_T S(\mathbf{k})$ (`nb × n_ao`) by reading each real `SparseMatrixCSC{Float64}` $S_{\mathbf{R}}$ block **once** instead of $n_b$ times, accumulating into an L1-resident `2*nb` real vector `z_col` with AVX2 `@simd` FMAs and applying the complex phase `cis(2π k·R)` once per column (**`2.58×` faster** single-$k$ on `TBG11164`: `9.03 s -> 3.50 s`, `rel_err = 2.61e-16`). Wired into both `kmesh.get_overlap` (for large real Hermitian `S_R`) and `scdm_entanglement._LazySMul`.
2. **`scdm_entanglement.jl`**:
   - **Single-flight in-flight deduplication (`_INFLIGHT_BASIS`, `_INFLIGHT_QR`, `_INFLIGHT_PAIRED_QR`) + 4-slot `_BASIS_CACHE`:** Concurrent candidate tasks sharing the same basis/QR key wait cleanly on a `Base.Event` (with exception-safe `finally` cleanup) instead of executing 3× duplicate builds. Also parallelized `select_columns_paired` and added paired-QR pivot caching for SOC systems.
   - **Fast exact Lowdin `_lowdin_sqrt_mul`:** Single dense allocation + in-place Hermitian symmetrization + `eigen!(Hermitian(Sd))` + $O(N^2 n_b)$ `V * (sqrt.(λ) .* (V' * Ck))` (`1.39×` faster, `3×` lower temporary memory, `1.1e-15` exact parity).
   - **Exact lazy-verified read-only pivoted MGS-QRCP (`_qrcp_mgs_pivots`):** For wide matrices (`np >= 4*nb`, `np >= 256`), computes exact DGKS-reorthogonalized column pivots without mutating or swapping the `133 MB` matrix, with lazy single-candidate cancellation verification and on-demand `k_need = nw` caching (`4.21×` faster than LAPACK `zgeqp3` for `nw = 32` on `60 × 145,132` with **bit-for-bit exact pivot match**).
   - **Parallelized `cand_unitary` TRS gauge verification** in `_get_or_build_basis_cache`.
3. **`spread_functional.jl`**:
   - In `omega_and_grad!` (`ws.all_symmetric && G !== nothing`), eliminated the redundant `fill!(G, 0)` pass (writing directly on `j == 1`) and exploited exact conjugate symmetry $c_f + \overline{c_r} = 2 c_f$ off the branch cut ($p_f + p_r = 0$) to halve Pass-2 dot products and divisions.
4. **`mlwf_backend.jl`**:
   - Added `_omega_and_projected_gradient` sharing one `SpreadWorkspace` across `single_gauge_optimize` and `select_gauge_start`, eliminating duplicate workspace construction and redundant `projected_gradient` / `get_Omega` evaluations (preserving exact near-zero ULP parity for `rectangular_backend.jl`).

---

## 4. Measured Before-vs-After Speedups & Exact Parity on `w003`

| System | Metric | `52a1ffa` Baseline | `opt/wave3-audit-s1` | Speedup / Savings | Parity Verification |
|---|---|---:|---:|---|---|
| **`TBG11164_snap12`** (145,132 AO, warm) | Wall / Pipeline `elapsed` | `537.58 s` / `479.41 s` | **`367.37 s` / `320.81 s`** | **`1.46×` wall (`-170.2 s`)**, **`1.49×` elapsed**, **`1.66×` CPU** (`646→389 s`) | `rms = 0.101992342905 meV` (**12-digit exact!**), `Omega = 33907.7161021` (`6.8e-14`), 35-pt CSV all 4 scopes identical |
| **`TBG11164_snap12`** | **`scdm_seconds`** | `132.21 s` | **`43.52 s`** | **`3.04×` faster (`-88.7 s`)!** | Selected SCDM columns **bit-for-bit identical** (`min_eig = 1.379369436290e-03`) |
| **`MoS2_8x8_Vs`** (2,867 AO, warm, 3 cands) | Wall / Pipeline `elapsed` / CPU | `225.04 s` / `193.33 s` / `591.11 s` | **`184.42 s` / `145.99 s` / `342.18 s`** | **`1.22×` wall**, **`1.32×` elapsed**, **`1.73×` CPU** | `rms = 0.973634 meV` (exact), `Omega = 539.78343809` (**10-digit exact!**) |
| **`MoS2_8x8_Vs`** (warm) | **`scdm` wall / sum / Peak RSS** | `140.97 s` / `369.88 s` / `7.81 GiB` | **`60.75 s` / `60.75 s` / `5.19 GiB`** | **`2.32×` SCDM wall**, **`6.09×` SCDM CPU**, **`-2.62 GiB` (-33.5%) RSS!** | Single-flight zero-stampede verified (`52.83/60.75 s` exact across all 3 cands) |
| **`MoS2_8x8_Vs`** (cold, 3 cands) | Wall / Elapsed / `scdm` wall / RSS | `654.62 s` / `597.48 s` / `150.17 s` / `7.66 GiB` | **`558.23 s` / `511.32 s` / `52.83 s` / `5.82 GiB`** | **`-96.4 s` wall**, **`2.84×` SCDM wall**, **`-1.84 GiB` (-24%) RSS!** | `rms = 0.973634 meV`, `Omega = 539.78343809` (**10-digit exact!**) |
| **`TBG3676_6x6`** (47,788 AO, warm, 3 cands) | Wall / Pipeline `elapsed` / CPU | `534.94 s` / `477.95 s` / `1248.0 s` | **`460.21 s` / `425.94 s` / `1150.2 s`** | **`1.16×` wall (`-74.7 s`)**, **`scdm` `22.76→15.46 s` (`1.47×`)**, `subopt` `275.8→261.2 s` | `rms = 0.0527317 meV`, `Omega = 16002.29079974` (**12-digit exact!**) |

### Regression & Unit Tests
- **`tests/release/s1_perf_parity.jl`:** **25 / 25 PASS** (exact parity of `mul_adjoint_csc_sum!`, `get_overlap`, `_lowdin_sqrt_mul`, `_qrcp_mgs_pivots`, concurrent single-flight SCDM caching under 4 threads, `omega_and_grad!` finite-difference gradient check, and `_omega_and_projected_gradient`).
- **`tests/release/runtests.jl`:** **100% PASS (`exit_code = 0`)** across the entire release suite.
