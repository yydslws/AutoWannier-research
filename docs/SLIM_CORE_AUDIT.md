# AutoWannier Slim-Core Refactoring & `w003` Real-Data Report

- **Branch**: `agy/slim-core-workflow` (rebased cleanly on `dev-lws @ d68e8a3`; `dev-lws`, `main`, `rj`, and `docs/data/results.csv` untouched)
- **Archive / Backup**: Tag `archive/pre-slim-20261224 @ d68e8a3`; local desktop archives preserved in `Archive_AutoWannier_202612/` and `Standalone_Ideas_From_AutoWannier/`.
- **Net Diff vs `d68e8a3`**: `~210 files changed`, **net `~52,300` lines removed**.
- **Hard Guardrails Enforced**:
  - Removed `.git/hooks/pre-commit` file-size hook and `test_active_docs_under_hook_size_limit`; **zero core algorithm files split into `_p1.._p7` fragments**.
  - **Zero blocking refusal gates**: no seam-asymmetry refusal (`input_seam_diagnostics` recorded non-blockingly only), no 3D-metal refusal, no `unsupervised_gate` abort.
  - All battle-tested numerical/selection/optimization modules (`kmesh.jl`, `scdm_entanglement.jl`, `subspace_opt.jl`, `spread_functional.jl`, `maximally_localized.jl`, `tail_objective.jl`, `fermi_level.jl`, `window_bracket.jl`, `nw_feasible.jl`, `inertia*.jl`, `mixed_precision_solver.jl`, `fp32_direct_backend.jl`, `subspace_policy.jl`, `outer_buffer_policy.jl`, `primitive_unfold.jl`, `defect_extract.jl`, `chk_export.jl`, `mdr_ws.jl`, `tools/exact_overlaps.py`, `tools/eval_offgrid.py`) preserved intact as whole files.

---

## 1. Surgical Subtraction, 4-File `fewband.jl` Decoupling & Closeout Hotfixes

| Area | Action Taken | Preserved / Replacements |
|---|---|---|
| **1. Cross-config continuous gauge & derivatives** | Deleted `continuous_gauge.jl`, `workflow/{incremental_wannier,incremental_overlap,config_derivatives}.jl`, tests, and `--incremental-from`/`--warm-solve`/`--gauge-anchor-gamma` branches | `workflow/incremental_nb_expand.jl` kept intact (dead `inc_ov_mod` branch removed) |
| **2. Self-built `physics/` property engine** | Deleted `physics/{properties,backends,adapters,property_runner,analytical_models,error_analysis,metrics,interpolation,model,operators,ir,cli,constants,status,__main__}`, `tools/property_benchmark.py`, `property` CLI subcommand, `tests/physics/` | Kept `physics/wannier_io.py`, single-file `tools/exact_overlaps.py`, `workflow/chk_export.jl`, `.spn` export; simplified `tools/physics_check.py` (`numpy + physics.wannier_io` only); added `tools/verify_downstream_w90.py` |
| **3. `+D` shifted correction & fixed-basis/joint compression** | Deleted `workflow/shifted_*.jl` (9 files), `workflow/{adaptive_alpha_fit,fixed_basis_compress,joint_compress,residual_wiring,analytic_velocity,adaptive_pred_probes,adaptive_pred_select,discriminative_probe}.jl`, `tools/shifted_correction.jl`, and associated hooks/tests; removed dead `exact_shifted_rep_count` & `can_shifted` branch from `workflow/adaptive_loop_bridge.jl` | All systems (including 3D metals) output pure, standard orthogonal Wannier models (`wannier90_hr.dat` / `wannier90_tb.dat`) |
| **4. Legacy Route A & one-off tools** | Deleted `autowannier.py`, `sparse_calc_scdm_frozen_band.jl`, `workflow/*.py`, `methods/`, `scdm2hoptb/`, `baselines/`, `tools/{evaluation.py,final/,verify/,one-off scripts}`, legacy `jobs/job_*.jl` | All core tools (`preflight.jl`, `eval_offgrid.py`, `offgrid_*.py`, `_eval_common.py`, `eval_offgrid_ao.jl`, `exact_overlaps.py`, `deeph_tiling_diagnose.py`, `verify_large_ao_kpath.jl`, `physics_check.py`, `plot_band_overlay*.py`, `bench_perf.py`, `update_results_csv.py`) preserved intact |
| **5. Natural 4-file decoupling of `workflow/fewband.jl`** | Decoupled `workflow/fewband.jl` (7,431 → 5,228 lines) into `workflow/io_and_intake.jl` (109 lines), `workflow/modes_unfold_defect.jl` (459 lines), `workflow/deliverables_export.jl` (852 lines), `workflow/fewband.jl` | Identical selection, solving, and optimization numerical behavior |
| **6. Closeout hotfixes (`185b8fe`, `f677742`, `3e1520c`)** | ① `workflow/solver_precision_policy.jl`: `0.90 * Sys.total_memory()` fallback, sparse `d.H + d.S` `nnz_H` resident estimate, total-peak `<= 0.75 * ram_quota` & `lu <= 0.50 * ram_quota` FP64 rule; `workflow/fewband.jl`: aligned ephemeral `eigen_cache_directory` hash subdir & `sp_info` keys (`lu_mem_est_gb`/`ram_quota_gb`); `workflow/inertia.jl`: real `N×N` off-mesh TRIM cross-check at `e_gap` for `>= 15 meV` isolated flat-band gaps (eliminates `2N×2N` OOM on 10k-atom moiré cells). ② `scdm_entanglement.jl:1135`: passed missing `k=k` to `frozen_indices_soc(E[k], config; k=k)` (fixes `Bi2Se3_SOC --target auto`). ③ Cleaned dead `can_shifted`/`inc_ov_mod` branches. ④ `tools/{offgrid_io.py,eval_offgrid.py,eval_offgrid_ao.jl}`: unified `--spin-channel up|dn|down` (`down → dn`, auto-reads `report.json["spin_channel"]`). | Verified end-to-end on `w003` with `TBG11164_relaxed`, `Bi2Se3_SOC`, `Fe/spin_dn`, and `Cu_4x4x4_Ni` |

---

## 2. `w003` Core Regression Test Verification

All tests executed on `w003` compute nodes from synced worktree `/home/public/dftcourse3/liwensheng/AutoWannier-slim-core` (results under `/home/public/dftcourse3/liwensheng/slim_core_v2_20261224/`):

| Test Suite | Result | Notes |
|---|---|---|
| Standalone core Julia unit tests (15 scripts, incl. updated `test_solver_precision_policy.jl` `21/21 PASS`) | **15 / 15 PASS** | Covers 90% host quota fallback, sparse `nnz_H` resident RAM, `14k AO -> fp64` vs `145k AO -> fp32_ir_gmres` |
| Release test suite (`tests/release/runtests.jl`) | **80 / 80 suites PASS (1,268 / 1,268 assertions)** | Aligned pre-Nyquist kmesh assertions, replaced removed `fewband_score.py` parity call in `arch_wave2.jl` (`138/138`), added `kramers_trs + global_band_indices` regression test in `soc_scdm.jl` |
| Python CLI & evaluation tests (`tests/test_eval_offgrid.py` `15/15 PASS`, full suite `54/54 PASS`) | **54 / 54 PASS** | Covers `--spin-channel up|dn|down` normalization and `report.json["spin_channel"]` auto-detection |

---

## 3. `w003` Representative Real DeepH E2E Benchmarks

All Wannier runs executed with **zero manual `--kmesh`, `NB`, or `NW` tuning** (`--target auto` except explicit 3D metal energy window). Strict off-grid evaluation uses `tools/eval_offgrid.py --n-k 12` (12 non-grid k-points solved directly on the full AO Hamiltonian).

| System | Category / Mode | $N_{\text{AO}} \to N_W$ (Ratio) | Auto $k$-mesh / Precision | Path RMS (meV) | Strict Off-Grid RMS / P95 / Max (meV) | Off-Grid `sp/ms` | $\Omega/N_W$ ($\text{\AA}^2$) | Wall / Peak RSS | Status |
|---|---|---|---|---:|---|---:|---:|---:|---|
| **`hBN`** | 2D insulator (`auto`) | $26 \to 8$ (`3.25x`) | `12×12×1` / `fp64` | `3.592` | **`1.180` / `2.745` / `3.785`** | `0 / 0` | `0.71` | `139.5 s` / `3.47 GB` | **passed** (`hr+tb+chk`) |
| **`TBG148`** | Moiré cold (`auto`) | $1{,}924 \to 97$ (`19.8x`) | `6×6×1` / `fp64` | `0.594` | **`0.581` / `1.156` / `3.258`** | `0 / 0` | `8.84` | `559.1 s` / `10.46 GB` | **passed** (`hr+tb`) |
| **`TBG1084_relaxed`** | Moiré cold (`auto`) | $14{,}092 \to 8$ (`1,761.5x`) | `6×6×1` / `fp64` | `1.877` | **`2.794` / `5.752` / `10.735`** | `0 / 0` | `248.62` | `864.3 s` / `9.03 GB` | **passed** (`hr+tb`) |
| **`TBG11164_relaxed`** | 11k-atom moiré (`auto-ram-relief`) | $145{,}132 \to 21$ (**`6,911x`**) | `3×3×1` / **`fp32_ir_gmres`** | **`3.723`** | *(9/12 pts done at `31.2 GB` on `node47`; SSH kex drop before readback)* | — | `770.08` | `17m00s` (warm) / **`37.08 GB`** | **passed** (`hr+tb`) |
| **`MoS2_MoSe2_3p91`** | Hetero moiré cold (`auto`) | $14{,}196 \to 6$ (`2,366x`) | `6×6×1` / `fp64` | `0.0113` | **`0.0077` / `0.0148` / `0.0198`** | `0 / 0` | `91.72` | `1,675.7 s` / `8.40 GB` | **passed** (`hr+tb`) |
| **`GaP_4x4x4`** | Perfect supercell (`--mode auto`) | $2{,}048 \to 32$ (`64x`) | `primitive-unfold` | `0.0082` (parity) | `parity_max = 0.0326 meV` | — | — | `70.5 s` / `2.98 GB` | **passed** (auto-routed) |
| **`MoS2_8x8_Vs`** | Defect supercell (`auto`) | $2{,}867 \to 4$ (`716.8x`) | `3×3×1` / `fp64` | `0.213` | **`0.278` / `0.492` / `0.602`** | `0 / 0` | `10.04` | `305.1 s` / `5.16 GB` | **passed** (`hr+tb`) |
| **`Fe` (`spin_up`)** | Collinear metal (`--spin both`) | $36 \to 18$ (`2.0x`) | `12×12×12` / `fp64` | `0.374` | **`0.308` / `0.687` / `1.263`** | `0 / 0` | `1.43` | `756.4 s` / `9.23 GB` | **passed** (`hr+tb+spn`) |
| **`Fe` (`spin_dn`)** | Collinear metal (`--spin both`) | $36 \to 18$ (`2.0x`) | `12×12×12` / `fp64` | `4.905` | **`3.366` / `5.891` / `18.321`** | `0 / 0` | `3.13` | `424.0 s` / `9.23 GB` | **passed** (`hr+tb+spn`) |
| **`MoTe2_SOC`** | Strong SOC (`auto`) | $114 \to 32$ (`3.56x`) | `12×12×1` / `fp64` | `3.962` | **`2.986` / `5.641` / `11.916`** | `1 (bc) / 0` | `3.98` | `397.1 s` / `4.79 GB` | **passed** (`hr+tb+chk+spn`) |
| **`Bi2Se3_SOC`** | Strong SOC TI (`auto`) | $190 \to 24$ (`7.92x`) | `12×12×1` / `fp64` | `2.703` | **`1.782` / `3.155` / `6.048`** | **`0 / 0`** | `2.02` | `946.0 s` / `9.57 GB` | **passed** (`hr+tb+chk+spn`) |
| **`Cu_4x4x4_Ni`** | 3D metal no-`+D` (`window:-0.25,0.25`) | $3{,}584 \to 178$ (`20.13x`) | `4×4×4` / `fp64` | `9.964` (`edge: 8.976`) | **`9.482` / `18.563` / `29.760`** | `2 / 2` | `37.72` | `3h15m11s` / `24.56 GB` | pure Wannier delivered (`27,150x` per-k speedup) |

### Key Closeout Notes
- **`TBG11164_relaxed` (`145,132 AO`)**: Under default `--solver-precision auto-ram-relief`, `SolverPrecisionPolicy` automatically computed `ram_quota_gb = 83.78 GB` (`host.total_memory_90pct`), `resident_est_gb = 9.22 GB`, `lu_mem_est_gb = 57.08 GB`, `headroom_gb = 10.05 GB`, and switched cleanly to **`fp32_ir_gmres`** (`reason = fp64_exceeds_safe_ram_quota`, `fallbacks_triggered = 0`). Peak RSS dropped from `76.3 GB` (OOM) to **`37.08 GB`**, passing both model construction (`band_gap_error = 1.839 meV`, `hr_roundtrip = 1.07×10⁻¹⁴ eV`) and unmodified `wt.x`. Its 12-point `eval_offgrid.py` on `node47` ran steadily at `21.9–31.2 GB` RSS (`9/12` points cached by 08:24, output path `/home/public/dftcourse3/liwensheng/slim_core_v2_20261224/runs/TBG11164_relaxed/eval_offgrid.json`; bastion `166.111.26.247:4399` briefly closed SSH at kex before final readback).
- **`Al_5x5x5_VAl` (PBS `2070047.w003`)**: Shared the 6h PBS walltime after `Cu_4x4x4_Ni` (`3h15m`); ran cleanly with zero refusal gates through 8 candidates (`18.8 GB RSS`) until PBS 6h walltime expired. `Cu_4x4x4_Ni` provides the complete pure-Wannier 3D metal baseline with strict 12-point off-grid + `wt.x` verification.

---

## 4. Unmodified External Software Verification (`wt.x` & `postw90.x`)

Verified via `tools/verify_downstream_w90.py` using unmodified cluster binaries:
- **WannierTools**: `/home/public/caihz/opt/wannier_tools/bin/wt.x`
- **Wannier90**: `/home/public/caihz/opt/wannier90-3.1.0-parallel/postw90.x` (reading native `ChkExport` `wannier90/aw.{chk,eig,mmn,win,spn}` directly, **without** invoking `wannier90.x`)

| Model | `wt.x` Exit / Time | `wt.x` Band Parity Max / RMS (eV) | `postw90.x` Exit / Time | `postw90.x` DOS Integral (Expected, Rel Err) | `postw90.x` Berry / Spin / SHC |
|---|---|---|---|---|---|
| **`hBN`** (`NW=8`) | `0` (`1.37 s`) | **`1.26×10⁻⁹`** / `3.68×10⁻¹⁰` | **`0`** (`0.85 s`) | **`16.000002`** (`16.0`, `9.88×10⁻⁸`) | `kpath` Berry curvature peak `2.409 Å²` |
| **`MoTe2_SOC`** (`NW=32`, `SOC=1`) | `0` (`2.18 s`) | **`9.86×10⁻¹⁰`** / `3.10×10⁻¹⁰` | **`0`** (`10.92 s`) | **`32.000000`** (`32.0`, `3.50×10⁻⁹`) | `aw.spn` (`nb=62, nk=144`), $\max|\langle S_z\rangle|=0.5000\,\hbar$, **SHC = `-4.110 (ħ/e)·S/cm`** |
| **`Bi2Se3_SOC`** (`NW=24`, `SOC=1`) | `0` (`1.27 s`) | **`6.29×10⁻¹⁰`** / `2.90×10⁻¹⁰` | **`0`** (`30.79 s`) | **`24.000000`** (`24.0`, `2.58×10⁻⁹`) | `aw.spn` (`nb=110, nk=144`), $\max|\langle S_z\rangle|=0.4999\,\hbar$, **SHC = `-5.356 (ħ/e)·S/cm`** |
| **`Fe_up`** (`NW=18`) | `0` (`7.19 s`) | **`5.49×10⁻¹⁰`** / `2.96×10⁻¹⁰` | — | — | — |
| **`MoS2_8x8_Vs`** (`NW=4`) | `0` (`0.61 s`) | **`5.44×10⁻¹⁰`** / `3.00×10⁻¹⁰` | — | — | — |
| **`MoS2_MoSe2_3p91`** (`NW=6`) | `0` (`0.62 s`) | **`5.14×10⁻¹⁰`** / `2.88×10⁻¹⁰` | — | — | — |
| **`TBG148`** (`NW=97`) | `0` (`2.44 s`) | **`5.85×10⁻¹⁰`** / `2.91×10⁻¹⁰` | — | — | — |
| **`TBG1084_relaxed`** (`NW=8`) | `0` (`0.55 s`) | **`5.30×10⁻¹⁰`** / `2.85×10⁻¹⁰` | — | — | — |
| **`TBG11164_relaxed`** (`NW=21`) | `0` (`5.28 s`) | **`5.02×10⁻¹⁰`** / `2.92×10⁻¹⁰` | — | — | — |
| **`Cu_4x4x4_Ni`** (`NW=178`) | `0` (`56.87 s`) | **`5.28×10⁻¹⁰`** / `2.93×10⁻¹⁰` | — | — | — |

**Summary**: **`10 / 10` models** (up to 11,164-atom `TBG11164_relaxed` and 178-band 3D metal `Cu_4x4x4_Ni`) loaded and matched cleanly in unmodified `wt.x` to `5.0×10⁻¹⁰ – 1.3×10⁻⁹ eV`, and **all `3 / 3` native `ChkExport` models** (`hBN`, `MoTe2_SOC`, `Bi2Se3_SOC`) ran cleanly in unmodified `postw90.x` with `< 10⁻⁷` DOS integral accuracy and physical Berry curvature / Spin Hall Conductivity outputs.
