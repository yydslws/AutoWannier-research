# AutoWannier Property-Aware Framework Development Plan

This document records the Phase 0 codebase audit, verified capability matrix, target architecture, and milestone roadmap (`P0 -> P1 -> P2 -> P3`). Since `2026-12-13` (post-`archive/pre-physics-split-1213`), Wannier model construction is consolidated exclusively in the Julia builder (`./autowannier` → `workflow/fewband.jl`), while all downstream physics calculators, operators, adapters, external backends, and error decomposition live cleanly in top-level `physics/`.

See also: [Conventions & Status Taxonomy](property_conventions.md) · [Theory & Derivations](property_theory.md) · [Validation Report](property_validation.md) · [Property-Aware Wannierization](property_wannierization.md) · [Benchmarks](property_benchmarks.md) · [Limitations & Blockers](property_limitations.md) · [Progress Log](property_progress.md) · [Existing Capability Matrix](capability-matrix.md) · [Known Limitations](KNOWN-LIMITATIONS.md)

## Verified Phase 0 Capability Matrix

| Capability Area | Baseline Status (`ae73f31`) | Completed Status (`P0 -> P3`) | Evidence & Verified Boundaries | Local Blocker |
|---|---|---|---|---|
| **DeepH v0/v1 IR & Input Validation** | Working | Working (`P0`) | DeepH v0/v1 HDF5 & `.npz`, `split_hkb` shard rejection, Hermiticity, $S(\Gamma)$ positive-definiteness, 4 spin modes (`test_adapters_and_backends.py`) | None |
| **Portable Eigensolvers** | Working (Dense/Sparse); Blocked (PETSc/MKL) | Working (Dense/Sparse); Blocked (PETSc/MKL) | `DenseScipyBackend` + `SparseShiftInvertBackend` verified on macOS; `ExternalSubprocessBackend` verified via mock solver | No local `julia`, MKL, PETSc/SLEPc |
| **Wannier Construction (`aw_next build`)** | Working | Upgraded (`P0`, `P2`, `P3`) | 1D/2D/3D stencils, SCDM/PDWF/Joint/Isolated MLWF, TRS Kramers gate, $J_H$ smoothness regularization, `--target-property` & `--auto-refine` | Julia CLI `./autowannier` blocked (`julia` missing) |
| **Exact PAO Overlaps & `R_pos`** | Partial / Small-cell only | Upgraded (`P0`, `P3`) | `tools/exact_overlaps.py` dense + `--format csr`, `AW_PAO_DIR`, `l <= 4`, `aw_next.adapters.deeph.load_exact_overlaps_h5` + `pipeline.py` hook | `tests/MoTe2*/preprocessed` lack `.pao`/`openmx.dat` |
| **Spin Operators (`Sx, Sy, Sz`, `.spn`)** | Missing | Implemented (`P0`) | `aw_next.operators.build_ao_spin_operators`, $S$-metric projection, `write_spn`/`read_spn` | None (algorithmic) |
| **Downstream `physics_check.py`** | Defect-ridden | Refactored (`P0`) | Unified onto `aw_next.metrics.run_physics_check` with all 13 defects fixed and 4-axis `PropertyStatus` | None (algorithmic) |
| **Property Calculators (P1–P2)** | Missing | Implemented & Validated (`P1`, `P2`) | 40 registered properties across `electronic`, `transport`, `topology`, `magnetism`, `optics`, `quantum_geometry` | None (algorithmic) |
| **External Backends (W90/WB/WT/Z2Pack/HopTB)** | Partial (Julia W90 bridge only) | Adapters & Server Script Ready (`P2`, `P3`) | `aw_next/backends/external.py` + `scripts/server_cross_validate_backends.py` (cleanly skips unavailable tools locally) | `wannier90.x`, `postw90.x`, `wt.x`, `wannierberri`, `z2pack`, `julia` missing |
| **Property-Aware Wannierization & `property` CLI** | Missing | Implemented (`P2`, `P3`) | `aw_next/refine.py`, unified `aw_next property` CLI, `tools/property_benchmark.py`, and HPC scripts under `scripts/server_*` | Large DFT/supercell workloads require remote HPC server |

## Implemented Module Architecture (`physics/` & Tools)

1. **Core & Conventions (`P0`)**:
   - `physics/constants.py` — Physical constants, unit conversions, Fourier/sign conventions.
   - `physics/status.py` — 8-value status taxonomy (`STATUS_VALUES`) & `PropertyStatus`.
   - `physics/model.py` — Unified `WannierModel` & `ProjectedOperatorRecord` without silent zero-filling or `0.0` eV Fermi energy defaults.
   - `physics/interpolation.py` — Shared `WannierInterpolator` supporting $S=I$ Wannier and $S(\mathbf{k})\ne I$ AO models, degenerate clustering, $\tilde{D}_\alpha$, 4-term Berry curvature, signed effective mass tensor, FHS Chern, Wilson loop $\mathbb{Z}_2$, lattice-agnostic TRIMs & $k$-paths.
   - `physics/operators.py` — $S$-metric AO-to-Wannier projection with dual-grid (training + off-grid) verification, spin/atom/orbital/layer/sublattice/symmetry/energy-weighted/covariant/orbital-moment builders, `.spn` I/O.
   - `physics/wannier_io.py` — Wannier90 `hr.dat`, `tb.dat`, `centres.xyz`, `.spn` I/O and Wigner–Seitz cell utilities.
   - `physics/analytical_models.py` — Level 1 analytical tight-binding and non-orthogonal $S \ne I$ toy models with exact reference functions.
   - `tools/physics_check.py` & `tools/exact_overlaps.py` — Canonical downstream check CLI and PAO exact overlap generator (`--format csr`, `AW_PAO_DIR`, `l <= 4`).
2. **Core Property Calculators (`P1`)**:
   - `physics/properties/{__init__,registry,electronic,transport,topology,magnetism}.py` (27 calculators).
3. **Optics, Quantum Geometry, External Backends & Error Analysis (`P2`)**:
   - `physics/properties/{optics,quantum_geometry}.py` (13 calculators, 40 total).
   - `physics/backends/external.py` & `physics/error_analysis.py` (`select_property_targets`, `decompose_property_error`, `evaluate_property_aware_objective`).
4. **Unified `property` CLI, Level 3 Benchmarks & Server Scripts (`P3`)**:
   - `physics/{cli,property_runner}.py` & `./autowannier` — Unified `./autowannier property` and `./autowannier check` entrypoints (Wannier construction via Julia `./autowannier` → `workflow/fewband.jl`).
   - `tools/property_benchmark.py` — Level 3 wall-clock and `tracemalloc` scaling benchmark suite.
   - `scripts/server_run_dft_properties.sh` — PBS/SLURM-ready DFT/DeepH -> exact CSR overlaps -> Julia `./autowannier` build -> strict property validation runner.
   - `scripts/server_run_large_supercell.py` — Server-scale supercell / TBG / moire Julia Wannierization, unfolding, flat-band/QGT/form-factors, and compression-vs-accuracy sweeps.
   - `scripts/server_cross_validate_backends.py` — External-backend (`wannier90`/`postw90`, `wannierberri`, `wanniertools`, `hoptb`, `z2pack`) & dual AO-vs-Wannier cross-validation runner.

## Milestone Status (`P0 -> P3`)

- **P0 (Completed, `6eee1e5`)**: Repository audit, `physics_check.py` 13 defect repairs, `WannierModel`, `PropertyStatus`, `WannierInterpolator`, `operators.py`, CSR exact overlaps, `.spn` export, Level 1 analytical models.
- **P1 (Completed, `2565bab`)**: Electronic structure, CRTA Boltzmann transport, topology, magnetism/spin calculators + Level 1 & Level 2 (`tests/MoTe2`, `tests/MoTe2_soc`) validation.
- **P2 (Completed, `732e79b`)**: Optics/nonlinear response, quantum geometry/moire, optional external adapters (`wannier90`, `wannierberri`, `wanniertools`, `hoptb`, `z2pack` gracefully marked `unsupported` locally when absent), property-aware refinement controller.
- **P3 (Completed, `9668d96`)**: Unified `property` CLI, `--target-property`/`--auto-refine`, Level 3 scaling benchmarks (`tools/property_benchmark.py`), reproducible HPC server scripts (`scripts/server_*`), and full documentation (`docs/property_{benchmarks,limitations,development_plan,progress}.md`).
