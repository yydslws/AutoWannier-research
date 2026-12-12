# AutoWannier Property-Aware Framework Development Plan

This document records the Phase 0 codebase audit, verified capability matrix, target architecture, and milestone roadmap (`P0 -> P1 -> P2 -> P3`) on branch `agy/aw-next-prototype`.

See also: [Conventions & Status Taxonomy](property_conventions.md) · [Progress Log](property_progress.md) · [Existing Capability Matrix](capability-matrix.md) · [Known Limitations](KNOWN-LIMITATIONS.md)

## Verified Phase 0 Capability Matrix

| Capability Area | Baseline Status (`ae73f31`) | Evidence & Verified Boundaries | Local Blocker |
|---|---|---|---|
| **DeepH v0/v1 IR & Input Validation** | Working | DeepH v0/v1 HDF5 & `.npz`, `split_hkb` shard rejection, Hermiticity, $S(\Gamma)$ positive-definiteness, 4 spin modes (`test_adapters_and_backends.py`) | None |
| **Portable Eigensolvers** | Working (Dense/Sparse); Blocked (PETSc/MKL) | `DenseScipyBackend` + `SparseShiftInvertBackend` verified on macOS; `ExternalSubprocessBackend` verified via mock solver | No local `julia`, MKL, PETSc/SLEPc |
| **Wannier Construction (`aw_next build`)** | Working | 1D/2D/3D stencils, SCDM/PDWF/Joint/Isolated MLWF, TRS Kramers gate, $J_H$ smoothness regularization | Julia CLI `./autowannier` blocked (`julia` missing) |
| **Exact PAO Overlaps & `R_pos`** | Partial -> Upgraded in P0 | `tools/exact_overlaps.py` dense + CSR support; `aw_next.adapters.deeph.load_exact_overlaps_h5` + `pipeline.py` hook | `tests/MoTe2*/preprocessed` lack `.pao`/`openmx.dat` |
| **Spin Operators (`Sx, Sy, Sz`, `.spn`)** | Missing -> Implemented in P0 | `aw_next.operators.build_ao_spin_operators`, $S$-metric projection, `write_spn`/`read_spn` | None (algorithmic) |
| **Downstream `physics_check.py`** | Defect-ridden -> Refactored in P0 | Unified onto `aw_next.metrics.run_physics_check` with all 13 defects fixed and 4-axis `PropertyStatus` | None (algorithmic) |
| **Property Calculators (P1–P2)** | Planned (`P1`, `P2`) | Electronic structure, transport, topology, magnetism (`P1`); optics, quantum geometry/moire (`P2`) | None (algorithmic) |
| **External Backends (W90/WB/WT/Z2Pack/HopTB)** | Partial (Julia W90 bridge only) | `workflow/w90_bridge.jl` exists; Python adapters planned in `P2` | `wannier90.x`, `postw90.x`, `wt.x`, `wannierberri`, `z2pack`, `julia` missing |
| **Property-Aware Wannierization & `property` CLI** | Planned (`P2`, `P3`) | Outer refinement controller (`P2`) and `aw_next property` CLI + server HPC scripts (`P3`) | Large DFT/supercell workloads require remote HPC server |

## Target Module Architecture (`autowannier_prototype/aw_next/`)

1. **Core & Conventions (`P0`)**:
   - `constants.py` — Physical constants, unit conversions, Fourier/sign conventions.
   - `status.py` — 8-value status taxonomy (`STATUS_VALUES`) & `PropertyStatus`.
   - `model.py` — Unified `WannierModel` & `ProjectedOperatorRecord` without silent zero-filling or `0.0` eV Fermi energy defaults.
   - `interpolation.py` — Shared `WannierInterpolator` supporting $S=I$ Wannier and $S(\mathbf{k})\ne I$ AO models, degenerate clustering, $\tilde{D}_\alpha$, 4-term Berry curvature, signed effective mass tensor, FHS Chern, Wilson loop $\mathbb{Z}_2$, lattice-agnostic TRIMs & $k$-paths.
   - `operators.py` — $S$-metric AO-to-Wannier projection with dual-grid (training + off-grid) verification, spin/atom/orbital/layer/sublattice/symmetry/energy-weighted/covariant/orbital-moment builders, `.spn` I/O.
   - `analytical_models.py` — Level 1 analytical tight-binding and non-orthogonal $S \ne I$ toy models with exact reference functions.
2. **Core Property Calculators (`P1`)**:
   - `properties/{registry,electronic,transport,topology,magnetism}.py`.
3. **Optics, Quantum Geometry, External Backends & Refinement (`P2`)**:
   - `properties/{optics,quantum_geometry}.py`, `backends/external.py`, `refine.py`.
4. **Unified `property` CLI, Benchmarks & Server Scripts (`P3`)**:
   - `cli.py`, `config.py`, `tools/property_benchmark.py`, `scripts/server_*`.

## Milestone Roadmap & Local-vs-Server Boundaries

- **P0**: Repository audit, `physics_check.py` 13 defect repairs, `WannierModel`, `PropertyStatus`, `WannierInterpolator`, `operators.py`, CSR exact overlaps, `.spn` export, Level 1 analytical models.
- **P1**: Electronic structure, CRTA Boltzmann transport, topology, magnetism/spin calculators + Level 1 & Level 2 (`tests/MoTe2`, `tests/MoTe2_soc`) validation.
- **P2**: Optics/nonlinear response, quantum geometry/moire, optional external adapters (`wannier90`, `wannierberri`, `wanniertools`, `hoptb`, `z2pack` gracefully marked `unsupported` locally when absent), property-aware refinement controller.
- **P3**: Unified `property` CLI, `--target-property`/`--auto-refine`, Level 3 scaling benchmarks, and reproducible server scripts for HPC DFT/supercell workloads.
