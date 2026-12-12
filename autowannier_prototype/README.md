# `aw_next` — AutoWannier Software Prototype

`aw_next` is a clean, modular Python 3.12 software prototype implementing the redesigned AutoWannier architecture:

- **Canonical Tight-Binding IR (`aw_next.ir`)**: Decouples DeepH/DFT input formats from eigensolvers, Wannierization, search, and evaluation.
- **Unified DeepH Adapter (`aw_next.adapters.deeph`)**:
  - DeepH v0 (`lat.dat`, `rlat.dat`, `site_positions.dat`, `orbital_types.dat`, `element.dat`, `hamiltonians*.h5`, `overlaps.h5`, `info.json`, including compound `{'r', 'i'}` complex dtypes).
  - DeepH v1 (`POSCAR`, `info.json`, `hamiltonian*.h5`, `overlap.h5`, optional CSR `position_matrix.h5`, pre-doubled & un-doubled spinful overlap blocks).
  - `.npz` + JSON interchange fallback when `h5py` is not installed.
  - `split_hkb` shard detection (`ERR_INPUT_FORMAT`), `DeepH-dock` subprocess bridge (`--from-dft`), and full Hermiticity / $S(\Gamma)$ positive-definiteness / periodicity / spin & TRS checks.
- **Portable Eigensolver Backends (`aw_next.backends.eigensolver`)**:
  - `DenseScipyBackend`: `scipy.linalg.eigh` + exact Sylvester inertia via `scipy.linalg.ldl` ($LDL^T$).
  - `SparseShiftInvertBackend`: `scipy.sparse.linalg.splu` + `eigsh` shift-invert around $\sigma = E_F$ with adaptive window bracketing and explicit `ERR_INERTIA_UNAVAILABLE` guard for unbounded `count:N` when $n > n_{\text{dense}}$.
  - `ExternalSubprocessBackend`: file-exchange protocol compatible with `petsc_slepc_solver.py`.
- **Wannierization Core (`aw_next.wannier`)**:
  - Uniform $k$-mesh, 1D/2D/3D nonnegative $b$-vector stencil, midpoint & exact-overlap interface, Cauchy-Schwarz SVD contraction clamping.
  - SCDM (`erfc`, `gaussian`, `isolated`; `lowdin`, `pao`, `mulliken`; exact frozen-subspace completion) and symmetry-preserving PDWF shell projection.
  - Standard & log MV spread $\Omega = \Omega_I + \tilde{\Omega}$ with exact analytical gradients on the Stiefel/Grassmann manifold, Riemannian CG / L-BFGS, and damped SMV / joint manifold disentanglement.
  - Standard `wannier90_hr.dat`, `wannier90_tb.dat` (exact AO `position_matrix.h5` or finite-difference fallback), and `wannier90_centres.xyz` exporters.
- **Multi-Fidelity Search (`aw_next.search`)**: `CandidateGenerator` + `SuccessiveHalvingScheduler` with `search_log.jsonl` provenance and strict selection vs. holdout separation.
- **Multi-Dimensional Evaluation (`aw_next.metrics`)**: Holdout RMS/max/percentiles, constrained & unconstrained Hungarian matching, Fermi-weighted $\eta_2$, per-orbital spreads $\Omega_n$, real-space decay, orbital character projection fidelity, TRS auditing, `position_operator_quality`, and downstream `check` observables.

## Quick Start

```bash
# Run test suite inside the provisioned uv environment
.venv/bin/python -m pytest -v tests

# Validate a DeepH directory
.venv/bin/python -m aw_next validate <deeph_dir>

# Build Wannier tight-binding model
.venv/bin/python -m aw_next build <deeph_dir> -o <out_dir> --target auto

# Check downstream physical observables
.venv/bin/python -m aw_next check <out_dir>
```
