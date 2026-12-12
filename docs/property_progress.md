# AutoWannier Property Framework Progress Log

Chronological implementation, verification, blocker, and commit log on branch `agy/aw-next-prototype`.

See also: [Development Plan](property_development_plan.md) · [Conventions](property_conventions.md) · [Validation Report](property_validation.md) · [Overall Status](STATUS.md)

## Milestone P0 — Core, Physics-Check Fixes & Analytical Foundation

- **Base commit**: `ae73f31`
- **P0 local commit**: `6eee1e5`
- **Implemented modules**:
  - `autowannier_prototype/aw_next/constants.py`: physical constants, unit conversions, and Fourier/sign conventions.
  - `autowannier_prototype/aw_next/status.py`: 8-value status taxonomy, `PropertyStatus`, and `aggregate_status`.
  - `autowannier_prototype/aw_next/model.py`: `WannierModel`, `ProjectedOperatorRecord`, strict `from_tb_dat`/`from_hr_dat`/`from_wannier_dir`/`from_tight_binding_ir`/`from_analytical` loaders (no silent zero-filling of `r_R`, no silent `0.0` eV Fermi energy default), `H(-R)==H(R)^H` Hermiticity checks, `deg > 0` checks, and `H(R)`+dispersion dimensionality detection.
  - `autowannier_prototype/aw_next/interpolation.py`: `WannierInterpolator` supporting $S=I$ and $S(\mathbf{k})\ne I$, degenerate-subspace $\tilde{D}_\alpha$, 4-term Berry curvature (`exact_continuum_ao` vs `tight_binding_diagonal_or_tb_only` vs `finite_diff_fallback` vs `missing` rules, fixed $+2\operatorname{Im}$ DD and $-2\operatorname{Im}$ AA signs), signed effective mass tensor with eigenvectors and step convergence, FHS Chern (`-np.angle` fix + $S$-metric link overlap + gap/mesh convergence), Wilson loop $\mathbb{Z}_2$ for arbitrary periodic 2D planes + 3D $(\nu_0;\nu_1\nu_2\nu_3)$, lattice-agnostic TRIMs and $k$-paths.
  - `autowannier_prototype/aw_next/operators.py`: $S$-metric AO-to-Wannier projection with dual-grid (training + off-grid) verification, spin operator builders across all 4 spin modes, atom/orbital/layer/sublattice/symmetry/energy-weighted/covariant/orbital-moment operators, and Wannier90 `.spn` I/O.
  - `autowannier_prototype/aw_next/analytical_models.py`: Level 1 analytical models (1D chain, SSH 1D, Massive Dirac 2D, Haldane 2D, QWZ 2D, Kane-Mele 2D, Rashba 2D, anisotropic rotated parabolic semiconductor, flat-band toy, non-orthogonal $S \ne I$ toy).
  - `autowannier_prototype/aw_next/{ir.py,adapters/deeph.py,wannier/export.py,pipeline.py,metrics.py}`, `tools/physics_check.py`, and `tools/exact_overlaps.py`: unified canonical `run_physics_check`, fixed all 13 verified defects, wired CSR/dense `load_exact_overlaps_h5` and `.spn` export in `pipeline.py`, upgraded `exact_overlaps.py` with `--format csr`, `AW_PAO_DIR`, `l <= 4` (`g`-shell), and `dist >= cut[i] + cut[j]` early exit.
- **Local Blockers**:
  - `julia`, `wannier90.x`, `postw90.x`, `wt.x`, `wannierberri`, `z2pack`, `pythtb`, `tbmodels`, `ase` are not installed locally; `w003` cluster unreachable.
  - `tests/MoTe2/preprocessed` and `tests/MoTe2_soc/preprocessed` lack `.pao` and `openmx.dat` files for live PAO overlap integration.
- **P0 Verification (`6eee1e5`)**:
  - `python3 tools/check_repository.py`: PASS (`Checked 17 experiment groups and 138 Markdown documents.`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -q autowannier_prototype/tests`: PASS (`53 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/cli -p 'test_physics_check.py' -v`: PASS (`7 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/cli -p 'test_exact_overlaps.py' -v`: PASS (`8 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/structured -v`: PASS (`26 passed`)

## Milestone P1 — Property Registry, Electronic, Transport, Topology & Magnetism

- **Implemented modules**:
  - `autowannier_prototype/aw_next/properties/registry.py`: `PropertySpec` dataclass and `PropertyRegistry` with automatic pre-checks for dimension compatibility, required `fermi_energy_eV` (never defaulted to `0.0`), and required operators (`r_R`, `spin_R`, `S_R`, `orbital_moment_R`, `extra_operators_R`), returning canonical JSON-serializable payloads with 4-axis `PropertyStatus`.
  - `autowannier_prototype/aw_next/properties/__init__.py`: `get_default_registry()` and `compute_property()` auto-registering `electronic`, `transport`, `topology`, and `magnetism` (plus graceful optional imports for P2 `optics` and `quantum_geometry`).
  - `autowannier_prototype/aw_next/properties/electronic.py`: 10 calculators (`bands`, `dos`, `pdos_fat_bands` with explicit `"mulliken"` vs `"lowdin"` non-orthogonal conventions, `fermi_and_carriers`, `band_edges_and_gaps` with continuous Nelder-Mead edge refinement, `effective_mass`, `fermi_surface`, `vhs_lifshitz`, `band_unfolding` with $S$-metric projection, `ipr`).
  - `autowannier_prototype/aw_next/properties/transport.py`: 2 CRTA Boltzmann calculators (`boltzmann_crta`, `transport_scan`) with explicit 2D sheet vs 3D bulk normalization, Seebeck tensor, $\kappa_e/\tau$, Drude weight, Wiedemann-Franz consistency, and strict `sigma_absolute = None` / `mobility_absolute = None` (`CRTA_tau_unspecified`) whenever `tau_s is None`.
  - `autowannier_prototype/aw_next/properties/topology.py`: 10 calculators (`berry_curvature_grid`, `zak_phase`, `chern`, `z2`, `ahc`, `berry_curvature_dipole`, `topological_nodes`, `slab_surface_spectrum`, `mirror_chern`, `wannier_gauge_obstruction`).
  - `autowannier_prototype/aw_next/properties/magnetism.py`: 5 calculators (`spin_bands_and_dos`, `spin_texture`, `spin_magnetic_moment`, `spin_berry_and_shc` with explicit $J^\gamma_\alpha = \frac{1}{2}\{S_\gamma, v_\alpha\}$, `orbital_magnetization`).
  - **Bug fix during P1**: Updated `detect_dimensionality` in `autowannier_prototype/aw_next/model.py` (and `autowannier_prototype/aw_next/adapters/deeph.py` symmetry/dispersion handling) to probe off-$\Gamma$ $k$-points (`0.5 * b_ax` plus generic interior $k$-samples) so bands with $E(\pi/a) = E(0)$ (e.g., $\cos(2ka)$ or symmetric multi-band folding) are never misclassified as non-periodic.
- **Registered Properties (27 total)**:
  - `electronic` (10): `bands`, `dos`, `pdos_fat_bands`, `fermi_and_carriers`, `band_edges_and_gaps`, `effective_mass`, `fermi_surface`, `vhs_lifshitz`, `band_unfolding`, `ipr`
  - `transport` (2): `boltzmann_crta`, `transport_scan`
  - `topology` (10): `ahc`, `berry_curvature_dipole`, `berry_curvature_grid`, `chern`, `mirror_chern`, `slab_surface_spectrum`, `topological_nodes`, `wannier_gauge_obstruction`, `z2`, `zak_phase`
  - `magnetism` (5): `orbital_magnetization`, `spin_bands_and_dos`, `spin_berry_and_shc`, `spin_magnetic_moment`, `spin_texture`
- **P1 Verification**:
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -q autowannier_prototype/tests`: PASS (`68 passed in 61.86s`, covering P0 + `test_p1_electronic_and_transport.py`, `test_p1_topology_and_magnetism.py`, `test_p1_mote2_material.py`)
  - `python3 tools/check_repository.py`: PASS (`exit 0`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/structured -v`: PASS (`26 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/cli -p 'test_physics_check.py' -v`: PASS (`7 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/cli -p 'test_exact_overlaps.py' -v`: PASS (`8 passed`)
