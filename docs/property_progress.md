# AutoWannier Property Framework Progress Log

Chronological implementation, verification, blocker, and commit log on branch `agy/aw-next-prototype`.

See also: [Development Plan](property_development_plan.md) · [Conventions](property_conventions.md) · [Theory & Derivations](property_theory.md) · [Property-Aware Wannierization](property_wannierization.md) · [Validation Report](property_validation.md) · [Overall Status](STATUS.md)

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

## Milestone P2 — Optical/Nonlinear, Quantum Geometry, External Backends & Property-Aware Refinement

- **Implemented modules**:
  - `autowannier_prototype/aw_next/properties/optics.py`: 8 optical and nonlinear response calculators (`jdos`, `linear_optics`, `shift_current`, `injection_current`, `shg`, `nonlinear_hall`, `cpge`, `magneto_optics`) with 2D sheet vs 3D bulk normalization, generalized covariant derivatives, and independent-particle (RPA/exciton-free) caveats.
  - `autowannier_prototype/aw_next/properties/quantum_geometry.py`: 5 quantum-geometry and moire calculators (`flat_band_analysis`, `quantum_metric_qgt`, `form_factors`, `layer_valley_analysis`, `moire_compression`) enforcing QGT PSD and Cauchy–Schwarz bounds ($g_{\alpha\alpha}g_{\beta\beta} - g_{\alpha\beta}^2 \ge \frac{1}{4}\Omega_{\alpha\beta}^2$).
  - `autowannier_prototype/aw_next/backends/external.py`: `detect_external_backends()`, reproducible input preparation matching `workflow/w90_bridge.jl` conventions (`prepare_wannier90_inputs`, `prepare_wanniertools_inputs`, `prepare_hoptb_inputs`, `prepare_z2pack_inputs`), `run_external_backend()` (honest `unsupported` + blocker status when tools are absent locally), and `cross_validate_ao_vs_wannier()` dual $S$-metric AO-vs-Wannier validation.
  - `autowannier_prototype/aw_next/refine.py`: `PropertyTargetSpec` & `select_property_targets()`, 3-way `decompose_property_error()` (`modeling` vs `operator` vs `integration`), gauge-invariant multi-term `evaluate_property_aware_objective()`, and outer `refine_model_for_property()` refinement controller.
- **Registered Properties (40 total across P1 + P2)**:
  - P2 `optics` (8): `cpge`, `injection_current`, `jdos`, `linear_optics`, `magneto_optics`, `nonlinear_hall`, `shg`, `shift_current`
  - P2 `quantum_geometry` (5): `flat_band_analysis`, `form_factors`, `layer_valley_analysis`, `moire_compression`, `quantum_metric_qgt`
- **Documentation**:
  - [`docs/property_theory.md`](property_theory.md): derivations for $S$-metric projection, $\tilde{D}_\alpha$, 4-term WYSV06 Berry curvature, Wilson loop / QGT, Boltzmann CRTA, SHC, modern-theory orbital magnetization, and linear/nonlinear optics.
  - [`docs/property_wannierization.md`](property_wannierization.md): property-aware target selection, error-decomposition feedback loop, multi-term gauge-invariant objective, outer refinement controller, and external backend cross-validation.
- **Local External Backend Blockers**:
  - `detect_external_backends()` reports `0/9` locally available (`wannier90.x`, `postw90.x`, `wt.x`, `julia` + `HopTB.jl`, `wannierberri`, `z2pack`, `pythtb`, `tbmodels`, `ase` all absent locally); all unavailable backends prepare reproducible runnable inputs and return `execution="unsupported"` without mocking outputs.
- **P2 Verification**:
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -v autowannier_prototype/tests/test_p2_external_and_refine.py`: PASS (`11 passed in 14.23s`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -v autowannier_prototype/tests/test_p2_optics_and_quantum_geometry.py`: PASS (`7 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -q autowannier_prototype/tests`: PASS (`86 passed in 99.53s`)
  - `python3 tools/check_repository.py`: PASS (`exit 0`, checked 17 experiment groups and 141 Markdown documents)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/structured -v`: PASS (`26 passed`)

## Milestone P1 — Property Registry, Electronic, Transport, Topology & Magnetism

- **P1 local commit**: `2565bab`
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

## Milestone P2 — Optical/Nonlinear, Quantum Geometry, External Backends & Property-Aware Refinement

- **Implemented modules**:
  - `autowannier_prototype/aw_next/properties/optics.py`: 8 optical and nonlinear response calculators (`jdos`, `linear_optics`, `shift_current`, `injection_current`, `shg`, `nonlinear_hall`, `cpge`, `magneto_optics`) with 2D sheet vs 3D bulk normalization, generalized covariant derivatives, and independent-particle (RPA/exciton-free) caveats.
  - `autowannier_prototype/aw_next/properties/quantum_geometry.py`: 5 quantum-geometry and moire calculators (`flat_band_analysis`, `quantum_metric_qgt`, `form_factors`, `layer_valley_analysis`, `moire_compression`) enforcing QGT PSD and Cauchy–Schwarz bounds ($g_{\alpha\alpha}g_{\beta\beta} - g_{\alpha\beta}^2 \ge \frac{1}{4}\Omega_{\alpha\beta}^2$).
  - `autowannier_prototype/aw_next/backends/external.py`: `detect_external_backends()`, reproducible input preparation matching `workflow/w90_bridge.jl` conventions (`prepare_wannier90_inputs`, `prepare_wanniertools_inputs`, `prepare_hoptb_inputs`, `prepare_z2pack_inputs`), `run_external_backend()` (honest `unsupported` + blocker status when tools are absent locally), and `cross_validate_ao_vs_wannier()` dual $S$-metric AO-vs-Wannier validation.
  - `autowannier_prototype/aw_next/refine.py`: `PropertyTargetSpec` & `select_property_targets()`, 3-way `decompose_property_error()` (`modeling` vs `operator` vs `integration`), gauge-invariant multi-term `evaluate_property_aware_objective()`, and outer `refine_model_for_property()` refinement controller.
- **Registered Properties (40 total across P1 + P2)**:
  - P2 `optics` (8): `cpge`, `injection_current`, `jdos`, `linear_optics`, `magneto_optics`, `nonlinear_hall`, `shg`, `shift_current`
  - P2 `quantum_geometry` (5): `flat_band_analysis`, `form_factors`, `layer_valley_analysis`, `moire_compression`, `quantum_metric_qgt`
- **Documentation**:
  - [`docs/property_theory.md`](property_theory.md): derivations for $S$-metric projection, $\tilde{D}_\alpha$, 4-term WYSV06 Berry curvature, Wilson loop / QGT, Boltzmann CRTA, SHC, modern-theory orbital magnetization, and linear/nonlinear optics.
  - [`docs/property_wannierization.md`](property_wannierization.md): property-aware target selection, error-decomposition feedback loop, multi-term gauge-invariant objective, outer refinement controller, and external backend cross-validation.
- **Local External Backend Blockers**:
  - `detect_external_backends()` reports `0/9` locally available (`wannier90.x`, `postw90.x`, `wt.x`, `julia` + `HopTB.jl`, `wannierberri`, `z2pack`, `pythtb`, `tbmodels`, `ase` all absent locally); all unavailable backends prepare reproducible runnable inputs and return `execution="unsupported"` without mocking outputs.
- **P2 Verification**:
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -v autowannier_prototype/tests/test_p2_external_and_refine.py`: PASS (`11 passed in 14.23s`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -v autowannier_prototype/tests/test_p2_optics_and_quantum_geometry.py`: PASS (`7 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -q autowannier_prototype/tests`: PASS (`86 passed in 99.53s`)
  - `python3 tools/check_repository.py`: PASS (`exit 0`, checked 17 experiment groups and 141 Markdown documents)
