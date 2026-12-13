# AutoWannier Property Framework Progress Log

Chronological implementation, verification, blocker, and commit log on branch `agy/aw-next-prototype`.

See also: [Development Plan](property_development_plan.md) · [Conventions](property_conventions.md) · [Theory & Derivations](property_theory.md) · [Property-Aware Wannierization](property_wannierization.md) · [Validation Report](property_validation.md) · [Benchmarks](property_benchmarks.md) · [Limitations & Blockers](property_limitations.md) · [Overall Status](STATUS.md)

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
- **Registered Properties (27 total in P1)**:
  - `electronic` (10): `bands`, `dos`, `pdos_fat_bands`, `fermi_and_carriers`, `band_edges_and_gaps`, `effective_mass`, `fermi_surface`, `vhs_lifshitz`, `band_unfolding`, `ipr`
  - `transport` (2): `boltzmann_crta`, `transport_scan`
  - `topology` (10): `ahc`, `berry_curvature_dipole`, `berry_curvature_grid`, `chern`, `mirror_chern`, `slab_surface_spectrum`, `topological_nodes`, `wannier_gauge_obstruction`, `z2`, `zak_phase`
  - `magnetism` (5): `orbital_magnetization`, `spin_bands_and_dos`, `spin_berry_and_shc`, `spin_magnetic_moment`, `spin_texture`
- **P1 Verification (`2565bab`)**:
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -q autowannier_prototype/tests`: PASS (`68 passed in 61.86s`, covering P0 + `test_p1_electronic_and_transport.py`, `test_p1_topology_and_magnetism.py`, `test_p1_mote2_material.py`)
  - `python3 tools/check_repository.py`: PASS (`exit 0`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/structured -v`: PASS (`26 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/cli -p 'test_physics_check.py' -v`: PASS (`7 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/cli -p 'test_exact_overlaps.py' -v`: PASS (`8 passed`)

## Milestone P2 — Optical/Nonlinear, Quantum Geometry, External Backends & Property-Aware Refinement

- **P2 local commit**: `732e79b`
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
- **P2 Verification (`732e79b`)**:
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -v autowannier_prototype/tests/test_p2_external_and_refine.py`: PASS (`11 passed in 14.23s`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -v autowannier_prototype/tests/test_p2_optics_and_quantum_geometry.py`: PASS (`7 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -q autowannier_prototype/tests`: PASS (`86 passed in 99.53s`)
  - `python3 tools/check_repository.py`: PASS (`exit 0`, checked 17 experiment groups and 141 Markdown documents)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/structured -v`: PASS (`26 passed`)

## Milestone P3 — Unified `property` CLI, Level 3 Benchmarks, Server Scripts & Final Docs

- **P3 local commit**: `9668d96`
- **Implemented modules & scripts**:
  - `autowannier_prototype/aw_next/{cli,config,pipeline}.py`: unified `property` CLI subcommand (`--properties`, `--fermi-energy`, `--kmesh`, `--tau-s`, `--spin-down`, `--ao`, `--compare-ao`, `--out-dir`, `--out`, `--formats`, `--strict`) with structured JSON, CSV, HDF5 (with `.npz` fallback when `h5py` is absent), `plot_data`, and `repro_config` exports; plus `build --target-property <prop>` and `--auto-refine` wired into `parse_target_spec` / `resolve_build_config` / `build_command`.
  - `autowannier`: updated POSIX shell wrapper to route `autowannier property ...` to `python3 -m aw_next property ...` cleanly without requiring `julia`.
  - `autowannier_prototype/aw_next/backends/external.py`: fixed `cross_validate_ao_vs_wannier()` `mu_grid` / required-argument parameter passing across property calculators.
  - `tools/property_benchmark.py`: Level 3 performance & scaling benchmark CLI (`--out-json`, `--out-md`, `--quick`, `--skip-mote2`) measuring `time.perf_counter()` wall-clock runtime and `tracemalloc` peak Python heap.
  - `scripts/server_run_dft_properties.sh`: PBS/SLURM-ready end-to-end runner (`docs/data-locations.json` `--material` lookup, `AW_PAO_DIR` / `--pao-dir`, `tools/exact_overlaps.py --format csr`, `aw_next build --target-property <prop> --auto-refine`, `aw_next property --compare-ao ... --strict --out-dir ... --out ...`, `tools/physics_check.py --strict`).
  - `scripts/server_run_large_supercell.py`: server-scale supercell / TBG / moire Wannierization, band unfolding, flat-band analysis, QGT/form-factors, and `moire_compression` sweep driver (`--dry-run` verified).
  - `scripts/server_cross_validate_backends.py`: external-backend (`wannier90`/`postw90`, `wannierberri`, `wanniertools`, `hoptb`, `z2pack`) & dual AO-vs-Wannier cross-validation driver cleanly marking unavailable tools `unsupported`.
- **Documentation**:
  - [`docs/property_benchmarks.md`](property_benchmarks.md): genuine local Level 3 benchmark measurements (`--quick` and full local runs on `732e79b`), scaling analysis, and HPC server script usage.
  - [`docs/property_limitations.md`](property_limitations.md): verified physics boundaries (IPA/no-exciton optics, CRTA no fabricated mobility without $\tau$, TB vs continuum completeness $Q_W$, spin-dependent overlap approximation), local environment blockers, and non-production caveats.
  - [`docs/property_development_plan.md`](property_development_plan.md): updated capability matrix, module layout, and `P0 -> P3` completion status.
- **Real Local Level 3 Benchmark Summary (`tools/property_benchmark.py`)**:
  - Measured on `macOS-15.7.7-arm64-arm-64bit`, Python `3.12.8`, 10 CPUs (`--quick` ~30 s; full mode ~65 s):
    - `synth_nw64_wann_I` ($n_w = 64$, $24\times 24\times 1$, $N_k = 576$): `solve_k = 0.3165 s` (`180.45 MiB` peak) vs non-orthogonal `synth_nw64_ao_S`: `solve_k = 0.4475 s` (`216.45 MiB` peak).
    - `MoTe2` ($12\times 12\times 1$, $N_k = 144$): `MoTe2_AO_52` (`solve_k = 0.0833 s`, `eval_E_vel = 0.3934 s`, `35.87 MiB` peak) vs `MoTe2_Wannier_11` (`solve_k = 0.0016 s`, **$52\times$ faster**; `eval_E_vel = 0.0036 s`, **$109\times$ faster**; `1.56 MiB` peak, **$23\times$ smaller**).
    - `tools/exact_overlaps.py` sparse 1D PAO chain (`n_bvecs = 12`, quality `[72, 44, 24]`): `--format csr` cuts HDF5 size from `372.9 KiB -> 41.4 KiB` ($9.0\times$) at $n_{\text{ao}} = 24$ and `2286.5 KiB -> 90.6 KiB` (**$25.2\times$**) at $n_{\text{ao}} = 60$; on-site (`dist == 0`) `(300, 160, 64)` quadrature drives `~656 MiB` peak heap locally.
    - Core property calculators (`bands`, `dos`, `boltzmann_crta`, `berry_curvature_grid`, `ahc`, `linear_optics`, `quantum_metric_qgt`): all complete in `< 0.85 s` and `< 85 MiB` peak heap on both `massive_dirac_2d` ($n_w = 2$) and `MoTe2_AO_52` ($n_{\text{ao}} = 52$).
- **Local Blockers**:
  - `julia`, `wannier90.x`, `postw90.x`, `wt.x`, `wannierberri`, `z2pack`, `pythtb`, `tbmodels`, `ase`, MKL Pardiso, and PETSc/SLEPc remain absent locally; `tests/MoTe2*/preprocessed` omit `.pao` and `openmx.dat`; remote `w003` cluster paths in `docs/data-locations.json` are unreachable locally.
- **P3 & Gate 1 / Gate 2 Verification (`9668d96`, `145/145` passing tests + benchmark + 5-shard review)**:
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -q autowannier_prototype/tests`: PASS (`99/99 passed`: 86 P0-P2 + 1 P2-P3 test + 4 P3 in `test_p3_cli_benchmarks_and_scripts.py` + 8 Gate 2 regressions in `test_gate2_regressions.py` covering `effective_mass_at` hexagonal/skewed lattice fix, `layer_valley_analysis` `n_reg==0` guard, 1D SHG `nm^3/V` scale, non-orthogonal `r_deriv` & `orbital_magnetization`, `PropertyStatus.operator_quality` propagation, `cross_validate_ao_vs_wannier` canonical key alignment, `AW_EXACT_OVERLAPS_H5` auto-refine wiring, and `server_run_large_supercell.py` flag forwarding)
  - `unittest` (`tests/structured` + canonical `tests/cli` suites `test_physics_check.py`, `test_exact_overlaps.py`, `test_configuration.py`, `test_check_repository.py`): PASS (`46/46 passed`: `26` `tests/structured` + `20` canonical `tests/cli`)
  - `python3 tools/check_repository.py`: PASS (`exit 0`, checked 17 experiment groups and 143 Markdown documents)
  - `tools/property_benchmark.py --quick --skip-mote2`: PASS (verified clean execution on `9668d96`)
  - **Gate 2 5-shard cold-start review & adversarial probe**: **PASS** across all 5 shards (`R1`, `R2`, `R3`, `C1`, `C2`)

### 2026-12-13 `w003` Cluster Verification & `dev-lws` Integration (`a30f095` / `cee32d9`)

- **Integrated onto `dev-lws`** together with `feat/six-metrics-1212`, opt-in `agy/tail-objective`, and `agy/data-engine` (`agy/qo-proto` preserved unmerged as negative X1 record).
- **Cluster-discovered fixes applied in `a30f095`**:
  - Isolated `AW_DOCK` and `env={}` in `test_adapters_and_backends.py` / `test_p2_external_and_refine.py` so cluster env vars do not break negative-path tests.
  - Added `--project` discovery (`AW_JULIA_PROJECT` / repo `Project.toml`) and updated `prepare_hoptb_inputs` to `HopTB.Hall.getahc(tm, 1, 2, kmesh; Ts=[0.0], μs=[ef])` for real `HopTB.jl 0.8.2`.
  - Extended `_parse_wanniertools_outputs` to read `sigma_ahc.txt` (`wt.x 2.2.1`) in addition to `sigma_ahc.dat`.
  - Added honest `postw90.x` `.chk`/`.eig` precheck (returns `execution="unsupported"` instead of `MPI_Abort`).
  - Wired `target_window_eV` from `report.json` in `scripts/server_cross_validate_backends.py`, DeepH v1 `rlat` fallback in `scripts/server_run_dft_properties.sh`, and inertia-free `target_halfwidth_eV=0.5` default for `sparse_shift_invert` in `scripts/server_run_large_supercell.py`.
- **Real `w003` Verification Results (`cee32d9`, PBS jobs `2044743` & `2044744`, x86_64 + Intel MKL + Julia 1.10.13 + OpenMX 3.9 + Wannier90 3.1.0 + WannierTools 2.2.1)**:
  - `tools/check_repository.py`: PASS (`19` experiment groups, `145` Markdown docs).
  - `julia --project=. tests/release/runtests.jl`: PASS (`exit 0`); `experiments/x2_tail/test_tail_grad.jl`: PASS (`exit 0`).
  - `tests/structured`: **26/26 PASS**; `tests/cli` (incl. `test_six_metrics`, `test_physics_check`, `test_exact_overlaps`, real `wannier90.x` `test_fewband_contract`): **91/91 PASS**.
  - `pytest -v autowannier_prototype/tests` (with live `w003` env): **99/99 PASS** (`409.07 s`).
  - `tools/property_benchmark.py --quick`: PASS (`exit 0`).
  - `scripts/server_cross_validate_backends.py` on `haldane_2d`: PASS — live `wannier90.x` (`computed`), live `wt.x` AHC **`193.7029 S/cm`** (`reference_validated`), live **`HopTB.jl 0.8.2`** `Hall.getahc = -193.7057 S/cm` (`reference_validated`), matching analytical $e^2/(hc) = 193.7023\text{ S/cm}$ (`c = 20 Å`); `postw90.x` cleanly marked `unsupported` (missing `.chk`/`.eig`); `wannierberri` and `z2pack` remain uninstalled on `w003`.
  - `scripts/server_cross_validate_backends.py` on real DFT `hBN` (`algo-1210/out/hBN_V` vs `dft/hBN/preprocessed`): **`ao_vs_wannier overall_passed = True`** (6/6 properties `reference_validated`, target-window band RMS **`0.455 meV`**).
  - `scripts/server_run_dft_properties.sh` on real DeepH v1 `Fe_NC_111`: exact CSR PAO overlaps (`Fe6.0H.pao`, `89` blocks, `nnz = 28836`) passed in `17.5 s` (`b0_passed = True`, max abs error `8.92e-7`).
