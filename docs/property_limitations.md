# AutoWannier Property Framework Limitations & Blockers

Verified physics boundaries, software approximations, local environment blockers, and non-production caveats for the AutoWannier `physics/` downstream property engine on `dev-lws` (extracted from `archive/pre-physics-split-1213`).

See also: [Development Plan](property_development_plan.md) · [Conventions & Status Taxonomy](property_conventions.md) · [Validation Report](property_validation.md) · [Benchmarks](property_benchmarks.md) · [Legacy Limitations](KNOWN-LIMITATIONS.md)

## 1. Verified Physics & Algorithmic Boundaries

1. **Optics in the Independent-Particle Approximation (IPA)**:
   - `jdos`, `linear_optics`, `shift_current`, `injection_current`, `shg`, `nonlinear_hall`, `cpge`, and `magneto_optics` (`physics/properties/optics.py`) evaluate single-particle Bloch matrix elements with phenomenological broadening $\eta$.
   - Excitonic (Bethe–Salpeter), local-field (RPA/TDDFT), electron–phonon, and dynamical screening effects are **not** included; all optical payloads explicitly record IPA assumptions.
2. **Boltzmann CRTA Transport (No Fabricated Absolute Mobilities)**:
   - `boltzmann_crta` and `transport_scan` (`physics/properties/transport.py`) compute $\sigma/\tau$, $\kappa_e/(\tau T)$, and Seebeck tensor $S$ in the constant relaxation-time approximation.
   - When `tau_s is None`, `sigma_absolute` and `mobility_absolute` are strictly returned as `None` (`status.notes` records `CRTA_tau_unspecified`). Absolute conductivities and mobilities are never fabricated without an explicit scattering rate.
3. **Tight-Binding vs Continuum Completeness ($Q_W$) in Berry Curvature & QGT**:
   - In WYSV06 Berry curvature (`physics/interpolation.py`), models with `position_operator_mode == "exact_continuum_ao"` (from DeepH v1 `position_matrix.h5` or `tools/exact_overlaps.py` `X`) absorb continuum completeness $Q_W$ into $\Omega^{\bar{\Omega}}$ ($\Omega_{\text{total}} = \Omega^{\bar{\Omega}} + \Omega^{\text{DA+AD}} + \Omega^{\text{DD}}$).
   - Analytical tight-binding models (`tight_binding_diagonal_or_tb_only`) use diagonal orbital centers and must include $\Omega^{\text{AA}}$ explicitly ($\Omega^{\bar{\Omega}} + \Omega^{\text{DA+AD}} + \Omega^{\text{DD}} + \Omega^{\text{AA}}$).
   - Models built with `finite_diff_fallback` or missing `r_R` (`position_operator_mode == "missing"`) cannot capture intra-atomic dipole/continuum completeness $Q_W$ and are strictly tagged `operator_quality = "approximate"` or `"missing_operators"`.
4. **Spin-Dependent Overlap Approximation**:
   - For standard spin-independent spatial overlaps $S_{\text{spatial}}(\mathbf{R})$, `build_ao_spin_operators` (`physics/operators.py`) constructs exact AO spin matrices $\mathbf{S}(\mathbf{R}) = \frac{1}{2}\boldsymbol{\sigma}\otimes S_{\text{spatial}}(\mathbf{R})$ (`spin_operator_mode = "exact_ao_projected"`).
   - When $S(\mathbf{R})$ already has spin-dependent or spin-flip blocks ($S_{\uparrow\uparrow}\neq S_{\downarrow\downarrow}$ or $S_{\uparrow\downarrow}\neq 0$), the Hermitian overlap-symmetrized approximation $\frac{1}{4}(\Sigma_\alpha S + S \Sigma_\alpha)$ is used and strictly marked `spin_operator_mode = "approx_spin_channel"` (`operator_quality = "approximate"`).
5. **Non-Orthogonal Form Factors & Intra-Atomic Orbital Moments**:
   - `form_factors` (`physics/properties/quantum_geometry.py`) evaluates non-orthogonal AO Bloch overlaps via the $S$-metric midpoint $S(\mathbf{k}+\mathbf{q}/2)$ rather than full finite-$\mathbf{q}$ PAO integrals $I_R(\mathbf{q})$, marking `operator_quality = "approximate"`.
   - Raw `orbital_moment_R` alone omits itinerant inter-site Berry-curvature magnetization and reports `approximate` unless evaluated through modern-theory `orbital_magnetization`.
6. **Memory & Solver Scaling Limits**:
   - Wannier model construction for large supercells ($n_{\text{ao}} \gg 500$) runs exclusively through the Julia builder (`./autowannier` → `workflow/fewband.jl`) with sparse interior / PETSc-SLEPc backends on HPC nodes.
   - `tools/exact_overlaps.py --format dense` allocates $O(n_b n_R n_{\text{ao}}^2)$ memory; large systems must use `--format csr` (block-sparse HDF5).

## 2. Verified Local Environment Blockers

| Component | Local Status (macOS) | Exact Blocker & Impact | Mitigation / Server Path |
|---|---|---|---|
| **Julia & HopTB.jl** | Blocked (`0/1`) | `julia` / Intel MKL Pardiso unavailable locally on Apple Silicon; blocks `./autowannier` Julia builder and `HopTB.jl` backend | Run `./autowannier` and `scripts/server_cross_validate_backends.py` on `w003` HPC nodes with Julia + MKL + `HopTB.jl`; run `python3 -m physics property` / `pytest tests/physics` locally |
| **Wannier90 / postw90** | Blocked (`0/2`) | `wannier90.x` and `postw90.x` not installed locally; `run_external_backend` prepares `.win`/`.hr`/`.tb`/`.spn` and returns `execution="unsupported"` | Run `scripts/server_cross_validate_backends.py` on server with `AW_WANNIER90` / `AW_POSTW90` |
| **WannierTools (`wt.x`)** | Blocked | `wt.x` not installed locally; `prepare_wanniertools_inputs` writes `wt.in` and returns `execution="unsupported"` | Execute on HPC node via `scripts/server_cross_validate_backends.py` |
| **WannierBerri / Z2Pack / PythTB / TBmodels / ASE** | Blocked (`0/5`) | Python packages not installed in `.venv` or system Python (`ModuleNotFoundError`) | Install in server environment and run `scripts/server_cross_validate_backends.py` |
| **MKL Pardiso / PETSc / SLEPc** | Blocked | Not installed on local Apple Silicon macOS; `ExternalSubprocessBackend` verified via mock solver only | Configure `ExternalSubprocessBackend` on Linux HPC nodes |
| **`MoTe2` / `MoTe2_soc` PAO Inputs** | Partial local data | `tests/MoTe2/preprocessed` and `tests/MoTe2_soc/preprocessed` lack `.pao` radial files and `openmx.dat` | Run `scripts/server_run_dft_properties.sh` with `AW_PAO_DIR` on cluster hosting full DFT inputs |
| **`w003` HPC Cluster & `docs/data-locations.json`** | Unreachable locally | `/home/public/dftcourse3/...` paths in `docs/data-locations.json` are cluster-local and unreachable from local workstation | Use `scripts/server_run_dft_properties.sh --material <name>` and `scripts/server_run_large_supercell.py` on `w003` |

## 3. Non-Production Caveats

- **Local verification scope**: Local tests cover Level 1 analytical models, synthetic DeepH v0/v1 fixtures (including synthetic Gaussian PAOs), and `tests/MoTe2` / `tests/MoTe2_soc` (without `.pao` continuum `R_pos`).
- **Unverified external parity**: Live numerical parity against `wannier90.x`, `postw90.x`, `wannierberri`, `wt.x`, `HopTB.jl`, and `z2pack` has **not** been executed locally due to missing external packages/binaries; input generation and output parsers are verified, while live cross-validation awaits execution of `scripts/server_cross_validate_backends.py` on an HPC node.
- **Large supercell / TBG runs**: Compression sweeps, band unfolding, and QGT accuracy on server-scale moire supercells (`TBG1084`, `TBG11164`, or bulk DFT datasets in `docs/data-locations.json`) are **not** locally verified and must be executed via `scripts/server_run_large_supercell.py` and `scripts/server_run_dft_properties.sh`.
- **Single-Python `h5py` dependency**: System `/usr/bin/python3` / framework Python lacks `h5py`; use the workspace `.venv` Python (or an HPC environment with `h5py`, `numpy`, and `scipy`) for HDF5 inputs, `tools/exact_overlaps.py`, and HDF5 property exports.
