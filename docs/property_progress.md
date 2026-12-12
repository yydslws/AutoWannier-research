# AutoWannier Property Framework Progress Log

Chronological implementation, verification, blocker, and commit log on branch `agy/aw-next-prototype`.

See also: [Development Plan](property_development_plan.md) · [Conventions](property_conventions.md) · [Overall Status](STATUS.md)

## Milestone P0 — Core, Physics-Check Fixes & Analytical Foundation

- **Base commit**: `ae73f31`
- **Implemented modules**:
  - `autowannier_prototype/aw_next/constants.py`: physical constants, unit conversions, and Fourier/sign conventions.
  - `autowannier_prototype/aw_next/status.py`: 8-value status taxonomy, `PropertyStatus`, and `aggregate_status`.
  - `autowannier_prototype/aw_next/model.py`: `WannierModel`, `ProjectedOperatorRecord`, strict `from_tb_dat`/`from_hr_dat`/`from_wannier_dir`/`from_tight_binding_ir`/`from_analytical` loaders (no silent zero-filling of `r_R`, no silent `0.0` eV Fermi energy default), `H(-R)==H(R)^H` Hermiticity checks, `deg > 0` checks, and `H(R)`+dispersion dimensionality detection.
  - `autowannier_prototype/aw_next/interpolation.py`: `WannierInterpolator` supporting $S=I$ and $S(\mathbf{k})\ne I$, degenerate-subspace $\tilde{D}_\alpha$, 4-term Berry curvature (`exact_continuum_ao` vs `tight_binding_diagonal_or_tb_only` vs `finite_diff_fallback` vs `missing` rules, fixed $+2\operatorname{Im}$ DD and $-2\operatorname{Im}$ AA signs), signed effective mass tensor with eigenvectors and step convergence, FHS Chern (`-np.angle` fix + $S$-metric link overlap + gap/mesh convergence), Wilson loop $\mathbb{Z}_2$ for arbitrary periodic 2D planes + 3D $(\nu_0;\nu_1\nu_2\nu_3)$, lattice-agnostic TRIMs and $k$-paths.
  - `autowannier_prototype/aw_next/operators.py`: $S$-metric AO-to-Wannier projection with dual-grid (training + off-grid) verification, spin operator builders across all 4 spin modes, atom/orbital/layer/sublattice/symmetry/energy-weighted/covariant/orbital-moment operators, and Wannier90 `.spn` I/O.
  - `autowannier_prototype/aw_next/analytical_models.py`: Level 1 analytical models (1D chain, SSH 1D, Massive Dirac 2D, Haldane 2D, QWZ 2D, Kane-Mele 2D, Rashba 2D, anisotropic rotated parabolic semiconductor, flat-band toy, non-orthogonal $S \ne I$ toy).
  - `autowannier_prototype/aw_next/{ir.py,adapters/deeph.py,wannier/export.py,pipeline.py,metrics.py}` and `tools/physics_check.py`: unified canonical `run_physics_check`, fixed all 13 verified defects, wired CSR/dense `load_exact_overlaps_h5` and `.spn` export in `pipeline.py`, preserved CLI backward compatibility (`--fermi-energy`, `--strict`, exit codes `0..4`).
- **Local Blockers**:
  - `julia`, `wannier90.x`, `postw90.x`, `wt.x`, `wannierberri`, `z2pack`, `pythtb`, `tbmodels`, `ase` are not installed locally; `w003` cluster unreachable.
  - `tests/MoTe2/preprocessed` and `tests/MoTe2_soc/preprocessed` lack `.pao` and `openmx.dat` files for live PAO overlap integration.
- **Verification**:
  - `python3 tools/check_repository.py`: PASS (`Checked 17 experiment groups and 138 Markdown documents.`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m pytest -v autowannier_prototype/tests`: PASS (`24 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/cli -p 'test_physics_check.py' -v`: PASS (`1 passed`)
  - `PYTHONPATH="$PWD/autowannier_prototype:$PWD" /Users/yydslws/Desktop/课题研究/AutoWannier-research-workspace/autowannier_prototype/.venv/bin/python -m unittest discover -s tests/structured -v`: PASS (`26 passed`)
  - Smoke checks on Level 1 analytical models (Massive Dirac $\Omega_z(0) = 18.0\,\text{\AA}^2$, QWZ $C \in \{-1, +1, 0\}$ & Berry integral parity, Haldane $C = 1$, Kane-Mele $\mathbb{Z}_2 \in \{0, 1\}$, Rashba spin texture/splitting, Parabolic anisotropic signed $m_e/m_h$, Non-orthogonal $S \ne I$), dual-grid AO-to-Wannier spin & energy-weighted projection (`train_err < 1e-13`, `offgrid_err < 5e-3`), `.spn` round-trip, CSR `exact_overlaps.h5` wiring in `build_command`, and standalone `tools/physics_check.py` exit codes (`0, 1, 2, 3, 4`): PASS.
