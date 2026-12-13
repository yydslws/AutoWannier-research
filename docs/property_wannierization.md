# Property-Aware Wannierization & Outer Refinement Controller

This document specifies the design and mathematical formulation of AutoWannier's property-aware Wannierization pipeline implemented in [`aw_next/refine.py`](../autowannier_prototype/aw_next/refine.py) and its cross-validation with [`aw_next/backends/external.py`](../autowannier_prototype/aw_next/backends/external.py).

See also: [Theory & Derivations](property_theory.md) · [Conventions](property_conventions.md) · [Validation Report](property_validation.md) · [Development Plan](property_development_plan.md)

## 1. Motivation: Beyond Uniform Band-Error Wannierization

Conventional Wannierization optimizes a uniform band-energy RMS over an ad-hoc energy window and spread functional $\Omega$. That paradigm breaks down for downstream physical properties:

1. **Band-edge transport & effective mass** depend sensitively on curvature around VBM/CBM or $E_F \pm 4 k_B T$, not uniform deep-valence eigenvalues.
2. **Berry curvature, AHC, SHC, and optical shift current** depend on interband matrix elements ($\tilde{D}_\alpha$, $\bar{A}_\alpha$, $\mathbf{S}$) and avoided crossings across the gap, not just eigenvalues.
3. **Total error conflation**: a single scalar discrepancy cannot tell whether an inaccurate observable comes from poor subspace representation (modeling error), missing/truncated real-space operators (operator error), or an under-converged Brillouin-zone quadrature (integration error).

AutoWannier addresses all three challenges via property-aware target selection, an error-decomposition feedback loop, a gauge-invariant multi-term objective, and an outer refinement controller.

## 2. Property-Aware Target Selection (`select_property_targets`)

Given an input `TightBindingIR` or `WannierModel` and a `target_property`, [`select_property_targets`](../autowannier_prototype/aw_next/refine.py) probes the reference AO dispersion and produces a `PropertyTargetSpec`:

| Target Property | Energy Window & Manifold | Emphasized $k$-Regions | Required Operators | Weighting / Mesh Strategy |
|---|---|---|---|---|
| `bands` | $[E_F - 3, E_F + 3]\,\text{eV}$ (or spectrum midpoint if $E_F$ unset) | High-symmetry $k$-path | `projectors` | Uniform |
| `effective_mass` | Tightly brackets VBM and CBM ($[\text{VBM}-0.8, \text{CBM}+0.8]\,\text{eV}$) | VBM/CBM neighborhoods $\mathbf{k}_{\text{edge}} \pm \delta\mathbf{k}$ | `projectors` | Interval weights peaking near VBM/CBM; refined mesh |
| `dos` | $[E_F - 4, E_F + 4]\,\text{eV}$ | Uniform BZ coverage | — | Dense uniform $k$-mesh |
| `boltzmann_crta` | Thermal window bracketing $E_F \pm 4 k_B T$ | Fermi-surface / thermal-band crossings | `projectors` | High weight on $[E_F - 4k_BT, E_F + 4k_BT]$; dense mesh |
| `ahc` / `chern` | Occupied manifold + gap (or $[E_F-4, E_F+1.5]\,\text{eV}$ metallic) | Small-gap Berry hotspots | `r_R`, `projectors` | Dense BZ mesh |
| `z2` | Occupied Kramers-paired manifold | TRIMs + minimal-gap slices | `projectors` | Dense loop/slice mesh |
| `spin_hall` | $[E_F - 4, E_F + 2]\,\text{eV}$ | Near-$E_F$ SOC-split regions | `r_R`, `spin_R`, `projectors` | Dense BZ mesh |
| `linear_optics` / `shift_current` | $[E_F - \hbar\omega_{\max} - 0.5, E_F + \hbar\omega_{\max} + 0.5]\,\text{eV}$ | Vertical interband transition hotspots | `r_R`, `projectors` | Dense BZ mesh |
| `flat_band` / `quantum_metric` | Narrowest isolated gap-bounded manifold near $E_F$ | Full BZ across isolated manifold | `r_R` (for QGT), `projectors` | Tight band-index freeze; fine BZ mesh |
| `general` | Balanced cross-gap / Fermi window | High-symmetry sample | `projectors` | Standard adaptive mesh |

Missing `fermi_energy_eV` is **never** silently defaulted to `0.0` eV: Fermi-dependent target properties (`effective_mass`, `boltzmann_crta`, `ahc`, `spin_hall`, `linear_optics`, `shift_current`) raise an explicit `AWError` when no Fermi energy is supplied.

## 3. Error-Decomposition Feedback Loop (`decompose_property_error`)

To separate the three error channels cleanly, [`decompose_property_error`](../autowannier_prototype/aw_next/refine.py) evaluates both the $S$-metric AO reference (`ao_model`) and the Wannier model (`wannier_model`) across coarse and fine $k$-meshes:

1. **Modeling Error ($\varepsilon_{\text{model}}$)**:
   Evaluates AO ($S$-metric) vs Wannier discrepancy on the **fine** mesh under **matching operator mode** (e.g., comparing $\Omega^{\text{DD}}$ when either model lacks `r_R`), measuring band RMS $\Delta E_{\text{RMS}}$, matched velocity relative error $\|\mathbf{v}_{\text{W}} - \mathbf{v}_{\text{AO}}\|/\|\mathbf{v}_{\text{AO}}\|$, and fine-grid observable mismatch $|\mathcal{P}^{\text{fine}}_{\text{W}} - \mathcal{P}^{\text{fine}}_{\text{AO}}|$.
2. **Operator Error ($\varepsilon_{\text{op}}$)**:
   Measures three operator-fidelity diagnostics:
   - Missing or approximate operator penalties (`r_R` missing or `finite_diff_fallback`; `spin_R` missing or `approx_spin_channel`), plus the discrepancy between full 4-term and $\text{DD}$-only operators when `r_R` is present.
   - Real-space $R$-truncation edge-to-origin ratio $\max_{\|\mathbf{R}\| \ge 0.75 R_{\max}} \|O(\mathbf{R})\| / \|O(\mathbf{0})\|$ across $H(\mathbf{R})$, $r(\mathbf{R})$, and $\mathbf{S}(\mathbf{R})$.
   - Dual-grid off-grid projection residual from `ProjectedOperatorRecord.projection_offgrid_err`.
3. **Integration Error ($\varepsilon_{\text{int}}$)**:
   Evaluates the Wannier model on `coarse_kmesh` vs `fine_kmesh`: $|\mathcal{P}^{\text{fine}}_{\text{W}} - \mathcal{P}^{\text{coarse}}_{\text{W}}| / \max(|\mathcal{P}^{\text{fine}}_{\text{W}}|, 10^{-6})$.

Each channel is normalized to its acceptance threshold (`modeling_ratio`, `operator_ratio`, `integration_ratio`). The maximum ratio above $1.0$ identifies `dominant_error_source` (`"modeling"`, `"operator"`, `"integration"`, or `"none"`) and emits concrete remediation instructions.

## 4. Gauge-Invariant Multi-Term Property Objective (`evaluate_property_aware_objective`)

Candidate Wannier models are scored on independent off-grid $k$-points (plus `target_spec.emphasized_k_regions`) using a $U(n_w)$-invariant multi-term objective:

$$\mathcal{J}_{\text{prop}}(W) = w_E \frac{\Delta E_{\text{RMS}}^{\text{win}}(W)}{\Delta E_{\text{tol}}} + w_{\text{op}}\!\left(\varepsilon_v(W) + \varepsilon_S(W)\right) + w_H J_H(W) + w_{\mathcal{P}} \varepsilon_{\mathcal{P}}(W),$$

where:
- $\Delta E_{\text{RMS}}^{\text{win}}$ is the energy- and $k$-region-weighted band mismatch inside `target_spec.energy_window_eV`.
- $\varepsilon_v$ and $\varepsilon_S$ are matched-band velocity and spin expectation projection residuals on independent $k$-points (strictly invariant under Wannier gauge rotations).
- $J_H(W) = \frac{\sum_{\mathbf{R}\ne \mathbf{0}} \|\mathbf{R}_{\text{cart}}\|^2 \|H_W(\mathbf{R})\|_F^2}{a_{\text{char}}^2 \sum_{\mathbf{R}} \|H_W(\mathbf{R})\|_F^2}$ measures real-space Hamiltonian localization/smoothness.
- $\varepsilon_{\mathcal{P}}$ is the normalized target property residual between AO and Wannier models.

## 5. Outer Refinement Controller (`refine_model_for_property`)

[`refine_model_for_property`](../autowannier_prototype/aw_next/refine.py) orchestrates candidate generation (`CandidateGenerator`), multi-fidelity tournament search (`SuccessiveHalvingScheduler`), property-aware objective ranking (`evaluate_property_aware_objective`), and the outer error-decomposition loop:

1. **Round $r$**: Constructs candidate Wannier models (projecting exact `spin_R` and `R_pos` when available in `TightBindingIR`, or recording honest `finite_diff_fallback` / `missing` status), ranks them by $\mathcal{J}_{\text{prop}}$, and runs `decompose_property_error` on the leading candidate.
2. **Feedback Action** (when `auto_refine=True` and `dominant_error_source != "none"`):
   - `"modeling"`: expands `num_wann` (respecting spinor parity), increases `hamiltonian_weight`, pads the outer energy window, and increases `subspace_opt_iters`.
   - `"integration"`: refines `kmesh` by $1.5\times$ along periodic axes.
   - `"operator"`: refines `kmesh` to enlarge the Wigner–Seitz $\mathbf{R}$-cell support if $R$-truncation dominates, or halts cleanly with explicit blocker status if local PAO `R_pos` is absent.
3. **Deliverables**: Outputs the optimal `WannierModel`, `candidate_ranking`, `error_history`, `objective_breakdown`, multi-axis `PropertyStatus`, and (when `out_dir` is provided) Wannier90 files plus `refine_report.json` and `candidate_ranking.csv`.

## 6. External Backend Cross-Validation (`aw_next/backends/external.py`)

[`aw_next/backends/external.py`](../autowannier_prototype/aw_next/backends/external.py) provides:

- `detect_external_backends()`: live availability, version, and blocker detection for `wannier90.x`, `postw90.x`, `wannierberri`, `wt.x`, `julia`+`HopTB.jl`, `z2pack`, and optional `pythtb`, `tbmodels`, `ase`.
- Reproducible input preparation (`prepare_wannier90_inputs`, `prepare_wanniertools_inputs`, `prepare_hoptb_inputs`, `prepare_z2pack_inputs`) matching `workflow/w90_bridge.jl` lattice, Fourier, and `.spn` conventions without ever zero-filling missing `r_R` or defaulting `fermi_energy_eV` to `0.0`.
- `run_external_backend()`: executes real installed backends or returns honest `execution="unsupported"` + `blocker` without fabricating outputs.
- `cross_validate_ao_vs_wannier()`: dual $S$-metric AO vs Wannier cross-validation across bands, gaps, effective mass, DOS, Berry curvature, AHC, Chern/$\mathbb{Z}_2$, spin moments/SHC, and Boltzmann transport.
