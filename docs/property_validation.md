# AutoWannier Property Validation Report (P0–P1)

Comprehensive validation summary for Phase 0 (`tools/physics_check.py` and `tools/exact_overlaps.py` regression coverage) and Milestone P1 (`physics/properties/*` Level 1 analytical models and Level 2 `MoTe2` / `MoTe2_soc` material checks).

See also: [Development Plan](property_development_plan.md) · [Conventions & Status Taxonomy](property_conventions.md) · [Progress Log](property_progress.md)

## Level 1 Analytical Model Specifications & Verified Thresholds

All Level 1 analytical models are implemented in `physics/analytical_models.py` (plus targeted P1 analytical Hamiltonians in `tests/physics/test_p1_*.py`) and verified in `tests/physics/test_p0_analytical_models.py`, `tests/physics/test_p1_electronic_and_transport.py`, and `tests/physics/test_p1_topology_and_magnetism.py`.

| Model | Dimension & Operators | Exact Analytical Reference | Verified Threshold / Outcome |
|---|---|---|---|
| **1D Tight-Binding Chain** (`make_1d_chain`) | 1D, $S=I$, $r_R$ | $E(k)=\varepsilon_0+2t\cos(ka)$, $v=-2ta\sin(ka)$, $m^*=-\hbar^2/(2ta^2\cos(ka))$, $\text{DOS}(E)=\frac{1}{\pi\sqrt{4t^2-(E-\varepsilon_0)^2}}$, $L_0=\frac{\pi^2}{3}(k_B/e)^2$ | Band RMS $< 10^{-8}\,\text{eV}$ ($\le 5\,\text{meV}$), $m^*$ $< 5\%$, DOS $\le 5\%$, $E_F$ bisection $\le 5\,\text{meV}$, $|v_F|$ $\le 2\%$, Wiedemann-Franz $\le 5\%$ (`test_p1_electronic_and_transport.py`) |
| **SSH 1D Chain** (`make_ssh_chain`) | 1D, $S=I$, $r_R$ | Gap $2\|v-w\|$; Zak phase $\gamma=0$ ($\|v\|>\|w\|$) vs $\pi$ ($\|v\|<\|w\|$) | Gap $\le 10\,\text{meV}$, Zak phase error $\le 10^{-4}\,\text{rad}$ (`test_p1_topology_and_magnetism.py`) |
| **Massive Dirac 2D** (`make_massive_dirac_2d`) | 2D, $S=I$, $r_R$ (and $r_R=\text{None}$ check) | $\Omega_z(\Gamma)=\operatorname{sgn}(\Delta)\frac{v_F^2}{2\Delta^2}$, $g_{xx}(\Gamma)=\frac{v_F^2}{4\Delta^2}$, $\det(g)\ge \frac{1}{4}\Omega_z^2$ | $\Omega_z(\Gamma)$ within $1\%$ ($\le 10\%$), $g_{xx}$ within $5\%$, QGT bound satisfied, `missing_operators` surfaced when $r_R=\text{None}$ |
| **Haldane Honeycomb 2D** (`make_haldane_2d`) | 2D, $S=I$, $r_R$ (sublattice) | Chern $C \in \{0, \pm 1\}$ for $\|M\| \lessgtr 3\sqrt{3}t_2\sin\phi$; quantized 2D AHC $\sigma_{xy}=-C\,e^2/h$; chiral ribbon edge states for $C=\pm 1$ | Exact integer $C$, FHS vs Berry integral diff $\le 10^{-3}$, AHC within $0.05\,e^2/h$ ($\le 10\%$), slab edge spectral weight $>1.0$ ($C=1$) vs $<0.05$ ($C=0$) |
| **QWZ Square Lattice 2D** (`make_qwz_2d`) | 2D, $S=I$, $r_R$ | $C=-1$ ($0<M<2t$), $C=+1$ ($-2t<M<0$), $C=0$ ($\|M\|>2t$); $\sigma_{xy}=-C\,e^2/h$ | Exact integer $C$, FHS vs Berry integral diff $\le 10^{-3}$, AHC within $0.05\,e^2/h$ |
| **Kane-Mele 2D SOC** (`make_kane_mele_2d`) | 2D, SOC, $S=I$, $r_R$, $\mathbf{S}_R$ | $\mathbb{Z}_2=1$ ($\lambda_{\text{SO}}>\lambda_v/3\sqrt{3}$) vs $0$, mirror Chern $\|C_M\|=1$, quantized SHC $\|\sigma_{xy}^z\|=1$, TRIM Kramers splitting $=0$ | Exact $\mathbb{Z}_2$, exact $C_M$, SHC within $5\%$, Kramers $\le 10^{-6}\,\text{eV}$, gauge obstruction detected for $\mathbb{Z}_2=1$ |
| **Rashba 2D Spin-Split** (`make_rashba_2d`) | 2D, SOC, $S=I$, $r_R$, $\mathbf{S}_R$ | Splitting $2\alpha_R \sqrt{\sin^2 k_x a + \sin^2 k_y a}$, helical $\langle\mathbf{S}\rangle \perp \mathbf{k}$, universal Sinova SHC $= \frac{1}{2}\frac{e}{4\pi}$ | Splitting $\le 10^{-10}\,\text{eV}$, spin texture $\le 10^{-4}$, in-plane $S_z$ DOS symmetry, SHC within $10\%$ |
| **Parabolic / Flat-Band / Indirect 1D** (`make_parabolic_anisotropic_model`, `make_flat_band_toy`) | 1D/2D, $S=I$ | Signed rotated $m_e>0$ and $m_h<0$ tensors + principal axes; flat-band width $0.0012\,\text{eV}$; indirect off-grid VBM/CBM ($0.173, 0.419$); Seebeck $S<0$ ($n$), $S>0$ ($p$), `None` in gap | Gap $\le 10\,\text{meV}$, $m^*$ principal values $\le 5\%$, rotated axes $\le 10^{-2}$, flat-band width $\le 2\,\text{meV}$, off-grid VBM/CBM $\le 10^{-3}$ |
| **Non-Orthogonal Toy ($S \ne I$)** (`make_nonorthogonal_toy` & 2-band/supercell) | 1D, $S(\mathbf{k})\ne I$, $\mathbf{S}_R$ | $HC=SCE$ with $C^\dagger S C=I$; exact $m_z=1.0\,\mu_B$; Mulliken vs Löwdin PDOS completeness sum $=1.0$; $2\times 1\times 1$ supercell unfolding weights $\{0, 1\}$ | Band RMS $\le 1\,\text{meV}$, $S$-orthonormality $\le 10^{-10}$, magnetic moment $\le 0.05\,\mu_B$ (actual $<10^{-4}\,\mu_B$), unfolding weights exact to $10^{-10}$ |
| **3D Weyl Semimetal** (`test_topology_3d_weyl_nodes_chiralities_and_fermi_arcs`) | 3D, $S=I$ | 2 Weyl nodes at $(0, 0, \pm 0.25)$ with chiralities $\{-1, +1\}$; (100) Fermi-arc spectral weight between nodes vs outside | Exact node count & chiralities $[-1, +1]$, $k_z$ within $10^{-2}$, Fermi-arc weight $>1.0$ at $k_z=0$ vs $<0.05$ at $k_z=0.5$ |
| **Tilted Dirac 2D (BCD)** (`test_topology_haldane_qwz_chern_ahc_bcd_and_slab_edge_states`) | 2D, $S=I$, $r_R$ | Mirror symmetry $y \to -y$ enforces $D_{yz}=0$ while tilt breaks inversion giving $D_{xz}\ne 0$ | $\|D_{xz}\| > 0.02$, $\|D_{yz}\| < 10^{-8}$ |

Additional robustness checks verified in `test_p0_analytical_models.py` and `test_p1_electronic_and_transport.py`:
- Random $U(n_w)$ gauge invariance of band energies, 4-term Berry curvature, and FHS Chern numbers.
- Degenerate-subspace protection ($\tilde{D}_\alpha = 0$ inside degenerate clusters).
- Lattice scaling ($a \to \lambda a \implies v \to \lambda v$, $\Omega \to \lambda^2 \Omega$, $m^* \to \lambda^{-2} m^*$) and 2D sheet vs 3D bulk vacuum-thickness ($L_z$) invariance in CRTA transport.
- Explicit rejection of invalid inputs (invalid PDOS convention, missing `fermi_energy_eV`, missing operators, non-Hermitian $H(\mathbf{R})$, indefinite $S(\Gamma)$, non-positive $\operatorname{deg}(\mathbf{R})$) and strict non-fabrication of `sigma_absolute` / `mobility_absolute` when `tau_s is None`.

## P0 Regression Coverage (`physics_check.py` & `exact_overlaps.py`)

### `tools/physics_check.py` & `physics/metrics.py` (`tests/cli/test_physics_check.py` 7/7, `tests/physics/test_p0_physics_check_regressions.py` 12/12)

Every confirmed Phase 0 defect has dedicated regression coverage:
1. **Incomplete/zero position blocks**: `test_incomplete_and_zero_pos_never_computed` verifies truncated `r(R)` raises `AWError`, omitted or all-zero `r(R)` remains `None` with `operator_quality="missing_operators"`, and legacy `kubo_berry_z` refuses all-zero `pos` without explicit TB declaration.
2. **Missing Fermi energy**: `test_missing_fermi_energy_never_defaults_to_zero` & `test_missing_fermi_energy_fatal_without_override` verify missing `fermi_energy_eV` exits `1` unless `--fermi-energy` is supplied (never silently defaulting to `0.0` eV).
3. **`kmesh`-independent dimension detection**: `test_dimension_detection_ignores_kmesh_111_and_avoids_nan` verifies `H(R)` + Bloch dispersion detects 1D/2D/3D/0D regardless of `report.json["kmesh"]` (including `[1, 1, 1]` without `NaN`).
4. **2D sheet vs 3D bulk normalization**: `test_2d_sheet_vs_3d_bulk_normalization_invariant_to_vacuum` verifies 2D sheet Drude weight and DOS are invariant to $L_z$.
5. **Berry curvature 4-term decomposition & signs**: `test_berry_curvature_4_terms_signs_and_gauge_invariance` verifies the fixed `+2 Im` `om_dd` sign, 4-term decomposition (`exact_continuum_ao` vs `tight_binding_diagonal_or_tb_only`), and $U(n_w)$ invariance.
6. **FHS Chern sign & gap/mesh convergence**: `test_fhs_chern_sign_matches_berry_integral_and_checks_gap` verifies `-np.angle` parity with $\frac{1}{2\pi}\int\Omega_z d^2k$ and gap/mesh convergence checks.
7. **Signed effective mass tensor**: `test_effective_mass_signed_principal_values_and_rotated_axes` verifies signed $m_e>0$, $m_h<0$, principal axes, and step convergence.
8. **Wilson loop $\mathbb{Z}_2$**: `test_wilson_loop_z2_trs_planes_and_3d` verifies TRS gating, arbitrary 2D planes, WCC gap safety margin, and 3D $(\nu_0;\nu_1\nu_2\nu_3)$.
9. **Lattice-agnostic TRIMs, $k$-paths, and non-moire large cells**: `test_lattice_agnostic_trims_kpath_and_non_moire_large_cell` prevents $>20\,\text{\AA}$ dispersive cells from misrouting to `moire_flat_band`.
10. **Collinear spin-down & noncollinear moments**: `test_collinear_spin_down_validation_and_nc_moment_from_spin_r` validates `A_dn == A_up` / `ef_dn == ef_up` and computes $\langle 2\mathbf{S}\rangle$ from `spin_R`.
11. **Oblique fractional-to-Cartesian derivatives & `deg(R)`**: `test_oblique_fractional_cartesian_derivatives_and_deg_normalization` and `test_corrupted_non_hermitian_and_nonpositive_deg_exit_1`.
12. **CLI & exit-code contract**: `tests/cli/test_physics_check.py` verifies standalone `python3 tools/physics_check.py` and `./autowannier check` without `PYTHONPATH`, `wannier90_hr.dat` fallback, default exit `0`, fatal exit `1`, usage exit `2`, `--strict` exit `3`, and missing-files exit `4`.

### `tools/exact_overlaps.py` (`tests/cli/test_exact_overlaps.py` 8/8)

- Real spherical harmonics orthonormality up to $l=4$ (`g`-shell) and rejection of $l>4$.
- OpenMX-to-DeepH `wiki` orbital permutation parity.
- `AW_PAO_DIR` search-path override when `DATA.PATH` in `openmx.dat` is non-local.
- `site_positions.dat` shape normalization for both $N_{\text{atoms}} \ne 3$ and $N_{\text{atoms}} = 3$.
- `dist >= cut[i] + cut[j]` early exit producing exact zero overlap blocks.
- Block-sparse `--format csr` HDF5 output vs dense `"R"/"I_re"/"I_im"/"X"` equivalence and loading via `aw_next.adapters.deeph.load_exact_overlaps_h5`.

## Level 2 Material Benchmarks (`MoTe2` & `MoTe2_soc`)

Verified in `autowannier_prototype/tests/test_p1_mote2_material.py` against local DeepH v0 datasets:

1. **Spinless monolayer $\text{MoTe}_2$ (`tests/MoTe2/preprocessed`, $n_{\text{ao}} = 52$, $E_F = -4.139468\,\text{eV}$)**:
   - **AO model**: 2D (`periodic_axes = (True, True, False)`), band RMS vs `openmx.Band` $< 0.05\,\text{meV}$ ($\le 5\,\text{meV}$), direct gap $= 1.1416\,\text{eV}$, signed effective masses $m_e \approx +0.623\,m_0$, $m_h \approx -0.723\,m_0$.
   - **PDOS & Transport**: Non-orthogonal Mulliken and Löwdin PDOS both satisfy exact weight sum $= 1.0$ and sum-to-DOS conservation; 2D sheet CRTA conductivity $\sigma_{xx}/\tau > 0$ with `sigma_absolute = None` and `mobility_absolute = None`.
   - **Dual AO vs Wannier validation**: 11-band Wannier model built on a $12\times 12\times 1$ mesh (`target_window_relative_eV = [-2.0, 2.0]`) achieves target RMS $\le 5.0\,\text{meV}$ vs `openmx.Band`, direct gap within $5\,\text{meV}$ of AO, and effective masses within $5\%$ of AO.
   - **Operator honesty**: `berry_curvature_grid` and `spin_bands_and_dos` on AO (without `r_R` / `spin_R`) surface `operator_quality = "missing_operators"`; `run_physics_check` on the finite-difference Wannier model surfaces `operator_quality = "approximate"` (never `"computed"`).
2. **Spinful SOC monolayer $\text{MoTe}_2$ (`tests/MoTe2_soc/preprocessed`, $n_{\text{ao}} = 114$, $E_F = -4.110486\,\text{eV}$)**:
   - **AO + Spin model**: Classified as `SpinMode.NONCOLLINEAR` (`trs_err < 1e-4`), `build_ao_spin_operators` constructs `exact_ao_projected` $\mathbf{S}(\mathbf{R})$, band RMS vs `openmx.Band` $< 0.05\,\text{meV}$ ($\le 5\,\text{meV}$).
   - **TRS, Gap, Spin Texture, $\mathbb{Z}_2$ & SHC**: TRIM Kramers splitting $< 10^{-4}\,\text{eV}$, direct SOC gap $\approx 0.9107\,\text{eV}$, `spin_bands_and_dos` satisfies $\text{DOS}_{\uparrow} + \text{DOS}_{\downarrow} = \text{DOS}_{\text{tot}}$, valley-contrasting $S_z(K) = -S_z(-K)$ with $|S_z| > 0.2\,\hbar/2$, Wilson loop $\mathbb{Z}_2 = 0$ (trivial 2H-$\text{MoTe}_2$), `berry_curvature_grid` surfaces `missing_operators`, and `spin_berry_and_shc` executes cleanly with explicit $J^\gamma_\alpha = \frac{1}{2}\{S_\gamma, v_\alpha\}$ convention.

## Local Blockers

- **Missing PAO/DFT inputs in `MoTe2` fixtures**: `tests/MoTe2/preprocessed` and `tests/MoTe2_soc/preprocessed` include `openmx.Band` and DeepH v0 matrices (`hamiltonians.h5`, `overlaps.h5`) but omit `.pao` radial files and `openmx.dat`, blocking local end-to-end continuum `R_pos` generation via `tools/exact_overlaps.py` on these two materials.
- **External backends & Julia CLI unavailable locally**: `julia`, `wannier90.x`, `postw90.x`, `wt.x`, `wannierberri`, `z2pack`, `pythtb`, `tbmodels`, and `ase` are not installed on this macOS environment, and remote cluster `w003` is unreachable locally. Cross-validation against external backends and large-scale DFT/supercell workloads are deferred to `P2` adapters (cleanly returning `unsupported` locally) and `P3` server-ready scripts.
