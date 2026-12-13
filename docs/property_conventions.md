# AutoWannier Property Conventions & Status Taxonomy

Single-source reference for physical units, Fourier transforms, $k$-derivatives, Berry curvature, spinor conventions, `WannierModel`, and the 4-axis status taxonomy (`aw_next/constants.py`, `aw_next/status.py`, `aw_next/model.py`, `aw_next/interpolation.py`, `aw_next/operators.py`).

## Units & Physical Constants

- **Length**: Ångström ($\text{\AA}$); `BOHR_TO_ANGSTROM = 0.529177210903`.
- **Energy**: electron-volt ($\text{eV}$); `HARTREE_TO_EV = 27.211386245988`.
- **Effective mass**: `HBAR2_OVER_M0 = 7.619964231073853` $\text{eV}\cdot\text{\AA}^2$.
- **Drude plasma frequency**: `E2_OVER_EPS0 = 180.95128169876497` $\text{eV}\cdot\text{\AA}$.
- **Conductance quantum**: `E2_OVER_H_SI = 3.87404586e-5` $\text{S}$, `E2_OVER_H_S_PER_CM_ANG = 3874.04586` $(\text{S}/\text{cm})\cdot\text{\AA}$, `AHC_3D_PREFACTOR = 2 * pi * 3874.04586 = 24341.3480...` $(\text{S}/\text{cm})\cdot\text{\AA}$.
- **Bohr magneton**: `MU_B_EV_PER_TESLA = 5.7883818060e-5` $\text{eV}/\text{T}$.

## Lattice, Bloch Fourier & Derivative Conventions

- **Lattice storage**: `WannierModel.lattice` is $A_{\text{col}}$ (columns = $\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3$ in $\text{\AA}$); `rlat` is $B_{\text{col}} = 2\pi (A_{\text{col}}^{-1})^T$ (satisfying $B_{\text{col}}^T A_{\text{col}} = 2\pi I$). `wannier90_tb.dat` files store $A_{\text{rows}} = A_{\text{col}}^T$.
- **Bloch transform & Wigner-Seitz degeneracies**:
  $$O(\mathbf{k}) = \sum_{\mathbf{R}} \frac{e^{+i 2\pi \mathbf{k}_{\text{frac}}\cdot\mathbf{R}}}{\operatorname{deg}(\mathbf{R})} O(\mathbf{R}), \qquad \operatorname{deg}(\mathbf{R}) > 0.$$
- **Cartesian $k$-derivatives**:
  $$\partial_{k_\alpha} O(\mathbf{k}) = \sum_{\mathbf{R}} \frac{i R_{\text{cart},\alpha}}{\operatorname{deg}(\mathbf{R})} e^{+i 2\pi \mathbf{k}_{\text{frac}}\cdot\mathbf{R}} O(\mathbf{R}), \qquad R_{\text{cart}} = R A_{\text{rows}} = (A_{\text{col}} R^T)^T.$$
- **Dimensionality detection**: Determined from real-space $H(\mathbf{R})$ hopping range together with Bloch dispersion $E(0.5\,\mathbf{b}_\alpha) - E(\mathbf{0})$ (matching `workflow/input_validate.jl`), never from `report.json["kmesh"]` alone.

## Berry Curvature, Non-Orthogonal $S(\mathbf{k})$ & Topology

- **Eigenproblem**: $H(\mathbf{k}) C(\mathbf{k}) = S(\mathbf{k}) C(\mathbf{k}) E(\mathbf{k})$ with $C^\dagger S C = I$ ($S = I$ for orthonormal Wannier models).
- **Degenerate-subspace covariant $\tilde{D}_\alpha$**: Eigenvalues within $|E_m - E_n| \le \delta_{\text{deg}}$ are clustered; $\tilde{D}_{\alpha, mn} = 0$ inside a cluster, and between clusters:
  $$\tilde{D}_{\alpha, mn} = \frac{\bar{H}_{\alpha, mn} - \frac{1}{2}(E_m + E_n)\bar{S}_{\alpha, mn}}{E_n - E_m} \quad (\tilde{D}_\alpha^\dagger = -\tilde{D}_\alpha).$$
- **4-term WYSV06 Berry curvature** ($\Omega_{\alpha\beta} = \partial_\alpha A_\beta - \partial_\beta A_\alpha = -2\operatorname{Im}\langle\partial_\alpha u | \partial_\beta u\rangle$, with $\bar{A}^{\text{sym}}_\alpha = \frac{1}{2} C^\dagger(r_{k,\alpha}^\dagger + r_{k,\alpha})C$):
  - $\Omega^{\text{DD}}_{\alpha\beta} = +2\operatorname{Im}\sum_{n\in\text{occ}, m\in\text{unocc}} \tilde{D}_{\alpha,nm}\tilde{D}_{\beta,mn}$
  - $\Omega^{\text{DA+AD}}_{\alpha\beta} = -2\operatorname{Re}\sum_{n\in\text{occ}, m\in\text{unocc}} (\bar{A}^{\text{sym}}_{\alpha,nm}\tilde{D}_{\beta,mn} + \tilde{D}_{\alpha,nm}\bar{A}^{\text{sym}}_{\beta,mn})$
  - $\Omega^{\bar{\Omega}}_{\alpha\beta} = \operatorname{Re}\operatorname{Tr}_{\text{occ}}(C^\dagger \Omega^W_{\alpha\beta} C)$
  - $\Omega^{\text{AA}}_{\alpha\beta} = -2\operatorname{Im}\sum_{n\in\text{occ}, m\in\text{unocc}} \bar{A}^{\text{sym}}_{\alpha,nm}\bar{A}^{\text{sym}}_{\beta,mn}$
- **Mode rules (`position_operator_mode`)**:
  - `exact_continuum_ao`: $\Omega_{\text{total}} = \Omega^{\bar{\Omega}} + \Omega^{\text{DA+AD}} + \Omega^{\text{DD}}$ ($\Omega^{\text{AA}}$ reported separately).
  - `tight_binding_diagonal_or_tb_only`: $\Omega_{\text{total}} = \Omega^{\bar{\Omega}} + \Omega^{\text{DA+AD}} + \Omega^{\text{DD}} + \Omega^{\text{AA}}$.
  - `finite_diff_fallback`: $\Omega^{\bar{\Omega}} + \Omega^{\text{DA+AD}} + \Omega^{\text{DD}}$ with `operator_quality = "approximate"`.
  - `missing`: `r_R = None` (never zero-filled); only $\Omega^{\text{DD}}$ evaluated, with `operator_quality = "missing_operators"`.
- **FHS Chern & Wilson Loop $\mathbb{Z}_2$**:
  - FHS Chern uses `-np.angle(U1 * U2 * U3 * U4)` matching $C = \frac{1}{2\pi}\int \Omega_{\alpha\beta} d^2k$.
  - Non-orthogonal AO models use $S$-metric midpoint overlaps $C_{\mathbf{k}}^\dagger S_{\text{mid}}(\mathbf{k},\mathbf{k}') C_{\mathbf{k}'}$.
  - Both verify minimal direct gap $> 0$ and multi-mesh convergence; Wilson loop $\mathbb{Z}_2$ additionally verifies TRS and WCC gap margin.

## Spinor & Operator Projection Conventions

- **DeepH spinor ordering**: Atom-local `[orb_up; orb_dn]` per atom.
- **Spin operator units**: $\mathbf{S} = \frac{1}{2}\boldsymbol{\sigma}$ ($\hbar = 1$); Wannier90 `.spn` files store Pauli matrices $\boldsymbol{\sigma} = 2\mathbf{S}$ in upper-triangular packed `(m <= n)` format.
- **AO-to-Wannier projection**: $O_W(\mathbf{k}) = W_{\mathbf{k}}^\dagger O_{\text{AO}}(\mathbf{k}) W_{\mathbf{k}}$ (with $W_{\mathbf{k}}^\dagger S_{\mathbf{k}} W_{\mathbf{k}} = I_{n_w}$), verified on both training and independent off-grid $k$-points.

## Multi-Axis Status Taxonomy (`PropertyStatus`)

Allowed values (`STATUS_VALUES`): `unsupported`, `missing_operators`, `approximate`, `computed`, `not_converged`, `converged`, `reference_validated`, `failed`.

Every property output block carries a `status` dict with 4 axes (`execution`, `integration`, `operator_quality`, `reference_validation`) and `notes`. `physics_check` exits `0` by default on completion (reporting gaps/missing operators in `status` and `summary_status`), `1` on fatal errors (corrupted files, non-Hermitian $H(\mathbf{R})$, `deg <= 0`, missing `fermi_energy_eV`), `2` on usage errors, `3` under `--strict` if any status axis fails strict validation, and `4` if required model files are missing.
