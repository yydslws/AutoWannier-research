# AutoWannier Property Theory & Mathematical Derivations

This document presents the mathematical derivations underlying the AutoWannier property framework (`aw_next`), consistent with the single-source conventions in [`aw_next/constants.py`](../autowannier_prototype/aw_next/constants.py) and [`docs/property_conventions.md`](property_conventions.md).

See also: [Conventions](property_conventions.md) · [Property-Aware Wannierization](property_wannierization.md) · [Validation Report](property_validation.md) · [Development Plan](property_development_plan.md)

## 1. Non-Orthogonal $S$-Metric AO-to-Wannier Projection

In a localized atomic-orbital (AO) basis $|\phi_{\mu\mathbf{R}}\rangle$ with overlap matrix $S_{\mu\nu}(\mathbf{R}) = \langle \phi_{\mu\mathbf{0}} | \phi_{\nu\mathbf{R}} \rangle$, the Bloch states satisfy the generalized Hermitian eigenproblem

$$H_{\text{AO}}(\mathbf{k})\, C(\mathbf{k}) = S_{\text{AO}}(\mathbf{k})\, C(\mathbf{k})\, E(\mathbf{k}), \qquad C^\dagger(\mathbf{k})\, S_{\text{AO}}(\mathbf{k})\, C(\mathbf{k}) = I_{n_b},$$

with Bloch Fourier convention

$$O(\mathbf{k}) = \sum_{\mathbf{R}} \frac{e^{+i 2\pi \mathbf{k}_{\text{frac}}\cdot \mathbf{R}}}{\operatorname{deg}(\mathbf{R})}\, O(\mathbf{R}), \qquad \operatorname{deg}(\mathbf{R}) = 1\ \text{for AO IR}.$$

Given a semi-unitary Wannier gauge transformation $U(\mathbf{k}) \in \mathbb{C}^{n_b \times n_w}$ ($U^\dagger U = I_{n_w}$), the Wannier-gauge AO coefficient matrix is $W(\mathbf{k}) = C(\mathbf{k}) U(\mathbf{k}) \in \mathbb{C}^{n_{\text{ao}} \times n_w}$, which automatically obeys $S$-orthonormality:

$$W^\dagger(\mathbf{k})\, S_{\text{AO}}(\mathbf{k})\, W(\mathbf{k}) = U^\dagger(\mathbf{k})\, \bigl[C^\dagger(\mathbf{k}) S_{\text{AO}}(\mathbf{k}) C(\mathbf{k})\bigr]\, U(\mathbf{k}) = I_{n_w}.$$

Any Hermitian physical operator $\hat{O}$ represented in the AO basis by its overlap-dressed matrix elements $O_{\text{AO}, \mu\nu}(\mathbf{R}) = \langle \phi_{\mu\mathbf{0}} | \hat{O} | \phi_{\nu\mathbf{R}} \rangle$ projects into the orthonormal Wannier gauge **without** an extra $S(\mathbf{k})$ factor:

$$O_W(\mathbf{k}) = W^\dagger(\mathbf{k})\, O_{\text{AO}}(\mathbf{k})\, W(\mathbf{k}) = \sum_{\mathbf{R}} \frac{e^{+i 2\pi \mathbf{k}_{\text{frac}}\cdot\mathbf{R}}}{\operatorname{deg}(\mathbf{R})}\, O_W(\mathbf{R}).$$

For a subspace projector onto AO subset $I$ (atom, shell, layer, or sublattice), the Hermitian Mulliken-symmetrized $S$-metric partition is

$$P_{I,\text{AO}}(\mathbf{R}) = \frac{1}{2}\bigl(D_I S(\mathbf{R}) + S(\mathbf{R}) D_I\bigr), \qquad \sum_I P_{I,\text{AO}}(\mathbf{R}) = S(\mathbf{R}),$$

while the Löwdin-orthogonalized partition uses $S^{1/2}(\mathbf{k}) D_I S^{1/2}(\mathbf{k})$, both satisfying exact sum-rule conservation $\sum_I \langle \psi_{n\mathbf{k}} | P_I | \psi_{n\mathbf{k}} \rangle = 1$.

Every projected real-space operator $O_W(\mathbf{R})$ in [`aw_next/operators.py`](../autowannier_prototype/aw_next/operators.py) is verified on both the training mesh and independent off-grid $k$-points by comparing the Fourier-reconstructed $O_W^{\text{interp}}(\mathbf{k})$ against direct AO projection $W_{\mathbf{k}}^\dagger O_{\text{AO}}(\mathbf{k}) W_{\mathbf{k}}$.

## 2. Generalized Non-Orthogonal $\tilde{D}_\alpha$ & Degenerate Subspaces

Differentiating $H(\mathbf{k}) C(\mathbf{k}) = S(\mathbf{k}) C(\mathbf{k}) E(\mathbf{k})$ and $C^\dagger(\mathbf{k}) S(\mathbf{k}) C(\mathbf{k}) = I$ with respect to Cartesian wavevector $k_\alpha$ yields, for $E_m \ne E_n$:

$$D_{\alpha, mn} \equiv \bigl(C^\dagger S\, \partial_\alpha C\bigr)_{mn} = \frac{\bar{H}_{\alpha, mn} - E_n \bar{S}_{\alpha, mn}}{E_n - E_m},$$

where $\bar{H}_\alpha = C^\dagger (\partial_\alpha H) C$ and $\bar{S}_\alpha = C^\dagger (\partial_\alpha S) C$. Unlike the orthonormal case ($S = I$, $\bar{S}_\alpha = 0$), differentiating $C^\dagger S C = I$ gives

$$D_\alpha^\dagger + D_\alpha = -\bar{S}_\alpha \ne 0.$$

To restore exact anti-Hermiticity and gauge-covariant pairing with the symmetric position connection $\bar{A}_\alpha^{\text{sym}} = \frac{1}{2} C^\dagger (r_{k,\alpha}^\dagger + r_{k,\alpha}) C$, we define the **anti-Hermitianized covariant derivative matrix**:

$$\tilde{D}_{\alpha, mn} = D_{\alpha, mn} + \frac{1}{2}\bar{S}_{\alpha, mn} = \frac{\bar{H}_{\alpha, mn} - \frac{1}{2}(E_m + E_n)\bar{S}_{\alpha, mn}}{E_n - E_m}, \qquad \tilde{D}_\alpha^\dagger = -\tilde{D}_\alpha.$$

Eigenvalues within $|E_m - E_n| \le \delta_{\text{deg}}$ (default $10^{-5}\,\text{eV}$) are grouped into degenerate clusters, and $\tilde{D}_{\alpha, mn}$ is set to $0$ inside each cluster so intracluster gauge rotations never cause singular $1/(E_n - E_m)$ divergences. When $S(\mathbf{k}) = I$, $\bar{S}_\alpha = 0$ and $\tilde{D}_\alpha$ reduces identically to standard $D_\alpha$.

## 3. Four-Term WYSV06 Berry Curvature Decomposition

With $\Omega_{\alpha\beta}(\mathbf{k}) = \partial_\alpha A_\beta - \partial_\beta A_\alpha = -2\operatorname{Im}\langle \partial_\alpha u | \partial_\beta u \rangle$ and Wannier-to-Hamiltonian rotation $U(\mathbf{k})$ ($u_{n\mathbf{k}} = \sum_m u^W_{m\mathbf{k}} U_{mn}(\mathbf{k})$), the total Berry connection in the Hamiltonian gauge is $\tilde{A}_\alpha = \bar{A}_\alpha + i \tilde{D}_\alpha$ (where $\bar{A}_\alpha = U^\dagger A_\alpha^W U$). Expanding the occupied-space curvature over occupied ($n$) and unoccupied ($m$) states gives four gauge-covariant pieces:

$$\begin{aligned}
\Omega^{\bar{\Omega}}_{\alpha\beta} &= \operatorname{Re}\operatorname{Tr}_{\text{occ}}\!\left[U^\dagger\bigl(\partial_\alpha A_\beta^W - \partial_\beta A_\alpha^W\bigr) U\right], \\
\Omega^{\text{DA+AD}}_{\alpha\beta} &= -2\operatorname{Re}\sum_{n\in\text{occ}}\sum_{m\in\text{unocc}} \Bigl(\bar{A}^{\text{sym}}_{\alpha, nm}\tilde{D}_{\beta, mn} + \tilde{D}_{\alpha, nm}\bar{A}^{\text{sym}}_{\beta, mn}\Bigr), \\
\Omega^{\text{DD}}_{\alpha\beta} &= +2\operatorname{Im}\sum_{n\in\text{occ}}\sum_{m\in\text{unocc}} \tilde{D}_{\alpha, nm}\tilde{D}_{\beta, mn}, \\
\Omega^{\text{AA}}_{\alpha\beta} &= -2\operatorname{Im}\sum_{n\in\text{occ}}\sum_{m\in\text{unocc}} \bar{A}^{\text{sym}}_{\alpha, nm}\bar{A}^{\text{sym}}_{\beta, mn}.
\end{aligned}$$

Two physically distinct completeness regimes govern which sum equals the exact total $\Omega_{\alpha\beta}$:

1. **Continuum / Exact AO Position Operator (`exact_continuum_ao`)**: In a complete continuum basis, $\partial_\alpha A_\beta^W - \partial_\beta A_\alpha^W$ already incorporates the Wannier-subspace projector complement $Q_W = 1 - P_W$ (Wang, Yates, Souza, Vanderbilt, PRB 74, 195118 (2006), Eq. 27), so
   $$\Omega^{\text{total}}_{\alpha\beta} = \Omega^{\bar{\Omega}}_{\alpha\beta} + \Omega^{\text{DA+AD}}_{\alpha\beta} + \Omega^{\text{DD}}_{\alpha\beta}.$$
2. **Tight-Binding Diagonal / Finite-Basis Position Gauge (`tight_binding_diagonal_or_tb_only`)**: In an isolated tight-binding model with $\mathbf{k}$-independent diagonal centres $r_\alpha(\mathbf{0})_{mn} = \delta_{mn} \tau_{m,\alpha}$, $\bar{\Omega}^W_{\alpha\beta} = 0$ identically, and gauge invariance under orbital-origin shifts $\tau_{m,\alpha} \to \tau_{m,\alpha} + \delta\tau_{m,\alpha}$ requires including $\Omega^{\text{AA}}$:
   $$\Omega^{\text{total}}_{\alpha\beta} = \Omega^{\bar{\Omega}}_{\alpha\beta} + \Omega^{\text{DA+AD}}_{\alpha\beta} + \Omega^{\text{DD}}_{\alpha\beta} + \Omega^{\text{AA}}_{\alpha\beta}.$$

With anomalous Hall sign $\sigma_{\alpha\beta} = -\frac{e^2}{\hbar}\int \frac{d^d k}{(2\pi)^d} \sum_n f_n \Omega_{n,\alpha\beta}$:

$$\sigma^{\text{2D}}_{\alpha\beta} = -C_{\alpha\beta}\frac{e^2}{h}, \qquad \sigma^{\text{3D}}_{\alpha\beta}\,[\text{S/cm}] = -\frac{2\pi (e^2/h)\times 10^8}{V_{\text{cell}}\,[\text{\AA}^3]} \left\langle \sum_n f_n \Omega_{n,\alpha\beta}\,[\text{\AA}^2] \right\rangle_{\text{BZ}}.$$

## 4. Non-Abelian Wilson Loop, $\mathbb{Z}_2$, FHS Chern & Quantum Geometric Tensor

### 4.1 FHS Chern Number & Non-Abelian Wilson Loop

On a discretized 2D Brillouin zone torus with plaquettes $(\mathbf{k}, \mathbf{k}+\Delta_1, \mathbf{k}+\Delta_1+\Delta_2, \mathbf{k}+\Delta_2)$ and occupied manifold link overlaps $M(\mathbf{k}, \mathbf{k}') = C_{\mathbf{k},\text{occ}}^\dagger S_{\text{mid}}(\mathbf{k}, \mathbf{k}') C_{\mathbf{k}',\text{occ}}$ (or $U_{\mathbf{k},\text{occ}}^\dagger U_{\mathbf{k}',\text{occ}}$ for orthonormal models), the Fukui–Hatsugai–Suzuki (FHS) plaquette flux is

$$F_{12}(\mathbf{k}) = -\arg\!\Bigl(\det M(\mathbf{k}, \mathbf{k}+\Delta_1)\,\det M(\mathbf{k}+\Delta_1, \mathbf{k}+\Delta_1+\Delta_2)\,\det M(\mathbf{k}+\Delta_1+\Delta_2, \mathbf{k}+\Delta_2)\,\det M(\mathbf{k}+\Delta_2, \mathbf{k})\Bigr),$$

giving $C = \frac{1}{2\pi}\sum_{\mathbf{k}} F_{12}(\mathbf{k}) \in \mathbb{Z}$, whose sign matches $\frac{1}{2\pi}\int \Omega_{12}\, d^2k$.

For time-reversal-invariant systems ($|\mathcal{T} H(\mathbf{k})\mathcal{T}^{-1} - H(-\mathbf{k})| \le \delta_{\text{TRS}}$), the non-Abelian Wilson loop along axis $k_1 \in [0, 1)$ at fixed $k_2 \in [0, 0.5]$ is

$$\mathcal{W}(k_2) = \prod_{j=0}^{N_1-1} \mathcal{U}\!\bigl(M(\mathbf{k}_j, \mathbf{k}_{j+1})\bigr),$$

where $\mathcal{U}(M) = V_L V_R^\dagger$ is the polar unitary factor from SVD $M = V_L \Sigma V_R^\dagger$. Eigenphases $\theta_n(k_2) = \arg(\lambda_n(\mathcal{W}(k_2))) \in (-\pi, \pi]$ give the Wannier charge centers (WCCs) $x_n(k_2) = \theta_n(k_2)/(2\pi)$. Tracking the largest gap midpoint across $k_2 \in [0, 0.5]$ yields the 2D $\mathbb{Z}_2$ invariant $\nu \in \{0, 1\}$, and evaluating the six $k_i \in \{0, 0.5\}$ planes yields the 3D strong and weak indices $(\nu_0; \nu_1\nu_2\nu_3)$.

### 4.2 Quantum Geometric Tensor (QGT) & Cauchy–Schwarz Bound

For an isolated manifold of occupied states $P(\mathbf{k}) = \sum_{n\in\text{occ}} |u_{n\mathbf{k}}\rangle\langle u_{n\mathbf{k}}|$, the non-Abelian Quantum Geometric Tensor is

$$Q_{\alpha\beta}(\mathbf{k}) = \operatorname{Tr}\!\bigl[P(\mathbf{k})\,(\partial_\alpha P(\mathbf{k}))\,(I - P(\mathbf{k}))\,(\partial_\beta P(\mathbf{k}))\bigr] = \sum_{n\in\text{occ}}\sum_{m\in\text{unocc}} \tilde{A}_{\alpha, nm}(\mathbf{k})\,\tilde{A}_{\beta, mn}(\mathbf{k}).$$

Decomposing $Q_{\alpha\beta}$ into its symmetric real part (Fubini–Study quantum metric $g_{\alpha\beta}$) and antisymmetric imaginary part (Berry curvature $\Omega_{\alpha\beta}$):

$$Q_{\alpha\beta}(\mathbf{k}) = g_{\alpha\beta}(\mathbf{k}) - \frac{i}{2}\,\Omega_{\alpha\beta}(\mathbf{k}), \qquad g_{\alpha\beta} = \operatorname{Re} Q_{\alpha\beta}, \qquad \Omega_{\alpha\beta} = -2\operatorname{Im} Q_{\alpha\beta}.$$

Because $Q_{\alpha\beta}$ is Hermitian positive semi-definite ($v^\dagger Q v \ge 0$ for all $v \in \mathbb{C}^d$), the $2 \times 2$ principal minor determinant inequality yields the exact quantum-geometry Cauchy–Schwarz bound:

$$g_{\alpha\alpha}(\mathbf{k})\,g_{\beta\beta}(\mathbf{k}) - g_{\alpha\beta}^2(\mathbf{k}) \ge \frac{1}{4}\,\Omega_{\alpha\beta}^2(\mathbf{k}), \qquad \operatorname{Tr} g(\mathbf{k}) \ge |\Omega_{\alpha\beta}(\mathbf{k})|.$$

## 5. Boltzmann CRTA Transport

Within the constant relaxation-time approximation (CRTA) using band velocities $v_{n\alpha}(\mathbf{k}) = \frac{1}{\hbar}\frac{\partial E_{n\mathbf{k}}}{\partial k_\alpha}$, the transport distribution tensors are

$$\Sigma_{\alpha\beta}(E) = \frac{g_s}{V_{\text{meas}}}\int_{\text{BZ}} \frac{d^d k}{(2\pi)^d_{\text{BZ}}} \sum_n v_{n\alpha}(\mathbf{k}) v_{n\beta}(\mathbf{k})\, \delta(E - E_{n\mathbf{k}}),$$

where $V_{\text{meas}}$ is the periodic cell measure ($L$ in 1D, $A_{\text{cell}}$ in 2D sheet response, $V_{\text{cell}}$ in 3D bulk). Introducing the Onsager integrals ($m = 0, 1, 2$):

$$\mathcal{L}^{(m)}_{\alpha\beta}(\mu, T) = \int dE\, \Sigma_{\alpha\beta}(E)\,(E - \mu)^m \left(-\frac{\partial f_0(E; \mu, T)}{\partial E}\right),$$

the normalized conductivity-to-scattering-time ratio, Seebeck tensor, and electronic thermal conductivity ratio are:

$$\frac{\sigma_{\alpha\beta}}{\tau} = e^2 \mathcal{L}^{(0)}_{\alpha\beta}, \qquad S_{\alpha\beta} = -\frac{1}{e T} \bigl(\mathcal{L}^{(0)}\bigr)^{-1}_{\alpha\gamma} \mathcal{L}^{(1)}_{\gamma\beta}, \qquad \frac{\kappa_{e,\alpha\beta}}{\tau} = \frac{1}{T}\left[\mathcal{L}^{(2)}_{\alpha\beta} - \mathcal{L}^{(1)}_{\alpha\gamma}\bigl(\mathcal{L}^{(0)}\bigr)^{-1}_{\gamma\delta}\mathcal{L}^{(1)}_{\delta\beta}\right].$$

Absolute $\sigma$ and $\mu$ are reported only when an explicit $\tau$ is provided; otherwise they remain `None` (`CRTA_tau_unspecified`).

## 6. Spin Hall Conductivity (SHC)

Using the conventional Hermitian spin-current operator with spin quantization axis $\gamma$ and transport direction $\alpha$:

$$J^{\gamma}_{\alpha}(\mathbf{k}) = \frac{1}{2}\bigl\{S_\gamma(\mathbf{k}),\, v_\alpha(\mathbf{k})\bigr\}, \qquad S_\gamma = \frac{\hbar}{2}\sigma_\gamma,$$

the Kubo spin Berry curvature for band $n$ is

$$\Omega^{S_\gamma}_{n,\alpha\beta}(\mathbf{k}) = -2\operatorname{Im}\sum_{m \ne n} \frac{\langle u_{n\mathbf{k}} | J^{\gamma}_{\alpha}(\mathbf{k}) | u_{m\mathbf{k}} \rangle\, \langle u_{m\mathbf{k}} | v_\beta(\mathbf{k}) | u_{n\mathbf{k}} \rangle}{(E_{n\mathbf{k}} - E_{m\mathbf{k}})^2 + \eta^2},$$

and the spin Hall conductivity is $\sigma^{\gamma}_{\alpha\beta} = -\frac{e}{\hbar}\int_{\text{BZ}}\frac{d^d k}{(2\pi)^d}\sum_n f_{n\mathbf{k}} \Omega^{S_\gamma}_{n,\alpha\beta}(\mathbf{k})$ (in $\frac{\hbar}{2e}\,(\text{S/cm})$ for 3D or $\frac{\hbar}{2e}\,(e^2/h)$ for 2D, converted consistently to $(\hbar/e)\,\text{S/cm}$).

## 7. Modern-Theory Orbital Magnetization

In the modern theory of orbital magnetization (Thonhauser, Ceresoli, Vanderbilt, Resta, PRL 95, 137205 (2005); Ceresoli et al., PRB 74, 024408 (2006)), the total orbital magnetization is the sum of the local-circulation (LC) and itinerant-circulation (IC) pieces:

$$\mathbf{M}_{\text{orb}} = \mathbf{M}_{\text{LC}} + \mathbf{M}_{\text{IC}},$$

where in terms of the covariant derivative $\tilde{D}_\alpha$ and band energies $E_{n\mathbf{k}}$,

$$M_{\text{orb},\gamma} = \frac{e}{2\hbar}\int_{\text{BZ}}\frac{d^d k}{(2\pi)^d} \sum_{n\in\text{occ}}\sum_{m\in\text{unocc}} \epsilon_{\gamma\alpha\beta}\,\operatorname{Im}\!\Bigl[\tilde{D}_{\alpha, nm} \tilde{D}_{\beta, mn}\,\bigl(E_{n\mathbf{k}} + E_{m\mathbf{k}} - 2\mu\bigr)\Bigr],$$

supplemented by the intra-atomic orbital moment contribution when `orbital_moment_R` ($\mathbf{L}_{\text{atom}}$) is projected from AO shells.

## 8. Linear and Nonlinear Optics (Generalized Derivatives)

In the independent-particle velocity/length gauge with interband transition energies $\omega_{mn}(\mathbf{k}) = (E_{m\mathbf{k}} - E_{n\mathbf{k}})/\hbar$, occupation differences $f_{nm} = f_n - f_m$, and interband Berry connection $r^\alpha_{nm}(\mathbf{k}) = \tilde{A}^\alpha_{nm}(\mathbf{k}) = \bar{A}^\alpha_{nm} + i \tilde{D}^\alpha_{nm}$ ($n \ne m$):

1. **Joint Density of States (JDOS) & Linear Optical Conductivity**:
   $$\text{JDOS}(\omega) = \int_{\text{BZ}}\frac{d^d k}{(2\pi)^d}\sum_{n\ne m} f_{nm}\,\delta(\hbar\omega - E_{mn}),$$
   $$\sigma_{\alpha\beta}(\omega) = \frac{i e^2}{\hbar}\int_{\text{BZ}}\frac{d^d k}{(2\pi)^d}\sum_{n\ne m} \frac{f_{nm}\, r^\alpha_{nm} r^\beta_{mn}\, \omega_{mn}}{\omega - \omega_{mn} + i\eta}.$$
2. **Shift Current (Second-Order DC Photogalvanic Response)**:
   The shift current tensor $\sigma^{abc}_{\text{shift}}(0; \omega, -\omega)$ involves the gauge-covariant **generalized derivative** of the interband position matrix element:
   $$r^{b;a}_{nm}(\mathbf{k}) = \partial_{k_a} r^b_{nm} - i\bigl(r^a_{nn} - r^a_{mm}\bigr) r^b_{nm},$$
   evaluated via the sum-rule identity (Sipe & Shkrebtii, PRB 61, 5337 (2000)) using $v_{nm}$, $\Delta^a_{nm} = v^a_{nn} - v^a_{mm}$, $\partial_a v^b_{nm}$, and $\tilde{D}_a$:
   $$\sigma^{abc}_{\text{shift}}(\omega) = -\frac{i\pi e^3}{2\hbar^2}\int_{\text{BZ}}\frac{d^d k}{(2\pi)^d}\sum_{n\ne m} f_{nm}\bigl(r^b_{mn} r^{c;a}_{nm} + r^c_{mn} r^{b;a}_{nm}\bigr)\,\delta(\omega - \omega_{mn}).$$
3. **Injection Current & Second-Harmonic Generation (SHG)**:
   The injection current rate is governed by the velocity-difference asymmetry $\Delta^a_{nm}\operatorname{Im}(r^b_{mn} r^c_{nm})\,\delta(\omega - \omega_{mn})$, and SHG $\chi^{(2)}_{\alpha\beta\gamma}(-2\omega; \omega, \omega)$ combines interband and intraband generalized-derivative contributions with explicit 2D sheet vs 3D bulk volume normalization and independent-particle (RPA/exciton-free) caveats.
