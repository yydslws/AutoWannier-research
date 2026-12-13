"""Single source of truth for physical constants, unit conversions, and Fourier/sign conventions."""
from __future__ import annotations

import math

# CODATA 2018 / 2022 exact / standard atomic & condensed-matter constants
BOHR_TO_ANGSTROM: float = 0.529177210903
ANGSTROM_TO_BOHR: float = 1.0 / BOHR_TO_ANGSTROM
HARTREE_TO_EV: float = 27.211386245988
EV_TO_HARTREE: float = 1.0 / HARTREE_TO_EV
RYDBERG_TO_EV: float = 0.5 * HARTREE_TO_EV

# hbar^2 / m_e in eV * Angstrom^2
HBAR2_OVER_M0: float = 7.619964231073853

# 4*pi * e^2 / (4*pi*eps0) = e^2 / eps0 in eV * Angstrom (used in Drude plasma frequency)
E2_OVER_EPS0: float = 180.95128169876497

# Conductance quantum e^2 / h in Siemens (Ohm^-1) and (S/cm)*Angstrom
E_CHARGE_SI: float = 1.602176634e-19
H_PLANCK_SI: float = 6.62607015e-34
E2_OVER_H_SI: float = 3.87404586e-5
E2_OVER_H_S_PER_CM_ANG: float = 3874.04586  # (e^2 / h) / 1e-8 cm/Angstrom

# 3D anomalous Hall conductivity prefactor:
# sigma_ab [S/cm] = -(2*pi * e^2/h * 1e8 [S/cm * A]) / V_cell[A^3] * <sum_n f_n Omega_n,ab[A^2]>_BZ
AHC_3D_PREFACTOR: float = 2.0 * math.pi * E2_OVER_H_S_PER_CM_ANG

# Bohr magneton & Boltzmann / Planck constants
MU_B_EV_PER_TESLA: float = 5.7883818060e-5
KB_EV_PER_K: float = 8.617333262e-5
HBAR_EV_S: float = 6.582119569e-16

# Canonical sign & Fourier conventions recorded in provenance / observable payloads
CONVENTIONS: dict[str, str] = {
    "length_unit": "Angstrom",
    "energy_unit": "eV",
    "reciprocal_unit": "1/Angstrom (Cartesian) or dimensionless [0,1)^3 (fractional)",
    "lattice_storage": "A_col (columns = a1, a2, a3 in Angstrom); wannier90_tb.dat stores A_rows = A_col.T",
    "bloch_fourier_sign": "O(k) = sum_R exp(+2*pi*i * k_frac . R) / deg(R) * O(R)",
    "k_derivative_sign": "dO/dk_alpha = sum_R (i * R_cart_alpha / deg(R)) * exp(+2*pi*i * k_frac . R) * O(R)",
    "berry_connection": "A_alpha_nm(k) = i <u_nk | d/dk_alpha u_mk>",
    "berry_curvature": "Omega_ab = d_alpha A_beta - d_beta A_alpha = -2 Im <d_alpha u | d_beta u>; pseudovector Omega_z = Omega_xy",
    "ahc_sign": "sigma_ab = -(e^2/hbar) * int d^d k/(2*pi)^d sum_n f_n Omega_n_ab",
    "spin_operator_unit": "hbar/2 (dimensionless spin-1/2: S_alpha = sigma_alpha / 2; W90 .spn stores Pauli sigma_alpha = 2 * S_alpha)",
}
