"""Level 1 analytical tight-binding and non-orthogonal AO model constructors and exact reference functions."""
from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from .constants import HBAR2_OVER_M0
from .ir import SpinMode
from .model import WannierModel


def _diag_pos_r(R: np.ndarray, centres_cart: np.ndarray) -> np.ndarray:
    """Build tight-binding diagonal position operator r(R=0)_{m,n,a} = delta_{mn} tau_{m,a}."""
    nr = len(R)
    nw = centres_cart.shape[1]
    r_R = np.zeros((nr, 3, nw, nw), dtype=np.complex128)
    for idx, r in enumerate(R):
        if r[0] == 0 and r[1] == 0 and r[2] == 0:
            for ax in range(3):
                r_R[idx, ax] = np.diag(centres_cart[ax].astype(np.complex128))
    return r_R


def make_1d_chain(
    *,
    a: float = 3.0,
    t: float = -1.0,
    eps0: float = 0.0,
    L_vac: float = 20.0,
    fermi_energy_eV: Optional[float] = 0.0,
) -> tuple[WannierModel, dict[str, Any]]:
    """1D single-band tight-binding chain: E(k) = eps0 + 2*t*cos(k*a)."""
    lat = np.diag([a, L_vac, L_vac])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int64)
    H_R = np.zeros((3, 1, 1), dtype=np.complex128)
    H_R[0, 0, 0] = eps0
    H_R[1, 0, 0] = t
    H_R[2, 0, 0] = t
    centres = np.zeros((3, 1), dtype=np.float64)
    r_R = _diag_pos_r(R, centres)

    model = WannierModel.from_analytical(
        name="1d_chain",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        centres_cart=centres,
        fermi_energy_eV=fermi_energy_eV,
        n_valence=1,
        spin_mode=SpinMode.SPINLESS,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
        metadata={"a": a, "t": t, "eps0": eps0},
    )

    def energy_fn(k_fracs: np.ndarray) -> np.ndarray:
        k = np.atleast_2d(k_fracs)
        return (eps0 + 2.0 * t * np.cos(2.0 * np.pi * k[:, 0]))[:, None]

    def vel_fn(k_fracs: np.ndarray) -> np.ndarray:
        k = np.atleast_2d(k_fracs)
        vx = -2.0 * t * a * np.sin(2.0 * np.pi * k[:, 0])
        out = np.zeros((len(k), 1, 3), dtype=np.float64)
        out[:, 0, 0] = vx
        return out

    def mass_at_k0(k0_frac_x: float) -> float:
        curv = -2.0 * t * (a ** 2) * np.cos(2.0 * np.pi * k0_frac_x)
        return float(HBAR2_OVER_M0 / curv)

    def dos_fn(E: np.ndarray) -> np.ndarray:
        e_arr = np.asarray(E, dtype=np.float64)
        diff = 4.0 * t * t - (e_arr - eps0) ** 2
        out = np.zeros_like(e_arr)
        mask = diff > 1e-12
        out[mask] = 1.0 / (np.pi * np.sqrt(diff[mask]))
        return out

    refs = {"energy_fn": energy_fn, "vel_fn": vel_fn, "mass_at_k0": mass_at_k0, "dos_fn": dos_fn}
    return model, refs


def make_ssh_chain(
    *,
    a: float = 3.0,
    v: float = 1.0,
    w: float = 2.0,
    L_vac: float = 20.0,
) -> tuple[WannierModel, dict[str, Any]]:
    """SSH 1D dimerized chain: gap = 2|v-w|, Zak phase = 0 (|v|>|w|) vs pi (|v|<|w|)."""
    lat = np.diag([a, L_vac, L_vac])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int64)
    H_R = np.zeros((3, 2, 2), dtype=np.complex128)
    H_R[0] = np.array([[0.0, v], [v, 0.0]], dtype=np.complex128)
    H_R[1] = np.array([[0.0, 0.0], [w, 0.0]], dtype=np.complex128)
    H_R[2] = H_R[1].conj().T
    centres = np.zeros((3, 2), dtype=np.float64)
    r_R = _diag_pos_r(R, centres)

    model = WannierModel.from_analytical(
        name="ssh_1d",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        centres_cart=centres,
        fermi_energy_eV=0.0,
        n_valence=1,
        spin_mode=SpinMode.SPINLESS,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
        metadata={"a": a, "v": v, "w": w},
    )
    exact_gap = 2.0 * abs(abs(v) - abs(w))
    exact_zak = math.pi if abs(w) > abs(v) else 0.0

    def energy_fn(k_fracs: np.ndarray) -> np.ndarray:
        k = np.atleast_2d(k_fracs)
        d = np.sqrt(v * v + w * w + 2.0 * v * w * np.cos(2.0 * np.pi * k[:, 0]))
        return np.column_stack([-d, d])

    refs = {"gap_eV": exact_gap, "zak_phase_rad": exact_zak, "energy_fn": energy_fn}
    return model, refs


def make_massive_dirac_2d(
    *,
    v_F: float = 3.0,
    delta: float = 0.5,
    a: float = 1.0,
    wilson_mass: float = 0.0,
    L_vac: float = 20.0,
) -> tuple[WannierModel, dict[str, Any]]:
    """2D Massive Dirac lattice model: near Gamma, H = v_F*(kx*sigma_x + ky*sigma_y) + delta*sigma_z."""
    lat = np.diag([a, a, L_vac])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    t = v_F / a
    H_R = np.zeros((5, 2, 2), dtype=np.complex128)
    H_R[0] = (delta + 2.0 * wilson_mass) * sz
    H_R[1] = -0.5j * t * sx - 0.5 * wilson_mass * sz
    H_R[2] = H_R[1].conj().T
    H_R[3] = -0.5j * t * sy - 0.5 * wilson_mass * sz
    H_R[4] = H_R[3].conj().T

    centres = np.zeros((3, 2), dtype=np.float64)
    r_R = _diag_pos_r(R, centres)

    model = WannierModel.from_analytical(
        name="massive_dirac_2d",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        centres_cart=centres,
        fermi_energy_eV=0.0,
        n_valence=1,
        spin_mode=SpinMode.SPINLESS,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
        metadata={"v_F": v_F, "delta": delta, "a": a, "wilson_mass": wilson_mass},
    )
    sgn = 1.0 if delta >= 0 else -1.0
    refs = {
        "omega_z_gamma_A2": float(sgn * (v_F ** 2) / (2.0 * delta ** 2)),
        "g_xx_gamma_A2": float((v_F ** 2) / (4.0 * delta ** 2)),
        "gap_gamma_eV": float(2.0 * abs(delta)),
    }
    return model, refs


def make_qwz_2d(
    *,
    M: float = 1.0,
    t: float = 1.0,
    a: float = 1.0,
    L_vac: float = 20.0,
) -> tuple[WannierModel, dict[str, Any]]:
    """QWZ 2D Chern insulator: H = t*sin(kx*a)*sx + t*sin(ky*a)*sy + (M - t*cos(kx*a) - t*cos(ky*a))*sz."""
    lat = np.diag([a, a, L_vac])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    H_R = np.zeros((5, 2, 2), dtype=np.complex128)
    H_R[0] = M * sz
    H_R[1] = -0.5j * t * sx - 0.5 * t * sz
    H_R[2] = H_R[1].conj().T
    H_R[3] = -0.5j * t * sy - 0.5 * t * sz
    H_R[4] = H_R[3].conj().T

    centres = np.zeros((3, 2), dtype=np.float64)
    r_R = _diag_pos_r(R, centres)

    model = WannierModel.from_analytical(
        name="qwz_2d",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        centres_cart=centres,
        fermi_energy_eV=0.0,
        n_valence=1,
        spin_mode=SpinMode.SPINLESS,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
        metadata={"M": M, "t": t, "a": a},
    )
    if 0.0 < M < 2.0 * t:
        chern = -1
    elif -2.0 * t < M < 0.0:
        chern = 1
    else:
        chern = 0
    return model, {"chern": chern, "n_occ": 1}


def make_haldane_2d(
    *,
    t1: float = 1.0,
    t2: float = 0.2,
    phi: float = math.pi / 2.0,
    M: float = 0.0,
    a: float = 2.46,
    L_vac: float = 20.0,
    sublattice_pos: bool = True,
) -> tuple[WannierModel, dict[str, Any]]:
    """Haldane honeycomb Chern insulator model."""
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0])
    a3 = np.array([0.0, 0.0, L_vac])
    lat = np.column_stack([a1, a2, a3])

    R = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [1, -1, 0],
            [-1, 1, 0],
        ],
        dtype=np.int64,
    )
    rmap = {tuple(int(x) for x in rv): i for i, rv in enumerate(R)}
    H_R = np.zeros((len(R), 2, 2), dtype=np.complex128)
    # Onsite sublattice mass M * sigma_z and NN hopping t1
    H_R[rmap[(0, 0, 0)]] = np.array([[M, t1], [t1, -M]], dtype=np.complex128)
    for r_ab in ((-1, 0, 0), (0, -1, 0)):
        H_R[rmap[r_ab]][0, 1] += t1
        r_ba = (-r_ab[0], -r_ab[1], 0)
        H_R[rmap[r_ba]][1, 0] += t1

    # NNN complex hopping t2 * exp(+i phi) along (-1,0,0), (0,1,0), (1,-1,0) for A->A, conjugate for B->B
    nnn_pos = [(-1, 0, 0), (0, 1, 0), (1, -1, 0)]
    hp = t2 * np.exp(1j * phi)
    hm = t2 * np.exp(-1j * phi)
    for rp in nnn_pos:
        rn = (-rp[0], -rp[1], 0)
        H_R[rmap[rp]][0, 0] += hp
        H_R[rmap[rn]][0, 0] += hm
        H_R[rmap[rp]][1, 1] += hm
        H_R[rmap[rn]][1, 1] += hp

    if sublattice_pos:
        tau_a = np.zeros(3)
        tau_b = (a1 + a2) / 3.0
        centres = np.column_stack([tau_a, tau_b])
    else:
        centres = np.zeros((3, 2), dtype=np.float64)
    r_R = _diag_pos_r(R, centres)

    model = WannierModel.from_analytical(
        name="haldane_2d",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        centres_cart=centres,
        fermi_energy_eV=0.0,
        n_valence=1,
        spin_mode=SpinMode.SPINLESS,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
        metadata={"t1": t1, "t2": t2, "phi": phi, "M": M, "a": a},
    )
    m_crit = 3.0 * math.sqrt(3.0) * t2 * math.sin(phi)
    if abs(M) < abs(m_crit):
        chern = 1 if m_crit > 0 else -1
    else:
        chern = 0
    return model, {"chern": chern, "n_occ": 1, "m_crit": m_crit}


def make_kane_mele_2d(
    *,
    t1: float = 1.0,
    lam_so: float = 0.1,
    lam_v: float = 0.1,
    lam_r: float = 0.0,
    a: float = 2.46,
    L_vac: float = 20.0,
) -> tuple[WannierModel, dict[str, Any]]:
    """Kane-Mele 2D QSH insulator in basis [A_up, A_dn, B_up, B_dn]."""
    hal_up, _ = make_haldane_2d(t1=t1, t2=lam_so, phi=math.pi / 2.0, M=lam_v, a=a, L_vac=L_vac, sublattice_pos=True)
    hal_dn, _ = make_haldane_2d(t1=t1, t2=lam_so, phi=-math.pi / 2.0, M=lam_v, a=a, L_vac=L_vac, sublattice_pos=True)

    R = hal_up.R.copy()
    nr = len(R)
    rmap = {tuple(int(x) for x in rv): i for i, rv in enumerate(R)}
    # Order: [A_up(0), A_dn(1), B_up(2), B_dn(3)] -> permutation from [A_up, B_up, A_dn, B_dn] is [0, 2, 1, 3]
    H_R = np.zeros((nr, 4, 4), dtype=np.complex128)
    for ir in range(nr):
        hu = hal_up.H_R[ir]
        hd = hal_dn.H_R[ir]
        # A=(0,1), B=(2,3)
        H_R[ir, 0, 0] = hu[0, 0]; H_R[ir, 0, 2] = hu[0, 1]
        H_R[ir, 2, 0] = hu[1, 0]; H_R[ir, 2, 2] = hu[1, 1]
        H_R[ir, 1, 1] = hd[0, 0]; H_R[ir, 1, 3] = hd[0, 1]
        H_R[ir, 3, 1] = hd[1, 0]; H_R[ir, 3, 3] = hd[1, 1]

    if abs(lam_r) > 0.0:
        # Nearest-neighbor Rashba term: i * lam_R * (s x d_hat)_z
        a1 = hal_up.lattice[:, 0]
        a2 = hal_up.lattice[:, 1]
        tau_b = (a1 + a2) / 3.0
        nn_list = [((0, 0, 0), tau_b), ((-1, 0, 0), tau_b - a1), ((0, -1, 0), tau_b - a2)]
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
        for r_ab, d_vec in nn_list:
            d_hat = d_vec / np.linalg.norm(d_vec)
            # (s x d_hat)_z = sx * d_y - sy * d_x
            rashba_2x2 = 1j * lam_r * (sx * d_hat[1] - sy * d_hat[0])
            H_R[rmap[r_ab], 0:2, 2:4] += rashba_2x2
            r_ba = (-r_ab[0], -r_ab[1], 0)
            H_R[rmap[r_ba], 2:4, 0:2] += rashba_2x2.conj().T

    centres = np.column_stack([
        hal_up.centres_cart[:, 0], hal_up.centres_cart[:, 0],
        hal_up.centres_cart[:, 1], hal_up.centres_cart[:, 1],
    ])
    r_R = _diag_pos_r(R, centres)

    # Exact spin operator at R=(0,0,0) in [A_up, A_dn, B_up, B_dn]
    spin_R = np.zeros((nr, 3, 4, 4), dtype=np.complex128)
    sx = 0.5 * np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = 0.5 * np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    i0 = rmap[(0, 0, 0)]
    for ax, sm in enumerate((sx, sy, sz)):
        spin_R[i0, ax, 0:2, 0:2] = sm
        spin_R[i0, ax, 2:4, 2:4] = sm

    model = WannierModel.from_analytical(
        name="kane_mele_2d",
        lattice_cols=hal_up.lattice,
        R=R,
        H_R=H_R,
        r_R=r_R,
        spin_R=spin_R,
        centres_cart=centres,
        fermi_energy_eV=0.0,
        n_valence=2,
        spin_mode=SpinMode.NONCOLLINEAR,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
        spin_operator_mode="exact_ao_projected",
        metadata={"t1": t1, "lam_so": lam_so, "lam_v": lam_v, "lam_r": lam_r, "a": a},
    )
    z2_expected = 1 if abs(lam_v) < 3.0 * math.sqrt(3.0) * abs(lam_so) and abs(lam_r) < 0.5 * abs(lam_so) else (
        0 if abs(lam_v) > 3.0 * math.sqrt(3.0) * abs(lam_so) else None
    )
    return model, {"z2": z2_expected, "n_occ": 2}


def make_rashba_2d(
    *,
    t: float = 1.0,
    alpha_R: float = 0.4,
    a: float = 3.0,
    L_vac: float = 20.0,
    fermi_energy_eV: float = 0.2,
) -> tuple[WannierModel, dict[str, Any]]:
    """2D Rashba spin-split tight-binding model: H(k) ~ (hbar^2 k^2 / 2m*) + alpha_R*(kx*sy - ky*sx)."""
    lat = np.diag([a, a, L_vac])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    s0 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    ar = alpha_R / a
    H_R = np.zeros((5, 2, 2), dtype=np.complex128)
    H_R[0] = 2.0 * t * s0
    # -0.5*t*(e^{ikx} + e^{-ikx}) -> -t cos(kx)
    # + alpha_R/a * sin(kx) * sy = -0.5i * ar * (e^{ikx} - e^{-ikx}) * sy
    H_R[1] = -0.5 * t * s0 - 0.5j * ar * sy
    H_R[2] = H_R[1].conj().T
    # - alpha_R/a * sin(ky) * sx = +0.5i * ar * (e^{iky} - e^{-iky}) * sx
    H_R[3] = -0.5 * t * s0 + 0.5j * ar * sx
    H_R[4] = H_R[3].conj().T

    centres = np.zeros((3, 2), dtype=np.float64)
    r_R = _diag_pos_r(R, centres)
    spin_R = np.zeros((5, 3, 2, 2), dtype=np.complex128)
    spin_R[0, 0] = 0.5 * sx
    spin_R[0, 1] = 0.5 * sy
    spin_R[0, 2] = 0.5 * sz

    model = WannierModel.from_analytical(
        name="rashba_2d",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        spin_R=spin_R,
        centres_cart=centres,
        fermi_energy_eV=fermi_energy_eV,
        n_valence=1,
        spin_mode=SpinMode.NONCOLLINEAR,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
        spin_operator_mode="exact_ao_projected",
        metadata={"t": t, "alpha_R": alpha_R, "a": a},
    )

    def exact_splitting(k_fracs: np.ndarray) -> np.ndarray:
        k = np.atleast_2d(k_fracs)
        sx_k = np.sin(2.0 * np.pi * k[:, 0])
        sy_k = np.sin(2.0 * np.pi * k[:, 1])
        return 2.0 * ar * np.sqrt(sx_k ** 2 + sy_k ** 2)

    def exact_spin_expectation_upper(k_fracs: np.ndarray) -> np.ndarray:
        k = np.atleast_2d(k_fracs)
        sx_k = np.sin(2.0 * np.pi * k[:, 0])
        sy_k = np.sin(2.0 * np.pi * k[:, 1])
        norm = np.maximum(np.sqrt(sx_k ** 2 + sy_k ** 2), 1e-15)
        out = np.zeros((len(k), 3), dtype=np.float64)
        out[:, 0] = -0.5 * sy_k / norm
        out[:, 1] = 0.5 * sx_k / norm
        return out

    return model, {
        "m_star_over_m0": float(HBAR2_OVER_M0 / (t * a * a)),
        "exact_splitting": exact_splitting,
        "exact_spin_upper": exact_spin_expectation_upper,
    }


def make_parabolic_anisotropic_model(
    *,
    m_e: tuple[float, float] = (0.25, 1.0),
    m_h: tuple[float, float] = (-0.4, -1.6),
    theta_deg: float = 30.0,
    gap_eV: float = 1.5,
    a: float = 3.0,
    L_vac: float = 20.0,
) -> tuple[WannierModel, dict[str, Any]]:
    """2-band anisotropic rotated semiconductor model with exact signed m_e > 0 and m_h < 0 at Gamma."""
    lat = np.diag([a, a, L_vac])
    R = np.array(
        [
            [0, 0, 0],
            [1, 0, 0], [-1, 0, 0],
            [0, 1, 0], [0, -1, 0],
            [1, 1, 0], [-1, -1, 0],
            [1, -1, 0], [-1, 1, 0],
        ],
        dtype=np.int64,
    )
    rmap = {tuple(int(x) for x in rv): i for i, rv in enumerate(R)}
    th = math.radians(theta_deg)
    Q = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=np.float64)

    def _band_coeffs(m1: float, m2: float) -> tuple[np.ndarray, float, float, float]:
        # Curvature matrix C = Q diag(hbar^2/m1, hbar^2/m2) Q^T
        C = Q @ np.diag([HBAR2_OVER_M0 / m1, HBAR2_OVER_M0 / m2]) @ Q.T
        cxx, cyy, cxy = float(C[0, 0]), float(C[1, 1]), float(C[0, 1])
        return C, cxx, cyy, cxy

    # E(k) = E0 + (cxx/a^2)*(1-cos(kx a)) + (cyy/a^2)*(1-cos(ky a)) + (cxy/a^2)*sin(kx a)*sin(ky a)
    # sin(kx a)*sin(ky a) = -0.25*(e^{i(kx+ky)} + e^{-i(kx+ky)} - e^{i(kx-ky)} - e^{-i(kx-ky)})
    H_R = np.zeros((len(R), 2, 2), dtype=np.complex128)
    for band, (m_pair, e0) in enumerate(((m_h, -0.5 * gap_eV), (m_e, 0.5 * gap_eV))):
        _, cxx, cyy, cxy = _band_coeffs(m_pair[0], m_pair[1])
        tx = cxx / (a * a)
        ty = cyy / (a * a)
        txy = cxy / (a * a)
        H_R[rmap[(0, 0, 0)], band, band] = e0 + tx + ty
        H_R[rmap[(1, 0, 0)], band, band] = -0.5 * tx
        H_R[rmap[(-1, 0, 0)], band, band] = -0.5 * tx
        H_R[rmap[(0, 1, 0)], band, band] = -0.5 * ty
        H_R[rmap[(0, -1, 0)], band, band] = -0.5 * ty
        H_R[rmap[(1, 1, 0)], band, band] = -0.25 * txy
        H_R[rmap[(-1, -1, 0)], band, band] = -0.25 * txy
        H_R[rmap[(1, -1, 0)], band, band] = 0.25 * txy
        H_R[rmap[(-1, 1, 0)], band, band] = 0.25 * txy

    centres = np.zeros((3, 2), dtype=np.float64)
    r_R = _diag_pos_r(R, centres)
    model = WannierModel.from_analytical(
        name="parabolic_anisotropic_2d",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        centres_cart=centres,
        fermi_energy_eV=0.0,
        n_valence=1,
        spin_mode=SpinMode.SPINLESS,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
        metadata={"m_e": m_e, "m_h": m_h, "theta_deg": theta_deg, "gap_eV": gap_eV},
    )
    refs = {
        "gap_eV": gap_eV,
        "m_e_principal": sorted(m_e, key=abs),
        "m_h_principal": sorted(m_h, key=abs),
        "rotation_matrix": Q,
    }
    return model, refs


def make_flat_band_toy(
    *,
    bandwidth_eV: float = 0.001,
    gap_eV: float = 0.5,
    a: float = 25.0,
    L_vac: float = 20.0,
) -> tuple[WannierModel, dict[str, Any]]:
    """Flat-band toy model (e.g. moire-scale cell) with exact controllable bandwidth."""
    lat = np.diag([a, a, L_vac])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    t_flat = 0.125 * bandwidth_eV  # bandwidth = 8 * t_flat
    H_R = np.zeros((5, 2, 2), dtype=np.complex128)
    H_R[0] = np.diag([-0.5 * gap_eV, 0.5 * gap_eV]).astype(np.complex128)
    for ir in (1, 2, 3, 4):
        H_R[ir] = np.diag([t_flat, -t_flat]).astype(np.complex128)
    centres = np.zeros((3, 2), dtype=np.float64)
    r_R = _diag_pos_r(R, centres)
    model = WannierModel.from_analytical(
        name="flat_band_toy",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        centres_cart=centres,
        fermi_energy_eV=0.0,
        n_valence=1,
        spin_mode=SpinMode.SPINLESS,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    return model, {"bandwidth_eV": bandwidth_eV, "gap_eV": gap_eV - bandwidth_eV}


def make_nonorthogonal_toy(
    *,
    a: float = 3.0,
    s_hop: float = 0.15,
    h_hop: float = -0.6,
    exchange_split: float = 0.4,
    L_vac: float = 20.0,
) -> tuple[WannierModel, dict[str, Any]]:
    """Non-orthogonal S != I spinful toy model with analytical eigenvalues and exact magnetic moment."""
    lat = np.diag([a, L_vac, L_vac])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int64)
    # 2 spin orbitals (up, dn) on 1 site:
    # S(k) = (1 + 2*s_hop*cos(k*a)) * I_2, H(k) = diag(-exchange_split/2 + 2*h_hop*cos(k*a), +exchange_split/2 + 2*h_hop*cos(k*a))
    S_R = np.zeros((3, 2, 2), dtype=np.complex128)
    S_R[0] = np.eye(2, dtype=np.complex128)
    S_R[1] = s_hop * np.eye(2, dtype=np.complex128)
    S_R[2] = s_hop * np.eye(2, dtype=np.complex128)

    H_R = np.zeros((3, 2, 2), dtype=np.complex128)
    H_R[0] = np.diag([-0.5 * exchange_split, 0.5 * exchange_split]).astype(np.complex128)
    H_R[1] = h_hop * np.eye(2, dtype=np.complex128)
    H_R[2] = h_hop * np.eye(2, dtype=np.complex128)

    # Exact spin operator S_alpha(R) = 0.5 * sigma_alpha * S(R)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    spin_R = np.zeros((3, 3, 2, 2), dtype=np.complex128)
    for ir in range(3):
        for ax, sm in enumerate((sx, sy, sz)):
            spin_R[ir, ax] = 0.5 * sm @ S_R[ir]

    centres = np.zeros((3, 2), dtype=np.float64)
    r_R = np.zeros((3, 3, 2, 2), dtype=np.complex128)

    # Set Ef = 0.0 so lower spin-up band E_up(k) = (-exchange_split/2 + 2*h_hop*cos) / (1 + 2*s_hop*cos)
    # Wait: make exchange_split large enough that spin-up is fully below Ef=0 and spin-dn is partly/unoccupied
    model = WannierModel.from_analytical(
        name="nonorthogonal_toy",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        S_R=S_R,
        r_R=r_R,
        spin_R=spin_R,
        centres_cart=centres,
        fermi_energy_eV=0.0,
        n_valence=1,
        spin_mode=SpinMode.NONCOLLINEAR_MAGNETIC,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
        spin_operator_mode="exact_ao_projected",
    )

    def energy_fn(k_fracs: np.ndarray) -> np.ndarray:
        k = np.atleast_2d(k_fracs)
        c = np.cos(2.0 * np.pi * k[:, 0])
        sk = 1.0 + 2.0 * s_hop * c
        e_up = (-0.5 * exchange_split + 2.0 * h_hop * c) / sk
        e_dn = (0.5 * exchange_split + 2.0 * h_hop * c) / sk
        return np.column_stack([np.minimum(e_up, e_dn), np.maximum(e_up, e_dn)])

    return model, {"energy_fn": energy_fn, "s_hop": s_hop}
