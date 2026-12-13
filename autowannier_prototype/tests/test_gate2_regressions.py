"""Permanent regression tests covering all Gate 2 repair findings (C1, C2, R2, R3)."""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from aw_next import metrics as aw_metrics
from aw_next.analytical_models import (
    make_1d_chain,
    make_haldane_2d,
    make_kane_mele_2d,
    make_massive_dirac_2d,
    make_nonorthogonal_toy,
    make_qwz_2d,
    make_rashba_2d,
    make_ssh_chain,
)
from aw_next.backends.external import cross_validate_ao_vs_wannier
from aw_next.config import resolve_build_config
from aw_next.constants import E2_OVER_EPS0, HBAR2_OVER_M0
from aw_next.interpolation import WannierInterpolator
from aw_next.ir import AWError, ERR_INPUT_INVALID, SpinMode
from aw_next.model import ProjectedOperatorRecord, WannierModel
from aw_next.pipeline import _build_plot_data, _summarize_property_metric, build_command
from aw_next.properties import compute_property
from aw_next.properties.optics import _extract_band_matrices
from aw_next.refine import _evaluate_scalar_observable, refine_model_for_property
from aw_next.wannier.kmesh import compute_b_stencil
from tests.fixtures import write_deeph_v0
import tools.physics_check as pc

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTO_ROOT = REPO_ROOT / "autowannier_prototype"


def _to_complex(val: Any) -> np.ndarray:
    if isinstance(val, dict) and "real" in val:
        return np.asarray(val["real"], dtype=np.float64) + 1j * np.asarray(val["imag"], dtype=np.float64)
    return np.asarray(val, dtype=np.complex128)


def _make_nonorthogonal_haldane(
    *,
    M: float = 0.0,
    t2: float = 0.2,
    phi: float = math.pi / 2.0,
    s_hop: float = 0.12,
    r_k_amp: float = 0.18,
    position_operator_mode: str = "exact_continuum_ao",
) -> WannierModel:
    """Construct a genuinely non-orthogonal (non-scalar k-dependent S(k) != I) 2D Haldane-derived AO model."""
    hal, _ = make_haldane_2d(M=M, t2=t2, phi=phi, sublattice_pos=True)
    # Build non-scalar, k-dependent symmetric positive-definite L(R) so S(R) is non-trivial:
    # L(k) = I + s_hop * diag(1.0, 0.45) * cos(k_1) + 0.5*s_hop * sigma_x * cos(k_2)
    # Use upper-triangular Cholesky-like factor in R-space: S(k) = L(k)^H L(k) or direct positive-definite S(R):
    # Direct S(R) with ||S(R!=0)||_sum < 0.5 guarantees S(k) > 0 everywhere and S(-R) = S(R)^H.
    rmap = {tuple(int(x) for x in rv): i for i, rv in enumerate(hal.R)}
    S_R = np.zeros_like(hal.S_R) if hal.S_R is not None else np.zeros_like(hal.H_R)
    S_R[rmap[(0, 0, 0)]] = np.diag([1.0, 1.15]).astype(np.complex128)
    s1 = np.array([[s_hop, 0.35 * s_hop], [0.20 * s_hop, 0.55 * s_hop]], dtype=np.complex128)
    s2 = np.array([[0.4 * s_hop, -0.25j * s_hop], [0.15j * s_hop, 0.85 * s_hop]], dtype=np.complex128)
    S_R[rmap[(1, 0, 0)]] = s1
    S_R[rmap[(-1, 0, 0)]] = s1.conj().T
    S_R[rmap[(0, 1, 0)]] = s2
    S_R[rmap[(0, -1, 0)]] = s2.conj().T

    # Build k-dependent r_R with nonzero Berry connection curl Ombar = d_x A_y - d_y A_x
    r_R = hal.r_R.copy()
    assert r_R is not None
    # Add Hermitian k-dependent off-diagonal + diagonal dipole terms along x and y
    rx1 = np.array([[0.0, r_k_amp], [r_k_amp, 0.1 * r_k_amp]], dtype=np.complex128)
    ry1 = np.array([[0.15 * r_k_amp, -1j * r_k_amp], [1j * r_k_amp, -0.1 * r_k_amp]], dtype=np.complex128)
    r_R[rmap[(1, 0, 0)], 0] += rx1
    r_R[rmap[(-1, 0, 0)], 0] += rx1.conj().T
    r_R[rmap[(1, 0, 0)], 1] += ry1
    r_R[rmap[(-1, 0, 0)], 1] += ry1.conj().T
    r_R[rmap[(0, 1, 0)], 0] += 0.6 * ry1
    r_R[rmap[(0, -1, 0)], 0] += 0.6 * ry1.conj().T
    r_R[rmap[(0, 1, 0)], 1] += -0.5 * rx1
    r_R[rmap[(0, -1, 0)], 1] += -0.5 * rx1.conj().T

    return WannierModel.from_analytical(
        name="nonorth_haldane_2d",
        lattice_cols=hal.lattice,
        R=hal.R,
        H_R=hal.H_R,
        S_R=S_R,
        r_R=r_R,
        centres_cart=hal.centres_cart,
        fermi_energy_eV=0.0,
        n_valence=1,
        spin_mode=SpinMode.SPINLESS,
        position_operator_mode=position_operator_mode,
    )


def _make_inversion_broken_polar_2d(
    *,
    v_t: float = 0.35,
    v_F: float = 1.5,
    delta: float = 0.30,
    w_m: float = 0.40,
    asym_x: float = 0.45,
    asym_y: float = 0.25,
    m_z: float = 0.0,
    fermi_energy_eV: float = 0.55,
    include_spin: bool = False,
) -> WannierModel:
    """2D tilted, inversion-broken (and optionally TRS-broken) polar Dirac model."""
    lat = np.diag([1.0, 1.0, 20.0])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    s0 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    H_R = np.zeros((5, 2, 2), dtype=np.complex128)
    H_R[0] = (delta + 2.0 * w_m) * sz + m_z * sx
    H_R[1] = -0.5j * v_t * s0 - 0.5j * v_F * sx - 0.5 * w_m * sz - 0.5j * asym_x * sz
    H_R[2] = H_R[1].conj().T
    H_R[3] = -0.5j * v_F * sy - 0.5 * w_m * sz - 0.5j * asym_y * sz
    H_R[4] = H_R[3].conj().T

    r_R = np.zeros((5, 3, 2, 2), dtype=np.complex128)
    r_R[0, 0] = 0.12 * sx + 0.08 * sz
    r_R[0, 1] = 0.09 * sy - 0.05 * sz
    r_R[1, 0] = 0.04 * sx
    r_R[2, 0] = 0.04 * sx
    r_R[3, 1] = 0.03 * sy
    r_R[4, 1] = 0.03 * sy

    spin_R = None
    spin_mode = SpinMode.SPINLESS
    spin_op_mode = "missing"
    if include_spin:
        spin_R = np.zeros((5, 3, 2, 2), dtype=np.complex128)
        spin_R[0, 0] = 0.5 * sx
        spin_R[0, 1] = 0.5 * sy
        spin_R[0, 2] = 0.5 * sz
        spin_mode = SpinMode.NONCOLLINEAR_MAGNETIC
        spin_op_mode = "exact_ao_projected"

    return WannierModel.from_analytical(
        name="polar_dirac_2d",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        spin_R=spin_R,
        centres_cart=np.array([[0.0, 0.12], [0.0, -0.08], [0.0, 0.0]], dtype=np.float64),
        fermi_energy_eV=fermi_energy_eV,
        n_valence=1,
        spin_mode=spin_mode,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
        spin_operator_mode=spin_op_mode,
    )


def _make_1d_inversion_broken_chain(*, a: float = 3.2, v: float = 1.2, w: float = 0.7, delta: float = 0.45) -> WannierModel:
    """1D Rice-Mele chain with broken inversion symmetry (sublattice potential delta != 0, v != w)."""
    lat = np.diag([a, 20.0, 20.0])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int64)
    H_R = np.zeros((3, 2, 2), dtype=np.complex128)
    H_R[0] = np.array([[delta, v], [v, -delta]], dtype=np.complex128)
    H_R[1] = np.array([[0.0, 0.0], [w, 0.0]], dtype=np.complex128)
    H_R[2] = H_R[1].conj().T

    centres = np.array([[0.0, 0.35 * a], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    r_R = np.zeros((3, 3, 2, 2), dtype=np.complex128)
    r_R[0, 0] = np.diag(centres[0]).astype(np.complex128)
    # Add weak inter-site x-dipole to represent continuous Wannier dipole
    r_R[0, 0, 0, 1] = 0.15
    r_R[0, 0, 1, 0] = 0.15

    return WannierModel.from_analytical(
        name="rice_mele_1d",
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


# ---------------------------------------------------------------------------
# 1. [C1-BUG-1] effective_mass_at on hexagonal and skewed non-symmetric lattices
# ---------------------------------------------------------------------------
def test_gate2_c1_effective_mass_hexagonal_and_skewed_lattices():
    # Hexagonal Haldane (non-symmetric upper-triangular lattice & rlat)
    hal, _ = make_haldane_2d(M=0.5, t1=1.0, t2=0.0, phi=0.0, a=2.46)
    assert not np.allclose(hal.lattice, hal.lattice.T)
    assert np.allclose(hal.rlat.T @ hal.lattice, 2.0 * np.pi * np.eye(3), atol=1e-12)

    k_K = np.array([1.0 / 3.0, -1.0 / 3.0, 0.0])
    m_cb_pc = pc.effective_mass_at(k_K, 1, hal.R, hal.deg, hal.H_R, hal.lattice_rows, hal.rlat_rows, dims=(0, 1))
    m_cb_aw = aw_metrics.effective_mass_at(k_K, 1, hal.R, hal.deg, hal.H_R, hal.rlat_rows, dims=(0, 1))
    m_vb_pc = pc.effective_mass_at(k_K, 0, hal.R, hal.deg, hal.H_R, hal.lattice_rows, hal.rlat_rows, dims=(0, 1))

    # Near massive Dirac K-point: E(q) = +- sqrt(M^2 + v_F^2 q^2), v_F = (sqrt(3)/2) * a * t1
    v_F = 0.5 * math.sqrt(3.0) * 2.46 * 1.0
    m_dirac_exact = HBAR2_OVER_M0 * 0.5 / (v_F ** 2)
    for m_list in (m_cb_pc, m_cb_aw):
        assert len(m_list) == 2
        assert m_list[0] is not None and m_list[1] is not None
        assert m_list[0] > 0.0 and m_list[1] > 0.0
        assert np.allclose(m_list, [m_dirac_exact, m_dirac_exact], rtol=5e-3)
    assert m_vb_pc[0] is not None and m_vb_pc[1] is not None
    assert m_vb_pc[0] < 0.0 and m_vb_pc[1] < 0.0
    assert np.allclose(m_vb_pc, [-m_dirac_exact, -m_dirac_exact], rtol=5e-3)

    # Skewed non-symmetric 3D lattice with exact analytical anisotropic Hessian
    A_col = np.array(
        [
            [3.0, 1.1, 0.2],
            [0.4, 3.4, -0.3],
            [0.0, 0.2, 4.1],
        ],
        dtype=np.float64,
    )
    assert not np.allclose(A_col, A_col.T)
    B_col = 2.0 * math.pi * np.linalg.inv(A_col).T
    assert np.allclose(B_col.T @ A_col, 2.0 * math.pi * np.eye(3), atol=1e-12)
    A_rows = A_col.T
    B_rows = B_col.T

    R = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ],
        dtype=np.int64,
    )
    deg = np.ones(len(R), dtype=np.float64)
    ts = (-0.50, -0.35, -0.22)  # E_cb(k) = 1.0 + sum_i (-t_i)*(1 - cos(k.a_i))
    H_R = np.zeros((len(R), 2, 2), dtype=np.complex128)
    sum_neg_t = sum(-t_i for t_i in ts)
    H_R[0] = np.diag([-(1.0 + sum_neg_t), +(1.0 + sum_neg_t)]).astype(np.complex128)
    for idx_ax, t_i in enumerate(ts):
        blk = np.diag([-0.5 * t_i, +0.5 * t_i]).astype(np.complex128)
        H_R[1 + 2 * idx_ax] = blk
        H_R[2 + 2 * idx_ax] = blk

    hess_cb = sum((-t_i) * np.outer(A_col[:, idx_ax], A_col[:, idx_ax]) for idx_ax, t_i in enumerate(ts))
    eig_h = np.linalg.eigvalsh(hess_cb)
    exact_cb = sorted((HBAR2_OVER_M0 / eig_h).tolist(), key=abs)
    exact_vb = [-x for x in exact_cb]

    k0 = np.array([0.0, 0.0, 0.0])
    got_cb_pc = pc.effective_mass_at(k0, 1, R, deg, H_R, A_rows, B_rows, dims=(0, 1, 2))
    got_cb_aw = aw_metrics.effective_mass_at(k0, 1, R, deg, H_R, B_rows, dims=(0, 1, 2))
    got_vb_pc = pc.effective_mass_at(k0, 0, R, deg, H_R, A_rows, B_rows, dims=(0, 1, 2))

    assert np.allclose(got_cb_pc, exact_cb, rtol=1e-2)
    assert np.allclose(got_cb_aw, exact_cb, rtol=1e-2)
    assert np.allclose(got_vb_pc, exact_vb, rtol=1e-2)


# ---------------------------------------------------------------------------
# 2. [R2-2] compute_layer_valley_analysis with n_reg == 0 and z-split / custom key
# ---------------------------------------------------------------------------
def test_gate2_r2_2_layer_valley_n_reg_zero_centres_z_split():
    hal, _ = make_haldane_2d(M=0.3, t2=0.15, phi=math.pi / 2.0)
    # Give orbital 0 and 1 distinct z coordinates so layer_ops_k comes from centres_cart z-split
    centres = hal.centres_cart.copy()
    centres[2, 0] = -1.5
    centres[2, 1] = +1.5
    m_zsplit = WannierModel.from_analytical(
        name="haldane_zsplit",
        lattice_cols=hal.lattice,
        R=hal.R,
        H_R=hal.H_R,
        r_R=hal.r_R,
        centres_cart=centres,
        fermi_energy_eV=0.0,
        n_valence=1,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    # Choose valley center far from 4x4 grid points {0, 0.25, 0.5, 0.75} with small radius -> n_reg == 0
    res = compute_property(
        "layer_valley_analysis",
        m_zsplit,
        kmesh=[4, 4, 1],
        valley_centers={"off_grid": [0.125, 0.125, 0.0]},
        valley_radius_frac=0.01,
        n_occ=1,
    )
    assert res["status"]["execution"] == "computed"
    v_sum = res["data"]["valleys"]["off_grid"]
    assert v_sum["n_grid_points_in_valley"] == 0
    lw = v_sum["layer_weights"]
    assert "bottom" in lw and "top" in lw
    assert lw["bottom"] + lw["top"] == pytest.approx(1.0, abs=1e-10)
    assert 0.0 <= lw["bottom"] <= 1.0 and 0.0 <= lw["top"] <= 1.0

    # Also test extra_operators_R key NOT prefixed by "layer:" (e.g. key="top_layer", kind="layer")
    op_top = np.zeros((1, 2, 2), dtype=np.complex128)
    op_top[0, 1, 1] = 1.0
    op_bot = np.zeros((1, 2, 2), dtype=np.complex128)
    op_bot[0, 0, 0] = 1.0
    m_extra = WannierModel.from_analytical(
        name="haldane_custom_layer_key",
        lattice_cols=hal.lattice,
        R=hal.R,
        H_R=hal.H_R,
        r_R=hal.r_R,
        centres_cart=hal.centres_cart,
        fermi_energy_eV=0.0,
        n_valence=1,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    m_extra.extra_operators_R["bottom_layer"] = ProjectedOperatorRecord(
        name="bottom_layer",
        kind="layer",
        R=np.array([[0, 0, 0]], dtype=np.int64),
        deg=np.array([1.0]),
        blocks_R=op_bot,
        operator_quality="computed",
    )
    m_extra.extra_operators_R["top_layer"] = ProjectedOperatorRecord(
        name="top_layer",
        kind="layer",
        R=np.array([[0, 0, 0]], dtype=np.int64),
        deg=np.array([1.0]),
        blocks_R=op_top,
        operator_quality="computed",
    )
    res_ex = compute_property(
        "layer_valley_analysis",
        m_extra,
        kmesh=[4, 4, 1],
        valley_centers={"off_grid": [0.125, 0.125, 0.0]},
        valley_radius_frac=0.01,
        n_occ=1,
    )
    assert res_ex["data"]["valleys"]["off_grid"]["n_grid_points_in_valley"] == 0
    lw_ex = res_ex["data"]["valleys"]["off_grid"]["layer_weights"]
    assert set(lw_ex.keys()) == {"bottom_layer", "top_layer"}
    assert lw_ex["bottom_layer"] + lw_ex["top_layer"] == pytest.approx(1.0, abs=1e-10)


# ---------------------------------------------------------------------------
# 3. [R2-3] 1D SHG unit scaling ("nm^3/V" == E2_OVER_EPS0 * 1e-3 * chi2_natural)
# ---------------------------------------------------------------------------
def test_gate2_r2_3_1d_shg_unit_scaling():
    m_1d = _make_1d_inversion_broken_chain()
    assert m_1d.dimension == 1
    res = compute_property("shg", m_1d, omega_eV=[0.8, 1.4], kmesh=[64, 1, 1], eta_eV=0.04, check_convergence=False)
    assert res["status"]["execution"] == "computed"
    d = res["data"]
    assert d["unit"] == "nm^3/V"

    chi2 = _to_complex(d["chi2"])
    chi2_nat = _to_complex(d["chi2_natural"])
    chi2_inter = _to_complex(d["chi2_inter"])
    chi2_intra = _to_complex(d["chi2_intra"])

    assert np.max(np.abs(chi2_nat[:, 0, 0, 0])) > 1e-4
    expected_scale = E2_OVER_EPS0 * 1e-3
    assert np.allclose(chi2, expected_scale * chi2_nat, rtol=1e-12, atol=1e-14)
    assert np.allclose(chi2_inter + chi2_intra, chi2, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# 4. [R2-4 & C2-2] Non-orthogonal S_R != None: r_deriv vs parallel-transport FD & M_orb energy shift
# ---------------------------------------------------------------------------
def test_gate2_r2_4_c2_2_nonorthogonal_r_deriv_and_orbital_magnetization():
    # A) Non-scalar k-dependent S(k) != I: r_deriv matches parallel-transported finite differences
    # Break inversion (M != 0) on non-orthogonal Haldane with nonzero k-dependent r_R
    m_no = _make_nonorthogonal_haldane(M=0.35, t2=0.2, phi=math.pi / 2.0, s_hop=0.14, r_k_amp=0.20)
    interp = WannierInterpolator(m_no)
    k0 = np.array([[0.17, 0.29, 0.0]], dtype=np.float64)
    E0, C0_all = interp.solve_k(k0, return_vectors=True)
    mats0 = _extract_band_matrices(interp, k0, E_all=E0, C_all=C0_all, need_gen_deriv=True, deg_tol=1e-6)
    r_deriv_got = mats0["r_deriv"][0]  # (3, 3, nw, nw)

    C0 = C0_all[0]
    AW0 = [interp.bloch_AW(k0, a)[0] for a in range(3)]
    Abar0 = [0.5 * (C0.conj().T @ AW0[a] @ C0 + (C0.conj().T @ AW0[a] @ C0).conj().T) for a in range(3)]

    dk_cart = 1e-4
    inv_rlat_T = np.linalg.inv(m_no.rlat)  # dk_frac = inv(B_col) @ dk_cart
    for a in (0, 1):
        dk_c = np.zeros(3, dtype=np.float64)
        dk_c[a] = dk_cart
        dk_f = inv_rlat_T @ dk_c

        def _r_pt_at(sign: float) -> np.ndarray:
            k_s = k0 + sign * dk_f[None, :]
            k_mid = k0 + 0.5 * sign * dk_f[None, :]
            Es, Cs_all = interp.solve_k(k_s, return_vectors=True)
            Cs = Cs_all[0]
            S_mid = interp.bloch_S(k_mid)[0]
            # Parallel-transport gauge alignment for non-orthogonal S(k) + intra-band connection phase
            ov = C0.conj().T @ S_mid @ Cs
            for n in range(m_no.num_wann):
                p = ov[n, n]
                ph = (p.conjugate() / abs(p)) * np.exp(+1j * sign * dk_cart * float(np.real(Abar0[a][n, n])))
                Cs[:, n] *= ph
            mats_s = _extract_band_matrices(interp, k_s, E_all=Es, C_all=Cs[None, :, :], need_gen_deriv=False, deg_tol=1e-6)
            return mats_s["r"][0]  # (3, nw, nw)

        r_plus = _r_pt_at(+1.0)
        r_minus = _r_pt_at(-1.0)
        fd_deriv = (r_plus - r_minus) / (2.0 * dk_cart)
        for b in (0, 1):
            # Off-diagonal (interband) elements must match < 1e-4 relative error
            got_ab = r_deriv_got[a, b]
            ref_ab = fd_deriv[b].copy()
            np.fill_diagonal(ref_ab, 0.0)
            np.fill_diagonal(got_ab, 0.0)
            rel_err = float(np.linalg.norm(got_ab - ref_ab) / max(float(np.linalg.norm(ref_ab)), 1e-12))
            assert rel_err < 1e-4, f"r_deriv[{a},{b}] rel_err={rel_err:.3e}"

    # B) compute_orbital_magnetization on exact_continuum_ao with nonzero k-dependent r_R / Ombar
    # Must satisfy exact energy-shift invariance (H + dE * S, mu + dE) and Streda identity
    m_orth, _ = make_haldane_2d(M=0.0, t2=0.2, phi=math.pi / 2.0)
    # Build exact_continuum_ao orthonormal model with nonzero k-dependent Ombar
    rmap_o = {tuple(int(x) for x in rv): i for i, rv in enumerate(m_orth.R)}
    r_R_o = m_orth.r_R.copy()
    assert r_R_o is not None
    rx_o = np.array([[0.0, 0.2], [0.2, 0.05]], dtype=np.complex128)
    ry_o = np.array([[0.05, -0.2j], [0.2j, -0.05]], dtype=np.complex128)
    r_R_o[rmap_o[(1, 0, 0)], 0] += rx_o
    r_R_o[rmap_o[(-1, 0, 0)], 0] += rx_o.conj().T
    r_R_o[rmap_o[(0, 1, 0)], 1] += ry_o
    r_R_o[rmap_o[(0, -1, 0)], 1] += ry_o.conj().T

    m_cont_orth = WannierModel.from_analytical(
        name="cont_orth_ombar",
        lattice_cols=m_orth.lattice,
        R=m_orth.R,
        H_R=m_orth.H_R,
        r_R=r_R_o,
        centres_cart=m_orth.centres_cart,
        fermi_energy_eV=0.0,
        n_valence=1,
        position_operator_mode="exact_continuum_ao",
    )
    dE = 1.75
    H_shifted = m_cont_orth.H_R.copy()
    H_shifted[rmap_o[(0, 0, 0)]] += dE * np.eye(2, dtype=np.complex128)
    m_cont_orth_shift = WannierModel.from_analytical(
        name="cont_orth_ombar_shift",
        lattice_cols=m_cont_orth.lattice,
        R=m_cont_orth.R,
        H_R=H_shifted,
        r_R=r_R_o,
        centres_cart=m_cont_orth.centres_cart,
        fermi_energy_eV=dE,
        n_valence=1,
        position_operator_mode="exact_continuum_ao",
    )
    morb0 = compute_property("orbital_magnetization", m_cont_orth, fermi_energy_eV=0.0, kmesh=[18, 18, 1])
    morb1 = compute_property("orbital_magnetization", m_cont_orth_shift, fermi_energy_eV=dE, kmesh=[18, 18, 1])
    assert np.allclose(morb0["data"]["M_orb_muB_per_cell"], morb1["data"]["M_orb_muB_per_cell"], atol=1e-10)
    assert np.allclose(morb0["data"]["M_orb_itinerant_muB_per_cell"], morb1["data"]["M_orb_itinerant_muB_per_cell"], atol=1e-10)

    # Also verify non-orthogonal (S_R != None) exact_continuum_ao energy-shift invariance (H + dE*S, mu + dE) & Streda
    m_cont_no = _make_nonorthogonal_haldane(M=0.0, t2=0.2, phi=math.pi / 2.0, s_hop=0.10, r_k_amp=0.18, position_operator_mode="exact_continuum_ao")
    m_cont_no_shift = WannierModel.from_analytical(
        name="nonorth_cont_shift",
        lattice_cols=m_cont_no.lattice,
        R=m_cont_no.R,
        H_R=m_cont_no.H_R + dE * m_cont_no.S_R,
        S_R=m_cont_no.S_R,
        r_R=m_cont_no.r_R,
        centres_cart=m_cont_no.centres_cart,
        fermi_energy_eV=dE,
        n_valence=1,
        position_operator_mode="exact_continuum_ao",
    )
    r_no_0 = compute_property("orbital_magnetization", m_cont_no, fermi_energy_eV=0.0, kmesh=[18, 18, 1])
    r_no_s = compute_property("orbital_magnetization", m_cont_no_shift, fermi_energy_eV=dE, kmesh=[18, 18, 1])
    assert np.allclose(r_no_0["data"]["M_orb_muB_per_cell"], r_no_s["data"]["M_orb_muB_per_cell"], atol=1e-10)

    # Streda identity dM_z / dmu = (e/h)*C -> c_streda == +1 on Haldane C=+1 (exact_continuum_ao with Ombar and non-orthogonal S != I)
    r_lo_o = compute_property("orbital_magnetization", m_cont_orth, fermi_energy_eV=-0.1, kmesh=[20, 20, 1])
    r_hi_o = compute_property("orbital_magnetization", m_cont_orth, fermi_energy_eV=+0.1, kmesh=[20, 20, 1])
    dm_dmu_o = (r_hi_o["data"]["M_orb_muB_per_cell"][2] - r_lo_o["data"]["M_orb_muB_per_cell"][2]) / 0.2
    c_streda_o = dm_dmu_o * (math.pi * HBAR2_OVER_M0 / m_cont_orth.cell_measure)
    assert c_streda_o == pytest.approx(1.0, abs=1e-3)

    m_no_tb = _make_nonorthogonal_haldane(M=0.0, t2=0.2, phi=math.pi / 2.0, s_hop=0.10, r_k_amp=0.18, position_operator_mode="tight_binding_diagonal_or_tb_only")
    r_lo = compute_property("orbital_magnetization", m_no_tb, fermi_energy_eV=-0.1, kmesh=[20, 20, 1])
    r_hi = compute_property("orbital_magnetization", m_no_tb, fermi_energy_eV=+0.1, kmesh=[20, 20, 1])
    dm_dmu = (r_hi["data"]["M_orb_muB_per_cell"][2] - r_lo["data"]["M_orb_muB_per_cell"][2]) / 0.2
    c_streda = dm_dmu * (math.pi * HBAR2_OVER_M0 / m_no_tb.cell_measure)
    assert c_streda == pytest.approx(1.0, abs=1e-2)


# ---------------------------------------------------------------------------
# 5. [R2-5 & C2-3.1] Multi-axis PropertyStatus.operator_quality & edge cases
# ---------------------------------------------------------------------------
def test_gate2_r2_5_c2_3_operator_quality_and_edge_cases():
    # A) S_R != None -> operator_quality == "approximate" in zak_phase, chern, z2, mirror_chern
    m_toy_no, _ = make_nonorthogonal_toy(s_hop=0.12)
    res_zak = compute_property("zak_phase", m_toy_no, axis=0, n_occ=1, n_k=24)
    assert res_zak["status"]["operator_quality"] == "approximate"

    m_hal_no = _make_nonorthogonal_haldane(M=0.0, t2=0.2, phi=math.pi / 2.0, s_hop=0.10)
    res_chern = compute_property("chern", m_hal_no, n_occ=1, n_grid=16)
    assert res_chern["status"]["operator_quality"] == "approximate"
    assert res_chern["data"]["chern"] == 1

    # Non-orthogonal TRS-preserving Kane-Mele with S_R != None and mirror M_z
    km, _ = make_kane_mele_2d(lam_so=0.1, lam_v=0.05, lam_r=0.0)
    rmap_km = {tuple(int(x) for x in rv): i for i, rv in enumerate(km.R)}
    S_km = np.zeros_like(km.H_R)
    S_km[rmap_km[(0, 0, 0)]] = np.eye(4, dtype=np.complex128)
    S_km[rmap_km[(1, 0, 0)]] = 0.08 * np.eye(4, dtype=np.complex128)
    S_km[rmap_km[(-1, 0, 0)]] = 0.08 * np.eye(4, dtype=np.complex128)
    km_no = WannierModel.from_analytical(
        name="km_nonorth",
        lattice_cols=km.lattice,
        R=km.R,
        H_R=km.H_R,
        S_R=S_km,
        r_R=km.r_R,
        centres_cart=km.centres_cart,
        fermi_energy_eV=0.0,
        n_valence=2,
        spin_mode=SpinMode.NONCOLLINEAR,
    )
    res_z2 = compute_property("z2", km_no, n_occ=2, n_k_loop=16, n_k_half=17)
    assert res_z2["status"]["operator_quality"] == "approximate"
    assert res_z2["data"]["z2"] == 1

    M_z = np.diag([1.0, -1.0, 1.0, -1.0]).astype(np.complex128)
    res_mc = compute_property("mirror_chern", km_no, mirror_operator_R=M_z, n_occ=2, axis_perp=2, n_grid=16)
    assert res_mc["status"]["operator_quality"] == "approximate"

    # compute_ahc bounds-checks n_occ
    with pytest.raises(AWError) as exc_neg:
        compute_property("ahc", m_hal_no, n_occ=-1, fermi_energy_eV=None)
    assert exc_neg.value.code == ERR_INPUT_INVALID
    with pytest.raises(AWError) as exc_hi:
        compute_property("ahc", m_hal_no, n_occ=m_hal_no.num_wann + 1, fermi_energy_eV=None)
    assert exc_hi.value.code == ERR_INPUT_INVALID

    # B) compute_layer_valley_analysis & analyze_moire_compression reflect r_R=None & finite_diff_fallback
    hal, _ = make_haldane_2d(M=0.3, t2=0.15, phi=math.pi / 2.0)
    m_missing_r = WannierModel.from_analytical(
        name="hal_missing_r",
        lattice_cols=hal.lattice,
        R=hal.R,
        H_R=hal.H_R,
        r_R=None,
        centres_cart=hal.centres_cart,
        fermi_energy_eV=0.0,
        n_valence=1,
        position_operator_mode="missing",
    )
    m_fd_r = WannierModel.from_analytical(
        name="hal_fd_r",
        lattice_cols=hal.lattice,
        R=hal.R,
        H_R=hal.H_R,
        r_R=hal.r_R,
        centres_cart=hal.centres_cart,
        fermi_energy_eV=0.0,
        n_valence=1,
        position_operator_mode="finite_diff_fallback",
    )
    assert compute_property("layer_valley_analysis", m_missing_r, kmesh=[8, 8, 1])["status"]["operator_quality"] == "missing_operators"
    assert compute_property("layer_valley_analysis", m_fd_r, kmesh=[8, 8, 1])["status"]["operator_quality"] == "approximate"
    assert compute_property("moire_compression", m_missing_r, n_flat_bands=1, kmesh=[6, 6, 1])["status"]["operator_quality"] == "missing_operators"
    assert compute_property("moire_compression", m_fd_r, n_flat_bands=1, kmesh=[6, 6, 1])["status"]["operator_quality"] == "approximate"

    # C) compute_pdos_and_fat_bands and compute_ipr propagate "approximate" from extra_operators_R
    op0 = np.zeros((1, 2, 2), dtype=np.complex128)
    op0[0, 0, 0] = 1.0
    op1 = np.zeros((1, 2, 2), dtype=np.complex128)
    op1[0, 1, 1] = 1.0
    m_approx_op = WannierModel.from_analytical(
        name="hal_approx_extra",
        lattice_cols=hal.lattice,
        R=hal.R,
        H_R=hal.H_R,
        r_R=hal.r_R,
        centres_cart=hal.centres_cart,
        fermi_energy_eV=0.0,
        n_valence=1,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    m_approx_op.extra_operators_R["atom:0:A"] = ProjectedOperatorRecord(
        name="atom:0:A",
        kind="atom",
        R=np.array([[0, 0, 0]], dtype=np.int64),
        deg=np.array([1.0]),
        blocks_R=op0,
        operator_quality="approximate",
    )
    m_approx_op.extra_operators_R["atom:1:B"] = ProjectedOperatorRecord(
        name="atom:1:B",
        kind="atom",
        R=np.array([[0, 0, 0]], dtype=np.int64),
        deg=np.array([1.0]),
        blocks_R=op1,
        operator_quality="computed",
    )
    res_pdos = compute_property("pdos_fat_bands", m_approx_op, kmesh=[8, 8, 1], n_energies=21)
    assert res_pdos["status"]["operator_quality"] == "approximate"
    res_ipr = compute_property("ipr", m_approx_op, basis="atom")
    assert res_ipr["status"]["operator_quality"] == "approximate"

    # D) 1-band compute_quantum_metric_and_qgt(make_1d_chain()[0]) returns execution="unsupported" cleanly
    m_1band, _ = make_1d_chain()
    res_qgt_1b = compute_property("quantum_metric_qgt", m_1band)
    assert res_qgt_1b["status"]["execution"] == "unsupported"
    assert res_qgt_1b["data"] is None


# ---------------------------------------------------------------------------
# 6. [R3-1, R2-1, C2-1] Cross-module key alignment & no vacuous 0 == 0 passes
# ---------------------------------------------------------------------------
def test_gate2_r3_1_c2_1_key_alignment_and_no_vacuous_passes():
    # A) Optics + AHC + Berry curvature grid mismatches detected by cross_validate_ao_vs_wannier
    m_polar_a = _make_inversion_broken_polar_2d(v_F=1.5, delta=0.30, asym_x=0.45, asym_y=0.25, m_z=0.35, include_spin=True)
    m_polar_b = _make_inversion_broken_polar_2d(v_F=3.6, delta=0.95, asym_x=-0.55, asym_y=-0.30, m_z=-0.55, include_spin=True)

    cv_opt = cross_validate_ao_vs_wannier(
        m_polar_a,
        m_polar_b,
        properties=(
            "berry_curvature_grid",
            "jdos",
            "shg",
            "injection_current",
            "cpge",
            "magneto_optics",
        ),
        kmesh=[8, 8, 1],
        omega_eV=[0.8, 1.5, 2.2],
        check_convergence=False,
    )
    assert cv_opt["overall_passed"] is False
    m_nlh_a = _make_inversion_broken_polar_2d(v_t=0.35, v_F=1.5, delta=0.30, w_m=0.40, asym_x=0.0, asym_y=0.0, m_z=0.0, fermi_energy_eV=0.55)
    m_nlh_b = _make_inversion_broken_polar_2d(v_t=-0.35, v_F=2.5, delta=0.40, w_m=0.40, asym_x=0.0, asym_y=0.0, m_z=0.0, fermi_energy_eV=0.55)
    cv_nlh = cross_validate_ao_vs_wannier(
        m_nlh_a,
        m_nlh_b,
        properties=("nonlinear_hall",),
        kmesh=[24, 24, 1],
        temperature_K=50.0,
    )
    assert cv_nlh["overall_passed"] is False
    combined_props = {**cv_opt["properties"], **cv_nlh["properties"]}
    for pname in (
        "berry_curvature_grid",
        "jdos",
        "shg",
        "injection_current",
        "cpge",
        "magneto_optics",
        "nonlinear_hall",
    ):
        entry = combined_props[pname]
        assert entry["passed"] is False, f"{pname} passed vacuously"
        assert entry["status"]["reference_validation"] == "failed"
        if pname == "berry_curvature_grid":
            assert entry["metrics"]["diff_norm_A2"] > 0.0
        else:
            assert entry["metrics"]["diff_norm"] > 0.0
            assert entry["metrics"]["scale_norm"] > 0.0

    # B) AHC mismatch (Haldane C=+1 vs C=-1)
    hal_p, _ = make_haldane_2d(M=0.0, t2=0.2, phi=math.pi / 2.0)
    hal_m, _ = make_haldane_2d(M=0.0, t2=0.2, phi=-math.pi / 2.0)
    cv_ahc = cross_validate_ao_vs_wannier(hal_p, hal_m, properties=("ahc",), kmesh=[12, 12, 1], n_occ=1)
    assert cv_ahc["properties"]["ahc"]["passed"] is False
    assert cv_ahc["properties"]["ahc"]["status"]["reference_validation"] == "failed"
    assert cv_ahc["properties"]["ahc"]["metrics"]["abs_diff"] > 1.5

    # C) spin_magnetic_moment mismatch (+1.0 muB vs -1.0 muB)
    mag_a, _ = make_nonorthogonal_toy(h_hop=-0.3, exchange_split=1.6)
    mag_b, _ = make_nonorthogonal_toy(h_hop=-0.3, exchange_split=-1.6)
    cv_mag = cross_validate_ao_vs_wannier(mag_a, mag_b, properties=("spin_magnetic_moment",), kmesh=[16, 1, 1])
    assert cv_mag["properties"]["spin_magnetic_moment"]["passed"] is False
    assert cv_mag["properties"]["spin_magnetic_moment"]["status"]["reference_validation"] == "failed"
    assert cv_mag["properties"]["spin_magnetic_moment"]["metrics"]["diff_muB"] > 1.5

    # D) spin_berry_and_shc mismatch (Kane-Mele C_s=+1 vs C_s=-1: shc ~ -1.0 vs +1.0)
    km_shc_p, _ = make_kane_mele_2d(lam_so=0.1, lam_v=0.05, lam_r=0.0)
    km_shc_m, _ = make_kane_mele_2d(lam_so=-0.1, lam_v=0.05, lam_r=0.0)
    cv_shc = cross_validate_ao_vs_wannier(
        km_shc_p,
        km_shc_m,
        properties=("spin_berry_and_shc",),
        kmesh=[16, 16, 1],
        eta=1e-4,
        check_convergence=False,
    )
    assert cv_shc["properties"]["spin_berry_and_shc"]["passed"] is False
    assert cv_shc["properties"]["spin_berry_and_shc"]["status"]["reference_validation"] == "failed"
    assert cv_shc["properties"]["spin_berry_and_shc"]["metrics"]["abs_diff"] > 1.5

    # E) Generic fallback (zak_phase, fermi_and_carriers) must compare values, not only keys
    ssh_triv, _ = make_ssh_chain(v=2.0, w=1.0)
    ssh_topo, _ = make_ssh_chain(v=1.0, w=2.0)
    cv_zak = cross_validate_ao_vs_wannier(ssh_triv, ssh_topo, properties=("zak_phase",), n_occ=1, n_k=24)
    assert cv_zak["properties"]["zak_phase"]["passed"] is False
    assert cv_zak["properties"]["zak_phase"]["status"]["reference_validation"] == "failed"
    assert cv_zak["properties"]["zak_phase"]["metrics"]["max_diff_norm"] > 2.0

    m_fc_a, _ = make_massive_dirac_2d(v_F=1.5, delta=0.4)
    m_fc_b, _ = make_massive_dirac_2d(v_F=3.5, delta=0.9)
    cv_fc = cross_validate_ao_vs_wannier(m_fc_a, m_fc_b, properties=("fermi_and_carriers",), kmesh=[10, 10, 1], fermi_energy_eV=1.2)
    assert cv_fc["properties"]["fermi_and_carriers"]["passed"] is False
    assert cv_fc["properties"]["fermi_and_carriers"]["status"]["reference_validation"] == "failed"
    assert len(cv_fc["properties"]["fermi_and_carriers"]["metrics"]["failed_fields"]) > 0

    # F) _evaluate_scalar_observable: "spin_hall" reads "shc" (nonzero on Rashba) & xz-slab uses periodic_axis_indices[:2]
    rash_a, _ = make_rashba_2d(alpha_R=0.4, t=1.0, fermi_energy_eV=0.2)
    val_shc, d_shc = _evaluate_scalar_observable(rash_a, "spin_hall", (16, 16, 1), fermi_energy_eV=0.2)
    assert abs(val_shc) > 0.05
    assert "shc" in d_shc

    # Construct 2D QWZ model on xz-plane (periodic along axes 0 and 2, vacuum along y=1)
    qwz_xy, _ = make_qwz_2d(M=1.0)
    lat_xz = np.diag([3.0, 20.0, 3.0])
    R_xz = qwz_xy.R.copy()
    # Swap y (col 1) -> z (col 2) in R vectors
    R_xz[:, [1, 2]] = R_xz[:, [2, 1]]
    m_qwz_xz = WannierModel.from_analytical(
        name="qwz_xz",
        lattice_cols=lat_xz,
        R=R_xz,
        H_R=qwz_xy.H_R,
        fermi_energy_eV=0.0,
        n_valence=1,
    )
    assert m_qwz_xz.periodic_axis_indices == (0, 2)
    val_om_xz, _ = _evaluate_scalar_observable(m_qwz_xz, "ahc", (12, 1, 12), n_occ=1)
    # QWZ xy had C=-1; swapping y<->z flips orientation (Omega_xz = -Omega_xy), so |mean_om| is non-zero
    assert abs(val_om_xz) > 0.1

    # G) _summarize_property_metric & _build_plot_data emit non-null values matching canonical keys
    p_mag = compute_property("spin_magnetic_moment", mag_a, kmesh=[12, 1, 1])
    val_m, unit_m = _summarize_property_metric("spin_magnetic_moment", p_mag)
    assert val_m is not None and float(val_m) > 0.5 and unit_m

    p_shc = compute_property("spin_berry_and_shc", rash_a, kmesh=[16, 16, 1], eta=0.02, check_convergence=False)
    val_s, unit_s = _summarize_property_metric("spin_berry_and_shc", p_shc)
    assert val_s is not None and abs(float(val_s)) > 0.05 and unit_s

    p_bc = compute_property("berry_curvature_grid", hal_p, kmesh=[6, 6, 1], n_occ=1)
    plot_bundle = _build_plot_data({"berry_curvature_grid": p_bc}, hal_p)
    bc_series = plot_bundle["series"]["berry_curvature"]
    assert bc_series["omega_total_A2"] is not None
    assert bc_series["omega_dd_A2"] is not None
    assert np.max(np.abs(np.asarray(bc_series["omega_total_A2"]))) > 0.0


# ---------------------------------------------------------------------------
# 7. [R3-2] AW_EXACT_OVERLAPS_H5 env/config/auto-refine wiring on DeepH v0
# ---------------------------------------------------------------------------
def _write_synthetic_exact_overlaps_h5(path: Path, *, a: float = 3.0, c: float = 20.0, mesh: tuple[int, int, int] = (4, 4, 1)) -> Path:
    """Create a valid dense exact_overlaps.h5 compatible with write_deeph_v0 (8 spinless orbitals, 2 atoms)."""
    lat = np.diag([a, a, c])
    rlat = 2.0 * math.pi * np.linalg.inv(lat).T
    b_vecs, _ = compute_b_stencil(mesh, rlat)
    nb = len(b_vecs)
    rs = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    nr = len(rs)
    n_ao = 8

    I_re = np.zeros((nb, nr, n_ao, n_ao), dtype=np.float64)
    I_im = np.zeros((nb, nr, n_ao, n_ao), dtype=np.float64)
    # Populate onsite R=(0,0,0) with exp(-i b . tau_i) on diagonal so <u|u> stays well-conditioned
    orb_xyz = np.array([[0.0] * 4 + [1.5] * 4, [0.0] * 4 + [1.5] * 4, [7.0] * 8], dtype=np.float64)
    for ib, bv in enumerate(b_vecs):
        ph = np.exp(-1j * (orb_xyz.T @ bv))
        I_re[ib, 0] = np.diag(ph.real)
        I_im[ib, 0] = np.diag(ph.imag)

    X = np.zeros((3, nr, n_ao, n_ao), dtype=np.float64)
    for ax in range(3):
        X[ax, 0] = np.diag(orb_xyz[ax])

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("b", data=b_vecs)
        f.create_dataset("R", data=rs)
        f.create_dataset("I_re", data=I_re)
        f.create_dataset("I_im", data=I_im)
        f.create_dataset("X", data=X)
        f.create_dataset("report_json", data=json.dumps({"counts": [4, 4], "format": "dense"}))
    return path


def test_gate2_r3_2_aw_exact_overlaps_h5_auto_refine_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Config key must accept exact_overlaps_path
    cfg = resolve_build_config(
        {"exact_overlaps_path": "/tmp/custom_exact.h5"},
        n_ao=8,
        target_property="ahc",
        auto_refine=True,
    )
    assert cfg.params["exact_overlaps_path"] == "/tmp/custom_exact.h5"

    # DeepH v0 directory (no position_matrix.h5) + exact_overlaps.h5 OUTSIDE input_dir
    d_v0 = write_deeph_v0(tmp_path / "deeph_v0_in")
    ext_h5 = _write_synthetic_exact_overlaps_h5(tmp_path / "external_overlaps_dir" / "exact_overlaps.h5", mesh=(6, 6, 1))
    assert not (d_v0 / "exact_overlaps.h5").exists()

    monkeypatch.setenv("AW_EXACT_OVERLAPS_H5", str(ext_h5))

    # 1) Direct refine_model_for_property consumes AW_EXACT_OVERLAPS_H5
    ref_out = tmp_path / "refine_direct"
    ref_res = refine_model_for_property(
        d_v0,
        "bands",
        out_dir=ref_out,
        base_kmesh=[6, 6, 1],
        auto_refine=True,
        max_rounds=1,
        tolerance_meV=10.0,
        subspace_opt_iters=80,
    )
    assert ref_res.best_model.position_operator_mode == "exact_continuum_ao"
    assert ref_res.best_model.provenance.get("exact_overlaps_source") == str(ext_h5.resolve())
    assert ref_res.spread_stats is not None
    assert ref_res.orbital_char_err is not None

    # 2) End-to-end build_command(..., auto_refine=True) populates exact_overlaps_source, exact quality, and metrics.json fields
    build_out = tmp_path / "build_auto_refine"
    rc, rep = build_command(
        d_v0,
        build_out,
        target_property="bands",
        auto_refine=True,
        cli_overrides={"kmesh": [6, 6, 1], "tolerance_meV": 10.0, "subspace_opt_iters": 80},
    )
    assert rc == 0, rep
    assert rep["position_operator_quality"] == "exact"
    assert rep["exact_overlaps_source"] == str(ext_h5.resolve())

    metrics_d = json.loads((build_out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics_d["position_operator_quality"] == "exact"
    assert metrics_d["spread_mean"] is not None
    assert metrics_d["orbital_character_overlap_error"] is not None


# ---------------------------------------------------------------------------
# 8. [R3-4] scripts/server_run_large_supercell.py --dry-run flag parsing & forwarding
# ---------------------------------------------------------------------------
def test_gate2_r3_4_server_large_supercell_dry_run_flags(tmp_path: Path):
    script_path = REPO_ROOT / "scripts" / "server_run_large_supercell.py"
    d_v0 = write_deeph_v0(tmp_path / "sc_v0")
    out_dir = tmp_path / "sc_out"

    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--deeph-dir",
            str(d_v0),
            "--out-dir",
            str(out_dir),
            "--target-bands",
            "4",
            "--kmesh",
            "2,2,1",
            "--backend",
            "dense_scipy",
            "--fermi-energy",
            "-2.25",
            "--tolerance-meV",
            "3.5",
            "--auto-refine",
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["dry_run"] is True
    assert plan["backend"] == "dense_scipy"
    assert plan["tolerance_meV"] == pytest.approx(3.5)
    assert plan["auto_refine"] is True
    assert plan["kmesh"] == [2, 2, 1]
    assert plan["target_bands"] == 4

    # Verify build_parser parses --fermi-energy, --backend, --tolerance-meV accurately
    spec = importlib.util.spec_from_file_location("server_run_large_supercell", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = mod.build_parser().parse_args(
        [
            "--deeph-dir",
            str(d_v0),
            "--out-dir",
            str(out_dir),
            "--fermi-energy",
            "-2.25",
            "--backend",
            "dense_scipy",
            "--tolerance-meV",
            "3.5",
            "--auto-refine",
            "--dry-run",
        ]
    )
    assert args.fermi_energy == pytest.approx(-2.25)
    assert args.backend == "dense_scipy"
    assert args.tolerance_meV == pytest.approx(3.5)
    assert args.auto_refine is True
    assert args.dry_run is True
