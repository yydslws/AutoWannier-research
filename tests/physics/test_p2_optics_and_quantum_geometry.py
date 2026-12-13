"""P2 black-box validation tests for optics.py, quantum_geometry.py, and MoTe2 material checks."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from physics.adapters.deeph import DeepHAdapter
from physics.analytical_models import (
    make_flat_band_toy,
    make_haldane_2d,
    make_kane_mele_2d,
    make_massive_dirac_2d,
    make_nonorthogonal_toy,
)
from physics.ir import SpinMode
from physics.model import WannierModel
from physics.properties import compute_property, get_default_registry
from tests.physics.fixtures import lowdin_wannier_model_from_ir, write_wannier_dir_from_model

REPO_ROOT = Path(__file__).resolve().parents[2]
MOTE2_DIR = REPO_ROOT / "tests" / "MoTe2" / "preprocessed"
MOTE2_SOC_DIR = REPO_ROOT / "tests" / "MoTe2_soc" / "preprocessed"

OPTICS_PROPS = (
    "jdos",
    "linear_optics",
    "shift_current",
    "injection_current",
    "cpge",
    "shg",
    "nonlinear_hall",
    "magneto_optics",
)
QGEOM_PROPS = (
    "flat_band_analysis",
    "layer_valley_analysis",
    "quantum_metric_qgt",
    "form_factors",
    "moire_compression",
)


def _to_complex(val: Any) -> np.ndarray:
    if isinstance(val, dict) and "real" in val:
        return np.asarray(val["real"], dtype=np.float64) + 1j * np.asarray(val["imag"], dtype=np.float64)
    return np.asarray(val, dtype=np.complex128)


def _apply_constant_unitary_gauge(model: WannierModel, U: np.ndarray) -> WannierModel:
    """Apply a constant U(nw) gauge rotation in Wannier space."""
    H_rot = np.einsum("ia,rij,jb->rab", U.conj(), model.H_R, U)
    r_rot = np.einsum("ia,rcij,jb->rcab", U.conj(), model.r_R, U) if model.r_R is not None else None
    S_rot = np.einsum("ia,rij,jb->rab", U.conj(), model.S_R, U) if model.S_R is not None else None
    return WannierModel.from_analytical(
        name="u_gauge",
        lattice_cols=model.lattice,
        R=model.R,
        H_R=H_rot,
        S_R=S_rot,
        r_R=r_rot,
        centres_cart=None,
        fermi_energy_eV=model.fermi_energy_eV,
        n_valence=model.n_valence,
        spin_mode=model.spin_mode,
        position_operator_mode=model.position_operator_mode,
    )


def _make_tilted_dirac_2d(
    *,
    v_t: float = 0.35,
    v_F: float = 1.5,
    delta: float = 0.3,
    w_m: float = 0.4,
    a: float = 1.0,
    L_vac: float = 20.0,
    fermi_energy_eV: float = 0.55,
    asymmetric_mass_x: float = 0.0,
) -> WannierModel:
    lat = np.diag([a, a, L_vac])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    s0 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    H_R = np.zeros((5, 2, 2), dtype=np.complex128)
    H_R[0] = (delta + 2.0 * w_m) * sz
    H_R[1] = -0.5j * v_t * s0 - 0.5j * v_F * sx - 0.5 * w_m * sz - 0.5j * asymmetric_mass_x * sz
    H_R[2] = H_R[1].conj().T
    H_R[3] = -0.5j * v_F * sy - 0.5 * w_m * sz
    H_R[4] = H_R[3].conj().T
    r_R = np.zeros((5, 3, 2, 2), dtype=np.complex128)
    return WannierModel.from_analytical(
        name="tilted_dirac_2d",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        centres_cart=np.zeros((3, 2)),
        fermi_energy_eV=fermi_energy_eV,
        n_valence=1,
        spin_mode=SpinMode.SPINLESS,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )


def _make_chiral_3d_weyl(*, v_t: float = 0.25, t: float = 1.0, shift_E: float = 0.18, a: float = 3.0) -> WannierModel:
    """3D chiral non-centrosymmetric Weyl-like tight-binding model breaking inversion and mirrors."""
    lat = np.diag([a, a, a])
    R = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int64,
    )
    s0 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    # H(k) = v_t*(sin kx + sin ky)*I + shift_E*sin(kz)*I
    #      + t*sin(kx)*sx + t*sin(ky)*sy + (0.6*t*sin(kz) + 2*t - t*(cos kx + cos ky + cos kz))*sz
    H_R = np.zeros((7, 2, 2), dtype=np.complex128)
    H_R[0] = 2.0 * t * sz
    H_R[1] = -0.5j * v_t * s0 - 0.5j * t * sx - 0.5 * t * sz
    H_R[2] = H_R[1].conj().T
    H_R[3] = -0.5j * v_t * s0 - 0.5j * t * sy - 0.5 * t * sz
    H_R[4] = H_R[3].conj().T
    H_R[5] = -0.5j * shift_E * s0 - 0.3j * t * sz - 0.5 * t * sz
    H_R[6] = H_R[5].conj().T
    r_R = np.zeros((7, 3, 2, 2), dtype=np.complex128)
    return WannierModel.from_analytical(
        name="chiral_3d_weyl",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        centres_cart=np.zeros((3, 2)),
        fermi_energy_eV=0.25,
        n_valence=1,
        spin_mode=SpinMode.SPINLESS,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )


def test_p2_optics_registry_caveats_vacuum_invariance_and_prechecks():
    reg = get_default_registry()
    opt_list = reg.list_properties(category="optics")
    for name in OPTICS_PROPS:
        assert name in opt_list
        spec = reg.get(name)
        joined = " ".join(spec.assumptions).lower()
        assert "independent-particle" in joined or "exciton" in joined

    # 2D sheet vs vacuum L_vac invariance across optics calculators
    m20, _ = make_haldane_2d(M=0.35, t2=0.2, phi=math.pi / 2.0, L_vac=20.0)
    m40, _ = make_haldane_2d(M=0.35, t2=0.2, phi=math.pi / 2.0, L_vac=40.0)
    w_grid = [0.6, 1.2, 2.0]

    j20 = compute_property("jdos", m20, omega_eV=w_grid, kmesh=[18, 18, 1], check_convergence=False)
    j40 = compute_property("jdos", m40, omega_eV=w_grid, kmesh=[18, 18, 1], check_convergence=False)
    assert np.allclose(j20["data"]["jdos_per_measure"], j40["data"]["jdos_per_measure"], rtol=1e-10)

    l20 = compute_property("linear_optics", m20, omega_eV=w_grid, kmesh=[18, 18, 1], check_convergence=False)
    l40 = compute_property("linear_optics", m40, omega_eV=w_grid, kmesh=[18, 18, 1], check_convergence=False)
    assert np.allclose(_to_complex(l20["data"]["sigma_2d_e2_hbar"]), _to_complex(l40["data"]["sigma_2d_e2_hbar"]), rtol=1e-10)
    assert np.allclose(l20["data"]["sheet_absorbance_xx"], l40["data"]["sheet_absorbance_xx"], rtol=1e-10)

    s20 = compute_property("shift_current", m20, omega_eV=w_grid, kmesh=[18, 18, 1], check_convergence=False)
    s40 = compute_property("shift_current", m40, omega_eV=w_grid, kmesh=[18, 18, 1], check_convergence=False)
    assert np.allclose(s20["data"]["sigma_shift"], s40["data"]["sigma_shift"], rtol=1e-10)

    mo20 = compute_property("magneto_optics", m20, omega_eV=w_grid, kmesh=[18, 18, 1], check_convergence=False)
    mo40 = compute_property("magneto_optics", m40, omega_eV=w_grid, kmesh=[18, 18, 1], check_convergence=False)
    assert np.allclose(_to_complex(mo20["data"]["sigma_xy_antisym_e2_hbar"]), _to_complex(mo40["data"]["sigma_xy_antisym_e2_hbar"]), rtol=1e-10)

    shg20 = compute_property("shg", m20, omega_eV=w_grid, kmesh=[16, 16, 1], check_convergence=False)
    shg40 = compute_property("shg", m40, omega_eV=w_grid, kmesh=[16, 16, 1], check_convergence=False)
    assert np.allclose(_to_complex(shg20["data"]["chi2"]), _to_complex(shg40["data"]["chi2"]), rtol=1e-10)

    # Missing r_R -> missing_operators
    m_nopos = WannierModel.from_analytical(
        name="haldane_nopos",
        lattice_cols=m20.lattice,
        R=m20.R,
        H_R=m20.H_R,
        r_R=None,
        fermi_energy_eV=0.0,
        n_valence=1,
    )
    res_sh_np = compute_property("shift_current", m_nopos, omega_eV=w_grid, kmesh=[12, 12, 1])
    assert res_sh_np["status"]["execution"] == "unsupported"
    assert res_sh_np["status"]["operator_quality"] == "missing_operators"

    res_shg_np = compute_property("shg", m_nopos, omega_eV=w_grid, kmesh=[12, 12, 1])
    assert res_shg_np["status"]["execution"] == "unsupported"
    assert res_shg_np["status"]["operator_quality"] == "missing_operators"

    res_lin_np = compute_property("linear_optics", m_nopos, omega_eV=w_grid, kmesh=[12, 12, 1], check_convergence=False)
    assert res_lin_np["status"]["operator_quality"] == "missing_operators"

    # Missing fermi_energy_eV and n_valence -> execution == "failed" (never silent 0.0)
    m_noef = WannierModel.from_analytical(
        name="haldane_noef",
        lattice_cols=m20.lattice,
        R=m20.R,
        H_R=m20.H_R,
        r_R=m20.r_R,
        centres_cart=m20.centres_cart,
        fermi_energy_eV=None,
        n_valence=None,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    for prop in OPTICS_PROPS:
        kw: dict[str, Any] = {"kmesh": [10, 10, 1]}
        if prop != "nonlinear_hall":
            kw["omega_eV"] = [1.0]
            kw["check_convergence"] = False
        res_fail = compute_property(prop, m_noef, **kw)
        assert res_fail["status"]["execution"] == "failed"
        json.dumps(res_fail)

    # 0D model -> execution == "unsupported"
    m0d = WannierModel.from_analytical(
        name="mol_0d",
        lattice_cols=np.diag([20.0, 20.0, 20.0]),
        R=np.array([[0, 0, 0]], dtype=np.int64),
        H_R=np.diag([-1.0, 1.0])[None, :, :].astype(np.complex128),
        fermi_energy_eV=0.0,
    )
    for prop in OPTICS_PROPS:
        assert compute_property(prop, m0d)["status"]["execution"] == "unsupported"


def test_p2_optics_massive_dirac_jdos_linear_and_anisotropy():
    # Massive Dirac 2D (wilson_mass=0 -> 4 identical Dirac cones at (0,0), (pi,0), (0,pi), (pi,pi))
    delta = 0.25
    v_F = 1.5
    model, _ = make_massive_dirac_2d(v_F=v_F, delta=delta, a=1.0, wilson_mass=0.0)

    # Compare below threshold (0.20 eV < 2*delta=0.50 eV) and above threshold (0.75..1.15 eV)
    w_grid = [0.20, 0.75, 0.95, 1.15]
    jd = compute_property(
        "jdos",
        model,
        omega_eV=w_grid,
        kmesh=[180, 180, 1],
        sigma_eV=0.05,
        check_convergence=False,
    )
    assert jd["status"]["execution"] == "computed"
    jd_vals = np.asarray(jd["data"]["jdos_per_measure"])
    # Below gap should be strongly suppressed
    assert jd_vals[0] < 0.01 * jd_vals[2]
    # Analytical 4 cones, spin_factor g_s = 2 -> 4 * (w / (4 * pi * v_F^2)) = w / (pi * v_F^2)
    w_arr = np.asarray(w_grid[1:])
    jd_ref = w_arr / (math.pi * (v_F ** 2))
    rel_jd = np.max(np.abs(jd_vals[1:] - jd_ref) / jd_ref)
    assert rel_jd <= 0.10

    lo = compute_property(
        "linear_optics",
        model,
        omega_eV=w_grid,
        kmesh=[180, 180, 1],
        eta_eV=0.05,
        check_convergence=False,
    )
    assert lo["status"]["execution"] == "computed"
    sig_2d = _to_complex(lo["data"]["sigma_2d_e2_hbar"])
    re_sxx = np.real(sig_2d[:, 0, 0])
    re_syy = np.real(sig_2d[:, 1, 1])
    # Isotropic Dirac cones -> linear dichroism ~ 0
    assert np.allclose(re_sxx, re_syy, atol=1e-8)
    assert re_sxx[0] < 0.08 * re_sxx[2]
    # Analytical 4 cones, g_s = 2 -> 4 * (1/8) * (1 + 4*delta^2 / w^2) = 0.5 * (1 + 4*delta^2 / w^2)
    sxx_ref = 0.5 * (1.0 + 4.0 * (delta ** 2) / (w_arr ** 2))
    rel_sxx = np.max(np.abs(re_sxx[1:] - sxx_ref) / sxx_ref)
    assert rel_sxx <= 0.10
    # Sheet absorbance positive and physical (< 0.1 per Dirac sheet)
    abs_xx = np.asarray(lo["data"]["sheet_absorbance_xx"])
    assert np.all(abs_xx[1:] > 0.01) and np.all(abs_xx[1:] < 0.15)

    # Anisotropic 3D dielectric tensor check (vx != vy != vz)
    lat3 = np.diag([2.0, 3.0, 4.0])
    R3 = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    H3 = np.zeros((7, 2, 2), dtype=np.complex128)
    H3[0] = 0.8 * sz
    H3[1] = -0.5j * 2.0 * sx; H3[2] = H3[1].conj().T
    H3[3] = -0.5j * 0.8 * sy; H3[4] = H3[3].conj().T
    H3[5] = -0.4 * sz; H3[6] = H3[5].conj().T
    m_aniso3 = WannierModel.from_analytical(
        name="aniso_3d",
        lattice_cols=lat3,
        R=R3,
        H_R=H3,
        r_R=np.zeros((7, 3, 2, 2), dtype=np.complex128),
        centres_cart=np.zeros((3, 2)),
        fermi_energy_eV=0.0,
        n_valence=1,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    lo3 = compute_property("linear_optics", m_aniso3, omega_eV=[1.6, 2.2], kmesh=[12, 12, 12], eta_eV=0.08, check_convergence=False)
    eps = _to_complex(lo3["data"]["dielectric_tensor"])
    assert abs(np.real(eps[0, 0, 0] - eps[0, 1, 1])) > 0.1
    assert np.max(np.abs(lo3["data"]["linear_dichroism_re_xx_minus_yy"])) > 1.0
    assert np.all(np.asarray(lo3["data"]["absorption_coeff_per_cm"]) > 0.0)


def test_p2_optics_haldane_inversion_shift_shg_gauge_and_magneto_optics():
    w_grid = [0.8, 1.4, 2.0, 2.6]
    # 1) Centrosymmetric Haldane (M = 0): shift current & SHG must vanish by inversion symmetry
    m_inv, _ = make_haldane_2d(M=0.0, t2=0.2, phi=math.pi / 2.0, sublattice_pos=True)
    sh_inv = compute_property("shift_current", m_inv, omega_eV=w_grid, kmesh=[24, 24, 1], sigma_eV=0.06, check_convergence=False)
    shg_inv = compute_property("shg", m_inv, omega_eV=w_grid, kmesh=[24, 24, 1], eta_eV=0.06, check_convergence=False)
    assert np.max(np.abs(sh_inv["data"]["sigma_shift"])) <= 1e-10
    assert np.max(np.abs(_to_complex(shg_inv["data"]["chi2"]))) <= 1e-10

    # 2) Inversion-broken Haldane (M = 0.35): nonzero shift current & SHG
    m_nc, _ = make_haldane_2d(M=0.35, t2=0.2, phi=math.pi / 2.0, sublattice_pos=True)
    sh_nc = compute_property("shift_current", m_nc, omega_eV=w_grid, kmesh=[24, 24, 1], sigma_eV=0.06, check_convergence=False)
    shg_nc = compute_property("shg", m_nc, omega_eV=w_grid, kmesh=[24, 24, 1], eta_eV=0.06, check_convergence=False)
    assert np.max(np.abs(sh_nc["data"]["sigma_shift"])) > 1.0
    assert np.max(np.abs(_to_complex(shg_nc["data"]["chi2"]))) > 1.0

    # 3) Random U(n_w) unitary gauge invariance of shift current
    rng = np.random.default_rng(77)
    A_rand = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    U_rand, _ = np.linalg.qr(A_rand)
    m_nc_rot = _apply_constant_unitary_gauge(m_nc, U_rand)
    sh_rot = compute_property("shift_current", m_nc_rot, omega_eV=w_grid, kmesh=[24, 24, 1], sigma_eV=0.06, check_convergence=False)
    assert np.allclose(sh_rot["data"]["sigma_shift"], sh_nc["data"]["sigma_shift"], rtol=1e-9, atol=1e-9)

    # 4) Magneto-optics: Haldane (phi=pi/2 breaks TRS) vs TRS graphene (phi=0)
    mo_trs_broken = compute_property("magneto_optics", m_inv, omega_eV=w_grid, kmesh=[24, 24, 1], eta_eV=0.06, check_convergence=False)
    s_xy_anti = _to_complex(mo_trs_broken["data"]["sigma_xy_antisym_e2_hbar"])
    assert np.max(np.abs(s_xy_anti)) > 0.1
    assert np.max(np.abs(mo_trs_broken["data"]["kerr_angle_rad"])) > 1e-4
    assert np.max(np.abs(mo_trs_broken["data"]["faraday_angle_rad"])) > 1e-4

    m_trs_hal, _ = make_haldane_2d(M=0.35, t2=0.2, phi=0.0, sublattice_pos=True)
    mo_trs = compute_property("magneto_optics", m_trs_hal, omega_eV=w_grid, kmesh=[24, 24, 1], eta_eV=0.06, check_convergence=False)
    assert np.max(np.abs(_to_complex(mo_trs["data"]["sigma_xy_antisym_e2_hbar"]))) <= 1e-10
    assert np.max(np.abs(mo_trs["data"]["kerr_angle_rad"])) <= 1e-12


def test_p2_optics_chiral_injection_cpge_and_nonlinear_hall():
    # 1) Chiral 3D Weyl model: nonzero circular injection current and CPGE
    m_chiral = _make_chiral_3d_weyl()
    w_grid = [0.4, 0.8, 1.2]
    inj = compute_property(
        "injection_current",
        m_chiral,
        omega_eV=w_grid,
        kmesh=[14, 14, 14],
        sigma_eV=0.08,
        check_convergence=False,
    )
    assert inj["status"]["execution"] == "computed"
    eta_circ = np.asarray(inj["data"]["eta_circular"])
    assert np.max(np.abs(eta_circ)) > 1e4

    cpge = compute_property(
        "cpge",
        m_chiral,
        omega_eV=w_grid,
        kmesh=[14, 14, 14],
        sigma_eV=0.08,
        tau_s=1e-13,
        check_convergence=False,
    )
    assert cpge["status"]["execution"] == "computed"
    beta_nat = np.asarray(cpge["data"]["beta_cpge_natural"])
    assert np.max(np.abs(beta_nat)) > 1e-3
    assert cpge["data"]["sigma_cpge_steady"] is not None
    # CPGE without tau_s keeps steady conductivity None
    cpge_notau = compute_property(
        "cpge",
        m_chiral,
        omega_eV=w_grid,
        kmesh=[14, 14, 14],
        sigma_eV=0.08,
        check_convergence=False,
    )
    assert cpge_notau["data"]["sigma_cpge_steady"] is None

    # 2) Tilted Dirac 2D: Berry-curvature-dipole nonlinear Hall response
    m_tilt = _make_tilted_dirac_2d(v_t=0.35, v_F=1.5, delta=0.3, w_m=0.4, fermi_energy_eV=0.55)
    nlh_notau = compute_property("nonlinear_hall", m_tilt, kmesh=[48, 48, 1], temperature_K=50.0, eta=1e-4)
    assert nlh_notau["status"]["execution"] == "computed"
    assert nlh_notau["data"]["chi_nlh"] is None
    bcd = np.asarray(nlh_notau["data"]["berry_curvature_dipole"])
    assert abs(bcd[0, 2]) > 0.02
    assert abs(bcd[1, 2]) < 1e-8
    chi_ot = np.asarray(nlh_notau["data"]["chi_nlh_over_tau"])
    # Sodemann-Fu: chi_{yxx} = -0.5 * pref * eps_{yxz} * D_{xz} != 0 (~ 1 A*m/(V^2*s)), while chi_{xyy} ~ 0
    assert abs(chi_ot[1, 0, 0]) > 0.5
    assert abs(chi_ot[0, 1, 1]) < 1e-7

    nlh_tau = compute_property("nonlinear_hall", m_tilt, kmesh=[48, 48, 1], temperature_K=50.0, eta=1e-4, tau_s=1e-13)
    assert nlh_tau["data"]["chi_nlh"] is not None
    assert np.allclose(np.real(_to_complex(nlh_tau["data"]["chi_nlh"])), 1e-13 * chi_ot, rtol=1e-10)


def test_p2_quantum_geometry_metric_qgt_and_nonabelian():
    reg = get_default_registry()
    qg_list = reg.list_properties(category="quantum_geometry")
    for name in QGEOM_PROPS:
        assert name in qg_list

    # 1) Massive Dirac 2D: exact g_xx(Gamma) = v_F^2 / (4*delta^2) and QGT inequalities
    m_dir, refs = make_massive_dirac_2d(v_F=3.0, delta=0.5, a=1.0, wilson_mass=0.0)
    qgt_gamma = compute_property("quantum_metric_qgt", m_dir, k_fracs=[[0.0, 0.0, 0.0]], n_occ=1)
    assert qgt_gamma["status"]["execution"] == "computed"
    g0 = np.asarray(qgt_gamma["data"]["g_tensor_A2"])[0]
    assert g0[0, 0] == pytest.approx(refs["g_xx_gamma_A2"], rel=0.05)
    assert g0[1, 1] == pytest.approx(refs["g_xx_gamma_A2"], rel=0.05)
    assert abs(g0[0, 1]) <= 1e-10

    # Grid check across BZ: Cauchy-Schwarz, trace inequality, and PSD
    qgt_grid = compute_property("quantum_metric_qgt", m_dir, kmesh=[12, 12, 1], n_occ=1)
    assert qgt_grid["data"]["qgt_psd_ok"] is True
    assert qgt_grid["data"]["cauchy_schwarz_ok"] is True
    assert qgt_grid["data"]["trace_inequality_ok"] is True
    g_arr = np.asarray(qgt_grid["data"]["g_tensor_A2"])
    om_arr = np.asarray(qgt_grid["data"]["omega_tensor_proj_A2"])
    cs_vals = g_arr[:, 0, 0] * g_arr[:, 1, 1] - g_arr[:, 0, 1] ** 2 - 0.25 * (om_arr[:, 0, 1] ** 2)
    tr_vals = g_arr[:, 0, 0] + g_arr[:, 1, 1] - np.abs(om_arr[:, 0, 1])
    assert np.min(cs_vals) >= -1e-10
    assert np.min(tr_vals) >= -1e-10

    # 2) Non-Abelian composite-band metric on 4-band Kane-Mele model (occupied manifold [0, 1])
    m_km, _ = make_kane_mele_2d(lam_so=0.1, lam_v=0.1, lam_r=0.05)
    qgt_km = compute_property("quantum_metric_qgt", m_km, kmesh=[10, 10, 1], band_indices=[0, 1], check_convergence=False)
    g_na = _to_complex(qgt_km["data"]["g_nonabelian_A2"])  # (nk, 3, 3, 2, 2)
    g_tr = np.asarray(qgt_km["data"]["g_tensor_A2"])
    assert g_na.shape[1:] == (3, 3, 2, 2)
    # Trace over manifold indices equals Abelian manifold metric g_ab
    assert np.allclose(np.real(np.trace(g_na, axis1=3, axis2=4)), g_tr, atol=1e-10)
    # Hermitian in band indices (2,2) and symmetric in spatial indices (a,b)
    assert np.allclose(g_na, np.swapaxes(g_na.conj(), 3, 4), atol=1e-10)
    assert np.allclose(g_na, np.swapaxes(g_na, 1, 2), atol=1e-10)


def test_p2_quantum_geometry_flat_band_moire_layer_valley_and_form_factors():
    # 1) Flat-band toy model: exact bandwidth W <= 2 meV, gaps, flatness ratio, and moire_compression
    m_flat, refs = make_flat_band_toy(bandwidth_eV=0.001, gap_eV=0.5, a=25.0)
    fb = compute_property("flat_band_analysis", m_flat, band_indices=[0], kmesh=[16, 16, 1])
    assert fb["status"]["execution"] == "computed"
    assert fb["status"]["integration"] == "converged"
    assert fb["data"]["bandwidth_meV"] <= 2.0
    assert fb["data"]["bandwidth_meV"] == pytest.approx(refs["bandwidth_eV"] * 1000.0, rel=1e-3)
    assert fb["data"]["gap_above_meV"] == pytest.approx(refs["gap_eV"] * 1000.0, abs=0.5)
    assert fb["data"]["isolated"] is True
    assert fb["data"]["flatness_ratio"] == pytest.approx(499.0, rel=0.01)

    # Moire compression: 2-band flat model vs 4-band reference model (remote bands +/- 2.0 eV)
    H_ref = np.zeros((len(m_flat.R), 4, 4), dtype=np.complex128)
    H_ref[:, :2, :2] = m_flat.H_R
    H_ref[0, 2, 2] = -2.0
    H_ref[0, 3, 3] = 2.0
    r_ref = np.zeros((len(m_flat.R), 3, 4, 4), dtype=np.complex128)
    m_ref4 = WannierModel.from_analytical(
        name="moire_ref4",
        lattice_cols=m_flat.lattice,
        R=m_flat.R,
        H_R=H_ref,
        r_R=r_ref,
        centres_cart=np.zeros((3, 4)),
        fermi_energy_eV=0.0,
        n_valence=2,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    comp_ok = compute_property(
        "moire_compression",
        m_flat,
        reference_model=m_ref4,
        band_indices=[0, 1],
        reference_band_indices=[1, 2],
        kmesh=[10, 10, 1],
    )
    assert comp_ok["data"]["moire_compression_ratio"] == pytest.approx(2.0)
    assert comp_ok["data"]["band_rms_meV"] <= 1e-8
    assert comp_ok["data"]["form_factor_fidelity"] >= 0.999
    assert comp_ok["data"]["validation_passed"] is True
    assert comp_ok["status"]["reference_validation"] == "reference_validated"

    # Deliberately distorted bandwidth fails compression reference validation
    m_bad, _ = make_flat_band_toy(bandwidth_eV=0.050, gap_eV=0.5, a=25.0)
    comp_bad = compute_property(
        "moire_compression",
        m_bad,
        reference_model=m_ref4,
        band_indices=[0, 1],
        reference_band_indices=[1, 2],
        kmesh=[10, 10, 1],
    )
    assert comp_bad["data"]["validation_passed"] is False
    assert comp_bad["status"]["reference_validation"] == "failed"

    # 2) Layer / valley analysis on Haldane (TRS broken vs TRS gapped graphene)
    m_trsg, _ = make_haldane_2d(M=0.4, t2=0.0, phi=0.0, sublattice_pos=True)
    lv = compute_property(
        "layer_valley_analysis",
        m_trsg,
        n_occ=1,
        kmesh=[18, 18, 1],
        sublattice_subsets={"A": [0], "B": [1]},
    )
    assert lv["status"]["execution"] == "computed"
    # TRS forces Omega_z(K) = -Omega_z(K') != 0
    om_k = lv["data"]["valleys"]["K"]["berry_curvature_A2"]
    om_kp = lv["data"]["valleys"]["K_prime"]["berry_curvature_A2"]
    assert abs(om_k) > 0.5
    assert om_k == pytest.approx(-om_kp, rel=1e-6)
    assert abs(lv["data"]["valley_contrast"]["berry_difference_A2"]) > 1.0
    assert abs(lv["data"]["valley_contrast"]["berry_sum_A2"]) <= 1e-6
    assert abs(lv["data"]["sublattice_imbalance"]) > 0.05

    # 3) Form factors: orthogonal Haldane (unitarity at q=0 & full Hilbert space) + non-orthogonal S != I
    m_hal, _ = make_haldane_2d(M=0.3, t2=0.2, phi=math.pi / 2.0, sublattice_pos=True)
    ff_orth = compute_property(
        "form_factors",
        m_hal,
        kmesh=[8, 8, 1],
        q_fracs=[[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.5, 0.0, 0.0]],
        band_indices=[0],
    )
    assert ff_orth["data"]["max_unitarity_defect_full"] <= 1e-10
    assert ff_orth["data"]["min_singular_value_full"] == pytest.approx(1.0, abs=1e-10)
    assert ff_orth["data"]["max_singular_value_full"] == pytest.approx(1.0, abs=1e-10)
    assert ff_orth["data"]["mean_fubini_study_fidelity_per_q"][0] == pytest.approx(1.0, abs=1e-10)
    assert 0.0 < ff_orth["data"]["mean_fubini_study_fidelity_per_q"][1] < 1.0

    m_nonorth, _ = make_nonorthogonal_toy(s_hop=0.15)
    ff_no = compute_property(
        "form_factors",
        m_nonorth,
        kmesh=[12, 1, 1],
        q_fracs=[[0.0, 0.0, 0.0], [0.04, 0.0, 0.0]],
        band_indices=[0],
    )
    assert ff_no["status"]["operator_quality"] == "approximate"
    assert ff_no["data"]["mean_fubini_study_fidelity_per_q"][0] == pytest.approx(1.0, abs=1e-10)
    assert ff_no["data"]["max_unitarity_defect_small_q"] <= 0.05
    assert 0.90 <= ff_no["data"]["min_singular_value_full"] <= ff_no["data"]["max_singular_value_full"] <= 1.10


def test_p2_mote2_and_mote2_soc_optics_and_quantum_geometry(tmp_path: Path):
    if not MOTE2_DIR.is_dir() or not MOTE2_SOC_DIR.is_dir():
        pytest.skip("tests/MoTe2 or tests/MoTe2_soc not present")

    # 1) Spinless MoTe2 AO model (r_R absent locally) -> honest missing_operators on r_R-dependent metrics
    m_ao = WannierModel.from_tight_binding_ir(DeepHAdapter.load(MOTE2_DIR))
    res_jd_ao = compute_property("jdos", m_ao, omega_eV=[0.6, 1.4, 2.0], kmesh=[12, 12, 1], sigma_eV=0.05, check_convergence=False)
    assert res_jd_ao["status"]["execution"] == "computed"
    assert res_jd_ao["status"]["operator_quality"] == "computed"
    # Direct gap ~1.14 eV -> JDOS at 0.6 eV << JDOS at 2.0 eV
    assert res_jd_ao["data"]["jdos_per_measure"][0] < 0.01 * res_jd_ao["data"]["jdos_per_measure"][2]

    res_lo_ao = compute_property("linear_optics", m_ao, omega_eV=[0.6, 1.5, 2.2], kmesh=[12, 12, 1], eta_eV=0.05, check_convergence=False)
    assert res_lo_ao["status"]["execution"] == "computed"
    assert res_lo_ao["status"]["operator_quality"] == "missing_operators"

    res_qgt_ao = compute_property("quantum_metric_qgt", m_ao, kmesh=[9, 9, 1], check_convergence=False)
    assert res_qgt_ao["status"]["execution"] == "computed"
    assert res_qgt_ao["status"]["operator_quality"] == "missing_operators"
    assert res_qgt_ao["data"]["cauchy_schwarz_ok"] is True
    assert res_qgt_ao["data"]["trace_inequality_ok"] is True

    # 2) Spinless MoTe2 Wannier model (finite_diff_fallback) -> honest approximate operator_quality
    out_dir = tmp_path / "mote2_w12"
    m_orth = lowdin_wannier_model_from_ir(DeepHAdapter.load(MOTE2_DIR), kmesh=(12, 12, 1), position_operator_mode="finite_diff_fallback")
    write_wannier_dir_from_model(m_orth, out_dir, position_operator_quality="finite_diff_fallback", kmesh=[12, 12, 1])
    m_wan = WannierModel.from_wannier_dir(out_dir)
    assert m_wan.position_operator_mode == "finite_diff_fallback"

    res_fb_w = compute_property("flat_band_analysis", m_wan, kmesh=[12, 12, 1], check_convergence=False)
    assert res_fb_w["status"]["execution"] == "computed"
    assert res_fb_w["status"]["operator_quality"] == "computed"

    res_qgt_w = compute_property("quantum_metric_qgt", m_wan, kmesh=[9, 9, 1], check_convergence=False)
    assert res_qgt_w["status"]["execution"] == "computed"
    assert res_qgt_w["status"]["operator_quality"] == "approximate"
    assert res_qgt_w["data"]["cauchy_schwarz_ok"] is True

    res_lo_w = compute_property("linear_optics", m_wan, omega_eV=[0.6, 1.5, 2.2], kmesh=[12, 12, 1], eta_eV=0.05, check_convergence=False)
    assert res_lo_w["status"]["execution"] == "computed"
    assert res_lo_w["status"]["operator_quality"] == "approximate"
    json.dumps(res_lo_w)

    # 3) Spinful MoTe2_soc AO model: JDOS onset (~0.91 eV), linear_optics, QGT, and flat_band_analysis
    m_soc = WannierModel.from_tight_binding_ir(DeepHAdapter.load(MOTE2_SOC_DIR))
    res_jd_soc = compute_property("jdos", m_soc, omega_eV=[0.4, 1.3, 1.9], kmesh=[9, 9, 1], sigma_eV=0.05, check_convergence=False)
    assert res_jd_soc["status"]["execution"] == "computed"
    assert res_jd_soc["data"]["jdos_per_measure"][0] < 0.01 * res_jd_soc["data"]["jdos_per_measure"][2]

    res_lo_soc = compute_property("linear_optics", m_soc, omega_eV=[0.5, 1.5], kmesh=[9, 9, 1], eta_eV=0.05, check_convergence=False)
    assert res_lo_soc["status"]["execution"] == "computed"
    assert res_lo_soc["status"]["operator_quality"] == "missing_operators"

    res_qgt_soc = compute_property("quantum_metric_qgt", m_soc, kmesh=[9, 9, 1], check_convergence=False)
    assert res_qgt_soc["status"]["execution"] == "computed"
    assert res_qgt_soc["status"]["operator_quality"] == "missing_operators"
    assert res_qgt_soc["data"]["cauchy_schwarz_ok"] is True

    res_fb_soc = compute_property("flat_band_analysis", m_soc, kmesh=[9, 9, 1], check_convergence=False)
    assert res_fb_soc["status"]["execution"] == "computed"
    assert res_fb_soc["data"]["bandwidth_meV"] > 0.0
    json.dumps(res_fb_soc)
