"""P1 validation tests for topology and magnetism property calculators against Level 1 analytical targets."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from physics.analytical_models import (
    make_haldane_2d,
    make_kane_mele_2d,
    make_massive_dirac_2d,
    make_nonorthogonal_toy,
    make_qwz_2d,
    make_rashba_2d,
    make_ssh_chain,
)
from physics.constants import HBAR2_OVER_M0
from physics.ir import SpinMode
from physics.model import ProjectedOperatorRecord, WannierModel
from physics.properties import compute_property


def test_topology_ssh_zak_phase():
    for v, w, exp_zak in ((2.0, 1.0, 0.0), (1.0, 2.0, math.pi)):
        model, refs = make_ssh_chain(v=v, w=w)
        assert refs["zak_phase_rad"] == pytest.approx(exp_zak, abs=1e-12)
        res = compute_property("zak_phase", model, axis=0, n_occ=1, n_k=48)
        assert res["status"]["integration"] == "converged"
        got = float(res["data"]["zak_phase_rad"])
        diff = min(abs(got - exp_zak), abs(got - exp_zak - 2.0 * math.pi), abs(got - exp_zak + 2.0 * math.pi))
        assert diff <= 1e-4
        json.dumps(res)


def test_topology_massive_dirac_berry_curvature_and_missing_r():
    for delta in (0.5, -0.5):
        model, refs = make_massive_dirac_2d(v_F=3.0, delta=delta, a=1.0)
        res = compute_property("berry_curvature_grid", model, kmesh=[8, 8, 1], n_occ=1)
        assert res["status"]["operator_quality"] == "computed"
        # k_frac=(0,0,0) is index 0
        om_z_gamma = float(res["data"]["omega_vec_A2"][0][2])
        assert om_z_gamma == pytest.approx(refs["omega_z_gamma_A2"], rel=0.01)
        assert res["data"]["omega_bar_vec_A2"] is not None
        assert res["data"]["omega_da_ad_vec_A2"] is not None
        assert res["data"]["omega_aa_vec_A2"] is not None

        # When r_R is None -> missing_operators status
        m_nopos = WannierModel.from_analytical(
            name="dirac_nopos", lattice_cols=model.lattice, R=model.R, H_R=model.H_R, r_R=None
        )
        res_mp = compute_property("berry_curvature_grid", m_nopos, kmesh=[8, 8, 1], n_occ=1)
        assert res_mp["status"]["operator_quality"] == "missing_operators"
        assert res_mp["data"]["omega_bar_vec_A2"] is None
        assert res_mp["data"]["omega_aa_vec_A2"] is None


def test_topology_haldane_qwz_chern_ahc_bcd_and_slab_edge_states():
    # 1) QWZ & Haldane Chern + 2D quantized AHC
    for model, exp_c in (
        (make_qwz_2d(M=1.0)[0], -1),
        (make_qwz_2d(M=-1.0)[0], 1),
        (make_qwz_2d(M=3.0)[0], 0),
        (make_haldane_2d(M=0.0, t2=0.2, phi=math.pi / 2.0)[0], 1),
        (make_haldane_2d(M=0.0, t2=0.2, phi=-math.pi / 2.0)[0], -1),
        (make_haldane_2d(M=2.0, t2=0.2, phi=math.pi / 2.0)[0], 0),
    ):
        res_c = compute_property("chern", model, n_occ=1, n_grid=20)
        assert res_c["status"]["integration"] == "converged"
        assert res_c["data"]["chern"] == exp_c
        assert res_c["data"]["fhs_vs_berry_diff"] <= 1e-3

        res_ahc = compute_property("ahc", model, n_occ=1, kmesh=[24, 24, 1], eta=0.0)
        assert res_ahc["status"]["integration"] == "converged"
        assert res_ahc["data"]["unit"] == "e^2/h"
        assert res_ahc["data"]["sigma_xy"] == pytest.approx(-float(exp_c), abs=0.05)

    # 2) Tilted Dirac Berry curvature dipole: D_{x,z} != 0 while D_{y,z} == 0 by y -> -y symmetry
    # H(k) = vt * sin(kx) * I + vF * (sin(kx)*sx + sin(ky)*sy) + (delta + w*(2 - cos(kx) - cos(ky)))*sz
    a = 1.0
    vt, vF, delta, w_m = 0.35, 1.5, 0.3, 0.4
    lat = np.diag([a, a, 20.0])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    s0 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    H_R = np.zeros((5, 2, 2), dtype=np.complex128)
    H_R[0] = (delta + 2.0 * w_m) * sz
    H_R[1] = -0.5j * vt * s0 - 0.5j * vF * sx - 0.5 * w_m * sz
    H_R[2] = H_R[1].conj().T
    H_R[3] = -0.5j * vF * sy - 0.5 * w_m * sz
    H_R[4] = H_R[3].conj().T
    r_R = np.zeros((5, 3, 2, 2), dtype=np.complex128)
    m_tilt = WannierModel.from_analytical(
        name="tilted_dirac",
        lattice_cols=lat,
        R=R,
        H_R=H_R,
        r_R=r_R,
        fermi_energy_eV=0.55,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    res_bcd = compute_property("berry_curvature_dipole", m_tilt, kmesh=[48, 48, 1], temperature_K=50.0, eta=1e-4)
    D_t = np.asarray(res_bcd["data"]["D_tensor"])
    assert abs(D_t[0, 2]) > 0.02
    assert abs(D_t[1, 2]) < 1e-8

    # 3) Haldane slab/ribbon edge states (C=+1 has in-gap edge modes at Ef=0, C=0 does not)
    m_hal_topo, _ = make_haldane_2d(M=0.0, t2=0.2, phi=math.pi / 2.0)
    m_hal_triv, _ = make_haldane_2d(M=2.0, t2=0.2, phi=math.pi / 2.0)
    k_par = np.zeros((81, 3))
    k_par[:, 0] = np.linspace(0.0, 1.0, 81, endpoint=False)
    slab_topo = compute_property("slab_surface_spectrum", m_hal_topo, open_axis=1, n_layers=14, k_parallel=k_par, fermi_energy_eV=0.0, eta=0.03)
    slab_triv = compute_property("slab_surface_spectrum", m_hal_triv, open_axis=1, n_layers=14, k_parallel=k_par, fermi_energy_eV=0.0, eta=0.03)
    assert np.max(slab_topo["data"]["surface_spectral_top"]) > 1.0
    assert np.max(slab_topo["data"]["surface_spectral_bottom"]) > 1.0
    assert np.max(slab_triv["data"]["surface_spectral_top"]) < 0.05


def test_topology_3d_weyl_nodes_chiralities_and_fermi_arcs():
    # Standard 2-band 3D Weyl semimetal with 2 nodes at (0, 0, +/- 0.25) fractional
    # H(k) = t * [sin(kx)*sx + sin(ky)*sy + (2 - cos(kx) - cos(ky) - cos(kz))*sz]
    t = 1.0
    lat = np.diag([3.0, 3.0, 3.0])
    R = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int64,
    )
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    H_R = np.zeros((7, 2, 2), dtype=np.complex128)
    H_R[0] = 2.0 * t * sz
    H_R[1] = -0.5j * t * sx - 0.5 * t * sz
    H_R[2] = H_R[1].conj().T
    H_R[3] = -0.5j * t * sy - 0.5 * t * sz
    H_R[4] = H_R[3].conj().T
    H_R[5] = -0.5 * t * sz
    H_R[6] = H_R[5].conj().T
    m_weyl = WannierModel.from_analytical(name="weyl_3d", lattice_cols=lat, R=R, H_R=H_R, fermi_energy_eV=0.0)

    res_nodes = compute_property("topological_nodes", m_weyl, n_occ=1, kmesh=[12, 12, 12], gap_tol=0.05)
    weyl_nodes = [n for n in res_nodes["data"]["nodes"] if n["node_type"] == "weyl"]
    assert len(weyl_nodes) == 2
    chiralities = sorted(n["chirality"] for n in weyl_nodes)
    assert chiralities == [-1, 1]
    kzs = sorted(min(n["k_frac"][2], 1.0 - n["k_frac"][2]) for n in weyl_nodes)
    assert np.allclose(kzs, [0.25, 0.25], atol=1e-2)

    # Fermi-arc signature on (100) slab (open_axis=0): spectral weight at Ef=0 along ky=0 is high for |kz|<0.25 and near 0 for |kz|>0.25
    k_arc = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]])
    slab = compute_property("slab_surface_spectrum", m_weyl, open_axis=0, n_layers=12, k_parallel=k_arc, fermi_energy_eV=0.0, eta=0.03)
    spec_top = slab["data"]["surface_spectral_top"]
    assert spec_top[0] > 1.0  # inside arc (-0.25 < kz < 0.25)
    assert spec_top[1] < 0.05  # outside arc (kz = 0.5)


def test_topology_kane_mele_z2_mirror_chern_and_obstruction():
    # 1) Z2 = 1 vs 0
    m_topo, _ = make_kane_mele_2d(lam_so=0.1, lam_v=0.05, lam_r=0.0)
    m_triv, _ = make_kane_mele_2d(lam_so=0.1, lam_v=0.8, lam_r=0.0)
    z_topo = compute_property("z2", m_topo, n_occ=2, n_k_loop=20, n_k_half=21)
    z_triv = compute_property("z2", m_triv, n_occ=2, n_k_loop=20, n_k_half=21)
    assert z_topo["status"]["integration"] == "converged"
    assert z_topo["data"]["z2"] == 1
    assert z_triv["status"]["integration"] == "converged"
    assert z_triv["data"]["z2"] == 0

    # 2) Mirror Chern C_M = 1 with M_z = diag(1, -1, 1, -1) in [A_up, A_dn, B_up, B_dn]
    # Also test missing mirror operator -> missing_operators
    mc_miss = compute_property("mirror_chern", m_topo, n_occ=2)
    assert mc_miss["status"]["operator_quality"] == "missing_operators"

    M_z = np.diag([1.0, -1.0, 1.0, -1.0]).astype(np.complex128)
    mc_res = compute_property("mirror_chern", m_topo, mirror_operator_R=M_z, n_occ=2, axis_perp=2, n_grid=20)
    assert mc_res["status"]["integration"] == "converged"
    assert abs(mc_res["data"]["mirror_chern"]) == 1
    assert mc_res["data"]["c_plus"] == -mc_res["data"]["c_minus"]

    # 3) Wannier gauge obstruction diagnostics
    obs_topo = compute_property("wannier_gauge_obstruction", m_topo, n_occ=2, kmesh=[12, 12, 1])
    obs_triv = compute_property("wannier_gauge_obstruction", m_triv, n_occ=2, kmesh=[12, 12, 1])
    assert obs_topo["data"]["obstruction_detected"] is True
    assert obs_topo["data"]["topological_invariants"]["z2"] == 1
    assert any("nonzero_z2" in r for r in obs_topo["data"]["obstruction_reasons"])
    assert obs_triv["data"]["topological_invariants"]["z2"] == 0
    assert not any("nonzero_z2" in r for r in obs_triv["data"]["obstruction_reasons"])


def test_magnetism_rashba_spin_bands_dos_texture_and_shc():
    model, refs = make_rashba_2d(t=1.0, alpha_R=0.4, a=3.0, fermi_energy_eV=0.2)

    # 1) spin_bands_and_dos
    res_sd = compute_property("spin_bands_and_dos", model, kmesh=[24, 24, 1], sigma=0.05)
    assert res_sd["status"]["operator_quality"] == "computed"
    dos_tot = np.asarray(res_sd["data"]["dos_total_states_per_eV_cell"])
    dos_up = np.asarray(res_sd["data"]["dos_up_z_states_per_eV_cell"])
    dos_dn = np.asarray(res_sd["data"]["dos_dn_z_states_per_eV_cell"])
    assert np.allclose(dos_up + dos_dn, dos_tot, atol=1e-10)
    # In-plane Rashba has zero net S_z polarization -> dos_up == dos_dn
    assert np.allclose(dos_up, dos_dn, atol=1e-8)

    # 2) spin_texture: helical <sigma> perp k <= 1e-4
    k_pts = np.array([[0.05, 0.03, 0.0], [-0.07, 0.09, 0.0], [0.12, -0.04, 0.0]])
    res_tex = compute_property("spin_texture", model, k_fracs=k_pts, band_indices=[1])
    s_got = np.asarray(res_tex["data"]["spin_vectors_hbar_half"])[:, 0, :]
    assert np.allclose(s_got, refs["exact_spin_upper"](k_pts), atol=1e-4)

    # 3) Rashba SHC near parabolic bottom (universal Sinova value 0.25 (hbar/e)(e^2/h) = 0.5 e/(4*pi) within <= 10%)
    res_shc = compute_property("spin_berry_and_shc", model, fermi_energy_eV=0.2, kmesh=[80, 80, 1], eta=0.01, temperature_K=100.0)
    assert res_shc["status"]["integration"] == "converged"
    assert "J^gamma_alpha = 0.5 * {S_gamma, v_alpha}" in res_shc["conventions"]["spin_current_operator"]
    assert res_shc["data"]["shc_e_over_4pi"] == pytest.approx(0.5, rel=0.10)

    # 4) Kane-Mele quantized SHC (C_s = 1 -> |shc| = 1.0 (hbar/e)(e^2/h) within <= 10%)
    m_km, _ = make_kane_mele_2d(lam_so=0.1, lam_v=0.05, lam_r=0.0)
    shc_km = compute_property("spin_berry_and_shc", m_km, fermi_energy_eV=0.0, kmesh=[24, 24, 1], eta=1e-4)
    assert shc_km["status"]["integration"] == "converged"
    assert abs(shc_km["data"]["shc"]) == pytest.approx(1.0, rel=0.05)


def test_magnetism_nonorthogonal_moment_atom_resolved_and_haldane_streda():
    # 1) Non-orthogonal magnetic toy with atom-resolved projector
    model, _ = make_nonorthogonal_toy(a=3.0, s_hop=0.15, h_hop=-0.3, exchange_split=1.6)
    atom_rec = ProjectedOperatorRecord(
        name="atom:1:Toy",
        kind="atom",
        R=model.R.copy(),
        deg=model.deg.copy(),
        blocks_R=model.S_R.copy(),
        operator_quality="computed",
    )
    model.extra_operators_R["atom:1:Toy"] = atom_rec

    res_mag = compute_property("spin_magnetic_moment", model, fermi_energy_eV=0.0, kmesh=[32, 1, 1])
    assert res_mag["status"]["integration"] == "converged"
    m_vec = np.asarray(res_mag["data"]["magnetic_moment_muB_per_cell"])
    assert abs(m_vec[2] - 1.0) <= 0.05
    assert abs(m_vec[2] - 1.0) < 1e-4
    assert "atom:1:Toy" in res_mag["data"]["atom_resolved_moments"]
    assert res_mag["data"]["atom_resolved_moments"]["atom:1:Toy"]["moment_muB"][2] == pytest.approx(1.0, abs=1e-4)

    # Missing spin_R -> missing_operators
    m_nospin = WannierModel.from_analytical(
        name="nospin", lattice_cols=model.lattice, R=model.R, H_R=model.H_R, S_R=model.S_R, fermi_energy_eV=0.0
    )
    res_ms = compute_property("spin_magnetic_moment", m_nospin)
    assert res_ms["status"]["operator_quality"] == "missing_operators"

    # 2) Haldane orbital magnetization & Streda identity dM_z/dmu = (e/h)*C (within <= 10%)
    for phi, exp_c in ((math.pi / 2.0, 1), (-math.pi / 2.0, -1), (0.0, 0)):
        m_hal, _ = make_haldane_2d(M=0.0, t2=0.2, phi=phi)
        r_lo = compute_property("orbital_magnetization", m_hal, fermi_energy_eV=-0.1, kmesh=[24, 24, 1])
        r_hi = compute_property("orbital_magnetization", m_hal, fermi_energy_eV=+0.1, kmesh=[24, 24, 1])
        assert r_lo["status"]["integration"] == "converged"
        dm_dmu = (r_hi["data"]["M_orb_muB_per_cell"][2] - r_lo["data"]["M_orb_muB_per_cell"][2]) / 0.2
        c_streda = dm_dmu * (math.pi * HBAR2_OVER_M0 / m_hal.cell_measure)
        assert c_streda == pytest.approx(float(exp_c), abs=0.05)
