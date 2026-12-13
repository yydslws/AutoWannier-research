"""P1 tests for PropertyRegistry, electronic structure calculators, and CRTA Boltzmann transport."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from aw_next.analytical_models import (
    make_1d_chain,
    make_nonorthogonal_toy,
    make_parabolic_anisotropic_model,
)
from aw_next.constants import E_CHARGE_SI, KB_EV_PER_K
from aw_next.ir import AWError, ERR_INPUT_INVALID, SpinMode
from aw_next.model import WannierModel
from aw_next.properties import compute_property, get_default_registry
from aw_next.properties.registry import CANONICAL_PAYLOAD_KEYS


def test_registry_discovery_prechecks_and_json_serializable():
    reg = get_default_registry()
    props = reg.list_properties()
    for expected in (
        "bands",
        "dos",
        "pdos_fat_bands",
        "fermi_and_carriers",
        "band_edges_and_gaps",
        "effective_mass",
        "fermi_surface",
        "vhs_lifshitz",
        "band_unfolding",
        "ipr",
        "boltzmann_crta",
        "transport_scan",
    ):
        assert expected in props

    # 1) Missing required operator (spin_R=None on spinless model) -> missing_operators
    m1d, _ = make_1d_chain()
    p_spin = reg.run("spin_bands_and_dos", m1d)
    assert set(CANONICAL_PAYLOAD_KEYS).issubset(p_spin.keys())
    assert p_spin["status"]["operator_quality"] == "missing_operators"
    assert p_spin["data"] is None
    json.dumps(p_spin)

    # 2) Missing fermi_energy_eV -> execution="failed" (never silently defaulted to 0.0)
    m_noef, _ = make_1d_chain(fermi_energy_eV=None)
    for pname in ("band_edges_and_gaps", "effective_mass", "fermi_surface"):
        res = reg.run(pname, m_noef)
        assert res["status"]["execution"] == "failed"
        assert res["data"] is None
        json.dumps(res)

    # 3) Unsupported dimension (0D model on transport/effective_mass)
    m0d = WannierModel.from_analytical(
        name="mol0d",
        lattice_cols=np.diag([15.0, 15.0, 15.0]),
        R=np.array([[0, 0, 0]], dtype=np.int64),
        H_R=np.array([[[-1.0, 0.0], [0.0, 1.0]]], dtype=np.complex128),
        fermi_energy_eV=0.0,
    )
    assert m0d.dimension == 0
    for pname in ("effective_mass", "boltzmann_crta", "vhs_lifshitz"):
        res = reg.run(pname, m0d)
        assert res["status"]["execution"] == "unsupported"
        assert res["data"] is None
        json.dumps(res)


def test_electronic_1d_chain_bands_dos_idos_fermi_and_velocity():
    a, t, eps0 = 3.0, -1.2, 0.4
    model, refs = make_1d_chain(a=a, t=t, eps0=eps0, fermi_energy_eV=eps0)

    # 1) Bands along auto k-path & RMS <= 5 meV
    res_b = compute_property("bands", model, n_per_segment=30)
    kfs = np.asarray(res_b["data"]["k_fracs"])
    e_num = np.asarray(res_b["data"]["energies_eV"])
    e_ref = refs["energy_fn"](kfs)
    rms_mev = float(np.sqrt(np.mean((e_num - e_ref) ** 2)) * 1000.0)
    assert rms_mev <= 5.0
    assert rms_mev < 1e-8
    assert res_b["data"]["labels"] == ["G", "X", "-X", "G"]
    json.dumps(res_b)

    # 2) DOS & IDOS vs analytical 1 / (pi * sqrt(4t^2 - (E - eps0)^2))
    e_eval = np.linspace(eps0 - 1.4, eps0 + 1.4, 15)
    res_dos = compute_property("dos", model, kmesh=[480, 1, 1], energies=e_eval, sigma=0.03)
    assert res_dos["status"]["integration"] == "converged"
    spin_fac = res_dos["data"]["spin_factor"]
    assert spin_fac == 2.0
    dos_per_spin = np.asarray(res_dos["data"]["dos_per_cell"]) / spin_fac
    dos_ref = refs["dos_fn"](e_eval)
    assert np.max(np.abs(dos_per_spin - dos_ref) / dos_ref) <= 0.05

    res_dos_full = compute_property("dos", model, kmesh=[360, 1, 1], sigma=0.03, n_energies=501)
    assert res_dos_full["data"]["idos_per_cell"][-1] == pytest.approx(2.0, abs=0.02)

    # 3) Fermi energy bisection from n_electrons
    res_ef1 = compute_property("fermi_and_carriers", model, n_electrons=1.0, temperature_K=50.0, kmesh=[240, 1, 1])
    assert res_ef1["data"]["fermi_energy_eV"] == pytest.approx(eps0, abs=1e-3)
    res_ef05 = compute_property("fermi_and_carriers", model, n_electrons=0.5, temperature_K=50.0, kmesh=[240, 1, 1])
    # Quarter-filled spinless (0.5 e per cell, spin_fac=2 -> k_F*a = pi/4) -> E_F = eps0 + 2*t*cos(pi/4)
    ef_quarter = eps0 + 2.0 * t * math.cos(math.pi / 4.0)
    assert res_ef05["data"]["fermi_energy_eV"] == pytest.approx(ef_quarter, abs=5e-3)

    # 4) Fermi velocity at Ef = eps0 (k_F*a = pi/2 -> |v_F| = 2*|t|*a)
    res_fs = compute_property("fermi_surface", model, fermi_energy_eV=eps0, kmesh=[360, 1, 1], window_eV=0.06)
    v_f_exact = 2.0 * abs(t) * a
    assert res_fs["data"]["is_metallic"] is True
    assert res_fs["data"]["v_F_mean_eV_A"] == pytest.approx(v_f_exact, rel=0.02)


def test_electronic_semiconductor_gaps_refinement_and_effective_mass():
    # 1) Parabolic anisotropic model (direct gap at Gamma, signed rotated m_e > 0, m_h < 0)
    m_para, refs = make_parabolic_anisotropic_model(m_e=(0.25, 1.0), m_h=(-0.4, -1.6), theta_deg=30.0, gap_eV=1.5)
    res_gap = compute_property("band_edges_and_gaps", m_para, kmesh=[18, 18, 1], refine=True)
    assert res_gap["data"]["is_direct"] is True
    assert abs(res_gap["data"]["direct_gap_eV"] - refs["gap_eV"]) <= 0.010
    assert abs(res_gap["data"]["indirect_gap_eV"] - refs["gap_eV"]) <= 0.010

    res_em = compute_property("effective_mass", m_para, kmesh=[18, 18, 1], refine=True)
    assert res_em["status"]["integration"] == "converged"
    me = res_em["data"]["m_e_over_m0"]
    mh = res_em["data"]["m_h_over_m0"]
    assert me[0] > 0 and me[1] > 0
    assert mh[0] < 0 and mh[1] < 0
    assert me[0] == pytest.approx(refs["m_e_principal"][0], rel=0.05)
    assert me[1] == pytest.approx(refs["m_e_principal"][1], rel=0.05)
    assert mh[0] == pytest.approx(refs["m_h_principal"][0], rel=0.05)
    assert mh[1] == pytest.approx(refs["m_h_principal"][1], rel=0.05)
    Q = refs["rotation_matrix"]
    axes_e = np.asarray(res_em["data"]["electron_tensor"]["principal_axes_cart"])
    assert abs(np.dot(axes_e[0], Q[:, 0])) == pytest.approx(1.0, abs=1e-2)

    # 2) Indirect 1D semiconductor with off-grid VBM & CBM: E_v(k) = -1 - 0.5*(1 - cos(kx - phi_v)), E_c(k) = +1 + 0.5*(1 - cos(kx - phi_c))
    phi_v = 2.0 * math.pi * 0.173
    phi_c = 2.0 * math.pi * 0.419
    lat = np.diag([3.0, 15.0, 15.0])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int64)
    H_R = np.zeros((3, 2, 2), dtype=np.complex128)
    H_R[0] = np.diag([-1.5, 1.5])
    H_R[1] = np.diag([0.25 * np.exp(-1j * phi_v), -0.25 * np.exp(-1j * phi_c)])
    H_R[2] = H_R[1].conj().T
    m_ind = WannierModel.from_analytical(
        name="indirect_1d", lattice_cols=lat, R=R, H_R=H_R, fermi_energy_eV=0.0
    )
    res_ind = compute_property("band_edges_and_gaps", m_ind, kmesh=[40, 1, 1], refine=True)
    assert res_ind["data"]["is_direct"] is False
    assert res_ind["data"]["indirect_gap_eV"] == pytest.approx(2.0, abs=1e-4)
    assert res_ind["data"]["vbm_kfrac"][0] == pytest.approx(0.173, abs=1e-3)
    assert res_ind["data"]["cbm_kfrac"][0] == pytest.approx(0.419, abs=1e-3)


def test_electronic_nonorthogonal_pdos_unfolding_and_ipr():
    # 1) Non-orthogonal 2-orbital model with off-diagonal S(R) and orbital mixing -> Mulliken vs Lowdin PDOS
    lat = np.diag([3.0, 15.0, 15.0])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int64)
    S_R = np.zeros((3, 2, 2), dtype=np.complex128)
    S_R[0] = np.array([[1.0, 0.25], [0.25, 1.0]], dtype=np.complex128)
    S_R[1] = np.array([[0.12, 0.05], [0.05, 0.08]], dtype=np.complex128)
    S_R[2] = S_R[1].conj().T
    H_R = np.zeros((3, 2, 2), dtype=np.complex128)
    H_R[0] = np.array([[-1.2, 0.4], [0.4, 1.2]], dtype=np.complex128)
    H_R[1] = np.array([[-0.5, 0.15], [0.1, 0.4]], dtype=np.complex128)
    H_R[2] = H_R[1].conj().T
    m_nonorth = WannierModel.from_analytical(
        name="nonorth_pdos", lattice_cols=lat, R=R, H_R=H_R, S_R=S_R, fermi_energy_eV=0.0
    )

    groups = {"orb0": [0], "orb1": [1]}
    pdos_m = compute_property("pdos_fat_bands", m_nonorth, groups=groups, convention="mulliken", kmesh=[80, 1, 1])
    pdos_l = compute_property("pdos_fat_bands", m_nonorth, groups=groups, convention="lowdin", kmesh=[80, 1, 1])

    # Both satisfy exact completeness sum-to-DOS conservation
    assert pdos_m["data"]["weight_sum_min"] == pytest.approx(1.0, abs=1e-10)
    assert pdos_m["data"]["weight_sum_max"] == pytest.approx(1.0, abs=1e-10)
    assert pdos_l["data"]["weight_sum_min"] == pytest.approx(1.0, abs=1e-10)
    assert pdos_l["data"]["weight_sum_max"] == pytest.approx(1.0, abs=1e-10)
    sum_m = np.asarray(pdos_m["data"]["pdos_per_cell"]["orb0"]) + np.asarray(pdos_m["data"]["pdos_per_cell"]["orb1"])
    assert np.allclose(sum_m, pdos_m["data"]["total_dos_per_cell"], atol=1e-10)
    # Mulliken and Lowdin differ when S != I and orbitals hybridize
    assert np.max(np.abs(np.asarray(pdos_m["data"]["pdos_per_cell"]["orb0"]) - np.asarray(pdos_l["data"]["pdos_per_cell"]["orb0"]))) > 1e-3

    with pytest.raises(AWError) as exc_conv:
        compute_property("pdos_fat_bands", m_nonorth, convention="invalid_conv")
    assert exc_conv.value.code == ERR_INPUT_INVALID

    # 2) Band unfolding from 2x1x1 doubled supercell of non-orthogonal 1D chain
    a_prim = 3.0
    s_hop = 0.15
    h_hop = -1.0
    lat_sc = np.diag([2.0 * a_prim, 15.0, 15.0])
    R_sc = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0]], dtype=np.int64)
    S_sc = np.zeros((3, 2, 2), dtype=np.complex128)
    S_sc[0] = np.array([[1.0, s_hop], [s_hop, 1.0]], dtype=np.complex128)
    S_sc[1] = np.array([[0.0, 0.0], [s_hop, 0.0]], dtype=np.complex128)
    S_sc[2] = S_sc[1].conj().T
    H_sc = np.zeros((3, 2, 2), dtype=np.complex128)
    H_sc[0] = np.array([[0.0, h_hop], [h_hop, 0.0]], dtype=np.complex128)
    H_sc[1] = np.array([[0.0, 0.0], [h_hop, 0.0]], dtype=np.complex128)
    H_sc[2] = H_sc[1].conj().T
    centres_sc = np.array([[0.0, a_prim], [0.0, 0.0], [0.0, 0.0]], dtype=np.float64)
    m_sc = WannierModel.from_analytical(
        name="sc_2x1x1", lattice_cols=lat_sc, R=R_sc, H_R=H_sc, S_R=S_sc, centres_cart=centres_sc
    )
    k_prim = np.array([[0.12, 0.0, 0.0], [0.35, 0.0, 0.0]])
    res_unf = compute_property(
        "band_unfolding",
        m_sc,
        supercell_matrix=np.diag([2, 1, 1]),
        k_prim_fracs=k_prim,
        orbital_prim_map=[0, 0],
    )
    w_unf = np.asarray(res_unf["data"]["unfolding_weights"])
    e_sc = np.asarray(res_unf["data"]["supercell_energies_eV"])
    for ik, kp in enumerate(k_prim):
        e_prim_exact = (2.0 * h_hop * math.cos(2.0 * math.pi * kp[0])) / (1.0 + 2.0 * s_hop * math.cos(2.0 * math.pi * kp[0]))
        w_sorted = np.sort(w_unf[ik])
        assert w_sorted[0] == pytest.approx(0.0, abs=1e-10)
        assert w_sorted[1] == pytest.approx(1.0, abs=1e-10)
        matched_band = int(np.argmax(w_unf[ik]))
        assert e_sc[ik, matched_band] == pytest.approx(e_prim_exact, abs=1e-10)

    # 3) IPR: decoupled localized state (IPR=1) vs symmetric hybridized state (IPR=0.5)
    H_loc = np.array([[[0.0, 0.0], [0.0, 2.0]]], dtype=np.complex128)
    m_loc = WannierModel.from_analytical(
        name="loc_ipr", lattice_cols=lat, R=np.array([[0, 0, 0]], dtype=np.int64), H_R=H_loc
    )
    res_ipr_loc = compute_property("ipr", m_loc, basis="orbital", k_fracs=np.array([[0.0, 0.0, 0.0]]))
    assert np.allclose(res_ipr_loc["data"]["ipr"], [[1.0, 1.0]], atol=1e-12)

    H_ext = np.array([[[-1.0, -0.5], [-0.5, -1.0]]], dtype=np.complex128)
    m_ext = WannierModel.from_analytical(
        name="ext_ipr", lattice_cols=lat, R=np.array([[0, 0, 0]], dtype=np.int64), H_R=H_ext
    )
    res_ipr_ext = compute_property("ipr", m_ext, basis="orbital", k_fracs=np.array([[0.0, 0.0, 0.0]]))
    assert np.allclose(res_ipr_ext["data"]["ipr"], [[0.5, 0.5]], atol=1e-12)


def test_electronic_vhs_and_lifshitz_transitions():
    # 2D square lattice TB: E(k) = -2t*(cos kx + cos ky), t=1.0 -> min=-4 at G, max=+4 at M, saddle at X/Y E=0.0
    lat = np.diag([3.0, 3.0, 15.0])
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    H_R = np.zeros((5, 1, 1), dtype=np.complex128)
    H_R[1:] = -1.0
    m_sq = WannierModel.from_analytical(name="sq2d", lattice_cols=lat, R=R, H_R=H_R, fermi_energy_eV=0.0)

    res_vhs = compute_property("vhs_lifshitz", m_sq, kmesh=[32, 32, 1], mu_grid=np.linspace(-4.5, 4.5, 19))
    saddles = res_vhs["data"]["saddle_energies_eV"]
    assert len(saddles) >= 1
    assert any(abs(e - 0.0) < 0.02 for e in saddles)
    kinds = {cp["kind"] for cp in res_vhs["data"]["critical_points"]}
    assert {"local_minimum", "local_maximum", "saddle_point"}.issubset(kinds)
    assert len(res_vhs["data"]["lifshitz_transitions"]) >= 2


def test_transport_crta_normalization_seebeck_wf_and_no_fabricated_tau():
    # 1) 2D sheet vs 3D vacuum-invariance check (Lz=20 vs Lz=40)
    def _make_2d_metal(lz: float) -> WannierModel:
        lat = np.diag([3.0, 3.0, lz])
        R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
        H_R = np.zeros((5, 1, 1), dtype=np.complex128)
        H_R[1:] = -1.0
        return WannierModel.from_analytical(name=f"metal_{lz}", lattice_cols=lat, R=R, H_R=H_R, fermi_energy_eV=-1.0)

    r20 = compute_property("boltzmann_crta", _make_2d_metal(20.0), temperature_K=300.0, kmesh=[120, 120, 1])
    r40 = compute_property("boltzmann_crta", _make_2d_metal(40.0), temperature_K=300.0, kmesh=[120, 120, 1])

    assert r20["data"]["normalization_scope"] == "2D_sheet"
    assert r20["status"]["integration"] == "converged"
    # Sheet sigma/tau, kappa/tau, Seebeck are strictly invariant to vacuum Lz
    assert np.allclose(r20["data"]["sigma_over_tau_SI"], r40["data"]["sigma_over_tau_SI"], rtol=1e-10)
    assert np.allclose(r20["data"]["kappa_e_over_tau_SI"], r40["data"]["kappa_e_over_tau_SI"], rtol=1e-10)
    assert np.allclose(r20["data"]["seebeck_uV_per_K"], r40["data"]["seebeck_uV_per_K"], rtol=1e-10)
    assert r20["data"]["omega_p_sq_eV2"][0][0] == pytest.approx(2.0 * r40["data"]["omega_p_sq_eV2"][0][0], rel=1e-8)

    # Hard assertion: no fabricated absolute sigma or mobility when tau_s is None
    assert r20["data"]["tau_s"] is None
    assert r20["data"]["sigma_absolute"] is None
    assert r20["data"]["mobility_absolute"] is None
    assert r20["data"]["results"][0]["kappa_e_absolute"] is None

    # When explicit tau_s is provided, sigma_absolute = tau_s * sigma_over_tau_SI and mobility > 0
    tau = 1e-14
    r_tau = compute_property("boltzmann_crta", _make_2d_metal(20.0), temperature_K=300.0, kmesh=[120, 120, 1], tau_s=tau)
    assert np.allclose(r_tau["data"]["sigma_absolute"], np.asarray(r_tau["data"]["sigma_over_tau_SI"]) * tau, rtol=1e-12)
    assert r_tau["data"]["mobility_absolute"][0][0] > 0.0

    # 3D bulk normalization check
    lat3 = np.diag([3.0, 3.0, 3.0])
    R3 = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)
    H3 = np.zeros((7, 1, 1), dtype=np.complex128)
    H3[1:] = -1.0
    m3d = WannierModel.from_analytical(name="bulk3d", lattice_cols=lat3, R=R3, H_R=H3, fermi_energy_eV=-1.0)
    r3d = compute_property("boltzmann_crta", m3d, temperature_K=300.0, kmesh=[20, 20, 20])
    assert r3d["data"]["normalization_scope"] == "3D_bulk"
    assert r3d["units"]["sigma_over_tau_SI"] == "S/(m*s)"
    assert r3d["data"]["sigma_absolute"] is None
    assert r3d["data"]["mobility_absolute"] is None

    # 2) Seebeck sign: n-type (E_F near band bottom -> S < 0), p-type (E_F near band top -> S > 0), and wide gap -> None
    m_para, _ = make_parabolic_anisotropic_model(m_e=(0.5, 0.5), m_h=(-0.5, -0.5), theta_deg=0.0, gap_eV=6.0)
    r_seebeck = compute_property(
        "boltzmann_crta",
        m_para,
        mu_grid=[3.05, 0.0, -3.05],  # n-type CBM+0.05, midgap 0.0, p-type VBM-0.05
        temperature_K=300.0,
        kmesh=[36, 36, 1],
    )
    s_n = r_seebeck["data"]["results"][0]["seebeck_uV_per_K"]
    s_gap = r_seebeck["data"]["results"][1]["seebeck_uV_per_K"]
    s_p = r_seebeck["data"]["results"][2]["seebeck_uV_per_K"]
    assert s_n is not None and s_n[0][0] < 0.0
    assert s_gap is None
    assert s_p is not None and s_p[0][0] > 0.0

    # 3) Wiedemann-Franz law at low T on 1D metal: kappa_e / (sigma * T) = L_0 = pi^2/3 * (k_B/e)^2
    m_1d, _ = make_1d_chain(a=3.0, t=-1.5, eps0=0.0, fermi_energy_eV=0.0)
    T_wf = 100.0
    r_wf = compute_property("boltzmann_crta", m_1d, temperature_K=T_wf, kmesh=[2000, 1, 1])
    sig_xx = float(r_wf["data"]["sigma_over_tau_SI"][0][0])
    kap_xx = float(r_wf["data"]["kappa_e_over_tau_SI"][0][0])
    L_num = kap_xx / (sig_xx * T_wf)
    # Note: k_B in J/K / e_SI = KB_EV_PER_K (since eV/K / 1e = J/(C*K) = V/K)
    L_0 = (math.pi ** 2 / 3.0) * (KB_EV_PER_K ** 2)
    assert L_num == pytest.approx(L_0, rel=0.05)

    # 4) transport_scan across temperatures & mus with tau_s=None
    r_scan = compute_property(
        "transport_scan",
        m_1d,
        mu_grid=[-0.5, 0.0, 0.5],
        temperatures_K=[100.0, 300.0],
        kmesh=[180, 1, 1],
    )
    assert r_scan["data"]["sigma_absolute"] is None
    assert r_scan["data"]["mobility_absolute"] is None
    assert set(r_scan["data"]["scan"].keys()) == {"T_100.0K", "T_300.0K"}
    assert len(r_scan["data"]["scan"]["T_300.0K"]) == 3
    json.dumps(r_scan)
