"""P1 Level 2 material validation tests on tests/MoTe2/preprocessed and tests/MoTe2_soc/preprocessed."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aw_next.adapters.deeph import DeepHAdapter, detect_spin_mode
from aw_next.constants import HARTREE_TO_EV
from aw_next.interpolation import WannierInterpolator, generate_trims
from aw_next.ir import SpinMode
from aw_next.metrics import run_physics_check
from aw_next.model import WannierModel
from aw_next.operators import build_ao_spin_operators
from aw_next.pipeline import build_command
from aw_next.properties import compute_property

REPO_ROOT = Path(__file__).resolve().parents[2]
MOTE2_DIR = REPO_ROOT / "tests" / "MoTe2" / "preprocessed"
MOTE2_SOC_DIR = REPO_ROOT / "tests" / "MoTe2_soc" / "preprocessed"


def _parse_openmx_band(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    n_seg = int(lines[2].strip())
    idx = 3 + n_seg
    ks: list[list[float]] = []
    es: list[list[float]] = []
    while idx < len(lines):
        s = lines[idx].strip()
        if not s:
            idx += 1
            continue
        hdr = s.split()
        idx += 1
        ks.append([float(hdr[1]), float(hdr[2]), float(hdr[3])])
        es.append([float(x) * HARTREE_TO_EV for x in lines[idx].split()])
        idx += 1
    return np.asarray(ks, dtype=np.float64), np.asarray(es, dtype=np.float64)


def test_p1_mote2_spinless_ao_and_wannier_dual_validation(tmp_path: Path):
    if not MOTE2_DIR.is_dir():
        pytest.skip("tests/MoTe2/preprocessed not present")

    # 1) Exact non-orthogonal AO WannierModel from DeepH v0
    ir = DeepHAdapter.load(MOTE2_DIR)
    m_ao = WannierModel.from_tight_binding_ir(ir)
    assert m_ao.dimension == 2
    assert m_ao.periodic_axes == (True, True, False)
    assert m_ao.spin_mode == SpinMode.SPINLESS
    assert m_ao.r_R is None
    assert m_ao.spin_R is None

    # Band RMS vs openmx.Band <= 5 meV
    k_band, e_omx = _parse_openmx_band(MOTE2_DIR / "openmx.Band")
    res_b = compute_property("bands", m_ao, k_fracs=k_band)
    e_ao = np.asarray(res_b["data"]["energies_eV"])
    ao_rms_mev = float(np.sqrt(np.mean((e_ao - e_omx) ** 2)) * 1000.0)
    assert ao_rms_mev <= 5.0
    assert ao_rms_mev < 0.05

    # Semiconducting direct gap ~ 1.1416 eV & signed effective mass
    res_gap = compute_property("band_edges_and_gaps", m_ao, kmesh=[12, 12, 1])
    assert res_gap["data"]["electronic_phase"] == "insulator_or_semiconductor"
    assert res_gap["data"]["is_direct"] is True
    assert res_gap["data"]["direct_gap_eV"] == pytest.approx(1.1416, abs=0.010)

    res_em = compute_property("effective_mass", m_ao, kmesh=[12, 12, 1])
    assert res_em["data"]["m_e_over_m0"][0] > 0.0
    assert res_em["data"]["m_h_over_m0"][0] < 0.0
    assert res_em["data"]["m_e_over_m0"][0] == pytest.approx(0.623, rel=0.05)
    assert res_em["data"]["m_h_over_m0"][0] == pytest.approx(-0.723, rel=0.05)

    # Non-orthogonal Mulliken vs Lowdin PDOS sum-to-DOS conservation
    for conv in ("mulliken", "lowdin"):
        pdos = compute_property("pdos_fat_bands", m_ao, convention=conv, kmesh=[9, 9, 1], k_fracs=k_band[:15])
        assert pdos["data"]["weight_sum_min"] == pytest.approx(1.0, abs=1e-10)
        assert pdos["data"]["weight_sum_max"] == pytest.approx(1.0, abs=1e-10)
        dos_sum = sum(np.asarray(v) for v in pdos["data"]["pdos_per_cell"].values())
        assert np.allclose(dos_sum, pdos["data"]["total_dos_per_cell"], atol=1e-10)

    # CRTA transport (n-doped mu = Ef + 0.75 eV, tau_s=None -> no fabricated mobility)
    res_tr = compute_property("boltzmann_crta", m_ao, mu_grid=[m_ao.fermi_energy_eV + 0.75], kmesh=[18, 18, 1], temperature_K=300.0)
    assert res_tr["data"]["normalization_scope"] == "2D_sheet"
    assert res_tr["data"]["sigma_absolute"] is None
    assert res_tr["data"]["mobility_absolute"] is None
    assert res_tr["data"]["sigma_over_tau_SI"][0][0] > 0.0

    # Honest missing_operators status when .pao / r_R and spin_R are absent locally
    res_bc = compute_property("berry_curvature_grid", m_ao, kmesh=[9, 9, 1])
    assert res_bc["status"]["operator_quality"] == "missing_operators"
    res_sp = compute_property("spin_bands_and_dos", m_ao, k_fracs=k_band[:10], kmesh=[6, 6, 1])
    assert res_sp["status"]["operator_quality"] == "missing_operators"

    # 2) Build 11-band Wannier model (12x12x1, window:-2,2) and dual-check AO vs Wannier
    out_dir = tmp_path / "mote2_w12"
    rc, rep = build_command(
        MOTE2_DIR,
        out_dir,
        cli_overrides={"kmesh": [12, 12, 1], "target_window_relative_eV": [-2.0, 2.0]},
    )
    assert rc == 0
    assert rep["num_wann"] == 11
    assert rep["metrics"]["target_rms_meV"] <= 5.0
    assert rep["position_operator_quality"] == "finite_diff_fallback"

    m_w = WannierModel.from_wannier_dir(out_dir)
    assert m_w.position_operator_mode == "finite_diff_fallback"
    res_bw = compute_property("bands", m_w, k_fracs=k_band)
    e_w = np.asarray(res_bw["data"]["energies_eV"])
    # Compare Wannier bands against openmx.Band inside target window [Ef-2, Ef+2]
    ef = float(m_ao.fermi_energy_eV)
    win_diffs = []
    for ik in range(len(k_band)):
        in_win = [val for val in e_omx[ik] if ef - 2.0 <= val <= ef + 2.0]
        for v_ref in in_win:
            win_diffs.append(float(np.min(np.abs(e_w[ik] - v_ref))))
    wann_rms_mev = float(np.sqrt(np.mean(np.square(win_diffs))) * 1000.0)
    assert wann_rms_mev <= 5.0

    # Dual gap & effective mass parity between AO and Wannier
    w_gap = compute_property("band_edges_and_gaps", m_w, kmesh=[12, 12, 1])
    assert abs(w_gap["data"]["direct_gap_eV"] - res_gap["data"]["direct_gap_eV"]) <= 0.005
    w_em = compute_property("effective_mass", m_w, kmesh=[12, 12, 1])
    assert w_em["data"]["m_e_over_m0"][0] == pytest.approx(res_em["data"]["m_e_over_m0"][0], rel=0.05)
    assert w_em["data"]["m_h_over_m0"][0] == pytest.approx(res_em["data"]["m_h_over_m0"][0], rel=0.05)

    # Honest approximate status in physics_check (finite_diff_fallback -> never claims 'computed')
    chk = run_physics_check(out_dir, kgrid=18)
    assert chk["electronic_phase"] == "insulator_or_semiconductor"
    assert chk["berry_2d"]["status"]["operator_quality"] == "approximate"
    assert chk["summary_status"]["operator_quality"] == "approximate"
    json.dumps(chk)


def test_p1_mote2_soc_spinful_trs_spin_texture_z2_and_shc():
    if not MOTE2_SOC_DIR.is_dir():
        pytest.skip("tests/MoTe2_soc/preprocessed not present")

    ir_soc = DeepHAdapter.load(MOTE2_SOC_DIR)
    smode, coupling, trs_err = detect_spin_mode(ir_soc)
    assert smode == SpinMode.NONCOLLINEAR
    assert coupling > 0.1
    assert trs_err < 1e-4

    spin_ops, sp_mode, _ = build_ao_spin_operators(ir_soc, spin_mode=smode)
    assert spin_ops is not None
    assert sp_mode == "exact_ao_projected"
    ir_soc.spin_R = spin_ops
    m_soc = WannierModel.from_tight_binding_ir(ir_soc, spin_mode=smode)
    assert m_soc.dimension == 2
    assert m_soc.spin_operator_mode == "exact_ao_projected"
    assert m_soc.r_R is None  # .pao files absent locally

    # 1) Band RMS vs openmx.Band <= 5 meV
    k_band, e_omx = _parse_openmx_band(MOTE2_SOC_DIR / "openmx.Band")
    res_b = compute_property("bands", m_soc, k_fracs=k_band)
    e_ao = np.asarray(res_b["data"]["energies_eV"])
    rms_mev = float(np.sqrt(np.mean((e_ao - e_omx) ** 2)) * 1000.0)
    assert rms_mev <= 5.0
    assert rms_mev < 0.05

    # 2) TRS & TRIM Kramers degeneracy + SOC gap ~ 0.9107 eV
    interp = WannierInterpolator(m_soc)
    trs_info = interp.check_trs(n_samples=16, tol_eV=1e-4)
    assert trs_info["trs_ok"] is True
    Et = interp.solve_k(generate_trims(m_soc.periodic_axes), return_vectors=False)
    assert float(np.max(np.abs(Et[:, 1::2] - Et[:, 0::2]))) < 1e-4

    res_gap = compute_property("band_edges_and_gaps", m_soc, kmesh=[9, 9, 1])
    assert res_gap["data"]["is_direct"] is True
    assert res_gap["data"]["direct_gap_eV"] == pytest.approx(0.9107, abs=0.015)

    # 3) Spin-projected bands/DOS and valley-contrasting Sz texture at K vs -K
    res_sd = compute_property("spin_bands_and_dos", m_soc, k_fracs=k_band[:15], kmesh=[6, 6, 1])
    assert res_sd["status"]["operator_quality"] == "computed"
    dos_tot = np.asarray(res_sd["data"]["dos_total_states_per_eV_cell"])
    dos_up = np.asarray(res_sd["data"]["dos_up_z_states_per_eV_cell"])
    dos_dn = np.asarray(res_sd["data"]["dos_dn_z_states_per_eV_cell"])
    assert np.allclose(dos_up + dos_dn, dos_tot, atol=1e-10)

    k_valley = np.array([[1.0 / 3.0, 1.0 / 3.0, 0.0], [-1.0 / 3.0, -1.0 / 3.0, 0.0]])
    res_tex = compute_property("spin_texture", m_soc, k_fracs=k_valley, band_indices=[44, 45])
    sz_k = np.asarray(res_tex["data"]["spin_vectors_hbar_half"])[:, :, 2]  # (2, 2)
    # TRS forces S_z(-K) == -S_z(K) for spin-split top valence pair at K/K'
    assert np.allclose(sz_k[0], -sz_k[1], atol=1e-4)
    assert np.max(np.abs(sz_k[0])) > 0.2

    # 4) Z2 = 0 (2H-MoTe2 trivial SOC semiconductor), honest missing_operators Berry curvature, and SHC execution
    res_z2 = compute_property("z2", m_soc, n_occ=46, n_k_loop=12, n_k_half=13)
    assert res_z2["data"]["trs_ok"] is True
    assert res_z2["data"]["z2"] == 0

    res_bc = compute_property("berry_curvature_grid", m_soc, kmesh=[6, 6, 1], n_occ=46)
    assert res_bc["status"]["operator_quality"] == "missing_operators"

    res_shc = compute_property("spin_berry_and_shc", m_soc, kmesh=[6, 6, 1], check_convergence=False)
    assert res_shc["status"]["execution"] == "computed"
    assert res_shc["status"]["operator_quality"] == "computed"
    assert np.isfinite(res_shc["data"]["shc"])
    json.dumps(res_shc)
