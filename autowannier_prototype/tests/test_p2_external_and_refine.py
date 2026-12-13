"""P2 tests for external backend adapters, AO-vs-Wannier cross-validation, target selection, error decomposition, and outer refinement."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aw_next.adapters.deeph import DeepHAdapter
from aw_next.analytical_models import make_1d_chain, make_haldane_2d, make_massive_dirac_2d, make_rashba_2d
from aw_next.backends.external import (
    _parse_postw90_outputs,
    _parse_wanniertools_outputs,
    cross_validate_ao_vs_wannier,
    detect_external_backends,
    export_model_hr,
    export_model_tb,
    prepare_hoptb_inputs,
    prepare_wannier90_inputs,
    prepare_wanniertools_inputs,
    prepare_z2pack_inputs,
    run_external_backend,
)
from aw_next.ir import AWError, SpinMode
from aw_next.model import WannierModel
from aw_next.operators import build_ao_spin_operators
from aw_next.pipeline import build_command
from aw_next.refine import (
    decompose_property_error,
    evaluate_property_aware_objective,
    refine_model_for_property,
    select_property_targets,
)
from aw_next.wannier.export import read_wannier_spn
from tests.fixtures import write_deeph_v0, write_deeph_v1


def test_detect_external_backends_live_and_injected():
    det = detect_external_backends(probe_versions=False)
    assert "backends" in det
    for name in ("wannier90", "postw90", "wannierberri", "wanniertools", "hoptb", "z2pack", "pythtb", "tbmodels", "ase"):
        assert name in det["backends"]
        entry = det["backends"][name]
        assert isinstance(entry["available"], bool)
        if not entry["available"]:
            assert entry["blocker"]

    # Simulated detection via injection (testing detection logic only, never computation outputs)
    det_inj = detect_external_backends(
        env={"AW_WANNIER90": "/opt/bin/wannier90.x"},
        which_fn=lambda x: "/opt/bin/wannier90.x" if "wannier90" in x else None,
        import_fn=lambda pkg: (_ for _ in ()).throw(ImportError(f"no {pkg}")),
        probe_versions=False,
    )
    assert det_inj["backends"]["wannier90"]["available"] is True
    assert det_inj["backends"]["wannier90"]["path"] == "/opt/bin/wannier90.x"
    assert det_inj["backends"]["wannierberri"]["available"] is False


def test_prepare_external_inputs_and_w90_roundtrip_parity(tmp_path: Path):
    # 1. Spinful Rashba model (has spin_R and r_R)
    m_rashba, _ = make_rashba_2d(alpha_R=0.5, t=1.0)
    w90_dir = tmp_path / "w90_rashba"
    man = prepare_wannier90_inputs(
        m_rashba,
        w90_dir,
        kmesh=[6, 6, 1],
        property_blocks=("berry", "shc", "kubo"),
    )
    win_txt = Path(man["files"]["win"]).read_text(encoding="utf-8")
    assert "spinors = .true." in win_txt
    assert "berry = .true." in win_txt
    assert "shc_alpha = 1" in win_txt
    assert "kubo_freq_max" in win_txt
    assert "fermi_energy" in win_txt
    assert Path(man["files"]["spn"]).is_file()

    # Verify .spn roundtrip parity
    _, nb, nk, s_rd = read_wannier_spn(man["files"]["spn"], return_spin_half=True)
    assert nb == m_rashba.num_wann
    assert nk == 36
    assert np.all(np.isfinite(s_rd))

    # Verify hr/tb reload eigenvalue parity (< 1e-10 eV) matching w90_bridge.jl contract
    m_hr = WannierModel.from_hr_dat(man["files"]["hr_dat"], lattice=m_rashba.lattice, fermi_energy_eV=m_rashba.fermi_energy_eV)
    m_tb = WannierModel.from_tb_dat(man["files"]["tb_dat"], fermi_energy_eV=m_rashba.fermi_energy_eV)
    from aw_next.interpolation import WannierInterpolator

    k_test = np.array([[0.12, 0.31, 0.0], [0.27, 0.19, 0.0]])
    e_ref = WannierInterpolator(m_rashba).solve_k(k_test, return_vectors=False)
    e_hr = WannierInterpolator(m_hr).solve_k(k_test, return_vectors=False)
    e_tb = WannierInterpolator(m_tb).solve_k(k_test, return_vectors=False)
    assert np.max(np.abs(e_ref - e_hr)) < 1e-10
    assert np.max(np.abs(e_ref - e_tb)) < 1e-10

    # 2. Model with missing r_R and fermi_energy_eV=None: MUST NOT zero-fill r_R or default Ef to 0.0
    m_no_ef, _ = make_1d_chain(fermi_energy_eV=None)
    m_no_ef.r_R = None
    m_no_ef.position_operator_mode = "missing"
    w90_no_ef = tmp_path / "w90_no_ef"
    man2 = prepare_wannier90_inputs(m_no_ef, w90_no_ef)
    win2 = Path(man2["files"]["win"]).read_text(encoding="utf-8")
    assert "fermi_energy =" not in win2
    assert "fermi_energy intentionally omitted" in win2
    m_tb2 = WannierModel.from_tb_dat(man2["files"]["tb_dat"])
    assert m_tb2.r_R is None
    assert m_tb2.position_operator_mode == "missing"

    # 3. WannierTools, HopTB.jl, Z2Pack input preparation
    wt_info = prepare_wanniertools_inputs(m_rashba, tmp_path / "wt")
    assert Path(wt_info["files"]["wt_in"]).is_file()
    assert "Hrfile = 'wannier90_hr.dat'" in Path(wt_info["files"]["wt_in"]).read_text(encoding="utf-8")

    htb_info = prepare_hoptb_inputs(m_rashba, tmp_path / "hoptb")
    assert Path(htb_info["files"]["jl_script"]).is_file()
    htb_txt = Path(htb_info["files"]["jl_script"]).read_text(encoding="utf-8")
    assert "HopTB.Interface.createmodelwannier" in htb_txt
    assert "HopTB.Hall.getahc" in htb_txt

    # Verify WannierTools parser reads both sigma_ahc.txt (wt.x 2.2.x) and sigma_ahc.dat
    wt_txt_dir = tmp_path / "wt_parse_txt"
    wt_txt_dir.mkdir()
    (wt_txt_dir / "sigma_ahc.txt").write_text("# E sigma_xy sigma_yz sigma_zx\n0.0 193.7029 0.0 0.0\n", encoding="utf-8")
    parsed_wt = _parse_wanniertools_outputs(wt_txt_dir)
    assert parsed_wt["ahc_file"] == "sigma_ahc.txt"
    assert abs(parsed_wt["ahc_table"][0][1] - 193.7029) < 1e-6

    z2_info = prepare_z2pack_inputs(m_rashba, tmp_path / "z2pack")
    assert Path(z2_info["files"]["py_script"]).is_file()
    assert "z2pack.surface.run" in Path(z2_info["files"]["py_script"]).read_text(encoding="utf-8")


def test_run_external_backend_honest_unsupported_when_missing(tmp_path: Path):
    m_hal, _ = make_haldane_2d()
    for bname in ("wannier90", "postw90", "wannierberri", "wanniertools", "hoptb", "z2pack"):
        out_b = tmp_path / bname
        res = run_external_backend(
            bname,
            m_hal,
            out_dir=out_b,
            env={},
            which_fn=lambda _: None,
            import_fn=lambda pkg: (_ for _ in ()).throw(ImportError(f"missing {pkg}")),
        )
        assert res["available"] is False
        assert res["data"] is None
        assert res["status"]["execution"] == "unsupported"
        assert res["status"]["reference_validation"] == "unsupported"
        assert any("blocker:" in n for n in res["status"]["notes"])
        assert res["prepared"] is not None
        assert all(Path(p).is_file() for p in res["prepared"]["files"].values())


def test_cross_validate_ao_vs_wannier_pass_and_fail(tmp_path: Path):
    d_v0 = write_deeph_v0(tmp_path / "v0")
    ir = DeepHAdapter.load(d_v0)
    ao_model = WannierModel.from_tight_binding_ir(ir)

    out_w = tmp_path / "w_out"
    rc, _ = build_command(
        d_v0,
        out_w,
        cli_overrides={"target_window_relative_eV": [-8.0, -1.0], "kmesh": [6, 6, 1], "tolerance_meV": 10.0},
    )
    assert rc == 0
    w_model = WannierModel.from_wannier_dir(out_w)

    cv = cross_validate_ao_vs_wannier(
        ao_model,
        w_model,
        properties=("bands", "band_edges_and_gaps", "dos", "berry_curvature_grid"),
        kmesh=[6, 6, 1],
        window_eV=(float(ao_model.fermi_energy_eV) - 8.0, float(ao_model.fermi_energy_eV) - 1.0),
    )
    assert cv["properties"]["bands"]["passed"] is True
    assert cv["properties"]["bands"]["band_rms_meV"] <= 5.0
    assert cv["properties"]["dos"]["passed"] is True
    assert cv["properties"]["berry_curvature_grid"]["status"]["operator_quality"] == "missing_operators"

    # Perturbed Wannier model should fail reference validation
    w_bad = WannierModel(
        num_wann=w_model.num_wann,
        lattice=w_model.lattice,
        rlat=w_model.rlat,
        R=w_model.R,
        deg=w_model.deg,
        H_R=w_model.H_R + 0.5 * np.eye(w_model.num_wann)[None, :, :] * (
            (w_model.R[:, 0] == 0) & (w_model.R[:, 1] == 0) & (w_model.R[:, 2] == 0)
        )[:, None, None],
        fermi_energy_eV=w_model.fermi_energy_eV,
        dimension=w_model.dimension,
        periodic_axes=w_model.periodic_axes,
    )
    cv_bad = cross_validate_ao_vs_wannier(ao_model, w_bad, properties=("bands",), kmesh=[6, 6, 1])
    assert cv_bad["overall_passed"] is False
    assert cv_bad["status"]["reference_validation"] == "failed"


def test_select_property_targets_all_modes_and_missing_ef():
    m_dirac, _ = make_massive_dirac_2d(v_F=3.0, delta=0.5)
    for prop in (
        "bands",
        "effective_mass",
        "dos",
        "boltzmann_crta",
        "ahc",
        "chern",
        "z2",
        "spin_hall",
        "linear_optics",
        "shift_current",
        "flat_band",
        "quantum_metric",
        "general",
    ):
        spec = select_property_targets(m_dirac, prop)
        assert spec.energy_window_eV is not None
        assert spec.energy_window_eV[0] < spec.energy_window_eV[1]
        assert len(spec.recommended_kmesh) == 3

    spec_tr = select_property_targets(m_dirac, "boltzmann_crta", temperature_K=300.0)
    assert spec_tr.evaluation_weighting == "windows"
    assert len(spec_tr.energy_weights) == 3
    assert spec_tr.emphasized_k_regions[0]["label"] == "fermi_thermal_window"

    spec_em = select_property_targets(m_dirac, "effective_mass")
    assert spec_em.emphasized_k_regions[0]["label"] == "vbm_cbm_vicinity"

    spec_shc = select_property_targets(m_dirac, "spin_hall")
    assert "spin_R" in spec_shc.required_operators and "r_R" in spec_shc.required_operators

    # Missing Ef must raise AWError on Fermi-dependent properties (never silently default to 0.0)
    m_no_ef, _ = make_1d_chain(fermi_energy_eV=None)
    with pytest.raises(AWError):
        select_property_targets(m_no_ef, "boltzmann_crta")


def test_decompose_property_error_channels():
    # 1. Clean identical models on smooth grid -> dominant_error_source == "none"
    m_ref, _ = make_massive_dirac_2d(v_F=2.0, delta=0.8)
    dec_clean = decompose_property_error(
        m_ref,
        m_ref,
        "bands",
        coarse_kmesh=[6, 6, 1],
        fine_kmesh=[10, 10, 1],
    )
    assert dec_clean["dominant_error_source"] == "none"

    # 2. Modeling error: perturb H_R on Wannier model
    H_pert = m_ref.H_R.copy()
    H_pert[0] += 0.15 * np.diag([1.0, -1.0])
    m_mod_err = WannierModel.from_analytical(
        name="pert",
        lattice_cols=m_ref.lattice,
        R=m_ref.R,
        H_R=H_pert,
        r_R=m_ref.r_R,
        fermi_energy_eV=m_ref.fermi_energy_eV,
    )
    dec_mod = decompose_property_error(m_ref, m_mod_err, "bands", coarse_kmesh=[6, 6, 1], fine_kmesh=[10, 10, 1])
    assert dec_mod["dominant_error_source"] == "modeling"
    assert dec_mod["modeling_error"]["band_rms_meV"] > 50.0

    # 3. Operator error: missing r_R on AHC
    m_no_r = WannierModel.from_analytical(
        name="no_r",
        lattice_cols=m_ref.lattice,
        R=m_ref.R,
        H_R=m_ref.H_R,
        r_R=None,
        fermi_energy_eV=m_ref.fermi_energy_eV,
        position_operator_mode="missing",
    )
    dec_op = decompose_property_error(m_ref, m_no_r, "ahc", coarse_kmesh=[6, 6, 1], fine_kmesh=[10, 10, 1])
    assert dec_op["dominant_error_source"] == "operator"
    assert any("missing position operator" in x for x in dec_op["operator_error"]["issues"])

    # 4. Integration error: coarse [2, 2, 1] vs fine [20, 20, 1] on dispersive DOS
    m_chain, _ = make_1d_chain(t=-1.5, fermi_energy_eV=0.0)
    dec_int = decompose_property_error(m_chain, m_chain, "dos", coarse_kmesh=[2, 1, 1], fine_kmesh=[40, 1, 1])
    assert dec_int["dominant_error_source"] == "integration"


def test_evaluate_property_aware_objective_gauge_invariance():
    m_ref, _ = make_massive_dirac_2d(v_F=2.5, delta=0.6)
    spec = select_property_targets(m_ref, "effective_mass")
    obj1 = evaluate_property_aware_objective(m_ref, m_ref, spec)
    assert obj1["band_rms_meV"] < 1e-9
    assert obj1["velocity_projection_err"] < 1e-9
    assert obj1["property_residual"] < 1e-9

    # Global unitary basis rotation V: H_R -> V^H H_R V leaves objective strictly invariant
    rng = np.random.default_rng(7)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, _ = np.linalg.qr(A)
    H_rot = np.einsum("ia,rij,jb->rab", Q.conj(), m_ref.H_R, Q)
    r_rot = np.einsum("ia,rkij,jb->rkab", Q.conj(), m_ref.r_R, Q)
    m_rot = WannierModel.from_analytical(
        name="rot",
        lattice_cols=m_ref.lattice,
        R=m_ref.R,
        H_R=H_rot,
        r_R=r_rot,
        fermi_energy_eV=m_ref.fermi_energy_eV,
        position_operator_mode="tight_binding_diagonal_or_tb_only",
    )
    obj2 = evaluate_property_aware_objective(m_ref, m_rot, spec)
    assert abs(obj2["total_objective"] - obj1["total_objective"]) < 1e-8


def test_refine_model_for_property_end_to_end(tmp_path: Path):
    # DeepH v1 with exact position_matrix.h5
    d_v1 = write_deeph_v1(tmp_path / "v1", include_position_matrix=True)
    out_ref = tmp_path / "ref_out"
    res = refine_model_for_property(
        d_v1,
        "boltzmann_crta",
        out_dir=out_ref,
        base_kmesh=[4, 4, 1],
        auto_refine=True,
        max_rounds=2,
        subspace_opt_iters=40,
    )
    assert res.best_model.num_wann >= 2
    assert len(res.candidate_ranking) >= 1
    assert len(res.error_history) >= 1
    assert (out_ref / "refine_report.json").is_file()
    assert (out_ref / "candidate_ranking.csv").is_file()
    assert (out_ref / "wannier90_hr.dat").is_file()
    assert (out_ref / "wannier90_tb.dat").is_file()
    rep = json.loads((out_ref / "refine_report.json").read_text(encoding="utf-8"))
    assert rep["target_spec"]["canonical_property"] == "boltzmann_crta"


def test_external_parsers_and_w90_bridge_format_parity(tmp_path: Path):
    # Verify postw90 and WannierTools file parsers on real formatted files
    pw_dir = tmp_path / "pw"
    pw_dir.mkdir()
    (pw_dir / "wannier90.wpout").write_text("  AHC (S/cm):   1.250000  -2.500000   154.321000\n", encoding="utf-8")
    (pw_dir / "wannier90-ahc-fermi.dat").write_text("# Ef  ahc_x ahc_y ahc_z\n0.0  1.25  -2.50  154.321\n", encoding="utf-8")
    pw_parsed = _parse_postw90_outputs(pw_dir, "wannier90")
    assert pw_parsed["ahc_S_per_cm"] == pytest.approx([1.25, -2.5, 154.321])
    assert len(pw_parsed["ahc_fermi_table"]) == 1

    wt_dir = tmp_path / "wt"
    wt_dir.mkdir()
    (wt_dir / "WT.out").write_text("Z2 index: 1 ; 0 0 1\n", encoding="utf-8")
    (wt_dir / "sigma_ahc.dat").write_text("# Ef sigma_xy\n0.1 210.5\n", encoding="utf-8")
    wt_parsed = _parse_wanniertools_outputs(wt_dir)
    assert wt_parsed["z2_3d"] == [1, 0, 0, 1]
    assert wt_parsed["ahc_table"] == [[0.1, 210.5]]

    # Verify w90_bridge.jl lattice/spinor/Pauli parity
    m_rashba, _ = make_rashba_2d(alpha_R=0.4, t=1.0)
    # Use non-symmetric lattice to ensure row vs col orientation matches A_rows = A_col.T
    m_rashba.lattice = np.array([[3.0, 0.5, 0.0], [0.0, 3.2, 0.0], [0.0, 0.0, 20.0]], dtype=np.float64)
    m_rashba.rlat = 2.0 * np.pi * np.linalg.inv(m_rashba.lattice).T
    man = prepare_wannier90_inputs(m_rashba, tmp_path / "w90_lat", kmesh=[4, 4, 1])
    win_lines = Path(man["files"]["win"]).read_text(encoding="utf-8").splitlines()
    idx_uc = win_lines.index("begin unit_cell_cart")
    rows_read = np.array([[float(x) for x in win_lines[idx_uc + 2 + r].split()] for r in range(3)])
    assert np.allclose(rows_read, m_rashba.lattice.T, atol=1e-10)
    # .spn stores Pauli sigma = 2*S, and read_wannier_spn(..., return_spin_half=True) recovers S
    _, _, _, spn_half = read_wannier_spn(man["files"]["spn"], return_spin_half=True)
    _, _, _, spn_pauli = read_wannier_spn(man["files"]["spn"], return_spin_half=False)
    assert np.allclose(spn_pauli, 2.0 * spn_half, atol=1e-10)


def test_cross_validate_spinful_soc_and_p2_properties(tmp_path: Path):
    d_soc = write_deeph_v0(tmp_path / "soc", noncollinear_soc=True)
    ir_soc = DeepHAdapter.load(d_soc)
    spin_ops, _, _ = build_ao_spin_operators(ir_soc, spin_mode=SpinMode.NONCOLLINEAR)
    ir_soc.spin_R = spin_ops
    ao_soc = WannierModel.from_tight_binding_ir(ir_soc, spin_mode=SpinMode.NONCOLLINEAR)

    res = refine_model_for_property(
        ir_soc,
        "spin_hall",
        out_dir=tmp_path / "ref_soc",
        base_kmesh=[6, 6, 1],
        auto_refine=True,
        max_rounds=2,
        subspace_opt_iters=50,
    )
    w_soc = res.best_model
    assert w_soc.spin_R is not None
    assert (tmp_path / "ref_soc" / "wannier90.spn").is_file()

    cv = cross_validate_ao_vs_wannier(
        ao_soc,
        w_soc,
        properties=("bands", "spin_magnetic_moment", "flat_band_analysis", "quantum_metric_qgt"),
        kmesh=[6, 6, 1],
        window_eV=res.target_spec.energy_window_eV,
    )
    assert cv["properties"]["bands"]["passed"] is True
    assert cv["properties"]["spin_magnetic_moment"]["passed"] is True
    assert cv["properties"]["quantum_metric_qgt"]["status"]["execution"] == "computed"


def test_cross_validate_p2_optics_and_qgt():
    # Massive Dirac (with centrosymmetry broken by small diagonal shift or Rashba for shift_current)
    m_dirac, _ = make_massive_dirac_2d(v_F=2.5, delta=0.6)
    cv = cross_validate_ao_vs_wannier(
        m_dirac,
        m_dirac,
        properties=("linear_optics", "shift_current", "quantum_metric_qgt", "flat_band_analysis"),
        kmesh=[6, 6, 1],
    )
    assert cv["overall_passed"] is True
    for pname in ("linear_optics", "shift_current", "quantum_metric_qgt", "flat_band_analysis"):
        assert cv["properties"][pname]["passed"] is True
        assert cv["properties"][pname]["status"]["execution"] == "computed"
        assert cv["properties"][pname]["status"]["reference_validation"] == "reference_validated"

    # Also verify refine_model_for_property works cleanly with linear_optics target
    m_rashba, _ = make_rashba_2d(alpha_R=0.4, t=1.0)
    spec_opt = select_property_targets(m_rashba, "linear_optics")
    assert spec_opt.canonical_property == "linear_optics"
    dec_opt = decompose_property_error(m_dirac, m_dirac, "linear_optics", coarse_kmesh=[6, 6, 1], fine_kmesh=[10, 10, 1])
    assert dec_opt["modeling_error"]["observable_abs_diff"] < 1e-10


def test_cross_validate_electronic_and_transport_full_categories():
    from aw_next.properties import get_default_registry

    reg = get_default_registry()
    m_dirac, _ = make_massive_dirac_2d(v_F=2.5, delta=0.6)
    elec_props = reg.list_properties("electronic")
    trans_props = reg.list_properties("transport")
    cv = cross_validate_ao_vs_wannier(
        m_dirac,
        m_dirac,
        properties=[*elec_props, *trans_props],
        kmesh=[6, 6, 1],
    )
    assert cv["overall_passed"] is True
    assert cv["properties"]["vhs_lifshitz"]["status"]["execution"] == "computed"
    assert cv["properties"]["transport_scan"]["status"]["execution"] == "computed"
    assert cv["properties"]["band_unfolding"]["status"]["execution"] == "unsupported"
    assert cv["properties"]["band_unfolding"]["passed"] is None

