"""P2 tests for external backend adapters, AO-vs-Wannier cross-validation, target selection, error decomposition, and outer refinement."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from physics.adapters.deeph import DeepHAdapter
from physics.analytical_models import make_1d_chain, make_haldane_2d, make_massive_dirac_2d, make_rashba_2d
from physics.backends.external import (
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
from physics.ir import AWError, SpinMode
from physics.model import WannierModel
from physics.operators import build_ao_spin_operators
from physics.error_analysis import (
    decompose_property_error,
    evaluate_property_aware_objective,
    select_property_targets,
)
from physics.wannier_io import read_wannier_spn
from tests.physics.fixtures import lowdin_wannier_model_from_ir, write_deeph_v0, write_deeph_v1, write_wannier_dir_from_model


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
    from physics.interpolation import WannierInterpolator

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
    m_orth = lowdin_wannier_model_from_ir(ir, kmesh=(6, 6, 1), position_operator_mode="missing")
    write_wannier_dir_from_model(m_orth, out_w, position_operator_quality="missing", kmesh=[6, 6, 1])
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

    out_soc = tmp_path / "ref_soc"
    w_soc = lowdin_wannier_model_from_ir(ir_soc, kmesh=(6, 6, 1), spin_mode=SpinMode.NONCOLLINEAR)
    write_wannier_dir_from_model(w_soc, out_soc, kmesh=[6, 6, 1])
    assert w_soc.spin_R is not None
    assert (out_soc / "wannier90.spn").is_file()

    spec_soc = select_property_targets(ao_soc, "spin_hall")
    cv = cross_validate_ao_vs_wannier(
        ao_soc,
        w_soc,
        properties=("bands", "spin_magnetic_moment", "flat_band_analysis", "quantum_metric_qgt"),
        kmesh=[6, 6, 1],
        window_eV=spec_soc.energy_window_eV,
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

    # Also verify select_property_targets and decompose_property_error work cleanly with linear_optics target
    m_rashba, _ = make_rashba_2d(alpha_R=0.4, t=1.0)
    spec_opt = select_property_targets(m_rashba, "linear_optics")
    assert spec_opt.canonical_property == "linear_optics"
    dec_opt = decompose_property_error(m_dirac, m_dirac, "linear_optics", coarse_kmesh=[6, 6, 1], fine_kmesh=[10, 10, 1])
    assert dec_opt["modeling_error"]["observable_abs_diff"] < 1e-10


def test_cross_validate_electronic_and_transport_full_categories():
    from physics.properties import get_default_registry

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



def test_property_backend_preference_and_per_property_dispatch_plan(tmp_path: Path):
    from physics.backends.external import (
        PROPERTY_BACKEND_PREFERENCE,
        plan_property_backend_dispatch,
    )

    for key in ("bands", "dos", "boltzmann_crta", "ahc", "z2", "effective_mass", "quantum_metric_qgt", "flat_band_analysis"):
        assert key in PROPERTY_BACKEND_PREFERENCE
        assert PROPERTY_BACKEND_PREFERENCE[key][-1] == "native"
    assert PROPERTY_BACKEND_PREFERENCE["bands"][0] == "wanniertools"
    assert PROPERTY_BACKEND_PREFERENCE["dos"][:2] == ("postw90", "wanniertools")

    # Build a 2D Wannier directory without .chk and one WITH wannier90/aw.{chk,eig,win}
    d_v0 = write_deeph_v0(tmp_path / "v0_disp")
    ir = DeepHAdapter.load(d_v0)
    m_base = lowdin_wannier_model_from_ir(ir, kmesh=(6, 6, 1))
    w_no_chk = write_wannier_dir_from_model(m_base, tmp_path / "w_no_chk", kmesh=[6, 6, 1])
    w_with_chk = write_wannier_dir_from_model(m_base, tmp_path / "w_with_chk", kmesh=[6, 6, 1])
    w90_sub = w_with_chk / "wannier90"
    w90_sub.mkdir()
    for ext in ("chk", "eig", "win"):
        (w90_sub / f"aw.{ext}").write_text("placeholder\n", encoding="utf-8")

    det_both = {
        "backends": {
            "wanniertools": {"available": True, "path": "/opt/wt.x", "blocker": None},
            "postw90": {"available": True, "path": "/opt/postw90.x", "blocker": None},
            "wannierberri": {"available": False, "path": None, "blocker": "not installed"},
            "hoptb": {"available": False, "path": None, "blocker": "not installed"},
            "z2pack": {"available": False, "path": None, "blocker": "not installed"},
        },
        "summary": {"total": 5, "available_count": 2, "blocked_count": 3},
    }

    # With .chk present: bands -> wanniertools, dos/boltzmann_crta -> postw90, effective_mass -> native
    m_chk = WannierModel.from_wannier_dir(w_with_chk)
    plan_chk = plan_property_backend_dispatch(["bands", "dos", "boltzmann_crta", "effective_mass"], m_chk, det=det_both)
    assert plan_chk["bands"]["selected_backend"] == "wanniertools"
    assert plan_chk["bands"]["native_skipped"] is True
    assert plan_chk["dos"]["selected_backend"] == "postw90"
    assert plan_chk["dos"]["native_skipped"] is True
    assert plan_chk["boltzmann_crta"]["selected_backend"] == "postw90"
    assert plan_chk["effective_mass"]["selected_backend"] == "native"
    assert plan_chk["effective_mass"]["native_skipped"] is False

    # Without .chk (like TBG3676_6x6 with hr.dat only): postw90 ineligible -> dos cleanly routes to wanniertools
    m_nochk = WannierModel.from_wannier_dir(w_no_chk)
    plan_nochk = plan_property_backend_dispatch(["bands", "dos"], m_nochk, det=det_both)
    assert plan_nochk["bands"]["selected_backend"] == "wanniertools"
    assert plan_nochk["dos"]["selected_backend"] == "wanniertools"
    assert plan_nochk["dos"]["native_skipped"] is True
    checked_dos = {c["backend"]: c for c in plan_nochk["dos"]["candidates_checked"]}
    assert checked_dos["postw90"]["eligible"] is False
    assert ".chk" in checked_dos["postw90"]["reason"]
    assert checked_dos["wanniertools"]["eligible"] is True


def test_wanniertools_dos_input_and_output_parser(tmp_path: Path):
    m_dirac, _ = make_massive_dirac_2d(v_F=2.0, delta=0.5)
    wt_both = prepare_wanniertools_inputs(m_dirac, tmp_path / "wt_both", kmesh=[10, 10, 1], properties=["bands", "dos"])
    wt_txt = Path(wt_both["files"]["wt_in"]).read_text(encoding="utf-8")
    assert "BulkBand_calc = T" in wt_txt
    assert "Dos_calc = T" in wt_txt
    assert "OmegaMin =" in wt_txt
    assert "OmegaMax =" in wt_txt
    assert "OmegaNum = 401" in wt_txt
    assert "Fermi_broadening =" in wt_txt
    assert wt_both["active_flags"]["BulkBand_calc"] is True
    assert wt_both["active_flags"]["Dos_calc"] is True

    wt_dos_only = prepare_wanniertools_inputs(m_dirac, tmp_path / "wt_dos_only", kmesh=[8, 8, 1], properties=["dos"])
    wt_dos_txt = Path(wt_dos_only["files"]["wt_in"]).read_text(encoding="utf-8")
    assert "BulkBand_calc = F" in wt_dos_txt
    assert "Dos_calc = T" in wt_dos_txt

    # Parse synthetic bulkek.dat, bulkek.gnu, and 9-broadening dos.dat
    p_dir = tmp_path / "wt_parse"
    p_dir.mkdir()
    (p_dir / "bulkek.dat").write_text(
        "# klen E\n0.0 -1.0\n0.5 -0.5\n1.0 -0.2\n\n0.0 1.0\n0.5 0.5\n1.0 0.2\n",
        encoding="utf-8",
    )
    (p_dir / "bulkek.gnu").write_text('set xtics ("G  " 0.00000,"M  " 0.50000,"K  " 1.00000)\n', encoding="utf-8")
    (p_dir / "dos.dat").write_text(
        "# Density of state of bulk system\n"
        "# E(eV) DOS(E) (1/eV)\n"
        "#Broadening \\eta (meV):   1.00   2.00   4.00   8.00  10.00  20.00  40.00  80.00 100.00\n"
        "-1.000000 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0\n"
        " 0.000000 0.0 0.0 0.0 0.0 2.0 0.0 0.0 0.0 0.0\n"
        " 1.000000 0.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 0.0\n",
        encoding="utf-8",
    )
    parsed = _parse_wanniertools_outputs(p_dir, fermi_energy_eV=2.0)
    assert parsed["bulk_bands_present"] is True
    assert parsed["bulk_n_bands"] == 2
    assert parsed["bulk_n_kpoints"] == 3
    assert parsed["bulk_tick_labels"] == ["G", "M", "K"]
    assert np.allclose(parsed["bulk_energies_eV"][0], [1.0, 3.0])
    assert parsed["dos_present"] is True
    assert np.allclose(parsed["dos_energies_eV"], [1.0, 2.0, 3.0])
    assert np.allclose(parsed["dos_states_per_eV_per_cell"], [1.0, 2.0, 1.0])
    assert abs(parsed["dos_broadening_eV"] - 0.010) < 1e-9
    assert abs(parsed["dos_integral_states"] - 3.0) < 1e-9


def test_auto_dispatch_skips_native_and_supports_multi_backend_and_fallback(tmp_path: Path, monkeypatch):
    import physics.backends.external as ext_mod
    from physics.properties.registry import PropertyRegistry
    from physics.property_runner import property_command
    from physics.status import PropertyStatus

    d_v0 = write_deeph_v0(tmp_path / "v0_spy")
    ir = DeepHAdapter.load(d_v0)
    m_base = lowdin_wannier_model_from_ir(ir, kmesh=(6, 6, 1))
    w_dir = write_wannier_dir_from_model(m_base, tmp_path / "w_spy", kmesh=[6, 6, 1])
    w90_sub = w_dir / "wannier90"
    w90_sub.mkdir()
    for ext in ("chk", "eig", "win"):
        (w90_sub / f"aw.{ext}").write_text("dummy\n", encoding="utf-8")

    det_both = {
        "backends": {
            "wanniertools": {"available": True, "path": "/opt/wt.x", "blocker": None},
            "postw90": {"available": True, "path": "/opt/postw90.x", "blocker": None},
            "wannierberri": {"available": False, "path": None, "blocker": "missing"},
            "hoptb": {"available": False, "path": None, "blocker": "missing"},
            "z2pack": {"available": False, "path": None, "blocker": "missing"},
        },
        "available": ["wanniertools", "postw90"],
        "blocked": ["wannierberri", "hoptb", "z2pack"],
        "summary": {"total": 5, "available_count": 2, "blocked_count": 3},
    }
    monkeypatch.setattr(ext_mod, "detect_external_backends", lambda **kw: det_both)

    ext_calls: list[tuple[str, list[str]]] = []
    fail_backends: set[str] = set()

    def fake_run_external(bname, model, *, out_dir=None, properties=None, **kw):
        ext_calls.append((bname, list(properties or [])))
        if bname in fail_backends:
            return {
                "backend": bname,
                "available": True,
                "blocker": f"simulated {bname} failure",
                "status": PropertyStatus(
                    execution="failed",
                    integration="failed",
                    operator_quality="computed",
                    reference_validation="failed",
                    notes=[f"simulated {bname} failure"],
                ).to_dict(),
                "prepared": None,
                "data": None,
            }
        data = {}
        if bname == "wanniertools":
            if not properties or "bands" in properties:
                ef = float(model.fermi_energy_eV or 0.0)
                data.update({
                    "bulk_bands_present": True,
                    "bulk_n_bands": model.num_wann,
                    "bulk_n_kpoints": 3,
                    "bulk_s_dist_invA": [0.0, 0.5, 1.0],
                    "bulk_energies_minus_ef_eV": [[-1.0 + 0.1 * i for i in range(model.num_wann)]] * 3,
                    "bulk_energies_eV": [[ef - 1.0 + 0.1 * i for i in range(model.num_wann)]] * 3,
                    "bulk_gamma_energies_rel_ef_eV": [-1.0 + 0.1 * i for i in range(model.num_wann)],
                    "bulk_tick_labels": ["G", "M"],
                    "bulk_tick_positions": [0.0, 1.0],
                })
            if properties and "dos" in properties:
                data.update({
                    "dos_present": True,
                    "dos_energies_eV": [-5.0, -2.0, 1.0],
                    "dos_states_per_eV_per_cell": [0.5, 1.5, 0.5],
                    "dos_integral_states": 6.0,
                    "dos_broadening_eV": 0.05,
                })
        elif bname == "postw90":
            data.update({
                "dos_present": True,
                "dos_energies_eV": [-5.0, -2.0, 1.0],
                "dos_states_per_eV_per_cell": [0.4, 1.6, 0.4],
                "dos_integral_states": 6.0,
            })
        return {
            "backend": bname,
            "available": True,
            "blocker": None,
            "status": PropertyStatus(
                execution="computed",
                integration="approximate",
                operator_quality="computed",
                reference_validation="reference_validated",
                notes=[f"executed {bname}"],
            ).to_dict(),
            "prepared": {"files": {}},
            "data": data,
        }

    monkeypatch.setattr(ext_mod, "run_external_backend", fake_run_external)

    native_calls: list[str] = []
    orig_reg_run = PropertyRegistry.run

    def spy_reg_run(self, name, model, **kw):
        native_calls.append(name)
        return orig_reg_run(self, name, model, **kw)

    monkeypatch.setattr(PropertyRegistry, "run", spy_reg_run)

    # 1) Mixed multi-backend `--backend auto` call: bands -> wanniertools, dos -> postw90, effective_mass -> native
    out1 = tmp_path / "auto_mixed"
    rc1, rep1 = property_command(
        w_dir,
        properties="bands,dos,effective_mass",
        kmesh=[6, 6, 1],
        out_dir=out1,
        backend="auto",
    )
    assert rc1 == 0
    assert ext_calls == [("wanniertools", ["bands"]), ("postw90", ["dos"])]
    assert native_calls == ["effective_mass"]  # bands & dos native calculators GENUINELY SKIPPED!
    assert rep1["backend_dispatch"]["bands"]["selected_backend"] == "wanniertools"
    assert rep1["backend_dispatch"]["bands"]["native_skipped"] is True
    assert rep1["backend_dispatch"]["bands"]["fallback_used"] is False
    assert rep1["backend_dispatch"]["dos"]["selected_backend"] == "postw90"
    assert rep1["backend_dispatch"]["dos"]["native_skipped"] is True
    assert rep1["backend_dispatch"]["effective_mass"]["selected_backend"] == "native"
    assert rep1["backend_dispatch"]["effective_mass"]["native_skipped"] is False
    assert rep1["backend"] == "wanniertools+postw90+native"
    assert (out1 / "bands.csv").is_file()
    assert (out1 / "dos.csv").is_file()
    assert (out1 / "property_report.json").is_file()

    # 2) Opt-in `--cross-check-native`: native calculators ARE called alongside external backends
    ext_calls.clear()
    native_calls.clear()
    rc2, rep2 = property_command(
        w_dir,
        properties="bands,dos",
        kmesh=[6, 6, 1],
        backend="auto",
        cross_check_native=True,
    )
    assert rc2 == 0
    assert set(native_calls) == {"bands", "dos"}
    assert rep2["cross_check_native"] is True
    assert rep2["backend_dispatch"]["bands"]["native_skipped"] is False
    assert rep2["backend_dispatch"]["bands"]["cross_check_native"] is True
    assert "native_cross_check" in rep2["properties"]["bands"]
    assert "native_cross_check" in rep2["properties"]["dos"]

    # 3) Runtime fallback chain: postw90 fails on dos -> falls back to wanniertools (native still skipped!)
    ext_calls.clear()
    native_calls.clear()
    fail_backends.add("postw90")
    rc3, rep3 = property_command(w_dir, properties="dos", kmesh=[6, 6, 1], backend="auto")
    assert rc3 == 0
    assert ext_calls == [("postw90", ["dos"]), ("wanniertools", ["dos"])]
    assert native_calls == []
    assert rep3["backend_dispatch"]["dos"]["selected_backend"] == "wanniertools"
    assert rep3["backend_dispatch"]["dos"]["fallback_used"] is True
    assert rep3["backend_dispatch"]["dos"]["native_skipped"] is True
    assert any("postw90" in w and "wanniertools" in w for w in rep3["warnings"])

    # 4) Both postw90 and wanniertools fail -> falls back honestly to native
    ext_calls.clear()
    native_calls.clear()
    fail_backends.add("wanniertools")
    rc4, rep4 = property_command(w_dir, properties="dos", kmesh=[6, 6, 1], backend="auto")
    assert rc4 == 0
    assert native_calls == ["dos"]
    assert rep4["backend_dispatch"]["dos"]["selected_backend"] == "native"
    assert rep4["backend_dispatch"]["dos"]["fallback_used"] is True
    assert rep4["backend_dispatch"]["dos"]["native_skipped"] is False
    assert any("fallback" in n.lower() for n in rep4["properties"]["dos"]["status"]["notes"])
