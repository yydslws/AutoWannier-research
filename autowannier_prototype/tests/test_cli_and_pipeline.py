"""End-to-end CLI and pipeline contract tests covering validate, build, check, and exit codes 0..4."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from aw_next.ir import (
    EXIT_FAILED,
    EXIT_FILES_INCOMPLETE,
    EXIT_PASSED,
    EXIT_QUALITY_FAILED,
    EXIT_USAGE,
    REQUIRED_FILES,
)
from aw_next.pipeline import _finalize_report, build_command
from tests.fixtures import write_deeph_v0, write_deeph_v1


def _run_cli(*args: str, env=None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "aw_next", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_cli_validate_and_exit_codes(tmp_path: Path) -> None:
    d_v0 = write_deeph_v0(tmp_path / "v0")
    proc_ok = _run_cli("validate", str(d_v0), "--out", str(tmp_path / "val.json"))
    assert proc_ok.returncode == EXIT_PASSED, proc_ok.stderr
    val_data = json.loads((tmp_path / "val.json").read_text(encoding="utf-8"))
    assert val_data["status"] == "ok"
    assert val_data["source_format"] == "deeph_v0"

    # Sharded directory -> exit 1 (ERR_INPUT_FORMAT)
    d_shard = write_deeph_v1(tmp_path / "sharded", include_position_matrix=False)
    with h5py.File(d_shard / "hamiltonian_part0.h5", "w") as f:
        f.create_dataset("x", data=np.array([1.0]))
    proc_fail = _run_cli("validate", str(d_shard))
    assert proc_fail.returncode == EXIT_FAILED
    assert "ERR_INPUT_FORMAT" in proc_fail.stdout

    # Usage error -> exit 2
    proc_bad = _run_cli("build", str(d_v0), "-o", str(tmp_path / "bad_out"), "--unknown-flag")
    assert proc_bad.returncode == EXIT_USAGE

    proc_missing_o = _run_cli("build", str(d_v0))
    assert proc_missing_o.returncode == EXIT_USAGE


def test_cli_build_and_check_end_to_end_exit_0_and_3(tmp_path: Path) -> None:
    d_v0 = write_deeph_v0(tmp_path / "v0")
    out_pass = tmp_path / "out_pass"

    # Isolated valence cluster via auto:valence -> should achieve < 5 meV RMS and 0 ghosts
    proc = _run_cli(
        "build",
        str(d_v0),
        "-o",
        str(out_pass),
        "--target",
        "auto:valence",
        "--tolerance-meV",
        "10.0",
        "--kmesh",
        "6,6,1",
    )
    assert proc.returncode == EXIT_PASSED, proc.stderr + proc.stdout
    for fname in REQUIRED_FILES:
        assert (out_pass / fname).is_file() and (out_pass / fname).stat().st_size > 0
    assert (out_pass / "report.json").is_file()
    assert (out_pass / "report.md").is_file()
    assert (out_pass / "search_log.jsonl").is_file()
    assert (out_pass / "reference_selection.json").is_file()

    report = json.loads((out_pass / "report.json").read_text(encoding="utf-8"))
    metrics = json.loads((out_pass / "metrics.json").read_text(encoding="utf-8"))
    ref_sel = json.loads((out_pass / "reference_selection.json").read_text(encoding="utf-8"))
    ref_hold = json.loads((out_pass / "reference.json").read_text(encoding="utf-8"))
    assert ref_sel["evaluation_set"] == "selection"
    assert ref_hold["evaluation_set"] == "holdout"
    assert "evaluation" in ref_sel and "evaluation_scope" in ref_sel
    assert "evaluation" in ref_hold and "evaluation_scope" in ref_hold
    assert ref_sel["points"] != ref_hold["points"]
    assert "selection_metrics" in report and report["selection_metrics"].get("evaluation_set") == "selection"
    assert report["status"] == "passed"
    assert report["exit_code"] == EXIT_PASSED
    assert metrics["ghosts_total"] == 0
    assert metrics["unmatched_targets"] == 0
    assert metrics["target_rms_meV"] < 1.0
    assert metrics["hr_roundtrip_max_diff_eV"] < 1e-8
    assert metrics["spread_mean"] is not None and np.isfinite(metrics["spread_mean"])
    assert metrics["orbital_character_overlap_error"] is not None
    assert metrics["position_operator_quality"] == "finite_diff_fallback"

    # Downstream physics check -> exit 0 (pure valence model must NOT be misclassified as metal)
    proc_chk = _run_cli("check", str(out_pass), "--kgrid", "16")
    assert proc_chk.returncode == EXIT_PASSED, proc_chk.stderr
    chk_data = json.loads((out_pass / "physics_check.json").read_text(encoding="utf-8"))
    assert "hr_realspace_decay" in chk_data
    assert chk_data["electronic_phase"] in ("insulator_or_semiconductor", "valence_only_model")

    # Strict impossible tolerance -> exit 3 (quality_failed)
    out_qfail = tmp_path / "out_qfail"
    proc_qf = _run_cli(
        "build",
        str(d_v0),
        "-o",
        str(out_qfail),
        "--target",
        "count:2",
        "--tolerance-meV",
        "1e-9",
        "--kmesh",
        "4,4,1",
    )
    assert proc_qf.returncode == EXIT_QUALITY_FAILED, proc_qf.stderr + proc_qf.stdout
    rep_qf = json.loads((out_qfail / "report.json").read_text(encoding="utf-8"))
    assert rep_qf["status"] == "quality_failed"
    assert rep_qf["exit_code"] == EXIT_QUALITY_FAILED


def test_cli_build_v1_exact_position_collinear_and_soc(tmp_path: Path) -> None:
    # 1. DeepH v1 with position_matrix.h5 -> exact position_operator_quality
    d_v1 = write_deeph_v1(tmp_path / "v1", include_position_matrix=True)
    cfg_v1 = tmp_path / "v1.toml"
    cfg_v1.write_text(
        "\n".join([
            "target_window_relative_eV = [-8.0, -1.0]",
            "tolerance_meV = 10.0",
            "kmesh = [6, 6, 1]",
            "num_wann = 4",
            "[evaluation]",
            'weighting = "windows"',
            "energy_weights = [[-8.0, -5.0, 1.0], [-5.0, -1.0, 2.0]]",
            "max_match_delta_meV = 500.0",
        ]),
        encoding="utf-8",
    )
    out_v1 = tmp_path / "out_v1"
    proc_v1 = _run_cli("build", str(d_v1), "-o", str(out_v1), "--config", str(cfg_v1))
    assert proc_v1.returncode == EXIT_PASSED, proc_v1.stderr + proc_v1.stdout
    rep_v1 = json.loads((out_v1 / "report.json").read_text(encoding="utf-8"))
    assert rep_v1["position_operator_quality"] == "exact"
    assert rep_v1["metrics"]["weighted_rmse"] is not None

    # 2. Collinear channel selection (missing -> exit 1; --spin-channel dn -> exit 0)
    d_col = write_deeph_v0(tmp_path / "col", collinear=True)
    out_col_bad = tmp_path / "out_col_bad"
    proc_cb = _run_cli("build", str(d_col), "-o", str(out_col_bad), "--target", "auto:valence")
    assert proc_cb.returncode == EXIT_FAILED
    assert "spin_channel" in json.loads((out_col_bad / "report.json").read_text())["process"]["reason"]

    out_col_dn = tmp_path / "out_col_dn"
    proc_cd = _run_cli(
        "build",
        str(d_col),
        "-o",
        str(out_col_dn),
        "--target",
        "auto:valence",
        "--spin-channel",
        "dn",
        "--tolerance-meV",
        "10.0",
        "--kmesh",
        "6,6,1",
    )
    assert proc_cd.returncode == EXIT_PASSED, proc_cd.stderr + proc_cd.stdout
    rep_cd = json.loads((out_col_dn / "report.json").read_text(encoding="utf-8"))
    assert rep_cd["spin_mode"] == "collinear"
    assert rep_cd["spin_channel"] == "dn"

    # 3. Noncollinear SOC TRS audit
    d_soc = write_deeph_v0(tmp_path / "soc", noncollinear_soc=True)
    out_soc = tmp_path / "out_soc"
    proc_soc = _run_cli(
        "build",
        str(d_soc),
        "-o",
        str(out_soc),
        "--target",
        "auto:valence",
        "--tolerance-meV",
        "10.0",
        "--kmesh",
        "6,6,1",
    )
    assert proc_soc.returncode == EXIT_PASSED, proc_soc.stderr + proc_soc.stdout
    rep_soc = json.loads((out_soc / "report.json").read_text(encoding="utf-8"))
    assert rep_soc["spin_mode"] == "noncollinear"
    assert rep_soc["metrics"]["trs_audit"]["offgrid_k_minus_k_max_diff_meV"] < 0.1
    assert rep_soc["metrics"]["trs_audit"]["kramers_max_splitting_trims_meV"] is not None


def test_exit_code_4_files_incomplete_and_from_dft_pipeline(tmp_path: Path) -> None:
    incomplete_dir = tmp_path / "incomplete"
    incomplete_dir.mkdir()
    (incomplete_dir / "wannier90_hr.dat").write_text("dummy", encoding="utf-8")
    rc = _finalize_report(incomplete_dir, {})
    assert rc == EXIT_FILES_INCOMPLETE
    rep = json.loads((incomplete_dir / "report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "files_incomplete"
    assert rep["exit_code"] == EXIT_FILES_INCOMPLETE

    # Mock --from-dft inside build_command
    d_v1 = write_deeph_v1(tmp_path / "converted_v1", include_position_matrix=True)
    raw_dft = tmp_path / "raw_openmx"
    raw_dft.mkdir()

    def copy_as_mock_dock(cmd: list[str]) -> None:
        dst = Path(cmd[-1])
        dst.mkdir(parents=True, exist_ok=True)
        for item in d_v1.iterdir():
            (dst / item.name).write_bytes(item.read_bytes())

    out_dft = tmp_path / "out_from_dft"
    rc_dft, rep_dft = build_command(
        raw_dft,
        out_dft,
        cli_overrides={"target_window_relative_eV": [-8.0, -1.0], "tolerance_meV": 10.0, "kmesh": [6, 6, 1], "num_wann": 4},
        from_dft="openmx",
        dock_runner=copy_as_mock_dock,
    )
    assert rc_dft == EXIT_PASSED
    assert rep_dft["dock_convert"]["format"] == "openmx"
    assert rep_dft["position_operator_quality"] == "exact"

    # check command on incomplete directory -> EXIT_FILES_INCOMPLETE (4)
    (out_dft / "wannier90_hr.dat").unlink()
    proc_chk_inc = _run_cli("check", str(out_dft))
    assert proc_chk_inc.returncode == EXIT_FILES_INCOMPLETE
    chk_inc_payload = json.loads(proc_chk_inc.stdout)
    assert chk_inc_payload["status"] == "files_incomplete"
    assert "wannier90_hr.dat" in chk_inc_payload["missing_files"]


def test_gamma_only_kmesh_111_and_truncated_spectrum_global_indexing(tmp_path: Path) -> None:
    import scipy.sparse as sp
    from aw_next.adapters.deeph import save_ir_npz
    from aw_next.ir import TightBindingIR

    # 1. --kmesh 1,1,1 Gamma-only build must exit 0 cleanly without AssertionError
    d_v0 = write_deeph_v0(tmp_path / "v0_gamma")
    out_gamma = tmp_path / "out_gamma"
    proc_g = _run_cli(
        "build",
        str(d_v0),
        "-o",
        str(out_gamma),
        "--target",
        "count:2",
        "--kmesh",
        "1,1,1",
        "--tolerance-meV",
        "10.0",
    )
    assert proc_g.returncode == EXIT_PASSED, proc_g.stderr + proc_g.stdout
    rep_g = json.loads((out_gamma / "report.json").read_text(encoding="utf-8"))
    assert "holdout_warning" in rep_g
    assert rep_g["metrics"]["evaluation_set"] == "gamma_only"

    # 2. Truncated spectrum (n_ao = 270 > 256, num_band = 24) with count:4 & auto:valence
    n_ao = 270
    # 135 valence bands (-10..-2 eV) and 135 conduction bands (+2..+10 eV) around Ef = 0.0
    diag_vals = np.concatenate([np.linspace(-10.0, -2.0, 135), np.linspace(2.0, 10.0, 135)])
    h0 = sp.diags([diag_vals], [0], format="csc", dtype=np.complex128)
    hx = sp.diags([np.full(n_ao, 0.05)], [0], format="csc", dtype=np.complex128)
    lat = np.diag([3.0, 3.0, 20.0])
    rlat = 2.0 * np.pi * np.linalg.inv(lat).T
    ir_big = TightBindingIR(
        n_ao=n_ao,
        counts=[n_ao],
        lattice=lat,
        rlat=rlat,
        orbital_positions=np.zeros((3, n_ao)),
        site_positions=np.zeros((3, 1)),
        H_R={(0, 0, 0): h0, (1, 0, 0): hx, (-1, 0, 0): hx.getH()},
        S_R={(0, 0, 0): sp.eye(n_ao, dtype=np.complex128, format="csc")},
        fermi_energy_eV=0.0,
        n_valence=270,
    )
    big_dir = tmp_path / "big_270"
    save_ir_npz(ir_big, big_dir)

    out_trunc_cnt = tmp_path / "out_trunc_cnt"
    rc_tc, rep_tc = build_command(
        big_dir,
        out_trunc_cnt,
        cli_overrides={"target_count": 4, "num_band": 24, "kmesh": [4, 1, 1], "tolerance_meV": 5.0},
    )
    assert rc_tc == EXIT_PASSED, rep_tc.get("process")
    assert rep_tc["unmatched_targets"] == 0
    assert rep_tc["ghosts_total"] == 0
    assert rep_tc["target_rms_meV"] < 1.0

    out_trunc_auto = tmp_path / "out_trunc_auto"
    rc_ta, rep_ta = build_command(
        big_dir,
        out_trunc_auto,
        auto_target=True,
        cli_overrides={"auto_target": True, "auto_target_mode": "valence", "num_band": 24, "kmesh": [4, 1, 1], "tolerance_meV": 5.0},
    )
    assert rc_ta == EXIT_PASSED, rep_ta.get("process")
    assert rep_ta["unmatched_targets"] == 0
    assert rep_ta["ghosts_total"] == 0
    assert rep_ta["target_rms_meV"] < 1.0

