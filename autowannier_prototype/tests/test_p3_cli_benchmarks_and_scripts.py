"""P3 CLI, auto-refine build, property export, Level 3 benchmark, and server script tests."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import h5py
import pytest

from aw_next.config import parse_target_spec, resolve_build_config
from aw_next.ir import AWError, ERR_USAGE, EXIT_FAILED, EXIT_FILES_INCOMPLETE, EXIT_PASSED, EXIT_QUALITY_FAILED, EXIT_USAGE
from tests.fixtures import write_deeph_v0, write_deeph_v1

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTO_ROOT = REPO_ROOT / "autowannier_prototype"
AUTOWANNIER_BIN = REPO_ROOT / "autowannier"


def _sub_env(extra: Optional[dict[str, str]] = None) -> dict[str, str]:
    env = os.environ.copy()
    pp = f"{PROTO_ROOT}:{REPO_ROOT}"
    env["PYTHONPATH"] = f"{pp}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else pp
    env["AW_PYTHON"] = sys.executable
    if extra:
        env.update(extra)
    return env


def _run_aw_next(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "aw_next", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_sub_env(),
        timeout=180,
    )


def _run_autowannier(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(AUTOWANNIER_BIN), *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_sub_env(),
        timeout=180,
    )


def test_p3_config_target_property_and_auto_refine_build(tmp_path: Path):
    # 1) parse_target_spec / resolve_build_config accepts --target-property without --target, rejects missing both
    with pytest.raises(AWError) as exc_info:
        parse_target_spec({})
    assert exc_info.value.code == ERR_USAGE

    ts_tp = parse_target_spec({}, target_property="ahc")
    assert ts_tp.mode == "auto"
    assert ts_tp.raw_spec == "property:ahc"

    cfg_tp = resolve_build_config({}, n_ao=8, target_property="boltzmann_crta", auto_refine=True)
    assert cfg_tp.params["target_property"] == "boltzmann_crta"
    assert cfg_tp.params["auto_refine"] is True

    # 2) End-to-end build --target-property ahc --auto-refine on DeepH v1 fixture (with position matrix)
    d_v1 = write_deeph_v1(tmp_path / "v1_pos", include_position_matrix=True)
    out_dir = tmp_path / "build_ahc_refine"
    proc = _run_aw_next(
        "build",
        str(d_v1),
        "-o",
        str(out_dir),
        "--target-property",
        "ahc",
        "--auto-refine",
        "--kmesh",
        "6,6,1",
        "--tolerance-meV",
        "10.0",
    )
    assert proc.returncode == EXIT_PASSED, proc.stdout + proc.stderr
    for fname in (
        "property_refine_report.json",
        "candidate_ranking.csv",
        "report.json",
        "wannier90_tb.dat",
        "wannier90_hr.dat",
    ):
        f = out_dir / fname
        assert f.is_file() and f.stat().st_size > 0, f"missing or empty {fname}"

    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert rep["auto_refine"] is True
    assert rep["target_property"] == "ahc"
    ref_rep = json.loads((out_dir / "property_refine_report.json").read_text(encoding="utf-8"))
    assert ref_rep["target_spec"]["canonical_property"] == "ahc"
    with (out_dir / "candidate_ranking.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 1


def test_p3_property_cli_exports_ao_compare_and_check_cli(tmp_path: Path):
    d_v1 = write_deeph_v1(tmp_path / "v1_prop", include_position_matrix=True)
    w_dir = tmp_path / "wann_model"
    proc_b = _run_aw_next(
        "build",
        str(d_v1),
        "-o",
        str(w_dir),
        "--target-property",
        "bands",
        "--kmesh",
        "6,6,1",
        "--tolerance-meV",
        "10.0",
    )
    assert proc_b.returncode == EXIT_PASSED, proc_b.stdout + proc_b.stderr

    # 1) `python -m aw_next property` with --properties electronic + --compare-ao + --out-dir
    prop_out1 = tmp_path / "prop_elec"
    p_elec = _run_aw_next(
        "property",
        str(w_dir),
        "--properties",
        "electronic",
        "--kmesh",
        "6,6,1",
        "--compare-ao",
        str(d_v1),
        "--out-dir",
        str(prop_out1),
    )
    assert p_elec.returncode == EXIT_PASSED, p_elec.stdout + p_elec.stderr
    for fname in (
        "property_report.json",
        "property_summary.csv",
        "bands.csv",
        "dos.csv",
        "property_data.h5",
        "plot_data.json",
        "repro_config.json",
    ):
        assert (prop_out1 / fname).is_file(), f"missing {fname}"

    rep1 = json.loads((prop_out1 / "property_report.json").read_text(encoding="utf-8"))
    for axis in ("execution", "integration", "operator_quality", "reference_validation"):
        assert axis in rep1["summary_status"]
    assert "provenance" in rep1
    assert rep1["ao_comparison"] is not None
    assert "cross_validation" in rep1["ao_comparison"]
    for pname in ("bands", "dos"):
        assert pname in rep1["properties"]
        p_payload = rep1["properties"][pname]
        for k in ("status", "units", "conventions", "assumptions"):
            assert k in p_payload

    with h5py.File(prop_out1 / "property_data.h5", "r") as f:
        assert "properties/bands/energies_eV" in f
        assert "properties/dos/dos_normalized" in f
        assert int(f.attrs["num_wann"]) == rep1["num_wann"]

    plot_d = json.loads((prop_out1 / "plot_data.json").read_text(encoding="utf-8"))
    assert "bands" in plot_d["series"] and "dos" in plot_d["series"]
    repro_d = json.loads((prop_out1 / "repro_config.json").read_text(encoding="utf-8"))
    assert repro_d["command"] == "aw_next property"

    # 2) `./autowannier property` with --properties bands,dos,boltzmann_crta and --tau-s
    prop_out2 = tmp_path / "prop_aw_wrapper"
    p_wrap = _run_autowannier(
        "property",
        str(w_dir),
        "--properties",
        "bands,dos,boltzmann_crta",
        "--kmesh",
        "6,6,1",
        "--tau-s",
        "1e-14",
        "--out-dir",
        str(prop_out2),
    )
    assert p_wrap.returncode == EXIT_PASSED, p_wrap.stdout + p_wrap.stderr
    rep2 = json.loads((prop_out2 / "property_report.json").read_text(encoding="utf-8"))
    assert set(rep2["properties_evaluated"]) == {"bands", "dos", "boltzmann_crta"}
    assert rep2["properties"]["boltzmann_crta"]["data"]["sigma_absolute"] is not None

    # 3) `--properties all` on Wannier dir + `--ao` on DeepH directory
    prop_out_all = tmp_path / "prop_all"
    p_all = _run_aw_next(
        "property",
        str(w_dir),
        "--properties",
        "all",
        "--kmesh",
        "4,4,1",
        "--out-dir",
        str(prop_out_all),
    )
    assert p_all.returncode == EXIT_PASSED, p_all.stdout + p_all.stderr
    rep_all = json.loads((prop_out_all / "property_report.json").read_text(encoding="utf-8"))
    assert len(rep_all["properties"]) >= 20
    assert (prop_out_all / "optics.csv").is_file()

    prop_out_ao = tmp_path / "prop_ao"
    p_ao = _run_autowannier(
        "property",
        str(d_v1),
        "--ao",
        str(d_v1),
        "--properties",
        "bands,dos,linear_optics",
        "--kmesh",
        "4,4,1",
        "--out-dir",
        str(prop_out_ao),
    )
    assert p_ao.returncode == EXIT_PASSED, p_ao.stdout + p_ao.stderr
    rep_ao = json.loads((prop_out_ao / "property_report.json").read_text(encoding="utf-8"))
    assert rep_ao["ao_dir"] is not None
    assert (prop_out_ao / "optics.csv").is_file()

    # 4) Verify `check --fermi-energy` and `check --strict` via `aw_next` CLI
    chk_ok = _run_aw_next(
        "check",
        str(w_dir),
        "--fermi-energy",
        "-2.0",
        "--kgrid",
        "6",
        "--out",
        str(tmp_path / "check_ef.json"),
    )
    assert chk_ok.returncode == EXIT_PASSED, chk_ok.stdout + chk_ok.stderr
    chk_strict = _run_aw_next("check", str(w_dir), "--strict", "--kgrid", "6")
    assert chk_strict.returncode in (EXIT_PASSED, EXIT_QUALITY_FAILED)


def test_p3_property_cli_exit_codes_0_1_2_3_4(tmp_path: Path):
    # Prepare an hr.dat-only directory (no report.json -> fermi_energy_eV=None, r_R=None)
    d_v0 = write_deeph_v0(tmp_path / "v0_codes")
    w_dir = tmp_path / "w_built"
    rc_b = _run_aw_next(
        "build",
        str(d_v0),
        "-o",
        str(w_dir),
        "--target",
        "auto:valence",
        "--kmesh",
        "6,6,1",
        "--tolerance-meV",
        "10.0",
    )
    assert rc_b.returncode == EXIT_PASSED, rc_b.stdout + rc_b.stderr

    hr_only = tmp_path / "hr_only"
    hr_only.mkdir()
    (hr_only / "wannier90_hr.dat").write_text((w_dir / "wannier90_hr.dat").read_text(encoding="utf-8"), encoding="utf-8")
    (hr_only / "wannier90_centres.xyz").write_text((w_dir / "wannier90_centres.xyz").read_text(encoding="utf-8"), encoding="utf-8")
    (hr_only / "lat.dat").write_text((d_v0 / "lat.dat").read_text(encoding="utf-8"), encoding="utf-8")

    # Exit 1: missing fermi_energy_eV for Fermi-dependent property without --fermi-energy
    p_no_ef = _run_aw_next("property", str(hr_only), "--properties", "boltzmann_crta", "--kmesh", "4,4,1")
    assert p_no_ef.returncode == EXIT_FAILED, p_no_ef.stdout + p_no_ef.stderr

    # Providing --fermi-energy recovers exit 0
    p_with_ef = _run_aw_next(
        "property",
        str(hr_only),
        "--properties",
        "boltzmann_crta",
        "--fermi-energy",
        "-2.0",
        "--kmesh",
        "4,4,1",
    )
    assert p_with_ef.returncode == EXIT_PASSED, p_with_ef.stdout + p_with_ef.stderr

    # Exit 2: usage errors
    assert _run_aw_next("property", str(w_dir), "--properties", "nonexistent_prop").returncode == EXIT_USAGE
    assert _run_aw_next("property", str(w_dir), "--tau-s", "-1.0").returncode == EXIT_USAGE
    assert _run_aw_next("property", str(w_dir), "--formats", "badfmt").returncode == EXIT_USAGE

    # Exit 3 under --strict vs exit 0 default when r_R is missing on hr_only
    p_def = _run_aw_next(
        "property",
        str(hr_only),
        "--properties",
        "berry_curvature_grid",
        "--fermi-energy",
        "-2.0",
        "--kmesh",
        "4,4,1",
    )
    assert p_def.returncode == EXIT_PASSED, p_def.stdout + p_def.stderr
    p_strict = _run_aw_next(
        "property",
        str(hr_only),
        "--properties",
        "berry_curvature_grid",
        "--fermi-energy",
        "-2.0",
        "--kmesh",
        "4,4,1",
        "--strict",
    )
    assert p_strict.returncode == EXIT_QUALITY_FAILED, p_strict.stdout + p_strict.stderr

    # Exit 4: missing model files / nonexistent directory
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert _run_aw_next("property", str(empty_dir)).returncode == EXIT_FILES_INCOMPLETE
    assert _run_aw_next("property", str(tmp_path / "does_not_exist")).returncode == EXIT_FILES_INCOMPLETE


def test_p3_benchmark_and_server_scripts(tmp_path: Path):
    # 1) tools/property_benchmark.py --quick --skip-mote2
    bench_json = tmp_path / "bench.json"
    bench_md = tmp_path / "bench.md"
    p_bench = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "property_benchmark.py"),
            "--quick",
            "--skip-mote2",
            "--out-json",
            str(bench_json),
            "--out-md",
            str(bench_md),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_sub_env(),
        timeout=180,
    )
    assert p_bench.returncode == 0, p_bench.stdout + p_bench.stderr
    assert bench_json.is_file() and bench_md.is_file()
    b_data = json.loads(bench_json.read_text(encoding="utf-8"))
    assert len(b_data["interpolation_scaling"]) >= 4
    assert len(b_data["exact_overlaps"]["runs"]) >= 2
    assert len(b_data["property_calculators"]) >= 5
    assert "Level 3 Property Benchmark" in bench_md.read_text(encoding="utf-8")

    # 2) bash -n and --dry-run on scripts/server_run_dft_properties.sh
    sh_path = REPO_ROOT / "scripts" / "server_run_dft_properties.sh"
    p_syntax = subprocess.run(["bash", "-n", str(sh_path)], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)
    assert p_syntax.returncode == 0, p_syntax.stderr

    p_sh_dry = subprocess.run(
        [
            "bash",
            str(sh_path),
            "--material",
            "MoTe2",
            "--out-dir",
            str(tmp_path / "srv_dft"),
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_sub_env(),
        timeout=30,
    )
    assert p_sh_dry.returncode == 0, p_sh_dry.stdout + p_sh_dry.stderr
    assert "[dry-run] Planned execution steps:" in p_sh_dry.stdout
    assert "MoTe2" in p_sh_dry.stdout

    # 3) scripts/server_run_large_supercell.py --dry-run on MoTe2
    mote2_dir = REPO_ROOT / "tests" / "MoTe2" / "preprocessed"
    if not mote2_dir.is_dir():
        pytest.skip("tests/MoTe2/preprocessed not present")
    p_sc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "server_run_large_supercell.py"),
            "--deeph-dir",
            str(mote2_dir),
            "--out-dir",
            str(tmp_path / "srv_sc"),
            "--dry-run",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_sub_env(),
        timeout=60,
    )
    assert p_sc.returncode == 0, p_sc.stdout + p_sc.stderr
    sc_plan = json.loads(p_sc.stdout)
    assert sc_plan["dry_run"] is True
    assert sc_plan["deeph_exists"] is True
    assert sc_plan["input_summary"]["n_ao"] == 52

    # 4) scripts/server_cross_validate_backends.py --analytical massive_dirac_2d
    xval_dir = tmp_path / "srv_xval"
    p_xv = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "server_cross_validate_backends.py"),
            "--analytical",
            "massive_dirac_2d",
            "--out-dir",
            str(xval_dir),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=_sub_env(),
        timeout=120,
    )
    assert p_xv.returncode == 0, p_xv.stdout + p_xv.stderr
    xv_rep = json.loads((xval_dir / "cross_validation_report.json").read_text(encoding="utf-8"))
    assert xv_rep["inputs"]["analytical"] == "massive_dirac_2d"
    for bname, bres in xv_rep["external_backends"].items():
        if not xv_rep["backend_detection"]["backends"][bname]["available"]:
            assert bres["status"]["execution"] == "unsupported"
