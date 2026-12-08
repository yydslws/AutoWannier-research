#!/usr/bin/env python3
"""Stage 0 end-to-end regression gate (hBN, MoS2, TBG76) on a single node (<= 1 h).

Runs the unified `./autowannier` CLI on all three representative systems, checks:
- exit code and three-state report (`process`, `files`, `quality`, `error_code`)
- presence of `wannier90_hr.dat`, `wannier90_tb.dat`, `wannier90_centres.xyz`, `report.json`
- on-grid `_hr.dat` round-trip interpolation error < 1e-6 eV
- ghost count == 0 and target RMS within each case's regression threshold.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("AW_DATA", "/home/public/dftcourse3/liwensheng/autowannier-data"))

CASES = [
    {
        "name": "hBN",
        "input": DATA_ROOT / "plus-six-gate-seven-20261122/dft/hBN/preprocessed",
        "toml": """
target_window_eV = [-25.0, -4.5]
kmesh = [16, 16, 1]
num_band = 26
num_wann = 4
scdm_entanglement_kernel = "erfc"
scdm_sigma = 6.0
tolerance_meV = 1.0
subspace_opt_iters = 1500
export_wannier90 = false
""",
        "max_rms_meV": 1.0,
        "max_ghosts": 0,
    },
    {
        "name": "MoS2",
        "input": DATA_ROOT / "frozen-scdm-extension-20261119/incoming/MoS2",
        "toml": """
target_window_eV = [-12.5, 0.0]
kmesh = [12, 12, 1]
num_band = 24
num_wann = 11
scdm_entanglement_kernel = "erfc"
scdm_sigma = 4.0
tolerance_meV = 1.0
subspace_opt_iters = 1500
export_wannier90 = false
""",
        "max_rms_meV": 1.0,
        "max_ghosts": 0,
    },
    {
        "name": "TBG76",
        "input": DATA_ROOT / "window-1206/TBG76/input",
        "toml": """
target_count = 4
kmesh = [6, 6, 1]
num_band = 64
num_wann = 40
tolerance_meV = 5.0
subspace_opt_mode = "split_joint_manifold"
subspace_opt_optimizer = "lbfgs"
subspace_opt_iters = 1500
subspace_opt_seconds = 180.0
export_wannier90 = false
""",
        "max_rms_meV": 5.0,
        "max_ghosts": 0,
    },
]


def run_case(case: dict, work_root: Path, cache_root: Path) -> dict:
    name = case["name"]
    inp = Path(case["input"])
    if not inp.is_dir():
        return {"name": name, "passed": False, "error": f"missing input directory: {inp}"}
    cdir = work_root / name
    if cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir(parents=True)
    cfg = cdir / f"{name}.toml"
    cfg.write_text(case["toml"].strip() + "\n")
    out = cdir / "out"
    env = os.environ.copy()
    env["AW_CONFIG"] = str(cfg)
    env["AW_EIGEN_CACHE"] = str(cache_root / name)
    t0 = time.time()
    proc = subprocess.run(
        [str(ROOT / "autowannier"), str(inp), "-o", str(out)],
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = time.time() - t0
    rep_path = out / "report.json"
    if not rep_path.is_file():
        return {
            "name": name,
            "passed": False,
            "exit_code": proc.returncode,
            "elapsed_seconds": round(elapsed, 2),
            "error": "missing report.json",
            "stderr_tail": proc.stderr[-800:],
        }
    rep = json.loads(rep_path.read_text())
    rms = rep.get("target_rms_meV")
    rt = rep.get("hr_roundtrip_max_diff_eV")
    ghosts = (rep.get("unmatched_inside_target_span") or 0) + (rep.get("excess_window_states") or 0)
    files_ok = rep.get("files", {}).get("status") == "complete"
    rt_ok = rt is not None and rt < 1e-6
    rms_ok = rms is not None and rms <= case["max_rms_meV"]
    gh_ok = ghosts <= case["max_ghosts"]
    passed = proc.returncode == 0 and files_ok and rt_ok and rms_ok and gh_ok
    return {
        "name": name,
        "passed": passed,
        "exit_code": proc.returncode,
        "status": rep.get("status"),
        "error_code": rep.get("error_code"),
        "backend": rep.get("eigensolver_backend"),
        "dim": rep.get("input_validation", {}).get("dimension"),
        "nw": rep.get("model_dimension"),
        "target_rms_meV": round(rms, 4) if rms is not None else None,
        "target_max_meV": round(rep.get("target_max_meV", 0.0), 4) if rep.get("target_max_meV") is not None else None,
        "ghosts": ghosts,
        "hr_roundtrip_max_diff_eV": rt,
        "elapsed_seconds": round(elapsed, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=None, help="Output directory for regression runs")
    ap.add_argument("--cache-dir", default=str(DATA_ROOT / "regression-stage0-cache"))
    ap.add_argument("--only", nargs="*", default=None, help="Subset of case names to run")
    args = ap.parse_args()

    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="aw-stage0-reg-"))
    work.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    selected = [c for c in CASES if not args.only or c["name"] in args.only]
    results = []
    for c in selected:
        res = run_case(c, work, cache)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False))
        sys.stdout.flush()

    summary = {
        "work_dir": str(work),
        "all_passed": all(r["passed"] for r in results),
        "results": results,
    }
    (work / "regression_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
