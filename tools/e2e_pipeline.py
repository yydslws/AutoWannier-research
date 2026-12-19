#!/usr/bin/env python3
"""Task 17: one complete use of AutoWannier from a DeepH-UMM input.

  build (autowannier decides NB / NW / mesh)  ->  adaptive downfold (decides whether/how to reduce)
  ->  final independent off-grid report  ->  timing summary.

The downfold search runs once at the largest query volume; every smaller volume re-selects from
the same candidates (no recomputation). Cold totals include failed candidates, retries and the
search; the independent off-grid AO set is used only after all choices are made.

usage: e2e_pipeline.py <deeph_dir> --target SPEC --tolerance-meV X -o OUT
                       [--n-query 10000,100000,1000000] [--tol-downfold-meV Y] [--manual-time-s T]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))


def _run(cmd, log):
    t0 = time.time()
    with open(log, "w") as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            fh.write(time.strftime("%H:%M:%S ") + line)
            fh.flush()
        rc = p.wait()
    return rc, time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("deeph_dir")
    ap.add_argument("--target", required=True)
    ap.add_argument("--tolerance-meV", type=float, required=True)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--n-query", default="10000,100000,1000000")
    ap.add_argument("--tol-downfold-meV", type=float, default=None, help="default: build tolerance")
    ap.add_argument("--manual-time-s", type=float, default=None, help="manual Wannier build time, for the ratio")
    ap.add_argument("--extra", default="", help="extra autowannier args, e.g. '--kmesh 4,4,4 --config c.toml'")
    a = ap.parse_args(argv)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    build = out / "build"
    py = os.environ.get("AW_PYTHON", sys.executable)
    summary = {"input": a.deeph_dir, "target": a.target, "tolerance_meV": a.tolerance_meV}

    # 1. build (cold; autowannier decides NB/NW/mesh)
    cmd = [str(REPO / "autowannier"), a.deeph_dir, "--target", a.target, "--tolerance-meV", str(a.tolerance_meV),
           "--solver-precision", "auto-ram-relief", *a.extra.split(), "-o", str(build)]
    rc, t_build = _run(cmd, out / "build.log")
    summary.update({"build_rc": rc, "t_build_wall_s": round(t_build, 1)})
    rep = json.loads((build / "report.json").read_text()) if (build / "report.json").is_file() else {}
    summary.update({"num_wann": rep.get("num_wann"), "outer_nb": rep.get("outer_nb"), "kmesh": rep.get("kmesh"),
                    "t_build_report_s": rep.get("elapsed_seconds"),
                    "candidates_failed_runtime": (rep.get("controller") or {}).get("failed_candidates")})
    if not (build / "wannier90_hr.dat").is_file():
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return 1

    # 2. adaptive downfold, searched once at the largest query volume
    from adaptive_downfold import run_adaptive_pipeline
    from downfold_search import scratch_cost_s
    nqs = sorted(int(x) for x in a.n_query.split(","))
    t0 = time.time()
    df = run_adaptive_pipeline(build, tol_meV=a.tol_downfold_meV or a.tolerance_meV, n_query=nqs[-1],
                               has_parent=False, export_dir=out / "downfold")
    t_search = time.time() - t0
    (out / "downfold.json").write_text(json.dumps(df, indent=2))

    # 3. final independent off-grid report (AO reference saved for the downfolded models too)
    aoref = out / "ao_ref.json"
    rc_e, t_eval = _run([py, str(REPO / "tools/eval_offgrid.py"), "--model-dir", str(build), "--save-ao-ref", str(aoref),
                         "--out-json", str(out / "eval_offgrid.json")], out / "eval.log")
    ev = json.loads((out / "eval_offgrid.json").read_text()) if (out / "eval_offgrid.json").is_file() else {}
    ao_per_k = (ev.get("timing") or {}).get("ao_time_per_k_s")
    if aoref.is_file():
        df_rep = run_adaptive_pipeline(build, tol_meV=a.tol_downfold_meV or a.tolerance_meV, n_query=nqs[-1],
                                       has_parent=False, ao_ref_path=aoref)
        off = {r["label"]: r for r in df_rep.get("final_offgrid", [])}
    else:
        off = {}

    # 4. per query volume: winner from the same candidates, cold totals and speed-ups
    feas = [c for c in df["candidates"] if c.get("feasible")] or [c for c in df["candidates"] if c["method"] == "original"]
    rows = []
    for nq in nqs:
        w = min(feas, key=lambda c: scratch_cost_s(c, nq, t_build))
        t_auto = t_build + t_search + nq * w["interp_us"] * 1e-6
        row = {"n_query": nq, "winner": w["label"], "rank": w["rank"], "interp_us": w["interp_us"],
               "t_auto_cold_s": round(t_auto, 1), "offgrid": off.get(w["label"])}
        if ao_per_k:
            row["t_ao_direct_s"] = round(nq * ao_per_k, 1)
            row["speedup_total_incl_build"] = round(nq * ao_per_k / t_auto, 2)
            row["speedup_per_point"] = round(ao_per_k / (w["interp_us"] * 1e-6), 1)
        if a.manual_time_s:
            row["auto_over_manual_build"] = round((t_build + t_search) / a.manual_time_s, 3)
        rows.append(row)
    summary.update({"t_downfold_search_s": round(t_search, 2), "t_eval_s": round(t_eval, 1), "ao_time_per_k_s": ao_per_k,
                    "n_ao": (ev.get("metadata") or {}).get("ao_dim"),
                    "compression_ratio": (ev.get("metadata") or {}).get("compression_ratio"),
                    "parent_offgrid": {k: (ev.get("metrics") or {}).get(k) for k in ("rms_mev", "max_mev", "spurious_bands", "missing_bands")},
                    "per_query": rows})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
