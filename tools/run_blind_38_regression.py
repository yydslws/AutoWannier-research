#!/usr/bin/env python3
"""Zero-parameter blind regression runner for the frozen 38-system AutoWannier benchmark suite.

Every system is invoked with the EXACT SAME unified command:
    julia --project=. workflow/fewband.jl <deeph_dir> <out_dir> \
        --mode auto --target auto --validation-mode unsupervised --pdwf-auto-loop
No per-system manual --target, --num-wann, --scdm-mu, or solver-mode overrides are permitted.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "tests" / "data" / "blind_38_manifest.json"

UNIFIED_FLAGS: tuple[str, ...] = (
    "--mode", "auto",
    "--target", "auto",
    "--validation-mode", "unsupervised",
    "--pdwf-auto-loop",
)

FORBIDDEN_FLAGS: tuple[str, ...] = (
    "--num-wann",
    "--num-band",
    "--kmesh",
    "--scdm-mu",
    "--scdm-sigma",
    "--subspace-opt-mode",
    "--subspace-opt-iters",
    "--frozen-margin",
    "--config",
)


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_blind_command(
    entry: dict[str, Any],
    out_dir: str | Path,
    *,
    repo_root: Path = ROOT,
    global_solver_precision: str | None = "auto-ram-relief",
) -> list[str]:
    """Build the strictly zero-parameter unified CLI command for any frozen system."""
    cmd = [
        "julia",
        f"--project={repo_root}",
        str(repo_root / "workflow" / "fewband.jl"),
        str(entry["deeph_dir"]),
        str(out_dir),
        *UNIFIED_FLAGS,
    ]
    if global_solver_precision:
        cmd.extend(["--solver-precision", global_solver_precision])
    return cmd


def validate_command_zero_param(cmd: list[str]) -> None:
    """Assert strictly that `cmd` uses ONLY `--target auto` and zero forbidden manual flags."""
    for tok in cmd:
        flag = tok.split("=", 1)[0]
        if flag in FORBIDDEN_FLAGS:
            raise ValueError(f"Forbidden per-system manual tuning flag detected: {tok}")
    try:
        idx = cmd.index("--target")
    except ValueError as exc:
        raise ValueError("Missing required --target auto flag") from exc
    if idx + 1 >= len(cmd) or cmd[idx + 1] != "auto":
        raise ValueError(f"Expected strictly '--target auto', got: {cmd[idx:idx+2]}")
    if "--pdwf-auto-loop" not in cmd:
        raise ValueError("Missing required --pdwf-auto-loop flag")
    if "--validation-mode" not in cmd or cmd[cmd.index("--validation-mode") + 1] != "unsupervised":
        raise ValueError("Expected strictly '--validation-mode unsupervised'")


def _find_ao_ref(entry: dict[str, Any]) -> str | None:
    ref = entry.get("baseline_ao_ref")
    if isinstance(ref, str) and os.path.isfile(ref):
        return ref
    bdir = Path(entry["baseline_data_dir"])
    for cand in ("eval_offgrid_12k.json", "ao_ref_12k.json", "eval_offgrid.json", "offgrid_eval.json"):
        p = bdir / cand
        if p.is_file():
            return str(p)
    return None


def make_pbs_script(
    entry: dict[str, Any],
    out_dir: Path,
    log_path: Path,
    *,
    repo_root: Path = ROOT,
    queue: str = "cmt",
    ncpus: int = 24,
    walltime: str = "04:00:00",
    solver_precision: str | None = "auto-ram-relief",
) -> str:
    sys_name = entry["system"]
    cmd = build_blind_command(entry, out_dir, repo_root=repo_root, global_solver_precision=solver_precision)
    validate_command_zero_param(cmd)
    cmd_str = " ".join(shlex.quote(c) for c in cmd)
    ao_ref = _find_ao_ref(entry)
    eval_cmd = (
        f"python3 {shlex.quote(str(repo_root / 'tools' / 'eval_offgrid.py'))} "
        f"--model-dir {shlex.quote(str(out_dir))} "
        + (f"--ao-ref {shlex.quote(ao_ref)} " if ao_ref else "")
        + f"--out-json {shlex.quote(str(out_dir / 'blind_eval_offgrid.json'))}"
    )
    job_name = f"b38_{sys_name}"[:15]
    return f"""#!/usr/bin/env bash
#PBS -N {job_name}
#PBS -q {queue}
#PBS -l nodes=1:ppn={ncpus}
#PBS -l walltime={walltime}
#PBS -j oe
#PBS -o {log_path}

set -uo pipefail
umask 002
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
export JULIA_NUM_THREADS=12
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=12
export OMP_NUM_THREADS=12
export AW_DISABLE_K_PACKING=1

rm -rf {shlex.quote(str(out_dir))}
cd {shlex.quote(str(repo_root))}

/usr/bin/time -v {cmd_str}
RC=$?
echo "FEWBAND_RC=$RC"
if [ -f {shlex.quote(str(out_dir / 'wannier90_hr.dat'))} ]; then
  {eval_cmd} || true
fi
exit $RC
"""


def summarize_runs(manifest: dict[str, Any], run_root: Path) -> dict[str, Any]:
    rows = []
    for entry in manifest["systems"]:
        sys_name = entry["system"]
        odir = run_root / sys_name
        rep_p = odir / "report.json"
        ev_p = odir / "blind_eval_offgrid.json"
        if not rep_p.is_file():
            continue
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        ug = rep.get("unsupervised_gate") or {}
        lp = rep.get("lcao_projectability") or {}
        ev_raw = json.loads(ev_p.read_text(encoding="utf-8")) if ev_p.is_file() else {}
        ev = ev_raw.get("csv_row", ev_raw)
        rows.append({
            "system": sys_name,
            "category": entry["category"],
            "status": rep.get("status"),
            "execution_mode": rep.get("execution_mode", "wannier"),
            "nw": rep.get("model_dimension"),
            "base_nw": entry["baseline"]["wannier_dim"],
            "gate_passed": ug.get("passed"),
            "n_trials": lp.get("n_trials"),
            "search_s": lp.get("search_seconds"),
            "elapsed_s": rep.get("elapsed_seconds"),
            "H_edge_meV": (ug.get("hr_decay") or {}).get("max_H_edge_meV"),
            "m_min_sv": rep.get("m_min_sv"),
            "ongrid_sp": (ug.get("ongrid") or {}).get("ongrid_spurious"),
            "ongrid_ms": (ug.get("ongrid") or {}).get("ongrid_missing"),
            "blind_rms_meV": ev.get("rms_mev") if ev.get("rms_mev") is not None else (rep.get("defect_extract") or {}).get("overlay_rms_meV", (rep.get("primitive_unfold") or {}).get("parity_rms_meV")),
            "blind_eta_win_meV": (ev_raw.get("metrics") or {}).get("eta_win_mev"),
            "spread_per_wann_ang2": (ev_raw.get("metrics") or {}).get("spread_per_wann_ang2", rep.get("spread_mean")),
            "blind_max_meV": ev.get("max_mev") if ev.get("max_mev") is not None else (rep.get("defect_extract") or {}).get("overlay_max_meV", (rep.get("primitive_unfold") or {}).get("parity_max_meV")),
            "blind_sp": ev.get("spurious_bands"),
            "blind_ms": ev.get("missing_bands"),
            "base_rms_meV": entry["baseline"]["rms_mev"],
            "base_sp": entry["baseline"]["spurious_bands"],
            "base_ms": entry["baseline"]["missing_bands"],
        })
    return {"run_root": str(run_root), "completed": len(rows), "total": manifest["system_count"], "results": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-parameter 38-system blind regression runner.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--systems", type=str, default="", help="Comma-separated subset of system names (empty = all 38)")
    ap.add_argument("--submit-pbs", action="store_true", help="Submit PBS jobs via qsub")
    ap.add_argument("--summarize", action="store_true", help="Summarize completed runs under --run-root")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    ap.add_argument("--queue", default="cmt")
    ap.add_argument("--ncpus", type=int, default=24)
    ap.add_argument("--walltime", default="04:00:00")
    args = ap.parse_args(argv)

    manifest = load_manifest(args.manifest)
    if args.summarize:
        summary = summarize_runs(manifest, args.run_root)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    wanted = {s.strip() for s in args.systems.split(",") if s.strip()}
    entries = [e for e in manifest["systems"] if not wanted or e["system"] in wanted]
    if wanted and len(entries) != len(wanted):
        found = {e["system"] for e in entries}
        missing = sorted(wanted - found)
        print(f"ERROR: Unknown systems in --systems: {missing}", file=sys.stderr)
        return 2

    args.run_root.mkdir(parents=True, exist_ok=True)
    for e in entries:
        odir = args.run_root / e["system"]
        cmd = build_blind_command(e, odir)
        validate_command_zero_param(cmd)
        if args.dry_run:
            print(f"[{e['system']}] " + " ".join(shlex.quote(c) for c in cmd))
            continue
        if args.submit_pbs:
            pbs_dir = args.run_root / "pbs"
            pbs_dir.mkdir(parents=True, exist_ok=True)
            pbs_path = pbs_dir / f"{e['system']}.pbs"
            log_path = pbs_dir / f"{e['system']}.log"
            pbs_path.write_text(
                make_pbs_script(e, odir, log_path, queue=args.queue, ncpus=args.ncpus, walltime=args.walltime),
                encoding="utf-8",
            )
            res = subprocess.run(["qsub", str(pbs_path)], capture_output=True, text=True, check=True)
            print(f"SUBMITTED {e['system']:22s} -> {res.stdout.strip()} ({pbs_path})")
        else:
            subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
