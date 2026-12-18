#!/usr/bin/env python3
"""Experiment B automation runner & A/B/C comparison summarizer for the 38 systems."""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "tests" / "data" / "exp_b_targets_38.json"
DEFAULT_ENV_SH = "/home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh"

FORBIDDEN_SOLVER_FLAGS: tuple[str, ...] = (
    "--kmesh", "--num-band", "--num-wann", "--num-wann-candidates",
    "--subspace-opt-iters", "--subspace-opt-mode", "--subspace-opt-optimizer",
    "--subspace-opt-seconds", "--scdm-mu", "--scdm-sigma",
    "--scdm-entanglement-kernel", "--frozen-margin", "--config",
)


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    """Load the 38-system Experiment B manifest."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    base_p = ROOT / raw.get("base_manifest", "tests/data/blind_38_manifest.json")
    csv_p = ROOT / raw.get("baseline_results_csv", "docs/data/results.csv")
    bm = {e["system"]: e for e in json.loads(base_p.read_text(encoding="utf-8")).get("systems", [])} if base_p.is_file() else {}
    cm: dict[str, dict[str, str]] = {}
    if csv_p.is_file():
        with csv_p.open("r", encoding="utf-8") as fh:
            cm = {r["system"]: r for r in csv.DictReader(fh)}

    out_sys: list[dict[str, Any]] = []
    for item in raw["systems"]:
        s = item["system"]
        b, c = bm.get(s, {}), cm.get(s, {})
        e = dict(item)
        e.setdefault("n_atoms", int(c["n_atoms"]) if c.get("n_atoms") else b.get("n_atoms"))
        e.setdefault("ao_dim", int(c["ao_dim"]) if c.get("ao_dim") else b.get("ao_dim"))
        e.setdefault("deeph_dir", b.get("deeph_dir", ""))
        e.setdefault("baseline_data_dir", b.get("baseline_data_dir", ""))
        e.setdefault("baseline_ao_ref", b.get("baseline_ao_ref"))
        if "exp_a" not in e and c:
            e["exp_a"] = {
                "nw": int(c["wannier_dim"]), "rms_mev": float(c["rms_mev"]),
                "p95_mev": float(c["p95_mev"]), "max_mev": float(c["max_mev"]),
                "spurious_bands": int(c["spurious_bands"]), "missing_bands": int(c["missing_bands"]),
                "build_time_s": float(c["build_time_s"]), "peak_mem_gb": float(c["peak_mem_gb"]),
                "target_bands": c["target_bands"], "kmesh": c["build_kmesh"],
            }
        out_sys.append(e)
    return {**raw, "systems": out_sys}


def _flag_val(cmd: list[str], flag: str) -> str | None:
    for i, tok in enumerate(cmd):
        if tok == flag and i + 1 < len(cmd):
            return cmd[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def build_exp_b_command(
    entry: dict[str, Any], out_dir: str | Path, *,
    repo_root: Path = ROOT, solver_precision: str = "auto-ram-relief",
) -> list[str]:
    """Build CLI command for Experiment B."""
    cmd = [
        str(repo_root / "autowannier"), str(entry["deeph_dir"]),
        "--target", str(entry["exp_b_target"]),
        "--tolerance-meV", str(entry["exp_b_tolerance_meV"]),
    ]
    if solver_precision:
        cmd.extend(["--solver-precision", solver_precision])
    cmd.extend(["-o", str(out_dir)])
    return cmd


def validate_exp_b_command(cmd: list[str]) -> None:
    """Verify zero manual solver overrides and valid target + tolerance."""
    for tok in cmd:
        if tok.split("=", 1)[0] in FORBIDDEN_SOLVER_FLAGS:
            raise ValueError(f"Forbidden Experiment B solver override detected: {tok}")
    tgt = _flag_val(cmd, "--target")
    if not tgt or tgt == "auto" or tgt.startswith("auto:") or "--auto-target" in cmd:
        raise ValueError(f"Experiment B requires explicit physical target, not: {tgt}")
    tol = _flag_val(cmd, "--tolerance-meV")
    if tol is None or float(tol) <= 0:
        raise ValueError(f"Missing or non-positive --tolerance-meV: {tol}")
    if not (_flag_val(cmd, "-o") or _flag_val(cmd, "--output")):
        raise ValueError("Missing required -o / --output flag")


def make_pbs_script(
    entry: dict[str, Any], out_dir: Path, log_path: Path, *,
    repo_root: Path = ROOT, queue: str = "cmt", ncpus: int = 24,
    walltime: str = "04:00:00", solver_precision: str = "auto-ram-relief",
) -> str:
    """Generate PBS job script running build + off-grid evaluation."""
    cmd = build_exp_b_command(entry, out_dir, repo_root=repo_root, solver_precision=solver_precision)
    validate_exp_b_command(cmd)
    cmd_str = " ".join(shlex.quote(c) for c in cmd)
    ev_win, ev_bands = entry.get("eval_target_window_eV"), entry.get("eval_target_bands")
    t_args = f"--target-window {ev_win[0]},{ev_win[1]} " if isinstance(ev_win, (list, tuple)) and len(ev_win) == 2 else ""
    if ev_bands:
        t_args += f"--target-bands {shlex.quote(str(ev_bands))} "
    eval_cmd = (
        f"python3 {shlex.quote(str(repo_root / 'tools' / 'eval_offgrid.py'))} "
        f"--model-dir {shlex.quote(str(out_dir))} {t_args}"
        f"--out-json {shlex.quote(str(out_dir / 'expB_eval_offgrid.json'))}"
    )
    job_name = f"expB_{entry['system']}"[:15]
    return f"""#!/usr/bin/env bash
#PBS -N {job_name}
#PBS -q {queue}
#PBS -l nodes=1:ppn={ncpus}
#PBS -l walltime={walltime}
#PBS -j oe
#PBS -o {log_path}

set -uo pipefail
umask 002
source {shlex.quote(DEFAULT_ENV_SH)}
export JULIA_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=12 OMP_NUM_THREADS=12 AW_DISABLE_K_PACKING=1

rm -rf {shlex.quote(str(out_dir))}
cd {shlex.quote(str(repo_root))}

/usr/bin/time -v {cmd_str}
RC=$?
echo "FEWBAND_RC=$RC"
if [ -f {shlex.quote(str(out_dir / 'wannier90_hr.dat'))} ]; then
  {eval_cmd}
  EVAL_RC=$?
  echo "EVAL_RC=$EVAL_RC"
  [ "$RC" -eq 0 ] && [ "$EVAL_RC" -ne 0 ] && RC=$EVAL_RC
fi
exit $RC
"""


def _parse_pbs_log(log_p: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"max_rss_gb": None, "fewband_rc": None, "error_tail": None}
    try:
        if not log_p.is_file():
            return info
        txt = log_p.read_text(encoding="utf-8", errors="replace")
    except PermissionError:
        info["error_tail"] = "log_unreadable_other_account"
        return info
    if m := re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", txt):
        info["max_rss_gb"] = round(int(m.group(1)) / (1024.0 * 1024.0), 3)
    if m := re.search(r"FEWBAND_RC=(-?\d+)", txt):
        info["fewband_rc"] = int(m.group(1))
    errs = [ln.strip() for ln in txt.splitlines() if ("ERROR:" in ln or "[ERR_" in ln or "LoadError:" in ln)]
    if errs:
        info["error_tail"] = errs[-1][:220]
    return info


def _audit_exp_c_entry(entry: dict[str, Any], exp_c_root: Path) -> dict[str, Any] | None:
    odir = exp_c_root / entry["system"]
    rep_p = odir / "report.json"
    if not rep_p.is_file():
        return None
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    ev_p = odir / "blind_eval_offgrid.json"
    ev = json.loads(ev_p.read_text(encoding="utf-8")).get("csv_row", {}) if ev_p.is_file() else {}
    c_win, c_bands = rep.get("target_window_eV"), rep.get("bands")
    c_mode, exp_b_tgt = rep.get("execution_mode", "wannier"), entry["exp_b_target"]

    matched, note = False, f"mode={c_mode}"
    if c_mode == "wannier" and (exp_b_tgt.startswith("count:") or exp_b_tgt.startswith("bands:")) and c_bands is not None:
        m_a = re.search(r"\[(\d+)\.\.(\d+)\]", entry["exp_a"]["target_bands"])
        if m_a:
            a_b = list(range(int(m_a.group(1)), int(m_a.group(2)) + 1))
            matched = (list(c_bands) == a_b)
            note = f"bands={c_bands[0]}..{c_bands[-1]} vs A={a_b[0]}..{a_b[-1]}"
        elif exp_b_tgt.startswith("bands:"):
            la, ha = (int(x) for x in re.split(r"\.\.|:|-", exp_b_tgt.split(":", 1)[1]))
            matched = (list(c_bands) == list(range(la, ha + 1)))
            note = f"bands={c_bands[0]}..{c_bands[-1]} vs {la}..{ha}"
        else:
            matched = (len(c_bands) == int(exp_b_tgt.split(":", 1)[1]))
            note = f"n_bands={len(c_bands)}"
    elif c_mode == "wannier" and exp_b_tgt.startswith("abs-window:") and c_win and len(c_win) == 2:
        la, ha = (float(x) for x in exp_b_tgt.split(":", 1)[1].split(","))
        lc, hc = float(c_win[0]), float(c_win[1])
        u = max(ha, hc) - min(la, lc)
        iou = max(0.0, min(ha, hc) - max(la, lc)) / u if u > 0 else 0.0
        matched = (iou >= 0.70 and abs(lc - la) <= 0.15 and abs(hc - ha) <= 0.15)
        note = f"win=[{lc:.3f},{hc:.3f}] vs A=[{la:.3f},{ha:.3f}] (IoU={iou:.2f})"
    elif c_mode == "wannier":
        note = f"kind_mismatch(win={c_win}, bands={len(c_bands) if c_bands else None})"

    c_tgt_str = f"bands {c_bands[0]}..{c_bands[-1]}" if c_bands else (f"[{c_win[0]:.3f},{c_win[1]:.3f}]" if c_win else str(c_mode))
    return {
        "system": entry["system"], "exp_a_target": entry["exp_a"]["target_bands"],
        "exp_c_mode": c_mode, "exp_c_target_source": (rep.get("selection") or {}).get("target_source"),
        "exp_c_target": c_tgt_str, "target_matched": matched, "audit_note": note,
        "exp_c_nw": rep.get("model_dimension"), "exp_c_rms_meV": ev.get("rms_mev"),
        "exp_c_spurious": ev.get("spurious_bands"), "exp_c_missing": ev.get("missing_bands"),
    }


def summarize_exp_b(
    manifest: dict[str, Any], run_root: Path, *,
    exp_c_root: Path | None = None, entries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect Experiment B reports and failure logs."""
    rows, c_audit = [], []
    for e in (entries if entries is not None else manifest["systems"]):
        s = e["system"]
        odir, log_p = run_root / s, run_root / "pbs" / f"{s}.log"
        rep = json.loads((odir / "report.json").read_text(encoding="utf-8")) if (odir / "report.json").is_file() else {}
        ev_raw = json.loads((odir / "expB_eval_offgrid.json").read_text(encoding="utf-8")) if (odir / "expB_eval_offgrid.json").is_file() else {}
        ev = ev_raw.get("csv_row", ev_raw)
        log_i = _parse_pbs_log(log_p)
        if not (rep or ev_raw or log_p.is_file()):
            continue

        ctrl = rep.get("controller") or {}
        phases = list(ctrl.get("phases_run") or (["default"] if rep else []))
        rec_cnt = sum(1 for p in phases if p != "default") if rep else None
        exp_a, el_s = e["exp_a"], rep.get("elapsed_seconds")
        t_ratio = (float(el_s) / float(exp_a["build_time_s"])) if (el_s is not None and exp_a["build_time_s"] > 0) else None
        rss_b = rep.get("peak_julia_rss_bytes")
        peak_gb = log_i["max_rss_gb"] if log_i["max_rss_gb"] is not None else (round(float(rss_b) / (1024.0 ** 3), 3) if rss_b else None)
        if "manual_solver_parameters" in rep:
            m_cnt = len([k for k in (rep.get("manual_solver_parameters") or []) if k != "tolerance_meV"])
        else:
            m_cnt = rep.get("manual_solver_parameter_count")
        manual_intervene = "-" if m_cnt is None else ("无" if m_cnt == 0 else f"异常({m_cnt}参数)")
        status = rep.get("status") or ("failed" if log_i["fewband_rc"] not in (None, 0) else "running_or_incomplete")

        fail_msg = ""
        if status != "passed":
            parts = [str(rep["error_code"])] if rep.get("error_code") else []
            if (rep.get("process") or {}).get("reason"):
                parts.append(str(rep["process"]["reason"])[:180])
            if not parts and log_i["error_tail"]:
                parts.append(log_i["error_tail"])
            fail_msg = "; ".join(parts) if parts else f"rc={log_i['fewband_rc']}"

        k_aud = ev_raw.get("kpoint_audit") or {}
        rows.append({
            "system": s, "category": e["category"], "pilot": bool(e.get("pilot", False)),
            "exp_b_target": e["exp_b_target"], "exp_b_tolerance_meV": e["exp_b_tolerance_meV"],
            "status": status, "exp_a_nw": exp_a["nw"], "auto_nw": rep.get("model_dimension"),
            "exp_a_rms_meV": exp_a["rms_mev"], "auto_rms_meV": ev.get("rms_mev"), "auto_max_meV": ev.get("max_mev"),
            "exp_a_sp": exp_a["spurious_bands"], "exp_a_ms": exp_a["missing_bands"],
            "auto_sp": ev.get("spurious_bands"), "auto_ms": ev.get("missing_bands"),
            "exp_a_time_s": exp_a["build_time_s"], "auto_time_s": el_s,
            "time_ratio": round(t_ratio, 3) if t_ratio is not None else None,
            "peak_mem_gb": peak_gb, "auto_kmesh": rep.get("kmesh") or (rep.get("parameters") or {}).get("kmesh"),
            "chosen_phase": ctrl.get("chosen_phase"), "phases_run": phases, "auto_recovery_count": rec_cnt,
            "manual_solver_parameter_count": m_cnt,
            "manual_intervention": manual_intervene,
            "n_offgrid_k": k_aud.get("n_offgrid_k"), "n_excluded_selection": k_aud.get("n_excluded_selection"),
            "failure_reason": fail_msg,
        })
        if exp_c_root is not None and (ca := _audit_exp_c_entry(e, exp_c_root)) is not None:
            c_audit.append(ca)

    return {
        "run_root": str(run_root), "attempted": len(rows),
        "passed": sum(1 for r in rows if r["status"] == "passed"),
        "offgrid_evaluated": sum(1 for r in rows if r["auto_rms_meV"] is not None),
        "results": rows, "exp_c_audit": c_audit,
    }


def _fn(v: Any, fmt: str = ".3f", fb: str = "-") -> str:
    return format(float(v), fmt) if v is not None else fb


def format_markdown_report(summary: dict[str, Any]) -> str:
    """Render Experiment A/B/C comparison Markdown report."""
    lines = [
        "# 实验 B：纯物理目标自动化对照结果", "",
        f"- 运行目录：`{summary['run_root']}`",
        f"- 统计范围：{summary['attempted']} 项（构建 PASS：{summary['passed']} 项，离网评估：{summary['offgrid_evaluated']} 项）", "",
        "## 核心对比表（实验 A 人工参考 vs 实验 B 纯物理目标自动）", "",
        "| 体系 | 人工 RMS | 自动 RMS | 人工 W | 自动 W | 耗时比 | 自动恢复次数 | 人工介入 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary["results"]:
        rec = r["auto_recovery_count"] if r["auto_recovery_count"] is not None else "-"
        anw = r["auto_nw"] if r["auto_nw"] is not None else "-"
        lines.append(
            f"| {r['system']} | {_fn(r['exp_a_rms_meV'])} | {_fn(r['auto_rms_meV'])} | "
            f"{r['exp_a_nw']} | {anw} | {_fn(r['time_ratio'], '.2f')} | {rec} | {r['manual_intervention']} |"
        )
    lines.extend([
        "", "## 完整诊断表（假带 / 漏带 / 最大误差 / 内存 / 恢复轨迹 / 失败记录）", "",
        "| 体系 | 类别 | 物理目标 | 状态 | 假/漏带 | Max误差 meV | 峰值内存 GB | kmesh | chosen_phase | phases_run | 离网(剔除选点) | 失败/备注 |",
        "|---|---|---|---|---:|---:|---:|---|---|---|---|---|",
    ])
    for r in summary["results"]:
        sm = f"{r['auto_sp']}/{r['auto_ms']}" if r["auto_sp"] is not None else "-"
        km = "x".join(str(x) for x in r["auto_kmesh"]) if r["auto_kmesh"] else "-"
        ko = f"{r['n_offgrid_k']}({r['n_excluded_selection']})" if r["n_offgrid_k"] is not None else "-"
        lines.append(
            f"| {r['system']} | {r['category']} | `{r['exp_b_target']}` | {r['status']} | {sm} | "
            f"{_fn(r['auto_max_meV'])} | {_fn(r['peak_mem_gb'], '.2f')} | {km} | {r['chosen_phase'] or '-'} | "
            f"{','.join(r['phases_run']) or '-'} | {ko} | {r['failure_reason'] or '-'} |"
        )
    if summary.get("exp_c_audit"):
        lines.extend([
            "", "## 实验 C（`--target auto`）目标一致性独立审计", "",
            "> 目标不一致体系仅评价目标选择合理性，不与实验 A/B 直接比较 RMS。", "",
            "| 体系 | 实验 A 目标 | 实验 C 自动目标 | 目标一致 | 实验 C RMS | 假/漏带 | 审计说明 |",
            "|---|---|---|:---:|---:|---:|---|",
        ])
        for c in summary["exp_c_audit"]:
            sm = f"{c['exp_c_spurious']}/{c['exp_c_missing']}" if c["exp_c_spurious"] is not None else "-"
            lines.append(
                f"| {c['system']} | `{c['exp_a_target']}` | `{c['exp_c_target']}` | "
                f"{'是' if c['target_matched'] else '否'} | {_fn(c['exp_c_rms_meV'])} | {sm} | {c['audit_note']} |"
            )
    return "\n".join(lines) + "\n"


def write_csv_report(summary: dict[str, Any], out_csv: Path) -> None:
    cols = ("system", "category", "pilot", "exp_b_target", "exp_b_tolerance_meV", "status",
            "exp_a_rms_meV", "auto_rms_meV", "auto_max_meV", "exp_a_nw", "auto_nw", "exp_a_sp",
            "exp_a_ms", "auto_sp", "auto_ms", "exp_a_time_s", "auto_time_s", "time_ratio",
            "peak_mem_gb", "auto_recovery_count", "chosen_phase", "manual_solver_parameter_count",
            "manual_intervention", "n_offgrid_k", "n_excluded_selection", "failure_reason")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows({k: r.get(k) for k in cols} for r in summary["results"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Experiment B automation runner & A/B/C summarizer.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--systems", default="")
    for f in ("--dry-run", "--generate-pbs", "--submit-pbs", "--summarize"):
        ap.add_argument(f, action="store_true")
    for f in ("--exp-c-root", "--out-md", "--out-csv"):
        ap.add_argument(f, type=Path, default=None)
    ap.add_argument("--queue", default="cmt")
    ap.add_argument("--ncpus", type=int, default=24)
    ap.add_argument("--walltime", default="04:00:00")
    ap.add_argument("--solver-precision", default="auto-ram-relief")
    args = ap.parse_args(argv)

    manifest = load_manifest(args.manifest)
    entries = [e for e in manifest["systems"] if e.get("pilot")] if args.pilot else manifest["systems"]
    if args.systems.strip():
        wanted = {s.strip() for s in args.systems.split(",") if s.strip()}
        entries = [e for e in entries if e["system"] in wanted]
        if len(entries) != len(wanted):
            print(f"ERROR: Unknown systems: {sorted(wanted - {e['system'] for e in entries})}", file=sys.stderr)
            return 2

    if args.summarize:
        summary = summarize_exp_b(manifest, args.run_root, exp_c_root=args.exp_c_root, entries=entries)
        if args.out_md:
            args.out_md.parent.mkdir(parents=True, exist_ok=True)
            args.out_md.write_text(format_markdown_report(summary), encoding="utf-8")
        if args.out_csv:
            write_csv_report(summary, args.out_csv)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    args.run_root.mkdir(parents=True, exist_ok=True)
    pbs_dir = args.run_root / "pbs"
    if args.generate_pbs or args.submit_pbs:
        pbs_dir.mkdir(parents=True, exist_ok=True)

    for e in entries:
        odir = args.run_root / e["system"]
        cmd = build_exp_b_command(e, odir, solver_precision=args.solver_precision)
        validate_exp_b_command(cmd)
        if args.dry_run:
            print(f"[{e['system']}] " + " ".join(shlex.quote(c) for c in cmd))
            continue
        if args.generate_pbs or args.submit_pbs:
            pbs_p, log_p = pbs_dir / f"{e['system']}.pbs", pbs_dir / f"{e['system']}.log"
            pbs_p.write_text(make_pbs_script(e, odir, log_p, queue=args.queue, ncpus=args.ncpus,
                                             walltime=args.walltime, solver_precision=args.solver_precision), encoding="utf-8")
            os.chmod(pbs_p, 0o664)
            if args.submit_pbs:
                res = subprocess.run(["qsub", str(pbs_p)], capture_output=True, text=True, check=True)
                print(f"SUBMITTED {e['system']:22s} -> {res.stdout.strip()} ({pbs_p})")
            else:
                print(f"WROTE_PBS {e['system']:22s} -> {pbs_p}")
        else:
            subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
