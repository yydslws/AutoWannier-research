#!/usr/bin/env python3
"""Audit measured (`实测`) vs extrapolated (`外推`) / reconstructed (`重构`) provenance & backfill build_time_s."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from _eval_common import DEFAULT_SPEEDUP_NK, compute_speed_metrics, compute_task_speedups

MEASURED = "实测"
EXTRAPOLATED = "外推"
RECONSTRUCTED = "重构"

# Verified 2-stage / sharded single-node cold reconstructions (never conflated with single-job wallclock).
RECONSTRUCTED_COLD_BUILDS: Dict[str, Dict[str, Any]] = {
    "TBG3676": {
        "build_time_s": 6170.56, "peak_mem_gb": 25.53, "method": "sharded_4node_to_1node_cold",
        "detail": "non_ref 1855.46s (tbg3676_6x6_run/out/report.json) + 20-kpt cold ref 4315.10s (live_shard_1..4.log)",
    },
    "TBG11164": {
        "build_time_s": 11472.42, "peak_mem_gb": 50.14, "method": "warm_build_plus_measured_1node_cold_ref",
        "detail": "non_ref 495.79s (wave3_fixed_tbg11164_sf_split) + 6x6x1 TRS cold ref 10976.63s (PBS 2053063)",
    },
    "hBN_72x72_Vb_5x5": {
        "build_time_s": 6460.68, "peak_mem_gb": 37.20, "method": "two_stage_cold_mesh_plus_val_opt",
        "detail": "Stage-1 3x3x1 mesh 1648.0s (live_hbn72_5x5_asm_ao.log) + Stage-2 8-kpt val+opt 4812.68s (live_hbn72_5x5_warm_aw.log)",
    },
    "MoS2_58x58_VS": {
        "build_time_s": 9684.80, "peak_mem_gb": 51.09, "method": "two_stage_cold_mesh_plus_wannier",
        "detail": "Stage-1 empty-cache 3x3x1 mesh 9548.0s / 51.09 GB (PBS 2053013) + Stage-2 3W Wannier 136.80s (PBS 2053350)",
    },
    "tMoS2_2p00": {
        "build_time_s": 3703.20, "peak_mem_gb": 59.07, "method": "two_stage_cold_mesh_est_plus_stage2",
        "detail": "5 canonical 3x3x1 mesh k-pts ~1436.4s (5 * 287.28s/k) + Stage-2 val+opt 2266.8s / 59.07 GB (PBS 2053055)",
    },
}


def _get_recon(system: str) -> Optional[Dict[str, Any]]:
    return RECONSTRUCTED_COLD_BUILDS.get("hBN_72x72_Vb_5x5" if system == "hBN_72x72_Vb" else system)


def parse_time_v_file(path: Path) -> Tuple[Optional[float], Optional[float], Optional[int]]:
    if not path.exists():
        return None, None, None
    txt = path.read_text(encoding="utf-8", errors="ignore")
    wall_s = max_rss_gb = exit_code = None
    if (m := re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", txt)):
        max_rss_gb = float(m.group(1)) / (1024.0 * 1024.0)
    if (m := re.search(r"Elapsed \(wall clock\) time.*?:\s*([0-9:.]+)", txt)):
        toks = m.group(1).split(":")
        wall_s = (int(toks[0]) * 60.0 + float(toks[1])) if len(toks) == 2 else (int(toks[0]) * 3600.0 + int(toks[1]) * 60.0 + float(toks[2]))
    if (m := re.search(r"Exit status:\s*(-?\d+)", txt)):
        exit_code = int(m.group(1))
    return wall_s, max_rss_gb, exit_code


def inspect_cache_freshness(rep_path: Path, rep: Dict[str, Any], slack_s: float = 120.0) -> Dict[str, Any]:
    elap = float(rep.get("elapsed_seconds") or 0.0)
    rep_mt = rep_path.stat().st_mtime
    start_est = rep_mt - elap - slack_s
    cdir_s = rep.get("cache")
    if not cdir_s or not Path(cdir_s).exists():
        return {"cache_exists": False, "total": 0, "pre_existing": 0, "created_during": 0, "is_empty_cache_cold": True}
    h5s = list(Path(cdir_s).glob("*.h5"))
    pre = sum(1 for p in h5s if p.stat().st_mtime < start_est)
    dur = sum(1 for p in h5s if start_est <= p.stat().st_mtime <= rep_mt + 30.0)
    return {"cache_exists": True, "total": len(h5s), "pre_existing": pre, "created_during": dur, "is_empty_cache_cold": pre == 0 and (dur > 0 or not h5s)}


def load_cold_run_override(cold_runs_dir: Optional[Path], system: str) -> Optional[Dict[str, Any]]:
    if cold_runs_dir is None:
        return None
    run_dir = cold_runs_dir / system
    rep_p = run_dir / "model" / "report.json"
    hr_p = run_dir / "model" / "wannier90_hr.dat"
    if not rep_p.exists() or not hr_p.exists():
        return None
    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    wall_s, max_rss_gb, exit_code = parse_time_v_file(run_dir / "time_v.txt")
    elap = rep.get("elapsed_seconds")
    if elap is None and wall_s is None:
        return None
    rep_rss = rep.get("peak_julia_rss_bytes")
    rep_rss_gb = float(rep_rss) / (1024.0 ** 3) if rep_rss else None
    peak_gb = max([v for v in (max_rss_gb, rep_rss_gb) if v is not None], default=None)
    bld_s = float(elap if elap is not None else wall_s)
    return {
        "build_time_s": bld_s, "wall_s": wall_s, "peak_mem_gb": peak_gb, "exit_code": exit_code,
        "reference_seconds": rep.get("reference_seconds"), "method": "wave2_fresh_empty_cache_pbs",
        "detail": f"Empty-cache PBS build at {run_dir} (elapsed={bld_s:.2f}s, ref={rep.get('reference_seconds')}, MaxRSS={peak_gb:.2f}GB)" if peak_gb else f"Empty-cache PBS build at {run_dir}",
    }


def audit_csv_rows(csv_path: Path, cold_runs_dir: Optional[Path] = None, perf_summary_path: Optional[Path] = None) -> Dict[str, Any]:
    perf_map: Dict[str, Dict[str, Any]] = {}
    if perf_summary_path and perf_summary_path.exists():
        for item in json.loads(perf_summary_path.read_text(encoding="utf-8")).get("systems", []):
            perf_map[item["system"]] = item

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    audited: List[Dict[str, Any]] = []
    patches: List[Dict[str, Any]] = []
    for row in rows:
        sysn = row["system"]
        ao_k = float(row["ao_time_per_k_s"]) if row.get("ao_time_per_k_s") else None
        w_k = float(row["interp_time_per_k_s"]) if row.get("interp_time_per_k_s") else None
        csv_bld = float(row["build_time_s"]) if row.get("build_time_s") else None
        csv_mem = float(row["peak_mem_gb"]) if row.get("peak_mem_gb") else None
        rep_p = (Path(row["data_dir"]) / "report.json") if row.get("data_dir") else None

        override = load_cold_run_override(cold_runs_dir, sysn)
        recon = _get_recon(sysn)
        pb_item = perf_map.get(sysn) or (perf_map.get("hBN_72x72_Vb") if sysn == "hBN_72x72_Vb_5x5" else None)

        e: Dict[str, Any] = {
            "system": sysn, "existing_csv_build_time_s": csv_bld, "build_time_s": None,
            "build_provenance": None, "build_method": None, "build_detail": None,
            "ao_per_k_provenance": MEASURED if ao_k is not None else None,
            "t1_ao_total_provenance": EXTRAPOLATED if ao_k is not None else None,
            "interp_per_k_provenance": MEASURED if w_k is not None else None,
            "speedup_total_t1_provenance": None, "peak_mem_gb": csv_mem, "needs_csv_update": False,
        }

        if override is not None:
            e.update(build_time_s=round(override["build_time_s"], 2), build_provenance=MEASURED, build_method=override["method"], build_detail=override["detail"])
            if override["peak_mem_gb"] is not None:
                e["peak_mem_gb"] = round(max(csv_mem or 0.0, override["peak_mem_gb"]), 2)
        elif recon is not None:
            e.update(build_time_s=round(recon["build_time_s"], 2), build_provenance=RECONSTRUCTED, build_method=recon["method"], build_detail=recon["detail"])
            if recon.get("peak_mem_gb") is not None:
                e["peak_mem_gb"] = round(max(csv_mem or 0.0, recon["peak_mem_gb"]), 2)
        elif pb_item and (pb_item.get("build_benchmark") or {}).get("source") == "cold_start_run":
            bb = pb_item["build_benchmark"]
            e.update(build_time_s=round(float(bb["build_time_s"]), 2), build_provenance=MEASURED, build_method="perf_bench_cold_start_run",
                     build_detail=f"Empty-cache cold PBS build ({pb_item.get('pbs_jobid')}, elapsed={bb['build_time_s']:.2f}s)")
            if bb.get("peak_mem_gb") is not None:
                e["peak_mem_gb"] = round(max(csv_mem or 0.0, float(bb["peak_mem_gb"])), 2)
        elif rep_p and rep_p.exists():
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            fresh = inspect_cache_freshness(rep_p, rep)
            elap = rep.get("elapsed_seconds")
            if rep.get("peak_julia_rss_bytes"):
                e["peak_mem_gb"] = round(max(csv_mem or 0.0, float(rep["peak_julia_rss_bytes"]) / (1024.0 ** 3)), 2)
            if fresh["is_empty_cache_cold"] and elap is not None:
                e.update(build_time_s=round(float(elap), 2), build_provenance=MEASURED, build_method="existing_empty_cache_report",
                         build_detail=f"0 pre-existing cache .h5 ({fresh['created_during']} created during run); elapsed={float(elap):.2f}s, ref={rep.get('reference_seconds')}")
            else:
                e.update(build_time_s=csv_bld, build_provenance="未测(需冷启动)" if csv_bld is None else "待核验(含旧缓存)",
                         build_method="warm_cache_detected",
                         build_detail=f"pre={fresh['pre_existing']}, dur={fresh['created_during']}, elap={elap}, ref={rep.get('reference_seconds')}")

        if e["build_time_s"] is not None and ao_k is not None and w_k is not None:
            sp = compute_speed_metrics(ao_k, e["build_time_s"], w_k, speedup_nk=DEFAULT_SPEEDUP_NK)
            e.update(speedup_post=sp["speedup_post"], speedup_total=sp["speedup_total"], nk_breakeven=sp["nk_breakeven"],
                     speedup_total_t1_provenance=f"{EXTRAPOLATED}+{RECONSTRUCTED}" if e["build_provenance"] == RECONSTRUCTED else EXTRAPOLATED)
        else:
            e.update(speedup_post=None, speedup_total=None, nk_breakeven=None)

        if e["build_time_s"] is not None and (csv_bld is None or abs(csv_bld - e["build_time_s"]) > 0.5):
            e["needs_csv_update"] = True
            patches.append({k: e[k] for k in ("system", "build_time_s", "peak_mem_gb", "speedup_total", "nk_breakeven", "build_provenance", "build_detail")})
        audited.append(e)

    counts = {
        "total_rows": len(audited),
        "measured_cold": sum(1 for x in audited if x["build_provenance"] == MEASURED),
        "reconstructed_cold": sum(1 for x in audited if x["build_provenance"] == RECONSTRUCTED),
        "unresolved": sum(1 for x in audited if x["build_provenance"] not in (MEASURED, RECONSTRUCTED)),
        "patches_count": len(patches),
    }
    return {"generated_utc": datetime.now(timezone.utc).isoformat(), "csv_path": str(csv_path), "counts": counts, "rows": audited, "csv_patches": patches}


def annotate_perf_bench_summary(summary_json: Path, out_json: Path, out_md: Path) -> Dict[str, Any]:
    data = json.loads(summary_json.read_text(encoding="utf-8"))
    for item in data.get("systems", []):
        recon = _get_recon(item["system"])
        bld = item.get("build_benchmark") or {}
        ao = item.get("ao_benchmark") or {}
        if recon is not None:
            bld.setdefault("stage2_warm_mesh_elapsed_s", bld.get("report_elapsed_s"))
            bld.update(build_time_s=recon["build_time_s"], source=recon["method"], note=recon["detail"], provenance=RECONSTRUCTED)
            if recon.get("peak_mem_gb") is not None:
                bld["peak_mem_gb"] = max(float(bld.get("peak_mem_gb") or 0.0), float(recon["peak_mem_gb"]))
                item["peak_memory_gb"]["build_gb"] = bld["peak_mem_gb"]
        else:
            bld["provenance"] = MEASURED

        t_build = bld.get("build_time_s")
        t_ao_k = ao.get("ao_steady_general_k_s")
        n_ao_k = ao.get("n_general_k_measured", len(ao.get("ao_general_k_s", [])))
        for tk, tv in (item.get("tasks") or {}).items():
            is_t3 = (tk == "T3")
            sp = compute_task_speedups(tv.get("t_ao_total_s"), tv.get("t_w_total_cold_s"), t_build, t_ao_k, tv.get("t_w_per_k_s"))
            tv.update(t_build_s=t_build, speedup_post=sp["speedup_post"], speedup_total=sp["speedup_total"], nk_breakeven=sp["nk_breakeven"])
            bp_rec = (bld["provenance"] == RECONSTRUCTED)
            tv["provenance"] = {
                "t_ao_total": MEASURED if is_t3 else f"{EXTRAPOLATED}({n_ao_k}k)",
                "t_w_total": MEASURED, "t_build": bld["provenance"],
                "speedup_post": MEASURED if is_t3 else EXTRAPOLATED,
                "speedup_total": (RECONSTRUCTED if bp_rec else MEASURED) if is_t3 else (f"{EXTRAPOLATED}+{RECONSTRUCTED}" if bp_rec else EXTRAPOLATED),
                "nk_breakeven": f"{EXTRAPOLATED}+{RECONSTRUCTED}" if bp_rec else EXTRAPOLATED,
            }

        rcm = item.get("results_csv_metrics") or {}
        t_w_ref = rcm.get("interp_time_per_k_s")
        if t_ao_k and t_w_ref and t_build is not None:
            sp200 = compute_speed_metrics(t_ao_k, t_build, t_w_ref, speedup_nk=DEFAULT_SPEEDUP_NK)
            t1 = (item.get("tasks") or {}).get("T1") or {}
            rcm.update(
                build_time_s=round(float(t_build), 2),
                peak_mem_gb=round(max(item["peak_memory_gb"]["ao_gb"] or 0.0, item["peak_memory_gb"]["build_gb"] or 0.0), 2),
                speedup_post=sp200["speedup_post"], speedup_total=sp200["speedup_total"], nk_breakeven=sp200["nk_breakeven"],
                t1_cold_speedup_post=round(t1["speedup_post"], 2) if t1.get("speedup_post") else None,
                t1_cold_speedup_total=round(t1["speedup_total"], 2) if t1.get("speedup_total") else None,
                build_provenance=bld["provenance"],
            )
        item["provenance_summary"] = {
            "t_ao_k": MEASURED, "t_build": bld["provenance"], "t_w_k": MEASURED,
            "t1_t2_ao_total": f"{EXTRAPOLATED}({n_ao_k}k)", "t3_gamma_ao_total": MEASURED, "peak_mem_ao_w": MEASURED,
        }

    data["results_csv_patches"] = [s["results_csv_metrics"] for s in data.get("systems", [])]
    data["provenance_legend"] = {
        MEASURED: "Single-job cold-start measurement on w003 (0 pre-existing cache, kernel VmHWM/time -v MaxRSS)",
        EXTRAPOLATED: "Multi-k T_AO(N_k) = ao_load + t_AO,1 + (N_k-1)*t_AO,k extrapolated from measured per-k solves",
        RECONSTRUCTED: "Single-node cold t_build reconstructed from 2-stage (cold mesh+opt) or sharded per-k timings",
    }
    out_json.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def _f(v: Any, sp: str = ".2f", na: str = "N/A") -> str:
        return na if v is None else format(v, sp)

    lines = [
        "# Section 2 Performance & Memory Benchmark Summary (Measured vs Extrapolated/Reconstructed)", "",
        f"- **`[{MEASURED}]`**: 单作业冷启动实测（空缓存 / 单点直接求解 / 完整 $N_k$ Wannier 冷启动实测；内存取内核 `VmHWM` 与 `/usr/bin/time -v` MaxRSS）",
        f"- **`[{EXTRAPOLATED}]`**: 多 $k$ 点 AO 总耗时由实测单 $k$ 耗时外推，及由此派生的加速比 / $N_k^*$",
        f"- **`[{RECONSTRUCTED}]`**: 单节点冷启动构建耗时由两阶段或分片单 $k$ 实测重构，不与单作业 wallclock 混淆", "",
        "| System | Atoms | AO / W (Comp.) | H+S / hr.dat (MB) | UMM Infer (s) | t_AO,k (s) `[实测]` | t_build (s) `[标签]` | t_W,k (ms) `[实测]` | Peak Mem AO/Bld/W (GB) `[实测]` | T1 (200k) S_post / S_tot | T2 (DOS) or T3 (Γ) S_post / S_tot | N_k* |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in data.get("systems", []):
        ao_b, bld_b, fs, pm, umm = d.get("ao_benchmark") or {}, d.get("build_benchmark") or {}, d.get("file_sizes") or {}, d.get("peak_memory_gb") or {}, d.get("deeph_umm_inference") or {}
        t1, t2, t3 = (d.get("tasks") or {}).get("T1") or {}, (d.get("tasks") or {}).get("T2"), (d.get("tasks") or {}).get("T3")
        bp_tag = bld_b.get("provenance", MEASURED)
        t1_tag = t1.get("provenance", {}).get("speedup_total", EXTRAPOLATED)
        t23 = (
            f"T2({t2['n_k']}): {_f(t2.get('speedup_post'), '.0f')}x / {_f(t2.get('speedup_total'), '.1f')}x `[{t2.get('provenance', {}).get('speedup_total', EXTRAPOLATED)}]`"
            if t2 else
            f"T3(Γ): {_f(t3.get('speedup_post'), '.0f')}x `[{t3.get('provenance', {}).get('speedup_post', MEASURED)}]` / {_f(t3.get('speedup_total'), '.4f')}x `[{t3.get('provenance', {}).get('speedup_total', MEASURED)}]`"
            if t3 else "N/A"
        )
        lines.append(
            f"| {d['system']} | {d.get('n_atoms')} | {d.get('ao_dim')} / {d.get('wannier_dim')} ({_f(d.get('compression_ratio'), '.0f')}x) | "
            f"{_f(fs.get('hs_total_mb'), '.1f')} / {_f(fs.get('hr_dat_mb'), '.2f')} | "
            f"{_f(umm.get('time_s'), '.1f') if umm.get('status') == 'recorded' else 'N/A'} | "
            f"{_f(ao_b.get('ao_steady_general_k_s'), '.2f')} | {_f(bld_b.get('build_time_s'), '.1f')} `[{bp_tag}]` | "
            f"{_f(t1['t_w_per_k_s'] * 1e3 if t1.get('t_w_per_k_s') else None, '.3f')} | "
            f"{_f(pm.get('ao_gb'), '.2f')} / {_f(pm.get('build_gb'), '.2f')} / {_f(pm.get('wannier_gb'), '.2f')} | "
            f"{_f(t1.get('speedup_post'), '.0f')}x / {_f(t1.get('speedup_total'), '.2f')}x `[{t1_tag}]` | {t23} | {_f(t1.get('nk_breakeven'), '.1f')} `[{t1_tag}]` |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data


def write_backfill_md(audit: Dict[str, Any], out_md: Path) -> None:
    c = audit["counts"]
    lines = [
        "# Wave-2 Build-Time Provenance Audit & Backfill (`docs/data/results.csv`)", "",
        f"- Total rows: **{c['total_rows']}** (`实测`: **{c['measured_cold']}**, `重构`: **{c['reconstructed_cold']}**, unresolved: **{c['unresolved']}**, CSV patches: **{c['patches_count']}**)", "",
        "| System | Old CSV `build_time_s` | Audited `build_time_s` | Provenance | `peak_mem_gb` | T1 `S_tot` `[外推]` | `N_k*` `[外推]` | Method |",
        "|---|---:|---:|---|---:|---:|---:|---|",
    ]
    for r in audit["rows"]:
        old_b = f"{r['existing_csv_build_time_s']:.2f}" if r["existing_csv_build_time_s"] is not None else "*(blank)*"
        new_b = f"{r['build_time_s']:.2f}" if r["build_time_s"] is not None else "N/A"
        pm = f"{r['peak_mem_gb']:.2f}" if r["peak_mem_gb"] is not None else "N/A"
        st = f"{r['speedup_total']:.2f}x" if r["speedup_total"] is not None else "N/A"
        nk = f"{r['nk_breakeven']:.2f}" if r["nk_breakeven"] is not None else "N/A"
        lines.append(f"| {r['system']} | {old_b} | **{new_b}** | `{r['build_provenance']}` | {pm} | {st} | {nk} | {r['build_method']} |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Audit measured vs extrapolated provenance & backfill build_time_s.")
    p.add_argument("--csv", type=Path, default=Path("docs/data/results.csv"))
    p.add_argument("--perf-summary", type=Path)
    p.add_argument("--out-perf-json", type=Path)
    p.add_argument("--out-perf-md", type=Path)
    p.add_argument("--cold-runs-dir", type=Path)
    p.add_argument("--out-backfill-json", type=Path)
    p.add_argument("--out-backfill-md", type=Path)
    args = p.parse_args(argv)
    if args.perf_summary:
        annotate_perf_bench_summary(args.perf_summary, args.out_perf_json or args.perf_summary, args.out_perf_md or args.perf_summary.with_suffix(".md"))
    if args.out_backfill_json:
        audit = audit_csv_rows(args.csv, cold_runs_dir=args.cold_runs_dir, perf_summary_path=args.perf_summary)
        args.out_backfill_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_backfill_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.out_backfill_md:
            write_backfill_md(audit, args.out_backfill_md)
        c = audit["counts"]
        print(f"[audit] rows={c['total_rows']} measured={c['measured_cold']} reconstructed={c['reconstructed_cold']} unresolved={c['unresolved']} patches={c['patches_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
