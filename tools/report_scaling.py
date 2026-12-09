#!/usr/bin/env python3
"""Generate verified cross-scale benchmark table (TBG76 -> TBG148 -> TBG1084 -> TBG3676 -> TBG11164)
with explicit separation of per-k eigensolve, cold-start total equivalent time, and warm-cache modeling time."""
import json
from pathlib import Path

DATA = Path("/home/public/dftcourse3/liwensheng/autowannier-data")

# (label, atoms, n_ao, h_source, report_path, per_k_solve_s, cold_equiv_s, fallback)
ENTRIES = [
    ("TBG76 (pz 76 WF, 6x6)", 76, 988, "DFT H", None, 2.5, 893.8,
     {"nw": 76, "rms": 0.297, "max": 2.192, "ghosts": 0, "warm_s": 893.8, "gib": 5.50}),
    ("TBG76 (few-band 40 WF, 6x6)", 76, 988, "DFT H",
     DATA / "regression-stage0-out/TBG76/out/report.json", 2.5, 400.0, None),
    ("TBG148 (few-band 48 WF, 6x6)", 148, 1924, "DFT H",
     DATA / "p3-generality-out/TBG148_2D_sc/out/report.json", 8.0, 1286.5, None),
    ("TBG1084 (few-band 48 WF, 4x4)", 1084, 14092, "DeepH H_pred",
     DATA / "tbg1084-sub1mev/out/report.json", 42.0, 1300.0, None),
    ("TBG1084 (few-band 32 WF, 6x6)", 1084, 14092, "DeepH H_pred",
     DATA / "tbg1084-6x6-run/out/report.json", 42.0, 7246.1, None),
    ("TBG3676 (few-band 40 WF, 4x4)", 3676, 47788, "DeepH H_pred (18A halo)",
     DATA / "tbg3676-4x4-run/out/report.json", 240.0, 9283.8, None),
    ("TBG11164 (few-band 24 WF, 4x4)", 11164, 145132, "DeepH H_pred (18A halo)",
     DATA / "tbg11164-trs-run/out-bench-new/report.json", 1560.0, 28029.0, None),
    ("TBG11164 (few-band 24 WF, 6x6)", 11164, 145132, "DeepH H_pred (18A halo)",
     DATA / "tbg11164-6x6-run/out-conv/report.json", 649.7, 26500.0, None),
]

def fmt_dur(sec):
    if sec is None:
        return "-"
    if sec < 120:
        return f"{sec:.0f}s"
    if sec < 7200:
        return f"{sec/60:.1f}m"
    return f"{sec/3600:.2f}h"

print("| 体系 | 原子数 | N_ao | N_wann | 降维比 | H 来源 | RMS (meV) | Max (meV) | 假带 | 单 k 点求解 | 冷启动单节点等效 | 热缓存建模 | 峰值 (GiB) |")
print("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
for name, nat, nao, hsrc, rpath, per_k, cold_s, fb in ENTRIES:
    if rpath is not None and rpath.exists():
        d = json.loads(rpath.read_text())
        nw = d.get("num_wann")
        rms = d.get("target_rms_meV")
        mx = d.get("target_max_meV")
        g = d.get("excess_window_states")
        if g is None:
            g = d.get("unmatched_inside_target_span")
        elap = d.get("elapsed_seconds")
        sol = d.get("solve_seconds") or 0.0
        warm_s = max(0.0, elap - sol) if elap is not None else None
        rss = d.get("peak_julia_rss_bytes")
        gib = rss / (2**30) if rss else None
    elif fb is not None:
        nw, rms, mx, g, warm_s, gib = fb["nw"], fb["rms"], fb["max"], fb["ghosts"], fb["warm_s"], fb["gib"]
    else:
        continue
    ratio = f"{nao / nw:.1f}x" if nw else "-"
    print(f"| {name} | {nat} | {nao} | {nw or '-'} | {ratio} | {hsrc} | "
          f"{rms:.3f} | {mx:.3f} | {g} | {fmt_dur(per_k)} | {fmt_dur(cold_s)} | {fmt_dur(warm_s)} | {gib:.2f} |")
