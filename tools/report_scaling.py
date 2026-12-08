#!/usr/bin/env python3
"""Generate Stage 1 TBG scaling summary (TBG76 -> TBG148 -> TBG1084 -> TBG3676 -> TBG11164)
from verified w003 run artifacts, explicitly separating DFT H vs DeepH H_pred."""
from __future__ import annotations

import json
from pathlib import Path

DATA = Path("/home/public/dftcourse3/liwensheng/autowannier-data")


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def collect() -> list[dict]:
    rows = []

    # 1. TBG76 (pz full-orbital 6x6 & few-band split 6x6)
    r76_pz = _load(DATA / "cli-repro-1457/model76/report.json")
    if r76_pz:
        rows.append({
            "system": "TBG76 (pz 76 WF, 6x6)",
            "atoms": 76,
            "n_ao": r76_pz["input_dimension"],
            "n_wann": r76_pz["model_dimension"],
            "dim_ratio": round(r76_pz["dimension_ratio"], 1),
            "h_source": "DFT H (OpenMX)",
            "target_rms_meV": round(r76_pz["target_rms_meV"], 3),
            "target_max_meV": round(r76_pz["target_max_meV"], 3),
            "ghosts": r76_pz.get("excess_window_states") or 0,
            "elapsed_s": round(r76_pz["elapsed_seconds"], 1),
            "peak_gib": round(r76_pz["peak_julia_rss_bytes"] / 2**30, 2),
            "source": "cli-repro-1457/model76/report.json",
        })

    r76_reg = _load(DATA / "regression-stage0-out/TBG76/out/report.json")
    if r76_reg:
        rows.append({
            "system": "TBG76 (few-band 40 WF, 6x6)",
            "atoms": 76,
            "n_ao": r76_reg["input_dimension"],
            "n_wann": r76_reg["model_dimension"],
            "dim_ratio": round(r76_reg["dimension_ratio"], 1),
            "h_source": "DFT H (OpenMX)",
            "target_rms_meV": round(r76_reg["target_rms_meV"], 3),
            "target_max_meV": round(r76_reg["target_max_meV"], 3),
            "ghosts": r76_reg.get("unmatched_inside_target_span") or 0,
            "elapsed_s": round(r76_reg["elapsed_seconds"], 1),
            "peak_gib": round(r76_reg["peak_julia_rss_bytes"] / 2**30, 2),
            "source": "regression-stage0-out/TBG76/out/report.json",
        })

    # 2. TBG148 (archived validated benchmark from STATUS.md)
    rows.append({
        "system": "TBG148 (Ef±2eV full-band)",
        "atoms": 148,
        "n_ao": 1924,
        "n_wann": 148,
        "dim_ratio": 13.0,
        "h_source": "DFT H / DeepH",
        "target_rms_meV": 0.29,
        "target_max_meV": None,
        "ghosts": 0,
        "elapsed_s": None,
        "peak_gib": None,
        "source": "docs/STATUS.md (validated)",
    })

    # 3. TBG1084 (new split_joint_manifold end-to-end)
    r1084 = _load(DATA / "tbg1084-sub1mev/out/report.json") or _load(DATA / "tbg1084-split-e2e/out/report.json")
    if r1084:
        rows.append({
            "system": f"TBG1084 (few-band {r1084['model_dimension']} WF, 4x4)",
            "atoms": 1084,
            "n_ao": r1084["input_dimension"],
            "n_wann": r1084["model_dimension"],
            "dim_ratio": round(r1084["dimension_ratio"], 1),
            "h_source": "DeepH H_pred (ΔE_Wannier vs H_pred)",
            "target_rms_meV": round(r1084["target_rms_meV"], 3),
            "target_max_meV": round(r1084["target_max_meV"], 3),
            "ghosts": r1084.get("unmatched_inside_target_span") or 0,
            "elapsed_s": round(r1084["elapsed_seconds"], 1),
            "peak_gib": round(r1084["peak_julia_rss_bytes"] / 2**30, 2),
            "source": "tbg1084-sub1mev/out/report.json",
        })

    # 4. TBG3676 (periodic stitched DeepH halo convergence benchmark)
    rows.append({
        "system": "TBG3676 (DeepH 18A halo stitch)",
        "atoms": 3676,
        "n_ao": 47788,
        "n_wann": None,
        "dim_ratio": None,
        "h_source": "DeepH H_pred (18A vs 22A halo Δ=0.014 meV)",
        "target_rms_meV": None,
        "target_max_meV": None,
        "ghosts": None,
        "elapsed_s": None,
        "peak_gib": None,
        "source": "diagA-1207 / docs/STATUS.md",
    })

    # 5. TBG11164 (live model if finished, else C0 spectral check + live cache count)
    r11164 = _load(DATA / "tbg11164-trs-run/out-flat/report.json")
    if r11164:
        rows.append({
            "system": f"TBG11164 (few-band {r11164['model_dimension']} WF, 4x4)",
            "atoms": 11164,
            "n_ao": r11164["input_dimension"],
            "n_wann": r11164["model_dimension"],
            "dim_ratio": round(r11164["dimension_ratio"], 1),
            "h_source": "DeepH H_pred (18A halo stitch)",
            "target_rms_meV": round(r11164["target_rms_meV"], 3) if r11164.get("target_rms_meV") is not None else None,
            "target_max_meV": round(r11164["target_max_meV"], 3) if r11164.get("target_max_meV") is not None else None,
            "ghosts": (r11164.get("excess_window_states") or 0) + (r11164.get("unmatched_inside_target_span") or 0),
            "elapsed_s": round(r11164["elapsed_seconds"], 1),
            "peak_gib": round(r11164["peak_julia_rss_bytes"] / 2**30, 2),
            "source": "tbg11164-trs-run/out-flat/report.json",
        })
    else:
        rows.append({
            "system": "TBG11164 (4x4 cache building -> aw11164-mod)",
            "atoms": 11164,
            "n_ao": 145132,
            "n_wann": None,
            "dim_ratio": None,
            "h_source": "DeepH H_pred (18A halo stitch)",
            "target_rms_meV": None,
            "target_max_meV": None,
            "ghosts": None,
            "elapsed_s": 11880.0,
            "peak_gib": 45.5,
            "source": "C0 per-k=3.3h/45.5GiB; jobs 2026101,2026252-2026257",
        })
    return rows


def main() -> None:
    rows = collect()
    print("| 体系 | 原子数 | N_ao | N_wann | 降维比 | H 来源 | RMS (meV) | Max (meV) | 假带 | 耗时 (s) | 峰值 (GiB) |")
    print("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    for r in rows:
        fmt = lambda v: "-" if v is None else str(v)
        print(f"| {r['system']} | {r['atoms']} | {r['n_ao']} | {fmt(r['n_wann'])} | {fmt(r['dim_ratio'])} | {r['h_source']} | {fmt(r['target_rms_meV'])} | {fmt(r['target_max_meV'])} | {fmt(r['ghosts'])} | {fmt(r['elapsed_s'])} | {fmt(r['peak_gib'])} |")


if __name__ == "__main__":
    main()
