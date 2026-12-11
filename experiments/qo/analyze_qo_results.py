#!/usr/bin/env python3
"""Summarize experiment X1 (QO prototype) results against V-group baseline."""
import json
import sys
from pathlib import Path
from statistics import median


def main():
    if len(sys.argv) < 2:
        print("Usage: analyze_qo_results.py <all_qo_summary.json>")
        sys.exit(1)
    data = json.loads(Path(sys.argv[1]).read_text())
    print(f"Loaded {len(data)} cases\n")

    families = [
        ("a_min_val_nomlwf", "(a) min-val"),
        ("a_min_val_mlwf", "(a) min-val+MLWF"),
        ("b_pdwf_1_nomlwf", "(b1) PDWF#1"),
        ("b_pdwf_1_mlwf", "(b1) PDWF#1+MLWF"),
        ("b_pdwf_2_nomlwf", "(b2) PDWF#2"),
        ("b_pdwf_2_mlwf", "(b2) PDWF#2+MLWF"),
        ("b_pdwf_3_nomlwf", "(b3) PDWF#3"),
        ("b_pdwf_3_mlwf", "(b3) PDWF#3+MLWF"),
        ("c_min_plus_b1_nomlwf", "(c) a+b1"),
        ("c_min_plus_b1_mlwf", "(c) a+b1+MLWF"),
    ]

    # Build lookup
    by_case = {}
    for cs in data:
        vmap = {v["variant"]: v for v in cs["variants"]}
        by_case[cs["case"]] = (cs, vmap)

    print("=== Summary by variant (5 meV, 0 ghosts) ===")
    print(f"{'Variant':22s} | {'All':7s} | {'Metal':7s} | {'Semi':7s} | {'Med RMS':8s} | {'Med t_algo/V':12s} | {'Med t_e2e/V':11s}")
    print("-" * 92)
    for key, label in families:
        tot = passed = m_tot = m_pass = s_tot = s_pass = 0
        rms_list = []
        ratio_algo = []
        ratio_e2e = []
        for cs in data:
            vmap = {v["variant"]: v for v in cs["variants"]}
            if key not in vmap:
                continue
            v = vmap[key]
            tot += 1
            is_m = cs["material_class"] == "metal"
            if is_m:
                m_tot += 1
            else:
                s_tot += 1
            if v.get("status") == "passed":
                passed += 1
                if is_m:
                    m_pass += 1
                else:
                    s_pass += 1
            if v.get("holdout_rms_meV") is not None:
                rms_list.append(v["holdout_rms_meV"])
            vt = cs["v_baseline"].get("elapsed_seconds")
            tm = v.get("timing", {})
            if vt and vt > 0:
                if tm.get("single_shot_algo_s") is not None:
                    ratio_algo.append(tm["single_shot_algo_s"] / vt)
                if tm.get("single_shot_e2e_s") is not None:
                    ratio_e2e.append(tm["single_shot_e2e_s"] / vt)
        med_r = f"{median(rms_list):.2f}" if rms_list else "NA"
        med_a = f"{median(ratio_algo):.3f}x" if ratio_algo else "NA"
        med_e = f"{median(ratio_e2e):.3f}x" if ratio_e2e else "NA"
        print(f"{label:22s} | {passed:2d}/{tot:<4d} | {m_pass:2d}/{m_tot:<4d} | {s_pass:2d}/{s_tot:<4d} | {med_r:8s} | {med_a:12s} | {med_e:11s}")

    # Best of (b1..b3) per case
    for mlwf_suf, label in [("nomlwf", "(b) best-of-3"), ("mlwf", "(b) best-of-3+MLWF")]:
        tot = passed = m_tot = m_pass = s_tot = s_pass = 0
        for cs in data:
            vmap = {v["variant"]: v for v in cs["variants"]}
            cands = [vmap[f"b_pdwf_{i}_{mlwf_suf}"] for i in (1, 2, 3) if f"b_pdwf_{i}_{mlwf_suf}" in vmap]
            if not cands:
                continue
            tot += 1
            is_m = cs["material_class"] == "metal"
            if is_m: m_tot += 1
            else: s_tot += 1
            # Choose by selection set (like a real controller) and also check oracle
            sel_best = min(cands, key=lambda x: (x.get("selection_ghosts", 999), x.get("selection_rms_meV") if x.get("selection_rms_meV") is not None else 1e9))
            if sel_best.get("status") == "passed":
                passed += 1
                if is_m: m_pass += 1
                else: s_pass += 1
        print(f"{label:22s} | {passed:2d}/{tot:<4d} | {m_pass:2d}/{m_tot:<4d} | {s_pass:2d}/{s_tot:<4d} | (by selection)")


if __name__ == "__main__":
    main()
