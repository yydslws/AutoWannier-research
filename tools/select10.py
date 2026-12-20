#!/usr/bin/env python3
"""Task 36: choose a metal model for an RMS target (10 meV) without trading completeness for RMS.

Input: rows written by tools/metal_table.py --out (task-35 edge-buffered metrics on the INTERNAL
points; the off-grid block is only printed afterwards for comparison). Rules, in order:

1. complete & accurate: internal RMS <= tol and no confirmed in-window true spurious/missing level.
   Several -> equal near-E_F behaviour first, then the cheaper one (smaller NW, then wall time):
   no Pareto pre-filter on RMS, so a cheap compliant model is never dropped.
2. nothing complete: order by near-E_F (E_F +- 50 meV) true defects, then all true defects in the
   window, then RMS. The best one is chosen if RMS <= tol (`accept_with_defects`, defects listed);
   if the most complete candidate is above tol while a lower-RMS one exists, both are kept
   (`keep_both`) and the complete one is flagged as the one to repair.
Many spurious levels are never offset by a low RMS: a candidate's true-defect rank always comes first.

usage: select10.py --tol 10 table.json [table2.json ...]   (each file = one system)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def key_defects(r):
    e = r["internal_edge"]
    return (e["loc_spur"] + e["loc_miss"], e["spur"] + e["miss"])


def choose(rows, tol):
    for r in rows:
        e = r["internal_edge"]
        r["_clean"] = e["spur"] == 0 and e["miss"] == 0
        r["_ok"] = e["rms_meV"] <= tol
    cheap = lambda r: (int(r.get("nw") or 0), float(r.get("wall_s") or 0.0))
    clean = [r for r in rows if r["_clean"] and r["_ok"]]
    if clean:
        best = min(clean, key=lambda r: (key_defects(r)[0], cheap(r)))
        return {"decision": "accept", "winner": best["label"], "reason": "RMS within target and no true in-window defect"}
    ranked = sorted(rows, key=lambda r: (*key_defects(r), r["internal_edge"]["rms_meV"]))
    top = ranked[0]
    # among candidates with the same defect rank prefer the cheaper one
    same = [r for r in ranked if key_defects(r) == key_defects(top) and r["_ok"]]
    if same:
        best = min(same, key=cheap)
        return {"decision": "accept_with_defects", "winner": best["label"],
                "defects": {"near_EF": key_defects(best)[0], "window": key_defects(best)[1]},
                "reason": "no defect-free candidate; fewest near-E_F then window defects, RMS within target, cheapest"}
    low = min(rows, key=lambda r: r["internal_edge"]["rms_meV"])
    return {"decision": "keep_both", "complete": top["label"], "low_rms": low["label"],
            "reason": f"most complete candidate above {tol} meV: keep both, repair the complete one"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tol", type=float, default=10.0)
    ap.add_argument("tables", nargs="+")
    a = ap.parse_args(argv)
    for t in a.tables:
        rows = json.loads(Path(t).read_text())
        d = choose(rows, a.tol)
        print(f"== {t}: {json.dumps(d, ensure_ascii=False)}")
        for r in sorted(rows, key=lambda r: (*key_defects(r), r["internal_edge"]["rms_meV"])):
            i, o = r["internal_edge"], r.get("offgrid_edge")
            print(f"   {r['label']:22s} NW={r.get('nw')} internal RMS {i['rms_meV']:.2f} true sp/ms {i['spur']}/{i['miss']} "
                  f"nearEF {i['loc_spur']}/{i['loc_miss']} | offgrid " +
                  (f"RMS {o['rms_meV']:.2f} true sp/ms {o['spur']}/{o['miss']} nearEF {o['loc_spur']}/{o['loc_miss']}" if o else "-"))


if __name__ == "__main__":
    main()
