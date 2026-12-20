#!/usr/bin/env python3
"""Task 29: internal model selection that sees near-E_F errors AND window-edge crossings.

One matcher for every count (strict window, order-preserving 1-to-1, `offgrid_metrics`), so
raw counts, edge crossings and non-edge defects never come from two different scorers.
Per internal k-point and candidate:
  raw spurious / missing      window-count difference (as the off-grid scorer reports it)
  edge crossings, per side    count-based: the part of the count difference that disappears
                              when that window edge is moved by `edge_tol` (shrunk for the side
                              being counted, widened for the other spectrum); never subtracted
                              when the point has no AO data outside the window
  non-edge spurious / missing raw minus the edge parts
  local (E_F +- `local_half`) the same decomposition in the narrow window around E_F
  RMS, P95, max, large pairs  over matched pairs; `large pairs` (> `swap_meV`) exposes a
                              lost-one/gained-one swap that leaves the counts at 0/0
Counts are also given per target state so point sets of different size compare.

Internal points = the selection k-path of reference.json + general points (`points`
subcommand) whose AO spectra come from eval_offgrid.py --save-ao-ref. The 12 final
off-grid points (seed 20261215) are excluded by construction and never used here.

Selection (`select`): keep the Pareto set over (RMS, max, local defects, non-edge defects);
among candidates within tolerance order by local defects, non-edge defects, P95, max, edge
crossings, wall time. If none is within tolerance, return the lowest-error and the
lowest-defect candidate (one each) with the trade-off, instead of a single winner.

usage:
  metal_select.py points --ref reference.json --kmesh 4,4,4 --n 8 --seed 20261221 --out pts.json
  metal_select.py score  --ref reference.json [--ao-ref general.json] --tol 5 --models D1 D2 ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

TOOLS = Path(__file__).resolve().parent
for p in (str(TOOLS.parent), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)
from offgrid_metrics import match_1to1_order_preserving  # noqa: E402


def decompose_k(ao_full, wan, wlo, whi, edge_tol=0.05, swap_meV=50.0, ao_outside_known=True):
    """Strict-window decomposition at one k (absolute eV).

    Raw counts and errors come from the order-preserving 1-to-1 matcher. The edge / non-edge
    split is count based (independent of WHICH level the matcher leaves unmatched, which in a
    dense metal spectrum is arbitrary): a defect is non-edge only if it survives shrinking the
    window by `edge_tol` on the side being counted and widening it on the other side;
    the per-side share is what fixing that one edge removes.
    """
    ao = np.sort(np.asarray(ao_full, float))
    w = np.sort(np.asarray(wan, float))
    n = lambda x, lo, hi: int(np.count_nonzero((x >= lo) & (x <= hi)))
    a_in = ao[(ao >= wlo) & (ao <= whi)]
    w_in = w[(w >= wlo) & (w <= whi)]
    mi, mj = match_1to1_order_preserving(a_in, w_in)
    errs = (w_in[mj] - a_in[mi]) * 1000.0 if len(mi) else np.zeros(0)
    t = float(edge_tol)
    nA, nW = len(a_in), len(w_in)
    sp, ms = max(0, nW - nA), max(0, nA - nW)
    if ao_outside_known:
        sp_core = max(0, n(w, wlo + t, whi - t) - n(ao, wlo - t, whi + t))
        sp_hi = sp - max(0, n(w, wlo, whi - t) - n(ao, wlo, whi + t))
    else:  # no AO data outside the window: nothing is attributed to the edges
        sp_core, sp_hi = sp, 0
    ms_core = max(0, n(ao, wlo + t, whi - t) - n(w, wlo - t, whi + t))
    ms_hi = ms - max(0, n(ao, wlo, whi - t) - n(w, wlo, whi + t))
    sp_hi = min(max(0, sp_hi), sp - sp_core)
    ms_hi = min(max(0, ms_hi), ms - ms_core)
    return {"n_target": nA, "sp": sp, "ms": ms, "errs": errs,
            "sp_core": sp_core, "ms_core": ms_core,
            "sp_hi": sp_hi, "sp_lo": sp - sp_core - sp_hi,
            "ms_hi": ms_hi, "ms_lo": ms - ms_core - ms_hi,
            "large": int(np.sum(np.abs(errs) > swap_meV))}


def score_candidate(points, ao_full, wan, win, ef, local_half=0.05, edge_tol=0.05, swap_meV=50.0,
                    outside_known=None) -> Dict[str, Any]:
    wlo, whi = win
    tot = {k: 0 for k in ("n_target", "sp", "ms", "sp_lo", "sp_hi", "ms_lo", "ms_hi", "sp_core", "ms_core", "large")}
    loc = {k: 0 for k in ("n_target", "sp", "ms", "sp_core", "ms_core")}
    errs: List[float] = []
    worst = (0.0, None)
    for i, k in enumerate(points):
        known = True if outside_known is None else bool(outside_known[i])
        d = decompose_k(ao_full[i], wan[i], wlo, whi, edge_tol, swap_meV, known)
        for key in tot:
            tot[key] += d[key]
        errs.extend(d["errs"].tolist())
        if len(d["errs"]) and np.max(np.abs(d["errs"])) > worst[0]:
            worst = (float(np.max(np.abs(d["errs"]))), [round(float(x), 4) for x in k])
        dl = decompose_k(ao_full[i], wan[i], ef - local_half, ef + local_half, min(edge_tol, local_half / 2), swap_meV, True)
        for key in loc:
            loc[key] += dl[key]
    e = np.abs(np.asarray(errs)) if errs else np.zeros(1)
    nt = max(1, tot["n_target"])
    return {
        **tot,
        "rms_meV": float(np.sqrt(np.mean(e ** 2))), "p95_meV": float(np.percentile(e, 95)), "max_meV": float(np.max(e)),
        "worst_k": worst[1],
        "edge": tot["sp_lo"] + tot["sp_hi"] + tot["ms_lo"] + tot["ms_hi"],
        "core_defects": tot["sp_core"] + tot["ms_core"],
        "core_per_target": (tot["sp_core"] + tot["ms_core"]) / nt,
        # the local window's edges sit inside the band continuum, so only its non-edge defects count
        "local": {**loc, "defects": loc["sp_core"] + loc["ms_core"]},
    }


def _dominates(a, b, keys):
    return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)


def select(cands: Sequence[Dict[str, Any]], tol_meV: float) -> Dict[str, Any]:
    """Pareto set, then lexicographic order inside the tolerance, else the two-sided trade-off."""
    for c in cands:
        c["_loc"] = c["local"]["defects"]
    keys = ("rms_meV", "max_meV", "_loc", "core_defects")
    front = [c for c in cands if not any(_dominates(o, c, keys) for o in cands if o is not c)]
    ok = [c for c in front if c["rms_meV"] <= tol_meV]
    order = lambda c: (c["_loc"], c["core_defects"], c["p95_meV"], c["max_meV"], c["edge"], c.get("wall_s") or 0.0)
    res = {"pareto": [c["label"] for c in front]}
    if ok:
        best = min(ok, key=order)
        res.update(decision="accept", winner=best["label"], reason="within tolerance; fewest local, then non-edge defects")
    else:
        low_err = min(front, key=lambda c: (c["rms_meV"], c["max_meV"]))
        low_def = min(front, key=lambda c: (c["_loc"] + c["core_defects"], c["rms_meV"]))
        res.update(decision="trade_off", low_error=low_err["label"], low_defect=low_def["label"],
                   reason=f"no candidate within {tol_meV} meV: keep both, fix by error source once")
    for c in cands:
        c.pop("_loc", None)
    return res


def _canon(k):
    k = np.mod(np.round(np.asarray(k, float), 6), 1.0)
    k[np.isclose(k, 1.0)] = 0.0
    return k


def load_internal(ref_path: Path, ao_ref: Optional[Path]):
    r = json.loads(Path(ref_path).read_text())
    pts = [list(map(float, k)) for k in r["points"]]
    ao = [list(map(float, x)) for x in r["ref_full"]]
    src = ["selection"] * len(pts)
    if ao_ref is not None:
        g = json.loads(Path(ao_ref).read_text())
        seen = [_canon(k) for k in pts]
        for k, a in zip(g["kpoints"], g["ao_full_eV"]):
            ck = _canon(k)
            if any(np.allclose(ck, s, atol=1e-5) or np.allclose(_canon(-np.asarray(k)), s, atol=1e-5) for s in seen):
                continue
            seen.append(ck)
            pts.append(list(map(float, k))); ao.append(list(map(float, a))); src.append("general")
    win = tuple(r["window"])
    ef = float(r.get("true_ef") or r["ef"])
    # AO data outside the window is "known" at a point when the solved spectrum extends past both edges
    known = [len(a) > 0 and min(a) < win[0] and max(a) > win[1] for a in ao]
    return {"points": pts, "ao_full": ao, "source": src, "window": win, "ef": ef, "outside_known": known}


def cmd_points(a):
    from offgrid_kpoints import DEFAULT_SEED, generate_offgrid_kpoints
    r = json.loads(Path(a.ref).read_text())
    km = [int(x) for x in a.kmesh.split(",")]
    sel = np.asarray(r["points"], float)
    final = generate_offgrid_kpoints(km, n_k=12, exclude_kpts=sel, seed=DEFAULT_SEED, check_trs=True)
    excl = np.vstack([sel, final])
    pts = generate_offgrid_kpoints(km, n_k=a.n, exclude_kpts=excl, seed=a.seed, check_trs=True)
    Path(a.out).write_text(json.dumps({"kpoints": pts.tolist(), "seed": a.seed, "excluded_final_seed": DEFAULT_SEED,
                                       "kmesh": km}, indent=1))
    print(f"wrote {len(pts)} points to {a.out}")


def cmd_score(a):
    from offgrid_kpoints import eval_wannier_bands, load_hr_dat
    ref = load_internal(Path(a.ref), Path(a.ao_ref) if a.ao_ref else None)
    if a.edge_tol is None:
        a.edge_tol = 3.0 * a.tol / 1000.0
    kp = np.asarray(ref["points"], float)
    cands = []
    for d in a.models:
        d = Path(d)
        if not (d / "wannier90_hr.dat").is_file():
            continue
        _, R, deg, H = load_hr_dat(d / "wannier90_hr.dat")
        wan = eval_wannier_bands(R, deg, H, kp)
        s = score_candidate(ref["points"], ref["ao_full"], wan, ref["window"], ref["ef"],
                            a.local_half, a.edge_tol, a.swap_meV, ref["outside_known"])
        rep = json.loads((d / "report.json").read_text()) if (d / "report.json").is_file() else {}
        s.update(label=d.name, model_dir=str(d), wall_s=rep.get("elapsed_seconds"),
                 nw=rep.get("parameters", {}).get("num_wann") or rep.get("num_wann"))
        cands.append(s)
    out = {"n_points": len(kp), "edge_tol_eV": a.edge_tol, "local_half_eV": a.local_half, "sources": {s: ref["source"].count(s) for s in set(ref["source"])},
           "window": ref["window"], "ef": ref["ef"], "tol_meV": a.tol, "candidates": cands,
           "selection": select(cands, a.tol)}
    txt = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    hdr = f"{'label':26s} {'RMS':>6s} {'P95':>6s} {'max':>6s} {'sp/ms':>9s} {'edge sp lo/hi ms lo/hi':>23s} {'core sp/ms':>10s} {'loc core':>11s} big"
    print(hdr)
    for c in cands:
        print(f"{c['label'][:26]:26s} {c['rms_meV']:6.2f} {c['p95_meV']:6.2f} {c['max_meV']:6.1f} {c['sp']:4d}/{c['ms']:<4d} "
              f"{c['sp_lo']:5d}/{c['sp_hi']:<4d}{c['ms_lo']:5d}/{c['ms_hi']:<6d} {c['sp_core']:4d}/{c['ms_core']:<5d} "
              f"{c['local']['sp_core']:5d}/{c['local']['ms_core']:<5d} {c['large']}")
    print(json.dumps(out["selection"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("points"); p.add_argument("--ref", required=True); p.add_argument("--kmesh", required=True)
    p.add_argument("--n", type=int, default=8); p.add_argument("--seed", type=int, default=20261221); p.add_argument("--out", required=True)
    s = sub.add_parser("score"); s.add_argument("--ref", required=True); s.add_argument("--ao-ref"); s.add_argument("--tol", type=float, default=5.0)
    s.add_argument("--local-half", type=float, default=0.05); s.add_argument("--edge-tol", type=float, default=None, help="eV; default 3 x tol (a dense metal spectrum always has AO levels within 50 meV of an edge)")
    s.add_argument("--swap-meV", type=float, default=50.0); s.add_argument("--out"); s.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args(argv)
    {"points": cmd_points, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
