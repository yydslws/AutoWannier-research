#!/usr/bin/env python3
"""Task 28-32 deliverable: one table per system with the actual setup, internal (selection) and
final off-grid metrics, both decomposed by the same matcher (tools/metal_select.py).

Off-grid AO spectra are not stored in eval_offgrid.json; the final 12 points are regenerated
exactly as eval_offgrid.py does (seed 20261215, selection points excluded) and read from the
eval cache (k_*.h5, the outer NB of the model). Wall time is report.json elapsed_seconds; the
`ao` column says whether build AO solves came from the cache (warm) or were solved (cold).

usage: metal_table.py --ref reference.json --ao-ref internal.json --eval-cache DIR --tol 5 --models D1 D2 ...
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

TOOLS = Path(__file__).resolve().parent
for p in (str(TOOLS.parent), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)
from edge_match import score_edge  # noqa: E402
from metal_select import _canon, load_internal, score_candidate  # noqa: E402
from offgrid_kpoints import DEFAULT_SEED, eval_wannier_bands, generate_offgrid_kpoints, load_hr_dat  # noqa: E402


def _cache_spectra(cdir):
    spec = {}
    for f in glob.glob(os.path.join(cdir, "**", "k_*.h5"), recursive=True):
        with h5py.File(f, "r") as h:
            k, e = h["k"][()], np.array(h["energy"][()])
        for kk in (k, -np.asarray(k)):
            key = tuple(np.round(_canon(kk), 5))
            if key not in spec or len(e) > len(spec[key]):
                spec[key] = e
    return spec


def setup_of(d):
    c = json.loads((d / "scdm_config.json").read_text()) if (d / "scdm_config.json").is_file() else {}
    r = json.loads((d / "report.json").read_text())
    p = r.get("parameters", {})
    g = lambda k, dflt=None: c.get(k, p.get(k, dflt))
    m = json.loads((d / "metrics.json").read_text()) if (d / "metrics.json").is_file() else {}
    cs = r.get("cache_stats", {})
    return {"mode": m.get("subspace_opt_mode_effective") or g("subspace_opt_mode"), "nb": r.get("outer_nb") or g("num_band"),
            "nw": g("num_wann") or m.get("num_wann"), "kmesh": r.get("kmesh") or p.get("kmesh"),
            "wall_s": r.get("elapsed_seconds"), "ao": "warm" if int(cs.get("eigen_misses", 1) or 0) == 0 else "cold",
            "split_plan": m.get("split_plan")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--ao-ref"); ap.add_argument("--eval-cache", required=True)
    ap.add_argument("--tol", type=float, default=5.0); ap.add_argument("--out"); ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--edge-tol", type=float, default=None, help="eV; default 3 x tol (task 29); task 35 uses 0.015 explicitly")
    ap.add_argument("--max-in", type=float, default=0.050, help="eV, largest in-window pair (task 35)")
    ap.add_argument("--legacy", action="store_true", help="print the task-29 count-based table instead of the task-35 one")
    a = ap.parse_args(argv)
    ref = load_internal(Path(a.ref), Path(a.ao_ref) if a.ao_ref else None)
    sel = np.asarray(json.loads(Path(a.ref).read_text())["points"], float)
    spec = _cache_spectra(a.eval_cache)
    edge = a.edge_tol if a.edge_tol is not None else 3.0 * a.tol / 1000.0
    rows = []
    for d in map(Path, a.models):
        if not (d / "wannier90_hr.dat").is_file():
            continue
        st = setup_of(d)
        _, R, deg, H = load_hr_dat(d / "wannier90_hr.dat")
        wi = eval_wannier_bands(R, deg, H, np.asarray(ref["points"], float))
        si = score_candidate(ref["points"], ref["ao_full"], wi, ref["window"], ref["ef"], 0.05, edge, 50.0, ref["outside_known"])
        ei = score_edge(ref["points"], ref["ao_full"], wi, ref["window"], ref["ef"], edge, a.max_in, 0.05, ref["outside_known"])
        km = st["kmesh"] or [4, 4, 4]
        fk = generate_offgrid_kpoints(km, n_k=12, exclude_kpts=sel, seed=DEFAULT_SEED, check_trs=True)
        ao = [spec.get(tuple(np.round(_canon(k), 5))) for k in fk]
        so = None
        if all(x is not None for x in ao):
            wo = eval_wannier_bands(R, deg, H, fk)
            known = [min(x) < ref["window"][0] and max(x) > ref["window"][1] for x in ao]
            so = score_candidate(fk.tolist(), ao, wo, ref["window"], ref["ef"], 0.05, edge, 50.0, known)
            eo = score_edge(fk.tolist(), ao, wo, ref["window"], ref["ef"], edge, a.max_in, 0.05, known)
        else:
            eo = None
        rows.append({"label": d.name, "dir": str(d), **st, "internal": si, "offgrid": so, "internal_edge": ei, "offgrid_edge": eo})
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1, default=float))
    if not a.legacy:
        print("| 模型 | 模式 | NB | NW | 网格 | 内部 RMS/max | 内部 严格伪/漏 | 内部 真伪/真漏 | 内部 E_F±50 伪/漏 | 内部 跨界 下/上 | 内部 疑似错配 | "
              "离网 RMS/max | 离网 严格伪/漏 | 离网 真伪/真漏 | 离网 E_F±50 伪/漏 | 离网 跨界 下/上 | 墙钟 s | AO |")
        print("|" + "---|" * 18)
        g = lambda e: (f"{e['rms_meV']:.2f}/{e['max_meV']:.1f} | {e['strict_sp']}/{e['strict_ms']} | {e['spur']}/{e['miss']} | "
                       f"{e['loc_spur']}/{e['loc_miss']} | {e['cross_lo']}/{e['cross_hi']}")
        for r in rows:
            i, o = r["internal_edge"], r["offgrid_edge"]
            mode = {"split_joint_manifold": "Split", "joint_manifold": "Joint"}.get(r["mode"], r["mode"])
            oo = g(o) if o else "– | – | – | – | –"
            print(f"| {r['label']} | {mode} | {r['nb']} | {r['nw']} | {'x'.join(map(str, r['kmesh'] or []))} | {g(i)} | {i['suspect']} | "
                  f"{oo} | {(r['wall_s'] or 0):.0f} | {r['ao']} |")
        return
    hdr = ("| 模型 | 模式 | NB | NW | 网格 | 内部 RMS/max | 内部 伪(边界 下/上) | 内部 漏(边界 下/上) | "
           "离网 RMS/max | 离网 伪(边界 下/上) | 离网 漏(边界 下/上) | 墙钟 s | AO |")
    print(hdr); print("|" + "---|" * 13)
    f = lambda s, k: f"{s[k]}({s[k + '_lo']}/{s[k + '_hi']})"
    for r in rows:
        i, o = r["internal"], r["offgrid"]
        mode = {"split_joint_manifold": "Split", "joint_manifold": "Joint"}.get(r["mode"], r["mode"])
        oo = (f"{o['rms_meV']:.2f}/{o['max_meV']:.1f} | {f(o, 'sp')} | {f(o, 'ms')}" if o else "– | – | –")
        print(f"| {r['label']} | {mode} | {r['nb']} | {r['nw']} | {'x'.join(map(str, r['kmesh'] or []))} | "
              f"{i['rms_meV']:.2f}/{i['max_meV']:.1f} | {f(i, 'sp')} | {f(i, 'ms')} | {oo} | "
              f"{(r['wall_s'] or 0):.0f} | {r['ao']} |")


if __name__ == "__main__":
    main()
