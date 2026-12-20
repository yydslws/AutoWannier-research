#!/usr/bin/env python3
"""Tasks 28-32 deliverable: AO / Split / Joint / automatic-choice bands on the hardest k segment.

The segment AO spectra come from eval_offgrid.py --kpts-file seg.json --save-ao-ref ao_seg.json
(build-mesh points on the segment are dropped by that filter; the models are exact there).
Wannier bands are interpolated from each model's wannier90_hr.dat at the same points.
usage: plot_segment_overlay.py --ao ao_seg.json --seg seg.json --ef EF --window LO HI --title T --out fig.png
                               --model LABEL DIR [--model LABEL DIR ...]   (at most 3, fixed colour order)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TOOLS = Path(__file__).resolve().parent
for p in (str(TOOLS.parent), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)
from edge_match import decompose_edge  # noqa: E402
from offgrid_kpoints import eval_wannier_bands, load_hr_dat  # noqa: E402

SERIES = ("#257de0", "#f47230", "#00b894")          # validated categorical slots 1-3, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ao", required=True); ap.add_argument("--seg", required=True)
    ap.add_argument("--ef", type=float, required=True); ap.add_argument("--window", type=float, nargs=2, required=True)
    ap.add_argument("--title", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=float, default=0.06, help="eV shown outside the window")
    ap.add_argument("--ylim", type=float, nargs=2, help="zoom (eV rel. E_F) on the region where the defects sit")
    ap.add_argument("--model", nargs=2, action="append", metavar=("LABEL", "DIR"), required=True)
    ap.add_argument("--mark-defects", action="store_true", help="mark true missing (open circle) / spurious (x), task-35 matching")
    ap.add_argument("--edge-tol", type=float, default=0.015)
    a = ap.parse_args(argv)
    seg = json.loads(Path(a.seg).read_text())
    k0, k1 = np.asarray(seg["segment"][0], float), np.asarray(seg["segment"][1], float)
    g = json.loads(Path(a.ao).read_text())
    kp = np.asarray(g["kpoints"], float)
    d = k1 - k0
    t = np.array([float(np.dot(k - k0, d) / np.dot(d, d)) for k in kp])
    order = np.argsort(t)
    t, kp = t[order], kp[order]
    ao = [np.asarray(g["ao_full_eV"][i], float) for i in order]
    lo, hi = a.window[0] - a.ef, a.window[1] - a.ef
    ylo, yhi = (a.ylim if a.ylim else (lo - a.pad, hi + a.pad))
    tt = np.linspace(0, 1, 121)
    kk = k0[None, :] + tt[:, None] * d[None, :]
    models = a.model[:3]
    fig, axes = plt.subplots(1, len(models), figsize=(3.3 * len(models), 4.4), sharey=True, squeeze=False)
    fmt = lambda k: "(" + ", ".join(f"{x:.3g}" for x in k) + ")"
    for i, ((lab, dd), ax) in enumerate(zip(models, axes[0])):
        for y in (lo, hi):
            if ylo <= y <= yhi:
                ax.axhline(y, color=INK2, lw=0.8, ls="--", zorder=1)
        _, R, deg, H = load_hr_dat(Path(dd) / "wannier90_hr.dat")
        w = eval_wannier_bands(R, deg, H, kk) - a.ef
        for b in range(w.shape[1]):
            if np.all((w[:, b] < ylo) | (w[:, b] > yhi)):
                continue
            ax.plot(tt, w[:, b], color=SERIES[i], lw=1.4, zorder=2)
        for ti, e in zip(t, ao):
            e = e - a.ef
            e = e[(e >= ylo) & (e <= yhi)]
            ax.scatter(np.full(len(e), ti), e, s=12, color=INK, zorder=10, linewidths=0)
        if a.mark_defects:
            wk = eval_wannier_bands(R, deg, H, kp)
            nm = ns = 0
            for ti, e, w in zip(t, ao, wk):
                dd = decompose_edge(e, w, a.window[0], a.window[1], a.ef, a.edge_tol, 0.05)
                for x in dd["miss_E"]:
                    ax.scatter([ti], [x - a.ef], s=70, facecolors="none", edgecolors=INK, linewidths=1.3, zorder=12,
                               label="true missing" if nm == 0 else None); nm += 1
                for x in dd["spur_E"]:
                    ax.scatter([ti], [x - a.ef], s=60, marker="x", color=INK, linewidths=1.5, zorder=12,
                               label="true spurious" if ns == 0 else None); ns += 1
            ax.set_title(f"{lab}\ntrue missing {nm}, spurious {ns} on this segment", fontsize=8.5, color=INK)
            if nm or ns:
                ax.legend(fontsize=7, frameon=False, loc="lower right")
        a.mark_defects or ax.set_title(lab, fontsize=8.5, color=INK)
        ax.set_xticks([0, 1]); ax.set_xticklabels([fmt(k0), fmt(k1)], fontsize=7)
        ax.set_xlim(0, 1); ax.set_ylim(ylo, yhi)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].set_ylabel("E − E_F (eV)")
    for y in (lo, hi):
        if ylo <= y <= yhi:
            axes[0][-1].text(1.01, y, " window edge", va="center", fontsize=7, color=INK2, transform=axes[0][-1].get_yaxis_transform())
    fig.suptitle(a.title + "   (dots: exact AO; lines: Wannier interpolation)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
