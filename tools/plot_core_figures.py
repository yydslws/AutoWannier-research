#!/usr/bin/env python3
"""Task 18: the four core figures (static PNG, light surface), reusing plot_band_overlays helpers.

fig1  metal AO vs Wannier bands on the selection k-path, zoomed on the target window, with
      spurious (x) and missing (open square) states marked per model;
fig2  spurious vs non-boundary missing for Al5 / Cu4 / Cu6 runs, colour = off-grid RMS;
fig3  one parent model: dimension vs off-grid RMS (top) and vs interpolation time (bottom),
      auto-selected model per query volume marked;
fig4  total time vs number of query points (AO direct / auto cold), plus the build-time
      breakdown of the four slowest systems.
Each figure is drawn only if its inputs exist.  usage: plot_core_figures.py --spec spec.json --out DIR
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

TOOLS = Path(__file__).resolve().parent
for p in (str(TOOLS.parent), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)
from plot_band_overlays import format_tick_label, interpolate_piecewise_kpath  # noqa: E402
from physics.wannier_io import eval_hr_bloch, read_wannier_hr  # noqa: E402
from offgrid_metrics import match_1to1_order_preserving  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = (BLUE, ORANGE, AQUA, YELLOW)          # validated categorical slots 1-4, fixed order, never cycled
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})


def _overlay_csv(path):
    rows = list(csv.DictReader(open(path)))
    ks = np.array([[float(r["kx"]), float(r["ky"]), float(r["kz"])] for r in rows])
    s = np.array([float(r["s_dist"]) for r in rows])
    ao = [np.array(sorted(float(v) for k, v in r.items() if k.startswith("ao_b") and v)) for r in rows]
    return ks, s, ao


def fig1(spec, out):
    f = spec["fig1"]
    ks, s, _ = _overlay_csv(f["overlay_csv"])
    ticks = json.load(open(f["ticks_json"]))
    # AO only where it is complete: the parent's selection points (reference.json), placed on the path
    ref = json.load(open(f["reference_json"]))
    sel_s, sel_ao = [], []
    for kp, rf in zip(ref["points"], ref["ref"]):
        j = [i for i in range(len(ks)) if np.allclose(ks[i], kp, atol=1e-6)]
        if j:
            sel_s.append(s[j[0]])
            sel_ao.append(np.asarray(rf, dtype=float))
    ks_sel = np.array([ks[[i for i in range(len(ks)) if np.isclose(s[i], x)][0]] for x in sel_s])
    s_path = s
    s, ao = np.array(sel_s), sel_ao
    ef, (wlo, whi) = float(ticks["fermi_energy_eV"]), ticks["target_window_eV"]
    kd, sd = interpolate_piecewise_kpath(ks, s_path, 400)
    fig, axes = plt.subplots(1, len(f["models"]), figsize=(3.4 * len(f["models"]), 3.6), sharey=True)
    for ax, (label, mdir, color) in zip(np.atleast_1d(axes), f["models"]):
        _, R, deg, H = read_wannier_hr(Path(mdir) / "wannier90_hr.dat")
        ed = eval_hr_bloch(R.astype(float), deg, H, kd) - ef
        ep = eval_hr_bloch(R.astype(float), deg, H, ks_sel) - ef
        ax.axhspan(wlo - ef, whi - ef, color=BLUE, alpha=0.06, lw=0)
        ax.plot(sd, ed, color=color, lw=0.6, alpha=0.55)
        n_sp = n_ms = 0
        for x, a, w in zip(s, ao, ep):
            a_in = a[(a >= wlo) & (a <= whi)] - ef
            w_in = w[(w >= wlo - ef) & (w <= whi - ef)]
            mi, mj = match_1to1_order_preserving(np.sort(a_in), np.sort(w_in))
            miss = np.setdiff1d(np.arange(len(a_in)), mi)
            spur = np.setdiff1d(np.arange(len(w_in)), mj)
            ax.plot(np.full(len(a_in), x), a_in, ".", color=INK, ms=3.5, zorder=4)
            ax.plot(np.full(len(miss), x), np.sort(a_in)[miss], "s", mfc="none", mec=INK, ms=7, mew=1.2, zorder=5)
            ax.plot(np.full(len(spur), x), np.sort(w_in)[spur], "x", color="white", ms=7.5, mew=3.2, zorder=5)
            ax.plot(np.full(len(spur), x), np.sort(w_in)[spur], "x", color=INK, ms=6.5, mew=1.4, zorder=6)
            n_sp += len(spur)
            n_ms += len(miss)
        ax.set_title(f"{label}\nselection points: {n_sp} spurious (x), {n_ms} missing (□)", fontsize=8.5, color=INK)
        ax.set_xticks(ticks["tick_positions"])
        ax.set_xticklabels([format_tick_label(t) for t in ticks["tick_labels"]])
        ax.set_xlim(sd[0], sd[-1])
        ax.set_ylim(wlo - ef - 0.06, whi - ef + 0.06)
    np.atleast_1d(axes)[0].set_ylabel("E − E_F (eV)")
    fig.suptitle(f.get("title", ""), fontsize=9, color=INK)
    fig.text(0.01, 0.01, "dots: AO direct solve; lines: Wannier; shaded: target window", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "fig1_metal_bands.png", dpi=200)
    plt.close(fig)


def fig2(spec, out):
    rows = spec["fig2"]["rows"]   # dicts: system, label, sp, ms, bnd, rms
    marks = {"Al_5x5x5_VAl": "o", "Cu_4x4x4_Ni": "s", "Cu_6x6x6_Ni": "^"}
    fig, ax = plt.subplots(figsize=(5.2, 4.0))
    vmax = max(r["rms"] for r in rows)
    for sysn, m in marks.items():
        rr = [r for r in rows if r["system"] == sysn]
        if not rr:
            continue
        sc = ax.scatter([r["sp"] for r in rr], [r["ms"] - r["bnd"] for r in rr], c=[r["rms"] for r in rr], cmap=SEQ,
                        vmin=0, vmax=vmax, marker=m, s=46, edgecolors="white", linewidths=1.2,
                        label={"Al_5x5x5_VAl": "Al5 (V_Al)", "Cu_4x4x4_Ni": "Cu4 (Ni)", "Cu_6x6x6_Ni": "Cu6 (Ni)"}[sysn])
        for r in rr:
            if r.get("tag"):
                txt = r["tag"] + (f" (+{r['bnd']} bnd)" if r["bnd"] else "")
                ax.annotate(txt, (r["sp"], r["ms"] - r["bnd"]), xytext=r.get("off", (6, 4)), textcoords="offset points",
                            fontsize=7, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("off-grid RMS (meV)")
    ax.set_xlabel("spurious states (off-grid)")
    ax.set_ylabel("missing states, boundary escapes excluded")
    leg = ax.legend(title="system (marker)", fontsize=7.5, title_fontsize=7.5, frameon=False, loc="upper right")
    for h in leg.legend_handles:
        h.set_color(INK2)
    ax.set_title("Metals: spurious vs non-boundary missing (labelled: representative runs)", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig2_metal_spurious_missing.png", dpi=200)
    plt.close(fig)


def fig3(spec, out):
    f = spec["fig3"]
    d = json.load(open(f["downfold_json"]))
    off = {r["label"]: r for r in d.get("final_offgrid", [])}
    groups = [("direct truncation", "direct_spectral_truncation", BLUE, "o"), ("static Löwdin (+cutoffs)", "lowdin_realspace", ORANGE, "D"),
              ("nonlinear re-opt.", "nonlinear_reopt", AQUA, "^"), ("original", "original", INK, "P")]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(5.2, 5.2), sharex=True)
    for name, meth, col, mk in groups:
        cc = [c for c in d["candidates"] if c["method"] == meth and c["label"] in off]
        if not cc:
            continue
        a1.scatter([c["rank"] for c in cc], [off[c["label"]]["off_rms_mev"] for c in cc], color=col, marker=mk, s=40,
                   edgecolors="white", linewidths=1.0, label=name, zorder=3)
        a2.scatter([c["rank"] for c in cc], [c["interp_us"] for c in cc], color=col, marker=mk, s=40, edgecolors="white", linewidths=1.0, zorder=3)
    wq = d.get("winners_by_query") or {}
    winners = f.get("winners") or [(float(q), w["label"]) for q, w in sorted(wq.items(), key=lambda kv: float(kv[0]))]
    by_lab = {}
    for nq, lab in winners:
        by_lab.setdefault(lab, []).append(nq)
    for lab, nqs in by_lab.items():
        nq_txt = ", ".join(f"1e{int(round(np.log10(q)))}" for q in nqs)
        c = next((c for c in d["candidates"] if c["label"] == lab), None)
        if c is None or lab not in off:
            continue
        for ax, y in ((a1, off[lab]["off_rms_mev"]), (a2, c["interp_us"])):
            ax.scatter([c["rank"]], [y], s=150, facecolors="none", edgecolors=INK, linewidths=1.2, zorder=4)
            ax.annotate(f"chosen for {nq_txt} queries", (c["rank"], y), xytext=(8, 4), textcoords="offset points", fontsize=7, color=INK)
    a1.axhline(f.get("tol_meV", 2.0), color=INK2, lw=0.8, ls="--")
    a1.text(a1.get_xlim()[0], f.get("tol_meV", 2.0), "  tolerance", va="bottom", fontsize=7, color=INK2)
    a1.set_ylabel("off-grid RMS (meV)")
    from matplotlib.ticker import ScalarFormatter
    for ax in (a1, a2):
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
    a1.set_yticks([0.5, 1, 2, 5, 10])
    a1.set_ylim(min(a1.get_ylim()[0], 0.8), a1.get_ylim()[1])
    a2.set_ylabel("interpolation (µs / k)")
    a2.set_xlabel("model dimension")
    a1.legend(fontsize=7.5, frameon=False)
    a1.set_title(f.get("title", ""), fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig3_dimension_rms_time.png", dpi=200)
    plt.close(fig)


def fig4(spec, out):
    f = spec["fig4"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.8), gridspec_kw={"width_ratios": [1.15, 1]})
    nq = np.logspace(3, 7, 60)
    for i, s in enumerate(f.get("e2e", [])):
        sm = json.load(open(s["summary"]))
        w = sm["per_query"][-1]
        tb = sm["t_build_wall_s"] + sm["t_downfold_search_s"]
        col = SERIES[i]
        if sm.get("ao_time_per_k_s"):
            a1.plot(nq, nq * sm["ao_time_per_k_s"], color=col, lw=1.2, ls=":")
        a1.plot(nq, tb + nq * w["interp_us"] * 1e-6, color=col, lw=2.0, label=s["name"])
        if s.get("manual_s"):
            a1.axhline(s["manual_s"], color=col, lw=0.8, ls="--")
    a1.set_xscale("log")
    a1.set_yscale("log")
    a1.set_xlabel("number of k-point queries")
    a1.set_ylabel("total time (s)")
    a1.legend(fontsize=7.5, frameon=False, title="solid: auto (cold build + search + queries)\ndotted: AO direct; dashed: manual build", title_fontsize=6.5)
    br = f.get("breakdown", [])
    parts = [("optimisation", BLUE), ("post-MLWF", AQUA), ("selection reference", ORANGE), ("unattributed (AO solves, I/O)", "#bdbdbd")]
    y = np.arange(len(br))
    left = np.zeros(len(br))
    for key, col in parts:
        v = np.array([b.get(key, 0.0) / 3600.0 for b in br])
        a2.barh(y, v, left=left, color=col, height=0.6, edgecolor="white", linewidth=2, label=key)
        left += v
    a2.set_yticks(y)
    a2.set_yticklabels([b["name"] for b in br])
    a2.invert_yaxis()
    a2.set_xlabel("build time (h)")
    a2.legend(fontsize=7, frameon=False, loc="lower right")
    a2.set_title("Where the slowest builds spend time", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig4_total_time.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    spec = json.load(open(a.spec))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("fig1", fig1), ("fig2", fig2), ("fig3", fig3), ("fig4", fig4)):
        if name in spec:
            try:
                fn(spec, out)
                print("wrote", name)
            except Exception as err:
                print("skip", name, repr(err))
