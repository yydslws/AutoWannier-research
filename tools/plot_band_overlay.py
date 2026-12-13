#!/usr/bin/env python3
"""Plot Original AO Reference Bands overlaid with Wannier Interpolated Bands along a high-symmetry k-path.

Reads `bands_overlay.csv` + `bands_overlay_ticks.json` produced by `autowannier` (under default
`--validation-mode kpath`), plots:
  - Top panel: Original AO eigenvalues (black solid curve for dense AO, black circles for sparse supercells)
    directly overlaid with Wannier interpolated bands (red dashed curve) and shaded target window.
  - Bottom panel: Point-by-point target-band error (meV), with explicit gray shading & annotation on
    k-segments where no AO band falls inside the target window (preventing unexplained curve gaps).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_overlay(out_dir: Path, save_path: Path, title: str | None = None, ylim_rel: tuple[float, float] | None = None) -> None:
    csv_p = out_dir / "bands_overlay.csv"
    tick_p = out_dir / "bands_overlay_ticks.json"
    if not (csv_p.is_file() and tick_p.is_file()):
        raise FileNotFoundError(f"Missing bands_overlay.csv or bands_overlay_ticks.json in {out_dir}")

    meta = json.loads(tick_p.read_text(encoding="utf-8"))
    ef = float(meta["fermi_energy_eV"])
    win = meta.get("target_window_eV")
    with csv_p.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    s = np.array([float(r["s_dist"]) for r in rows])
    ao_cols = [c for c in rows[0].keys() if c.startswith("ao_b")]
    w_cols = [c for c in rows[0].keys() if c.startswith("wann_b")]
    E_ao = np.column_stack([[float(r[c]) for r in rows] for c in ao_cols]) - ef
    E_w = np.column_stack([[float(r[c]) for r in rows] for c in w_cols]) - ef
    sparse_ao = len(s) <= 32

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.10})
    if win is not None and len(win) == 2:
        ax1.axhspan(win[0] - ef, win[1] - ef, color="#FADBD8", alpha=0.35, label="Target window", zorder=1)
    ax1.axhline(0.0, color="#666666", ls=":", lw=0.8)
    for tp in meta["tick_positions"]:
        ax1.axvline(tp, color="#D0D0D0", lw=0.7, zorder=1)
        ax2.axvline(tp, color="#D0D0D0", lw=0.7, zorder=1)

    for j in range(E_ao.shape[1]):
        if sparse_ao:
            ax1.scatter(s, E_ao[:, j], s=22, facecolor="none", edgecolor="#111111", lw=1.0,
                        label="Original AO (exact)" if j == 0 else None, zorder=5)
        else:
            ax1.plot(s, E_ao[:, j], color="#111111", lw=1.35, alpha=0.9,
                     label="Original AO (exact)" if j == 0 else None, zorder=3)
    for j in range(E_w.shape[1]):
        ax1.plot(s, E_w[:, j], color="#C0392B", lw=1.05, ls="--",
                 label="Wannier interpolated" if j == 0 else None, zorder=4)

    if ylim_rel is not None:
        ax1.set_ylim(*ylim_rel)
    elif win is not None and len(win) == 2:
        span = max(win[1] - win[0], 1.0)
        ax1.set_ylim(win[0] - ef - 0.6 * span, win[1] - ef + 0.6 * span)
    ax1.set_ylabel(r"$E - E_F$ (eV)")
    ax1.set_title(title or f"Original AO vs Wannier Band Overlay ({meta.get('path_name', '')})", loc="left")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Bottom panel: point-by-point max target error (meV) + shaded empty-window annotation
    max_err = np.full(len(s), np.nan)
    has_tgt = np.zeros(len(s), dtype=bool)
    for i in range(len(s)):
        if win is not None and len(win) == 2:
            tgt = E_ao[i][(E_ao[i] >= win[0] - ef) & (E_ao[i] <= win[1] - ef)]
        else:
            tgt = E_ao[i]
        if len(tgt) > 0:
            has_tgt[i] = True
            max_err[i] = max(float(np.min(np.abs(E_w[i] - v)) * 1000.0) for v in tgt)

    ax2.plot(s, max_err, color="#C0392B", lw=1.2, marker="o" if sparse_ao else None, markersize=3.5)
    ax2.fill_between(s, 0.0, np.where(has_tgt, max_err, np.nan), color="#FADBD8", alpha=0.55)
    # Explicitly shade empty-window k-segments so gaps are physically explained
    in_empty = False
    empty_start = 0.0
    shaded_once = False
    for i in range(len(s)):
        if not has_tgt[i] and not in_empty:
            in_empty = True
            empty_start = s[i]
        elif (has_tgt[i] or i == len(s) - 1) and in_empty:
            empty_end = s[i]
            ax2.axvspan(empty_start, empty_end, color="#EEEEEE", alpha=0.85,
                        label="No target bands in window" if not shaded_once else None, zorder=1)
            shaded_once = True
            in_empty = False

    ax2.set_xlim(s[0], s[-1])
    ax2.set_ylim(0.0, max(float(np.nanmax(max_err)) * 1.25 if np.any(has_tgt) else 5.0, 1.0))
    ax2.set_xticks(meta["tick_positions"])
    ax2.set_xticklabels([r"$\Gamma$" if l in ("G", "Gamma") else l for l in meta["tick_labels"]])
    ax2.set_ylabel("Max Target Error (meV)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    if shaded_once:
        ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Overlay original AO and Wannier bands along high-symmetry k-path.")
    ap.add_argument("out_dir", type=Path, help="AutoWannier output directory containing bands_overlay.csv")
    ap.add_argument("-o", "--output", type=Path, default=None, help="Output image path (default: <out_dir>/bands_overlay.png)")
    ap.add_argument("--title", default=None, help="Plot title")
    args = ap.parse_args()
    out_p = args.output or (args.out_dir / "bands_overlay.png")
    plot_overlay(args.out_dir, out_p, title=args.title)
    print(f"[plot_band_overlay] Saved {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
