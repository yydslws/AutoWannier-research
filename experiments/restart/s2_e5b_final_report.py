"""Summarize & plot merged E5b final evaluation (6 exact-OLPpo materials + 2 atom-centered)."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OLPPO_MATS = ["BP", "GaN", "InSe", "WS2", "graphene", "hBN"]
ATOM_MATS = ["MoS2", "GaS"]


def load_rows(csv_path):
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def median_stats(rows, quantity, materials):
    by_m = {}
    for r in rows:
        if r["quantity"] != quantity or r["material"] not in materials:
            continue
        m = r["model"]
        by_m.setdefault(m, []).append((
            float(r["band_all_meV"]),
            float(r["band_Ef2_meV"]) if r["band_Ef2_meV"] != "" else float("nan"),
            float(r["rel_rms_pct"]),
            float(r["med_rel_pct"]),
        ))
    out = {}
    for m, vals in by_m.items():
        arr = np.array(vals)
        ef2 = arr[:, 1][~np.isnan(arr[:, 1])]
        out[m] = dict(
            band_all=float(np.median(arr[:, 0])),
            band_ef2=float(np.median(ef2)) if len(ef2) else float("nan"),
            rel_rms=float(np.median(arr[:, 2])),
            med_rel=float(np.median(arr[:, 3])),
            n=len(vals),
        )
    return out


def print_report(csv_path):
    rows = load_rows(csv_path)
    models = [
        "B0-rfull", "P0", "C1o+r", "C1n+r", "C1-reg-sel",
        "P1", "P2", "P3-short", "P3-full", "P4",
        "J1-sel", "J2-sel",
    ]

    for title, mats in [
        ("MAIN: 6 exact-OLPpo materials (12 cases; Omega/Om_occ: 10 non-centro)", set(OLPPO_MATS)),
        ("SEPARATE (NOT IN MAIN CONCLUSION): 2 atom-centered materials (MoS2, GaS, 4 cases)", set(ATOM_MATS)),
    ]:
        print(f"\n=== {title} ===")
        s_om = median_stats(rows, "omega", mats)
        s_v2 = median_stats(rows, "v2_cv", mats)
        s_vw = median_stats(rows, "v2_win", mats)
        s_oo = median_stats(rows, "omega_occ", mats)
        s_g = median_stats(rows, "tr_g", mats)
        s_go = median_stats(rows, "tr_g_occ", mats)
        print(f"{'Model':12s} | {'Band(all/Ef2)':>13s} | {'Omega(rms/med)':>14s} | {'|v_cv|2':>8s} | {'|v_win|2':>8s} | {'Om_occ':>8s} | {'tr_g/occ':>13s}")
        for m in models:
            if m not in s_v2:
                continue
            ba = s_v2[m]["band_all"]
            be = s_v2[m]["band_ef2"]
            bs = f"{ba:5.2f}/{be:5.2f}" if not np.isnan(be) else f"{ba:5.2f}/  —  "
            om = f"{s_om[m]['rel_rms']:6.2f}/{s_om[m]['med_rel']:5.2f}%" if m in s_om else "—"
            v2 = f"{s_v2[m]['rel_rms']:6.2f}%"
            vw = f"{s_vw[m]['rel_rms']:6.2f}%" if m in s_vw else "—"
            oo = f"{s_oo[m]['rel_rms']:6.2f}%" if m in s_oo else "—"
            gg = f"{s_g[m]['rel_rms']:5.2f}/{s_go[m]['rel_rms']:5.2f}%" if (m in s_g and m in s_go) else "—"
            print(f"{m:12s} | {bs:>13s} | {om:>14s} | {v2:>8s} | {vw:>8s} | {oo:>8s} | {gg:>13s}")

    # Pairwise win counts on 6 exact-OLPpo materials
    print("\n=== Win counts on 6 exact-OLPpo materials (lower rel_rms_pct wins) ===")
    olppo_rows = [r for r in rows if r["material"] in OLPPO_MATS]
    idx = {(r["material"], int(r["shell"]), r["model"], r["quantity"]): float(r["rel_rms_pct"]) for r in olppo_rows}
    cases = sorted({(r["material"], int(r["shell"])) for r in olppo_rows})
    for a, b in [("J2-sel", "P1"), ("J2-sel", "P2"), ("J2-sel", "P3-short"), ("J2-sel", "P3-full"),
                 ("J2-sel", "P4"), ("J2-sel", "C1o+r"), ("J2-sel", "C1-reg-sel"), ("J2-sel", "B0-rfull"),
                 ("J1-sel", "C1-reg-sel"), ("J2-sel", "J1-sel")]:
        parts = []
        for q in ("omega", "v2_cv", "omega_occ"):
            wins, tot = 0, 0
            for m, s in cases:
                if (m, s, a, q) in idx and (m, s, b, q) in idx:
                    tot += 1
                    if idx[(m, s, a, q)] < idx[(m, s, b, q)]:
                        wins += 1
            parts.append(f"{q}:{wins}/{tot}")
        print(f"  {a:8s} vs {b:10s}: " + ", ".join(parts))

    # Per-case table for key models on 6 OLPpo materials
    print("\n=== Per-case (6 OLPpo materials): Band(meV) | Omega% | |v_cv|2% | Om_occ% ===")
    key_models = ["B0-rfull", "C1o+r", "C1-reg-sel", "P1", "P2", "P3-full", "P4", "J1-sel", "J2-sel"]
    b_idx = {(r["material"], int(r["shell"]), r["model"]): float(r["band_all_meV"]) for r in olppo_rows if r["quantity"] == "v2_cv"}
    for m, s in cases:
        print(f"\n  [{m} s{s}]")
        for km in key_models:
            if (m, s, km) not in b_idx:
                continue
            bv = b_idx[(m, s, km)]
            om = f"{idx[(m,s,km,'omega')]:6.2f}%" if (m,s,km,"omega") in idx else "   —   "
            v2 = f"{idx[(m,s,km,'v2_cv')]:6.2f}%"
            oo = f"{idx[(m,s,km,'omega_occ')]:6.2f}%" if (m,s,km,"omega_occ") in idx else f"{idx.get((m,s,km,'omega_occ_abs'), float('nan')):6.3f}A2"
            print(f"    {km:10s}: band={bv:6.2f} meV | Om={om} | v2={v2} | Om_occ={oo}")


def plot_pareto(csv_path, out_png):
    rows = load_rows(csv_path)
    mats = set(OLPPO_MATS)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=220)
    quantities = [
        ("omega", r"Single-band $\Omega$ (rel RMS %)"),
        ("v2_cv", r"Optical $|v_{cv}|^2$ (rel RMS %)"),
        ("omega_occ", r"Occupied $\Omega_{\mathrm{occ}}$ (rel RMS %)"),
    ]
    pts = [
        ("B0-rfull", "D", "#1f77b4", "B0-rfull"),
        ("C1o+r", "o", "#d62728", "C1o+r"),
        ("C1-reg-sel", "v", "#e377c2", "C1-reg"),
        ("P1", "x", "#7f7f7f", "P1 (Telle-Lange)"),
        ("P2", "+", "#8c564b", "P2 (Boykin R=0)"),
        ("P3-short", "^", "#ff7f0e", "P3-short"),
        ("P3-full", "s", "#9467bd", "P3-full"),
        ("P4", "p", "#bcbd22", "P4 (joint, no P_n)"),
        ("J1-sel", "P", "#2ca02c", "J1 (band+P_n, B0 r)"),
        ("J2-sel", "*", "#17becf", "J2 (joint band+P_n+r)"),
    ]
    for idx_q, (q_key, q_label) in enumerate(quantities):
        ax = axes[idx_q]
        st = median_stats(rows, q_key, mats)
        if "B0-rfull" in st:
            ax.axhline(st["B0-rfull"]["rel_rms"], color="#1f77b4", ls=":", lw=1.0, alpha=0.5)
        ax.axvline(1.0, color="#666666", ls=":", lw=0.9, alpha=0.5)
        for m_key, mk, col, lab in pts:
            if m_key not in st:
                continue
            s = st[m_key]
            sz = 200 if m_key == "J2-sel" else 75
            ec = "black" if m_key in ("J1-sel", "J2-sel", "P4") else col
            ax.scatter(s["band_all"], s["rel_rms"], marker=mk, s=sz, color=col, edgecolor=ec,
                       linewidth=0.8, label=lab if idx_q == 0 else None, zorder=7 if m_key == "J2-sel" else 5)
            ax.annotate(m_key.replace("-sel", ""), (s["band_all"], s["rel_rms"]),
                        xytext=(5, 4), textcoords="offset points", fontsize=7.5, color=col)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", ls=":", alpha=0.35)
        ax.set_xlabel("Independent test all-band RMS (meV)", fontsize=9.5)
        ax.set_ylabel(q_label, fontsize=9.5)
        ax.set_title(q_key, fontsize=11, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("Merged E5b Independent Final Eval (6 Exact-OLPpo Materials × Shells 1/2, WYS Curvature)",
                 fontsize=12, fontweight="bold", y=1.13)
    plt.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Pareto plot to {out_png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv_path")
    p.add_argument("--plot", default=None)
    args = p.parse_args()
    print_report(args.csv_path)
    if args.plot:
        plot_pareto(args.csv_path, args.plot)


if __name__ == "__main__":
    main()
