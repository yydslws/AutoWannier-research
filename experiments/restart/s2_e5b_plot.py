"""Generate validation Pareto frontier plots and summary statistics for E5b."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_table(csv_path):
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def median_by_model(rows, quantity, materials=None):
    by_m = {}
    for r in rows:
        if r["quantity"] != quantity:
            continue
        if materials is not None and r["material"] not in materials:
            continue
        m = r["model"]
        by_m.setdefault(m, []).append((float(r["band_all_meV"]), float(r["rel_rms_pct"]), float(r["med_rel_pct"])))
    out = {}
    for m, vals in by_m.items():
        arr = np.array(vals)
        out[m] = dict(
            band_med=float(np.median(arr[:, 0])),
            rel_rms_med=float(np.median(arr[:, 1])),
            med_rel_med=float(np.median(arr[:, 2])),
            n=len(vals),
        )
    return out


def plot_pareto(csv_path, out_png):
    rows = load_table(csv_path)
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=220)

    subsets = [
        ("All dev8 (16 cases; Ω / Ω_occ: 14 non-centro)", None),
        ("Clean isolated-band subset (MoS₂ + WS₂, 4 cases)", {"MoS2", "WS2"}),
    ]
    quantities = [
        ("omega", r"Single-band Berry curvature $\Omega$ (rel RMS %)"),
        ("v2_cv", r"Optical transition $|v_{cv}|^2$ (rel RMS %)"),
        ("omega_occ", r"Occupied manifold $\Omega_{\mathrm{occ}}$ (rel RMS %)"),
    ]

    baselines = [
        ("B0-diag", "s", "#7f7f7f", "B0-diag"),
        ("B0-rfull", "D", "#1f77b4", "B0-rfull"),
        ("D1-full", "^", "#8c564b", "D1-full"),
        ("C1o", "x", "#9467bd", "C1o (diag)"),
        ("C1o+r", "o", "#d62728", "C1o+r"),
        ("C1n+r", "v", "#ff7f0e", "C1n+r"),
    ]

    sweeps = [
        ("C1-reg", ["C1-reg-mu0.0001", "C1-reg-mu0.001", "C1-reg-mu0.01"],
         ["1e-4", "1e-3", "1e-2"], "C1-reg-sel", "#e377c2", "--", "o"),
        ("J1 (band+proj, B0 r)", ["J1-lam0.001", "J1-lam0.01", "J1-lam0.1"],
         ["1e-3", "1e-2", "1e-1"], "J1-sel", "#2ca02c", "-", "s"),
        ("J2 (joint H + r)", ["J2-lam0.001", "J2-lam0.01", "J2-lam0.1"],
         ["1e-3", "1e-2", "1e-1"], "J2-sel", "#17becf", "-", "P"),
    ]

    for r_idx, (sub_title, mats) in enumerate(subsets):
        for c_idx, (q_key, q_label) in enumerate(quantities):
            ax = axes[r_idx, c_idx]
            stats = median_by_model(rows, q_key, mats)

            # Reference lines at B0-rfull geometry & 1 meV band target
            if "B0-rfull" in stats:
                ax.axhline(stats["B0-rfull"]["rel_rms_med"], color="#1f77b4", ls=":", lw=1.0, alpha=0.6)
            ax.axvline(1.0, color="#666666", ls=":", lw=0.9, alpha=0.5)

            for m_key, marker, col, label in baselines:
                if m_key not in stats:
                    continue
                s = stats[m_key]
                ax.scatter(s["band_med"], s["rel_rms_med"], marker=marker, s=65, color=col,
                           label=label if (r_idx == 0 and c_idx == 0) else None, zorder=5)
                if m_key in ("B0-rfull", "C1o+r"):
                    ax.annotate(label, (s["band_med"], s["rel_rms_med"]),
                                xytext=(5, 4), textcoords="offset points", fontsize=8, color=col)

            for sw_label, keys, tags, sel_key, col, ls, mk in sweeps:
                xs, ys = [], []
                for k in keys:
                    if k in stats:
                        xs.append(stats[k]["band_med"])
                        ys.append(stats[k]["rel_rms_med"])
                if xs:
                    ax.plot(xs, ys, linestyle=ls, marker=mk, markersize=6, lw=1.8, color=col,
                            label=sw_label if (r_idx == 0 and c_idx == 0) else None, zorder=6)
                    for x, y, tg in zip(xs, ys, tags):
                        ax.annotate(tg, (x, y), xytext=(4, -10), textcoords="offset points",
                                    fontsize=7, color=col, alpha=0.85)
                if sel_key in stats:
                    ss = stats[sel_key]
                    ax.scatter(ss["band_med"], ss["rel_rms_med"], marker="*", s=160,
                               facecolor=col, edgecolor="black", linewidth=0.8, zorder=8,
                               label=(f"{sw_label.split()[0]}-sel" if (r_idx == 0 and c_idx == 0) else None))

            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="both", ls=":", alpha=0.35)
            ax.set_xlabel("Validation all-band RMS (meV)", fontsize=9.5)
            if c_idx == 0:
                ax.set_ylabel(f"{sub_title}\n\n{q_label}", fontsize=9)
            else:
                ax.set_ylabel(q_label, fontsize=9)
            if r_idx == 0:
                ax.set_title(q_key, fontsize=11, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("E5b Validation Pareto Frontier: Band Accuracy vs Quantum Geometry (dev8 × shell 1/2, atom-centered)",
                 fontsize=12.5, fontweight="bold", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Pareto plot to {out_png}")


def print_summary(csv_path):
    rows = load_table(csv_path)
    models = [
        "B0-diag", "B0-rfull", "D1-full", "C1o", "C1o+r", "C1n+r",
        "C1-reg-mu0.0001", "C1-reg-mu0.001", "C1-reg-mu0.01", "C1-reg-sel",
        "J1-lam0.001", "J1-lam0.01", "J1-lam0.1", "J1-sel",
        "J2-lam0.001", "J2-lam0.01", "J2-lam0.1", "J2-sel",
    ]
    for title, mats in [("ALL dev8 (16/14)", None), ("MoS2+WS2 (4)", {"MoS2", "WS2"})]:
        print(f"\n=== {title} (median rel_rms% / med_rel%) ===")
        print(f"{'Model':18s} | {'Band':>6s} | {'Omega':>14s} | {'v2_cv':>14s} | {'Om_occ':>14s} | {'tr_g+r2':>14s} | {'tr_g_occ+r2':>14s}")
        s_om = median_by_model(rows, "omega", mats)
        s_v2 = median_by_model(rows, "v2_cv", mats)
        s_oo = median_by_model(rows, "omega_occ", mats)
        s_g = median_by_model(rows, "tr_g", mats)
        s_go = median_by_model(rows, "tr_g_occ", mats)
        for m in models:
            if m not in s_v2:
                continue
            b = s_v2[m]["band_med"]
            om = f"{s_om[m]['rel_rms_med']:6.2f}/{s_om[m]['med_rel_med']:5.2f}%" if m in s_om else "—"
            v2 = f"{s_v2[m]['rel_rms_med']:6.2f}/{s_v2[m]['med_rel_med']:5.2f}%"
            oo = f"{s_oo[m]['rel_rms_med']:6.2f}/{s_oo[m]['med_rel_med']:5.2f}%" if m in s_oo else "—"
            mr2 = m + "+r2"
            gk = mr2 if mr2 in s_g else m
            gok = mr2 if mr2 in s_go else m
            g = f"{s_g[gk]['rel_rms_med']:6.2f}/{s_g[gk]['med_rel_med']:5.2f}%" if gk in s_g else "—"
            go = f"{s_go[gok]['rel_rms_med']:6.2f}/{s_go[gok]['med_rel_med']:5.2f}%" if gok in s_go else "—"
            print(f"{m:18s} | {b:6.2f} | {om:>14s} | {v2:>14s} | {oo:>14s} | {g:>14s} | {go:>14s}")

    # Pairwise win counts: J1-sel / J2-sel vs C1-reg-sel and vs B0-rfull
    print("\n=== Pairwise wins (rel_rms_pct lower is better; band_all_meV lower is better) ===")
    idx = {(r["material"], int(r["shell"]), r["model"], r["quantity"]): (float(r["band_all_meV"]), float(r["rel_rms_pct"]), float(r["med_rel_pct"]))
           for r in rows}
    pairs = sorted({(r["material"], int(r["shell"])) for r in rows})
    for a, b in [("J1-sel", "C1-reg-sel"), ("J2-sel", "C1-reg-sel"), ("J2-sel", "J1-sel"),
                 ("J1-sel", "B0-rfull"), ("J2-sel", "B0-rfull"), ("C1-reg-sel", "B0-rfull")]:
        parts = []
        bw = sum(1 for p in pairs if (p[0], p[1], a, "v2_cv") in idx and (p[0], p[1], b, "v2_cv") in idx
                 and idx[(p[0], p[1], a, "v2_cv")][0] < idx[(p[0], p[1], b, "v2_cv")][0])
        bt = sum(1 for p in pairs if (p[0], p[1], a, "v2_cv") in idx and (p[0], p[1], b, "v2_cv") in idx)
        parts.append(f"band:{bw}/{bt}")
        for q in ("omega", "v2_cv", "omega_occ"):
            w = sum(1 for p in pairs if (p[0], p[1], a, q) in idx and (p[0], p[1], b, q) in idx
                    and idx[(p[0], p[1], a, q)][1] < idx[(p[0], p[1], b, q)][1])
            t = sum(1 for p in pairs if (p[0], p[1], a, q) in idx and (p[0], p[1], b, q) in idx)
            if t:
                ratios = [idx[(p[0], p[1], a, q)][1] / max(idx[(p[0], p[1], b, q)][1], 1e-9)
                          for p in pairs if (p[0], p[1], a, q) in idx and (p[0], p[1], b, q) in idx]
                parts.append(f"{q}:{w}/{t} (med ratio {np.median(ratios):.2f}x)")
        print(f"  {a:10s} vs {b:10s}: " + " | ".join(parts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="s2_table.csv")
    p.add_argument("--out", default="restart-s2-pareto.png")
    p.add_argument("--print-summary", action="store_true")
    args = p.parse_args()
    plot_pareto(args.csv, args.out)
    if args.print_summary:
        print_summary(args.csv)


if __name__ == "__main__":
    main()
