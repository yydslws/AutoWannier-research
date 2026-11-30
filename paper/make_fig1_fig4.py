#!/usr/bin/env python3
"""Generate publication-grade Fig. 1 (Architecture Schematic) and Fig. 4 (26-Material Landscape)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO = Path("/home/public/dftcourse3/liwensheng/AutoWannier")
FIG_DIR = REPO / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SUM7 = json.loads((REPO / "experiments/final-validation/thesis-7layer-ablation/summary.json").read_text())

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def draw_box(ax, x, y, w, h, title, body, fc="#F8FAFC", ec="#334155", title_color="#0F172A", lw=1.2, title_fs=8.6, body_fs=7.5):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                         facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.77, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color=title_color, linespacing=1.18, zorder=3)
    ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
            fontsize=body_fs, color="#334155", linespacing=1.30, zorder=3)


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.4, rad=0.0, ls="-"):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          connectionstyle=f"arc3,rad={rad}",
                          arrowstyle="-|>,head_length=6,head_width=3.6",
                          color=color, linewidth=lw, linestyle=ls, zorder=4)
    ax.add_patch(arr)


def make_fig1():
    fig, ax = plt.subplots(figsize=(15.0, 7.5))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.968, "AutoWannier (L1–L7): Automated PAO-to-Wannier Pipeline & Constrained Grassmann × Unitary Optimization",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0F172A")

    # Section A frame
    secA = FancyBboxPatch((0.010, 0.515), 0.980, 0.415, boxstyle="round,pad=0.006,rounding_size=0.012",
                          facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.0, zorder=1)
    ax.add_patch(secA)
    ax.text(0.022, 0.908, "A. End-to-End Automated Pipeline (Single Frozen Global Configuration, Zero Manual Window Tuning)",
            ha="left", va="center", fontsize=9.4, fontweight="bold", color="#1E3A8A")

    draw_box(ax, 0.022, 0.595, 0.148, 0.265,
             "Input: PAO / DeepH",
             "Non-orthogonal H(R), S(R)\n24×24×1 & 16×16×1 meshes\nTarget bands & Fermi level",
             fc="#EFF6FF", ec="#2563EB", title_color="#1E40AF")

    draw_box(ax, 0.198, 0.595, 0.168, 0.265,
             "Stage I: Subspace (L3)",
             "Weighted Löwdin SCDM\n(erfc kernel, optimal anchor)\n+ Exact frozen completion\n($P_w P_f = P_f$ to $10^{-14}$)",
             fc="#F0FDF4", ec="#16A34A", title_color="#166534")

    draw_box(ax, 0.394, 0.595, 0.184, 0.265,
             "Stage II: Fixed-Subspace\nMLWF & Capacity (L4–L6)",
             "Log-spread ($-\\ln|M|^2$)\nProj.<0.25 → scan extra 0..6\n16×16 → 24×24 multiscale\n$W_{\\mathrm{AO}}$ bootstrap + 4 seeds",
             fc="#FEFCE8", ec="#CA8A04", title_color="#854D0E", title_fs=8.3, body_fs=7.4)

    draw_box(ax, 0.606, 0.595, 0.158, 0.265,
             "Stage III: Two-Condition\nAuto-Gate (L7)",
             "Cond. 1: $n_w > n_{\\mathrm{target}}$\n(extra capacity DOF)\nCond. 2: $\\Omega_I / n_w \\geq 0.60\\ \\mathrm{\\AA}^2$\n(high entanglement)",
             fc="#FFF7ED", ec="#EA580C", title_color="#9A3412", title_fs=8.3, body_fs=7.4)

    draw_box(ax, 0.806, 0.748, 0.172, 0.135,
             "Skip (17/26 Materials)",
             "16 $n_w=n_t$ + AlN ($<0.60$)\nUnchanged in num. prec.\nSubspace drift $\\leq 1.8\\times 10^{-15}$",
             fc="#EFF6FF", ec="#3B82F6", title_color="#1D4ED8", title_fs=8.1, body_fs=7.1)

    draw_box(ax, 0.806, 0.540, 0.172, 0.175,
             "Trigger (9/26 Entangled)",
             "Grassmann × Unitary Opt\n+ Post-MLWF gauge polish\nCoupled $n_w$ re-selection\n9/9 improved (-49% to -94%)",
             fc="#DCFCE7", ec="#15803D", title_color="#14532D", title_fs=8.1, body_fs=7.1)

    draw_arrow(ax, 0.174, 0.728, 0.194, 0.728)
    draw_arrow(ax, 0.370, 0.728, 0.390, 0.728)
    draw_arrow(ax, 0.582, 0.728, 0.602, 0.728)
    draw_arrow(ax, 0.768, 0.770, 0.802, 0.815, color="#2563EB")
    draw_arrow(ax, 0.768, 0.680, 0.802, 0.628, color="#15803D")
    ax.text(0.783, 0.822, "No", fontsize=7.8, fontweight="bold", color="#2563EB", ha="center")
    ax.text(0.783, 0.618, "Yes", fontsize=7.8, fontweight="bold", color="#15803D", ha="center")

    # Section B frame
    secB = FancyBboxPatch((0.010, 0.030), 0.980, 0.440, boxstyle="round,pad=0.006,rounding_size=0.012",
                          facecolor="#FFFFFF", edgecolor="#94A3B8", linewidth=1.1, zorder=1)
    ax.add_patch(secB)
    ax.text(0.022, 0.448, "B. Layer 7 Mathematical Architecture: Compressed Frozen-Constrained Grassmann × Unitary Joint Manifold Solver",
            ha="left", va="center", fontsize=9.4, fontweight="bold", color="#14532D")

    draw_box(ax, 0.022, 0.055, 0.296, 0.360,
             "1. Active-Band Compression &\nExact Frozen Decomposition",
             "• Outer window (pad = 25 eV) physically\n  compresses active basis $n_b \\rightarrow n_{b,c}$\n• Exact decomposition at each $k$-point:\n  $U_k = [F_k,\\; Q_k]\\, W_k$\n• $F_k$: frozen core + all targets ($n_w > n_t$)\n• $Q_k \\in \\mathbb{C}^{n_u \\times n_r}$: free complementary basis\n• $W_k \\in U(n_w)$: Wannier localization gauge",
             fc="#F0FDF4", ec="#16A34A", title_color="#166534", title_fs=8.5, body_fs=7.5)

    draw_box(ax, 0.348, 0.055, 0.308, 0.360,
             "2. Joint Objective & Gauge-Free\nGrassmann × Unitary Geometry",
             "• Joint functional (log-spread + fidelity + prox):\n  $J(Q,W)=\\Omega_{\\mathrm{log}}+\\frac{W_0}{N_k}\\sum_k[\\lambda L_{\\mathrm{fid}}+\\mu_p(n_r-\\|Q_{k,0}^\\dagger Q_k\\|_F^2)]$\n• Grassmann horizontal projection on $Q_k$:\n  $G_Q \\leftarrow G_Q - Q_k(Q_k^\\dagger G_Q)$\n  Eliminates $n_k n_r^2$-dim $U(n_r)$ nullspace\n  between $Q_k$ and $W_k$ (100–1000× tighter grad)\n• Tangent-preserving block SPD preconditioner\n  + zero-alloc Cholesky retraction + CG",
             fc="#FEFCE8", ec="#D97706", title_color="#92400E", title_fs=8.5, body_fs=7.35)

    draw_box(ax, 0.686, 0.055, 0.292, 0.360,
             "3. Post-MLWF Polish, Honest Audit\n& One-Shot Validation Firewall",
             "• Post-MLWF polish on fixed optimized $U_k$\n  (verified subspace drift $\\leq 1.6\\times 10^{-15}$)\n• Separated two-stage convergence audit:\n  joint_converged AND post_mlwf_converged\n  (post-MLWF never masks unconverged joint)\n• Preregistered SHA256 freeze (dev-lws @ 8909ded)\n  before opening brand-new 1000-pt holdout\n  (0 overlap with $16^2, 24^2$, 224 dev & Stage 1)",
             fc="#EFF6FF", ec="#2563EB", title_color="#1E3A8A", title_fs=8.5, body_fs=7.35)

    draw_arrow(ax, 0.322, 0.235, 0.344, 0.235, color="#15803D")
    draw_arrow(ax, 0.660, 0.235, 0.682, 0.235, color="#15803D")
    # Clean straight vertical dashed connector on the far right (zero text overlap!)
    draw_arrow(ax, 0.892, 0.536, 0.892, 0.476, color="#15803D", lw=1.6, ls="--")

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_architecture.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved polished fig1_architecture.{png,pdf}")


def make_fig4():
    rows = SUM7["materials"]
    iso = [r for r in rows if (r["layers"]["L2_fixed"].get("holdout_all") or 9999) < 1.0]
    ent = [r for r in rows if (r["layers"]["L2_fixed"].get("holdout_all") or 9999) >= 1.0]
    iso.sort(key=lambda r: r["layers"]["L7_joint_subspace"]["holdout_all"])
    ent.sort(key=lambda r: r["layers"]["L6_multiscale"]["holdout_all"], reverse=True)
    ordered = ent + iso

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.8), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A
    x = np.arange(len(ordered))
    l2 = [r["layers"]["L2_fixed"]["holdout_all"] for r in ordered]
    l6 = [r["layers"]["L6_multiscale"]["holdout_all"] for r in ordered]
    l7 = [r["layers"]["L7_joint_subspace"]["holdout_all"] for r in ordered]
    l7_ef = [r["layers"]["L7_joint_subspace"]["holdout_ef"] for r in ordered]
    trig = [r["layers"]["L7_joint_subspace"]["subspace_opt_performed"] for r in ordered]

    ax1.axvspan(-0.5, len(ent) - 0.5, color="#FEF2F2", alpha=0.55, zorder=0)
    ax1.axvspan(len(ent) - 0.5, len(ordered) - 0.5, color="#EFF6FF", alpha=0.45, zorder=0)
    ax1.axvline(len(ent) - 0.5, color="#475569", ls=":", lw=1.1)

    ax1.scatter(x, l2, marker="x", s=46, color="#94A3B8", lw=1.5, label="L2 Fixed (All-target)", zorder=3)
    ax1.scatter(x, l6, marker="s", s=44, color="#2563EB", alpha=0.82, label="L6 Multiscale (All-target)", zorder=4)
    for i in range(len(ordered)):
        if trig[i]:
            ax1.plot([i, i], [l6[i], l7[i]], color="#16A34A", lw=2.0, alpha=0.75, zorder=3)
    ax1.scatter(x, l7, marker="o", s=54,
                c=["#16A34A" if t else "#1D4ED8" for t in trig],
                edgecolors="#0F172A", lw=0.7, label="L7 Adaptive Module (green=triggered, blue=skipped)", zorder=5)

    ef_x = [i for i, v in enumerate(l7_ef) if v is not None]
    ef_v = [v for v in l7_ef if v is not None]
    ax1.scatter(ef_x, ef_v, marker="^", s=34, color="#0D9488", alpha=0.9, label="L7 Ef ± 2 eV (25/25 < 1 meV)", zorder=4)

    ax1.axhline(1.0, color="#DC2626", ls="--", lw=1.1, alpha=0.85)
    ax1.text(len(ordered) - 0.6, 1.18, "1 meV", color="#DC2626", fontsize=8.4, fontweight="bold", ha="right")
    ax1.text(len(ent) / 2 - 0.5, 4200, "14 Hard Systems (L2 ≥ 1 meV; L7: 12/14 < 1 meV)",
             ha="center", va="center", fontsize=8.8, fontweight="bold", color="#991B1B")
    ax1.text(len(ent) + len(iso) / 2 - 0.5, 4200, "12 Easy Systems (L2 < 1 meV; 12/12 < 0.05 meV)",
             ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1E40AF")

    ax1.set_yscale("log")
    ax1.set_ylim(4e-4, 8000)
    ax1.set_xlim(-0.6, len(ordered) - 0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["material"] for r in ordered], rotation=52, ha="right", fontsize=8.3, fontweight="bold")
    ax1.set_ylabel("New Holdout Band Interpolation RMS (meV, log scale)", fontsize=10.0, fontweight="bold")
    ax1.set_title("A. Complete 26-Material Error Landscape (Brand-New 1000-pt Holdout)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, which="major", axis="y", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=7.8, framealpha=0.95)

    # Panel B: uniform x-axis (224-pt Dev RMS) vs y-axis (Brand-New 1000-pt Holdout RMS)
    dev_t = [r["layers"]["L7_joint_subspace"]["dev_all"] for r in rows if r["layers"]["L7_joint_subspace"]["subspace_opt_performed"]]
    hol_t = [r["layers"]["L7_joint_subspace"]["holdout_all"] for r in rows if r["layers"]["L7_joint_subspace"]["subspace_opt_performed"]]
    nam_t = [r["material"] for r in rows if r["layers"]["L7_joint_subspace"]["subspace_opt_performed"]]

    dev_s = [r["layers"]["L7_joint_subspace"]["dev_all"] for r in rows if not r["layers"]["L7_joint_subspace"]["subspace_opt_performed"]]
    hol_s = [r["layers"]["L7_joint_subspace"]["holdout_all"] for r in rows if not r["layers"]["L7_joint_subspace"]["subspace_opt_performed"]]

    dev_all = [r["layers"]["L7_joint_subspace"]["dev_all"] for r in rows]
    om_all = [r["layers"]["L7_joint_subspace"]["holdout_all_min_omega"] for r in rows]

    lims = [5e-4, 5.0]
    ax2.plot(lims, lims, "--", color="#64748B", lw=1.1, label="Ideal parity (y = x)")
    ax2.fill_between(lims, [v * 0.7 for v in lims], [v * 1.43 for v in lims], color="#F1F5F9", alpha=0.7, label="±30% sampling band")

    ax2.scatter(dev_s, hol_s, s=55, marker="s", color="#3B82F6", edgecolors="#0F172A", lw=0.6, label="L7 Skipped, dev-selected (17 mats)", zorder=4)
    ax2.scatter(dev_t, hol_t, s=68, marker="o", color="#16A34A", edgecolors="#0F172A", lw=0.7, label="L7 Triggered, dev-selected (9 mats)", zorder=5)
    ax2.scatter(dev_all, om_all, s=30, marker="D", facecolors="none", edgecolors="#DC2626", lw=1.1,
                label="L7 min_omega endpoint (mean 0.275 vs 0.272)", zorder=6)

    lbl_pos = {
        "hBN": (1.02, 0.72),
        "BP": (1.12, 0.96),
        "GaTe": (1.08, 0.76),
        "GaN": (0.68, 1.32),
        "InSe": (0.55, 1.25),
    }
    for nm, dx_v, dy_v in zip(nam_t, dev_t, hol_t):
        if nm in lbl_pos:
            mx, my = lbl_pos[nm]
            ax2.text(dx_v * mx, dy_v * my, nm, fontsize=7.8, fontweight="bold", color="#14532D")

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("224-Point Development Set RMS (meV)", fontsize=10.0, fontweight="bold")
    ax2.set_ylabel("Brand-New 1000-Point Holdout RMS (meV)", fontsize=10.0, fontweight="bold")
    ax2.set_title("B. In-Material Off-Grid Generalization & Endpoint Control", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, which="major", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=7.7, framealpha=0.95)

    plt.tight_layout(pad=1.6)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig4_26mat_landscape.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved polished fig4_26mat_landscape.{png,pdf}")


if __name__ == "__main__":
    make_fig1()
    make_fig4()
