#!/usr/bin/env python3
"""Generate publication-grade Fig. 2 (7-Layer + Decomposition) and Fig. 3 (Mechanism + Real Band Overlay)."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/home/public/dftcourse3/liwensheng/AutoWannier")
DATA = Path("/home/public/dftcourse3/liwensheng/autowannier-data")
PUB = REPO / "experiments/final-validation/thesis-7layer-ablation"
FIG_DIR = REPO / "paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))
from tools.evaluation import AO, Model
from workflow.selection import load

SUM7 = load(PUB / "summary.json")
DECOMP = load(PUB / "fixed-capacity-decomposition.json")
REG = load(DATA / "final-hybrid-validation-20261126/registration.json")["materials"]

plt.rcParams.update({
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig2():
    s26 = SUM7["all26"]
    s_ent = SUM7["entangled14"]
    d26 = DECOMP["all26"]
    def25 = DECOMP["ef25"]
    dent = DECOMP["entangled14"]

    stages = [
        ("L1\nOriginal", s26["L1_original"]["all_mean"], s_ent["L1_original"]["all_mean"], s26["L1_original"]["ef_mean"], s26["L1_original"]["all_median"], s26["L1_original"]["all_lt_1meV"], 23),
        ("L2\nFixed", s26["L2_fixed"]["all_mean"], s_ent["L2_fixed"]["all_mean"], s26["L2_fixed"]["ef_mean"], s26["L2_fixed"]["all_median"], s26["L2_fixed"]["all_lt_1meV"], 26),
        ("L3\n+Subspace", s26["L3_subspace"]["all_mean"], s_ent["L3_subspace"]["all_mean"], s26["L3_subspace"]["ef_mean"], s26["L3_subspace"]["all_median"], s26["L3_subspace"]["all_lt_1meV"], 26),
        ("L4\n+Log-spread", s26["L4_logspread"]["all_mean"], s_ent["L4_logspread"]["all_mean"], s26["L4_logspread"]["ef_mean"], s26["L4_logspread"]["all_median"], s26["L4_logspread"]["all_lt_1meV"], 26),
        ("L5\n+Adaptive\nnw", s26["L5_adaptive_cap"]["all_mean"], s_ent["L5_adaptive_cap"]["all_mean"], s26["L5_adaptive_cap"]["ef_mean"], s26["L5_adaptive_cap"]["all_median"], s26["L5_adaptive_cap"]["all_lt_1meV"], 26),
        ("L6\n+Multiscale", s26["L6_multiscale"]["all_mean"], s_ent["L6_multiscale"]["all_mean"], s26["L6_multiscale"]["ef_mean"], s26["L6_multiscale"]["all_median"], s26["L6_multiscale"]["all_lt_1meV"], 26),
        ("L7-Pure*\n(Post-hoc)", d26["L7_pure_mean"], dent["L7_pure_mean"], def25["L7_pure_mean"], d26["L7_pure_median"], d26["L7_pure_lt_1meV"], 26),
        ("L7-Full\n(Adaptive)", s26["L7_joint_subspace"]["all_mean"], s_ent["L7_joint_subspace"]["all_mean"], s26["L7_joint_subspace"]["ef_mean"], s26["L7_joint_subspace"]["all_median"], s26["L7_joint_subspace"]["all_lt_1meV"], 26),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.5), gridspec_kw={"width_ratios": [1.22, 1.18]})
    fig.patch.set_facecolor("white")

    # --- Panel A ---
    x = np.arange(len(stages))
    all_m = [t[1] for t in stages]
    ent_m = [t[2] for t in stages]
    ef_m = [t[3] for t in stages]
    med_m = [t[4] for t in stages]

    ax1.axvspan(5.55, 7.45, color="#F0FDF4", alpha=0.75, zorder=0)
    ax1.plot(x, all_m, "-o", color="#1D4ED8", lw=2.5, ms=7.2, label="All 26 Mean (All-target)", zorder=4)
    ax1.plot(x, ent_m, "--s", color="#DC2626", lw=2.0, ms=6.2, label="14 Hard (L2 ≥ 1 meV) Mean", zorder=3)
    ax1.plot(x, ef_m, "-^", color="#0D9488", lw=2.0, ms=6.2, label="25 Valid Mean (Ef ± 2 eV)", zorder=4)
    ax1.plot(x, med_m, ":D", color="#7C3AED", lw=1.7, ms=5.5, label="All 26 Median (All-target)", zorder=3)

    ax1.axhline(1.0, color="#64748B", ls="-.", lw=1.0, alpha=0.85)
    ax1.text(-0.38, 1.15, "1 meV", color="#475569", fontsize=8.3, ha="left", va="bottom")

    pos_a = [
        (0.0, 1.25, "bottom", "center"),  # L1: 439.9
        (0.0, 1.25, "bottom", "center"),  # L2: 576.8
        (0.0, 0.56, "top", "center"),     # L3: 16.7
        (0.0, 0.55, "top", "center"),     # L4: 11.7
        (0.0, 1.42, "bottom", "center"),  # L5: 2.53
        (0.10, 1.12, "bottom", "left"),   # L6: 0.866
        (0.0, 1.24, "bottom", "center"),  # L7-Pure: 0.415 (clean gap below red 0.757)
        (0.14, 1.00, "center", "left"),   # L7-Full: 0.272
    ]
    for xi, val, (dx, mult, va, ha) in zip(x, all_m, pos_a):
        lbl = f"{val:.1f}" if val >= 10 else (f"{val:.2f}" if val >= 1 else f"{val:.3f}")
        ax1.text(xi + dx, val * mult, lbl, ha=ha, va=va, fontsize=8.0, fontweight="bold", color="#1E3A8A")

    ax1.text(6.0, ef_m[6] * 0.72, f"{ef_m[6]:.3f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#0F766E")
    ax1.text(7.14, ef_m[7] * 1.05, f"{ef_m[7]:.3f}", ha="left", va="center", fontsize=7.8, fontweight="bold", color="#0F766E")

    ax1.set_yscale("log")
    ax1.set_ylim(0.008, 4800)
    ax1.set_xlim(-0.48, 7.85)
    for xi, t in enumerate(stages):
        cnt, tot = t[5], t[6]
        is_l7f = (xi == 7)
        is_l7p = (xi == 6)
        bg = "#DCFCE7" if is_l7f else ("#FEF3C7" if is_l7p else "#F1F5F9")
        ec = "#16A34A" if is_l7f else ("#D97706" if is_l7p else "#CBD5E1")
        fc = "#15803D" if is_l7f else ("#92400E" if is_l7p else "#334155")
        ax1.text(xi, 2700, f"{cnt}/{tot}\n<1meV", ha="center", va="center", fontsize=7.2,
                 fontweight="bold" if (is_l7f or is_l7p) else "normal", color=fc,
                 bbox=dict(boxstyle="round,pad=0.20", facecolor=bg, edgecolor=ec, lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels([t[0] for t in stages], fontsize=8.0)
    ax1.set_ylabel("New Holdout Band Interpolation RMS (meV, log scale)", fontsize=10.0, fontweight="bold")
    ax1.set_title("A. 7-Layer Progression with Fixed-Capacity L7-Pure Decomposition", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(True, which="major", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8.0, framealpha=0.95)

    # --- Panel B: 9 Triggered Materials 3-Stage Paired Decomposition ---
    drows = sorted(DECOMP["materials"], key=lambda d: d["holdout_l6_all"], reverse=True)
    y = np.arange(len(drows))
    h = 0.25
    v6 = [d["holdout_l6_all"] for d in drows]
    vp = [d["holdout_l7_pure_all"] for d in drows]
    vf = [d["holdout_l7_full_all"] for d in drows]

    ax2.barh(y - h, v6, height=h, color="#94A3B8", edgecolor="#475569", lw=0.5, label="L6 (Fixed subspace)")
    ax2.barh(y, vp, height=h, color="#F59E0B", edgecolor="#92400E", lw=0.5, label="L7-Pure* (Post-hoc fixed nw, same L6 init: 76% of gain)")
    ax2.barh(y + h, vf, height=h, color="#16A34A", edgecolor="#14532D", lw=0.5, label="L7-Full (Adaptive module: 100% win rate)")

    ax2.axvline(1.0, color="#DC2626", ls="--", lw=1.1, alpha=0.85)
    ax2.text(1.06, len(drows) - 0.35, "1 meV", color="#DC2626", fontsize=8.2, fontweight="bold", va="top")

    for i, d in enumerate(drows):
        mx = max(d["holdout_l6_all"], d["holdout_l7_pure_all"], d["holdout_l7_full_all"])
        ex_lbl = f"ex:{d['extra_l6']}->{d['extra_l7_full']}" if d["nw_changed_in_full"] else f"ex:{d['extra_l6']} (fixed)"
        ax2.text(mx + 0.10, i, f"{d['holdout_l6_all']:.2f} → {d['holdout_l7_pure_all']:.2f} → {d['holdout_l7_full_all']:.2f}  [{ex_lbl}]",
                 va="center", ha="left", fontsize=7.6, fontweight="bold", color="#0F172A",
                 bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85))

    ax2.set_yticks(y)
    ax2.set_yticklabels([d["material"] for d in drows], fontsize=9.0, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 8.8)
    ax2.set_xlabel("New Holdout All-Target RMS (meV)", fontsize=10.0, fontweight="bold")
    ax2.set_title("B. Paired Decomposition on 9 Triggered Materials (L6 → L7-Pure → L7-Full)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(True, axis="x", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.95)

    plt.tight_layout(pad=1.5)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_7layer_and_decomposition.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig2_7layer_and_decomposition.{png,pdf}")


def make_fig3():
    fig = plt.figure(figsize=(17.2, 6.2))
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.0, 1.25], height_ratios=[3.0, 1.15], hspace=0.14, wspace=0.28)
    axA = fig.add_subplot(gs[:, 0])
    axB = fig.add_subplot(gs[:, 1])
    axC_top = fig.add_subplot(gs[0, 2])
    axC_bot = fig.add_subplot(gs[1, 2], sharex=axC_top)

    # --- Panel A: 9-Material Controlled Solver Benchmark ---
    brows = list(csv.DictReader((PUB / "solver-benchmark-9mat.csv").open()))
    mats_b = ["GaN", "hBN", "BP", "GaS", "InS", "GaSe", "GaTe", "InSe", "InTe"]
    def get_rec(m, tags):
        for tg in tags:
            for r in brows:
                if r["material"] == m and r["tag"] == tg:
                    return r
        return None

    x = np.arange(len(mats_b))
    w = 0.26
    g_cg, g_lb, g_al = [], [], []
    t_cg, t_al = [], []
    for m in mats_b:
        rcg = get_rec(m, ["Grassmann_CG_full", "Grassmann_CG_1200", "Grassmann_CG_400"])
        rlb = get_rec(m, ["Grassmann_LBFGS_m20"])
        ral = get_rec(m, ["Alt_plus_CG"])
        g_cg.append(float(rcg["joint_grad_inf"]))
        g_lb.append(float(rlb["joint_grad_inf"]))
        g_al.append(float(ral["joint_grad_inf"]))
        t_cg.append(float(rcg["joint_seconds"]))
        t_al.append(float(ral["joint_seconds"]))

    axA.bar(x - w, g_lb, width=w, color="#94A3B8", edgecolor="#475569", lw=0.6, label="Grassmann-LBFGS (m=20, 3/9 conv)")
    axA.bar(x, g_al, width=w, color="#F59E0B", edgecolor="#92400E", lw=0.6, label="Alt + CG (4/9 conv; faster on GaN/hBN/GaS/InS)")
    axA.bar(x + w, g_cg, width=w, color="#16A34A", edgecolor="#14532D", lw=0.6, label="Grassmann-CG (5/9 conv; 2–10× lower heavy grad)")

    axA.axhline(1e-6, color="#DC2626", ls="--", lw=1.2, label="Strict convergence tol (1e-6)")
    axA.axhspan(1e-3, 1.5e-2, color="#FEE2E2", alpha=0.55, zorder=0)
    axA.text(4.0, 3.8e-3, "Old Stiefel + L-BFGS (m=10) stalled range (1e-3 ~ 1e-2)",
             ha="center", va="center", fontsize=7.6, fontweight="bold", color="#991B1B")

    axA.set_yscale("log")
    axA.set_ylim(2e-7, 2.5e-2)
    axA.set_xticks(x)
    axA.set_xticklabels(mats_b, rotation=38, ha="right", fontsize=8.6, fontweight="bold")
    axA.set_ylabel("Final Joint Projected Gradient Norm (log scale)", fontsize=9.8, fontweight="bold")
    axA.set_title("A. 9-Material Controlled Solver Benchmark", fontsize=10.6, fontweight="bold", pad=10)
    axA.grid(True, which="major", axis="y", alpha=0.5)
    axA.legend(loc="upper left", fontsize=7.2, framealpha=0.95)

    # --- Panel B: Two-Condition Auto-Gate Phase Diagram (All 26 Materials) ---
    # Compute initial Omega_I/nw for all 26 materials from disentangle-report.json or freeze/summary
    L7_RUNS = DATA / "campaign-20261128/layer7-cli-26mat/runs"
    xs_skip1, ys_skip1 = [], []
    xs_skip2, ys_skip2, lbl_skip2 = [], [], []
    xs_trig, ys_trig, lbl_trig = [], [], []
    for r in SUM7["materials"]:
        m = r["material"]
        l7 = r["layers"]["L7_joint_subspace"]
        nw = int(r["nw_l7"])
        nt = int(r["N"])
        extra = nw - nt
        oi = l7.get("omega_I_per_wann")
        if oi is None:
            res = load(L7_RUNS / m / "result.json")
            out = Path(res["selected"]["all_target"]["receipt"]["output"])
            rep = load(out / "model/disentangle-report.json")
            oi = float(rep["Omega_I_initial"]) / nw
        if l7["subspace_opt_performed"]:
            xs_trig.append(extra); ys_trig.append(oi); lbl_trig.append(m)
        elif extra <= 0:
            xs_skip1.append(extra); ys_skip1.append(oi)
        else:
            xs_skip2.append(extra); ys_skip2.append(oi); lbl_skip2.append(m)

    # Shade quadrants
    axB.axvspan(-0.5, 0.5, color="#EFF6FF", alpha=0.7, zorder=0)
    axB.fill_between([0.5, 6.8], 0.0, 0.60, color="#FEF9C3", alpha=0.65, zorder=0)
    axB.fill_between([0.5, 6.8], 0.60, 5.8, color="#DCFCE7", alpha=0.55, zorder=0)
    axB.axvline(0.5, color="#2563EB", ls="--", lw=1.2)
    axB.axhline(0.60, color="#EA580C", ls="--", lw=1.2)

    axB.scatter(xs_skip1, ys_skip1, s=52, marker="s", color="#3B82F6", edgecolors="#0F172A", lw=0.6, label="Skip Cond.1: nw == nt (16 mats)", zorder=4)
    axB.scatter(xs_skip2, ys_skip2, s=78, marker="D", color="#D97706", edgecolors="#0F172A", lw=0.7, label="Skip Cond.2: Ω_I/nw < 0.60 (AlN)", zorder=5)
    axB.scatter(xs_trig, ys_trig, s=74, marker="o", color="#16A34A", edgecolors="#0F172A", lw=0.7, label="Trigger Joint Opt (9 mats)", zorder=5)

    for xi, yi, nm in zip(xs_skip2, ys_skip2, lbl_skip2):
        axB.text(xi + 0.16, yi - 0.03, f"{nm} ({yi:.2f})", fontsize=8.0, fontweight="bold", color="#92400E", va="center")

    offsets_b = {
        "GaN": (0.20, 0.16), "hBN": (0.20, -0.18),
        "GaS": (-0.24, 0.18), "GaSe": (-0.24, -0.18), "InTe": (0.22, 0.00),
        "BP": (-0.24, 0.04), "GaTe": (-0.26, 0.00), "InS": (-0.24, 0.16), "InSe": (-0.24, -0.16),
    }
    for xi, yi, nm in zip(xs_trig, ys_trig, lbl_trig):
        dx, dy = offsets_b.get(nm, (0.15, 0.0))
        ha = "left" if dx >= 0 else "right"
        axB.text(xi + dx, yi + dy, nm, fontsize=7.8, fontweight="bold", color="#14532D", ha=ha, va="center")

    axB.text(0.0, 2.55, "Cond. 1\nSkip\n(16 mats)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1D4ED8")
    axB.text(3.6, 0.18, "Cond. 2 Skip (Ω_I/nw < 0.60 Å²)", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#92400E")
    axB.text(3.6, 5.42, "Auto-Gate Trigger Region (9/9 Win)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#15803D")

    axB.set_xlim(-0.55, 6.75)
    axB.set_ylim(0.0, 5.75)
    axB.set_xticks([0, 1, 2, 4, 6])
    axB.set_xlabel("Extra Capacity DOF (nw - n_target)", fontsize=9.8, fontweight="bold")
    axB.set_ylabel("Initial Spread Density Ω_I / nw (Å²)", fontsize=9.8, fontweight="bold")
    axB.set_title("B. Two-Condition Auto-Gate Phase Diagram (26 Mats)", fontsize=10.6, fontweight="bold", pad=10)
    axB.grid(True, alpha=0.45)
    axB.legend(loc="center left", bbox_to_anchor=(0.13, 0.67), fontsize=6.9, framealpha=0.95)

    # --- Panel C: Real High-Symmetry Band Overlay on BP (Γ-X-S-Y-Γ) ---
    m_band = "BP"
    reg_bp = REG[m_band]
    pre_bp = Path(reg_bp["inputs"])
    ef_bp = float(reg_bp["config"]["fermi_level"])
    r_bp = next(r for r in SUM7["materials"] if r["material"] == m_band)
    lo, hi = int(r_bp["common_offset"]), int(r_bp["common_offset"]) + int(r_bp["common_count"])

    # High-symmetry path for 2D orthorhombic BP: Gamma(0,0) -> X(0.5,0) -> S(0.5,0.5) -> Y(0,0.5) -> Gamma(0,0)
    nodes = [
        ("Γ", np.array([0.0, 0.0, 0.0])),
        ("X", np.array([0.5, 0.0, 0.0])),
        ("S", np.array([0.5, 0.5, 0.0])),
        ("Y", np.array([0.0, 0.5, 0.0])),
        ("Γ", np.array([0.0, 0.0, 0.0])),
    ]
    nseg = 50
    ks_path, s_dist, tick_pos, tick_lbl = [], [], [0.0], [nodes[0][0]]
    cum = 0.0
    for seg in range(len(nodes) - 1):
        a, b = nodes[seg][1], nodes[seg + 1][1]
        for j in range(nseg):
            t = j / nseg
            pt = (1 - t) * a + t * b
            ks_path.append(pt)
            s_dist.append(cum + t * np.linalg.norm(b - a))
        cum += float(np.linalg.norm(b - a))
        tick_pos.append(cum)
        tick_lbl.append(nodes[seg + 1][0])
    ks_path.append(nodes[-1][1]); s_dist.append(cum)
    q_path = np.array(ks_path, dtype=np.float64)
    s_arr = np.array(s_dist, dtype=np.float64)

    ref_bp = AO(pre_bp).bands(q_path)[:, lo:hi] - ef_bp

    # Load L6, L7-Pure, and L7-Full models for BP
    ABL26 = DATA / "ablation-timing-20261126/materials"
    l6_seed = r_bp["layers"]["L6_multiscale"]["selected_seed"]
    l6_out = Path(load(ABL26 / m_band / "new_random24" / str(l6_seed) / "receipt.json")["output"])
    l6_cfg = load(l6_out / "config.json")
    off6 = int(l6_cfg["common_target_offset"])
    e_l6 = Model(l6_out / "model", correct=True, mesh=24).bands(q_path)[:, lo - off6:hi - off6] - ef_bp

    l7p_dir = DATA / "campaign-20261128/layer7-fixed-cap-decomp/runs" / m_band
    l7p_cfg = load(l7p_dir / "config.json")
    offp = int(l7p_cfg["common_target_offset"])
    e_l7p = Model(l7p_dir / "model", correct=True, mesh=24).bands(q_path)[:, lo - offp:hi - offp] - ef_bp

    l7f_res = load(L7_RUNS / m_band / "result.json")
    l7f_out = Path(l7f_res["selected"]["all_target"]["receipt"]["output"])
    l7f_cfg = load(l7f_out / "config.json")
    offf = int(l7f_cfg["common_target_offset"])
    e_l7f = Model(l7f_out / "model", correct=True, mesh=24).bands(q_path)[:, lo - offf:hi - offf] - ef_bp

    for b in range(ref_bp.shape[1]):
        axC_top.plot(s_arr, ref_bp[:, b], "-", color="#0F172A", lw=2.0, alpha=0.85, label="PAO Reference" if b == 0 else None)
        axC_top.plot(s_arr, e_l6[:, b], "--", color="#DC2626", lw=1.35, alpha=0.90, label="L6 (5.49 meV)" if b == 0 else None)
        axC_top.plot(s_arr, e_l7f[:, b], ":", color="#16A34A", lw=1.65, alpha=0.95, label="L7-Full (0.74 meV)" if b == 0 else None)

    axC_top.axhline(0.0, color="#64748B", ls="-.", lw=0.8)
    axC_top.axhspan(-2.0, 2.0, color="#F0FDFA", alpha=0.55, zorder=0)
    for tp in tick_pos[1:-1]:
        axC_top.axvline(tp, color="#CBD5E1", lw=0.8)
    axC_top.set_ylim(-5.5, 4.5)
    axC_top.set_xlim(0.0, cum)
    axC_top.set_ylabel("Energy − E_F (eV)", fontsize=9.5, fontweight="bold")
    axC_top.set_title("C. High-Symmetry Bands & Error Profile (BP, Γ–X–S–Y–Γ)", fontsize=10.6, fontweight="bold", pad=10)
    axC_top.legend(loc="lower right", fontsize=7.5, framealpha=0.95)
    plt.setp(axC_top.get_xticklabels(), visible=False)

    # Bottom error strip: max band error in meV along k-path
    err_l6 = np.max(np.abs(e_l6 - ref_bp), axis=1) * 1000.0
    err_l7p = np.max(np.abs(e_l7p - ref_bp), axis=1) * 1000.0
    err_l7f = np.max(np.abs(e_l7f - ref_bp), axis=1) * 1000.0
    axC_bot.plot(s_arr, err_l6, "-", color="#DC2626", lw=1.4, label="L6 max |ΔE|")
    axC_bot.plot(s_arr, err_l7p, "-", color="#D97706", lw=1.3, label="L7-Pure (nw=12)")
    axC_bot.plot(s_arr, err_l7f, "-", color="#16A34A", lw=1.5, label="L7-Full (nw=14)")
    axC_bot.axhline(1.0, color="#64748B", ls="--", lw=0.8)
    for tp in tick_pos[1:-1]:
        axC_bot.axvline(tp, color="#CBD5E1", lw=0.8)
    axC_bot.set_yscale("log")
    axC_bot.set_ylim(0.05, 160)
    axC_bot.set_xticks(tick_pos)
    axC_bot.set_xticklabels(tick_lbl, fontsize=9.0, fontweight="bold")
    axC_bot.set_ylabel("Max |ΔE| (meV)", fontsize=8.8, fontweight="bold")
    axC_bot.grid(True, axis="y", alpha=0.45)
    axC_bot.legend(loc="upper right", ncol=3, fontsize=6.5, framealpha=0.92, handlelength=1.2, columnspacing=0.7)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_mechanism_and_bands.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig3_mechanism_and_bands.{png,pdf}")


if __name__ == "__main__":
    make_fig2()
    make_fig3()
