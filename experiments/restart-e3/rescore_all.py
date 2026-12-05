"""Step 0: Re-score all saved models from E1c, E1e, E1f, E2 without refitting.

Computes three metrics symmetrically on the exact same 512 dev / 512 val k-points:
  1) low_n    : literal lowest n eigenvalues minus reference target bands (both D1 and B0)
  2) e_match  : pure eigenvalue Hungarian matching |E_model - E_ref| (both D1 and B0, no wavefunctions)
  3) ov_match : original wavefunction overlap Hungarian matching (D1 only, diagnostic)

Also reports semi-core buffer counts (bands below target_0 - 0.1 eV) and in-window
ghost-band k-point counts (> n model bands inside [target_0 - 0.1, target_{n-1} + 0.1]).
"""
import copy, csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, "/home/public/dftcourse3/liwensheng/autowannier-data/restart-e2")
from e1c_fit import AO, Model, adj, frame, projected, rms, sample

DATA_ROOT = Path("/home/public/dftcourse3/liwensheng/autowannier-data")
RUNS_DIR = Path(os.environ["AW_DATA"]) / "l7-dual-36mat-20261201/runs"
OUT_DIR = DATA_ROOT / "restart-e3/rescore"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def energy_match_diff(levels, target):
    """Pure eigenvalue matching: assign each of n target bands to a distinct model eigenvalue."""
    cost = np.abs(levels[:, None, :] - target[:, :, None])  # (Nk, n, Nw)
    idx = np.stack([linear_sum_assignment(c)[1] for c in cost])
    return np.take_along_axis(levels, idx, axis=1) - target, idx


def eval_d1(pts, r, c, sl, ef):
    k, _, _, energies, transform = pts
    b = transform @ frame(np.exp(2j * np.pi * k @ r.T), c)
    lam_min = float(np.linalg.eigvalsh(adj(b) @ b)[:, 0].min())
    levels, states, _ = projected(b, energies)
    target = energies[:, sl]
    n = target.shape[1]

    diff_low = levels[:, :n] - target
    rms_low = rms(diff_low, target, ef)

    diff_em, _ = energy_match_diff(levels, target)
    rms_em = rms(diff_em, target, ef)

    overlap = abs(states[:, sl]) ** 2
    idx_ov = np.stack([linear_sum_assignment(-p)[1] for p in overlap])
    diff_ov = np.take_along_axis(levels, idx_ov, axis=1) - target
    rms_ov = rms(diff_ov, target, ef)
    min_bproj = float(overlap.sum(axis=2).mean(axis=0).min())

    below = np.sum(levels < (target[:, 0:1] - 0.1), axis=1)
    in_win = np.sum((levels >= (target[:, 0:1] - 0.1)) & (levels <= (target[:, -1:] + 0.1)), axis=1)
    extra_in_win_k = int(np.sum(in_win > n))
    below_k = int(np.sum(below > 0))
    below_mean = float(np.mean(below))

    return dict(
        low_n=rms_low,
        e_match=rms_em,
        ov_match=rms_ov,
        lam_min=lam_min,
        min_bproj=min_bproj,
        below_k=below_k,
        below_mean=below_mean,
        extra_in_win_k=extra_in_win_k,
    )


def eval_b0(model_base, ao, radius, pts, sl):
    keep = np.linalg.norm(model_base.r @ ao.lat.T, axis=1) <= radius + 1e-8
    m = copy.copy(model_base)
    m.r = model_base.r[keep]
    m.h = model_base.h[keep]
    m.s = model_base.s[keep]
    m.mesh = model_base.mesh
    levels = m.bands(pts[0])
    target = pts[3][:, sl]
    n = target.shape[1]
    rms_low = rms(levels[:, :n] - target, target, ao.ef)
    diff_em, _ = energy_match_diff(levels, target)
    rms_em = rms(diff_em, target, ao.ef)
    below = np.sum(levels < (target[:, 0:1] - 0.1), axis=1)
    in_win = np.sum((levels >= (target[:, 0:1] - 0.1)) & (levels <= (target[:, -1:] + 0.1)), axis=1)
    return dict(
        low_n=rms_low,
        e_match=rms_em,
        below_k=int(np.sum(below > 0)),
        extra_in_win_k=int(np.sum(in_win > n)),
    )


mat_cache = {}
b0_cache = {}


def get_mat(mat):
    if mat not in mat_cache:
        src = RUNS_DIR / mat
        meta = json.loads((src / "run.json").read_text())
        ao = AO(meta["inputs"])
        sl = slice(meta["target_offset"], meta["target_offset"] + meta["target_count"])
        dev = sample(ao, False)
        val = sample(ao, True)
        folder = src / "all_target"
        cfg = json.loads((folder / "scdm_config.json").read_text())
        model_base = Model(folder, mesh=cfg["kmesh"])
        mat_cache[mat] = (ao, sl, meta, cfg["num_wann"], dev, val, model_base)
    return mat_cache[mat]


def get_b0(mat, radius):
    key = (mat, round(radius, 6))
    if key not in b0_cache:
        ao, sl, _, _, dev, val, model_base = get_mat(mat)
        b0_cache[key] = (
            eval_b0(model_base, ao, radius, dev, sl),
            eval_b0(model_base, ao, radius, val, sl),
        )
    return b0_cache[key]


def collect_dirs():
    jobs = []
    e1c_root = DATA_ROOT / "restart-e1c/batch-15000/fits"
    for p in sorted(e1c_root.glob("*/result.json")):
        d = json.loads(p.read_text())
        st = d["parameters"].get("stage")
        if st == "fidelity" or "probe" in p.parent.name:
            continue
        jobs.append(("E1c", p.parent))
    for p in sorted((DATA_ROOT / "restart-e1e/fits").glob("*/result.json")):
        jobs.append(("E1e", p.parent))
    for p in sorted((DATA_ROOT / "restart-e1f/fits").glob("*/result.json")):
        jobs.append(("E1f", p.parent))
    for p in sorted((DATA_ROOT / "restart-e2/fits").glob("*/result.json")):
        jobs.append(("E2", p.parent))
    return jobs


def main():
    jobs = collect_dirs()
    print(f"Total models to rescore: {len(jobs)}", flush=True)
    rows = []
    max_ov_drift = 0.0
    max_b0_drift = 0.0

    for exp, folder in jobs:
        d = json.loads((folder / "result.json").read_text())
        par = d["parameters"]
        mat = par["material"]
        ao, sl, meta, b0_nw, dev, val, _ = get_mat(mat)
        mod = np.load(folder / "model.npz")
        r, c = mod["r"], mod["c"]
        nw = c.shape[-1]
        radius = float(d["radius_A"])

        dev_d1 = eval_d1(dev, r, c, sl, ao.ef)
        val_d1 = eval_d1(val, r, c, sl, ao.ef)
        dev_b0, val_b0 = get_b0(mat, radius)

        if par.get("arm", "main") != "include":
            stored_val_ov = d["validation"]["rms_meV"][0]
            drift = abs(val_d1["ov_match"][0] - stored_val_ov)
            max_ov_drift = max(max_ov_drift, drift)
            stored_b0 = d["validation"].get("B0_meV") or d["validation"].get("B0_original_targets_meV")
            if stored_b0 is not None:
                b0_drift = abs(val_b0["low_n"][0] - stored_b0[0])
                max_b0_drift = max(max_b0_drift, b0_drift)

        rows.append(dict(
            exp=exp,
            folder=folder.name,
            material=mat,
            arm=par.get("arm", "main"),
            stage=par.get("stage", ""),
            shell=int(par["shell"]),
            extra=int(par["extra"]),
            n_target=int(meta["target_count"]),
            target_offset=int(meta["target_offset"]),
            nw=int(nw),
            b0_nw=int(b0_nw),
            b0_same_nw=int(nw == b0_nw),
            weight=int(par["weight"]),
            seed=int(par["seed"]),
            mu=float(par["mu"]),
            interval=d.get("interval", -1),
            radius_A=radius,
            dev_ov_all=dev_d1["ov_match"][0],
            dev_ov_e2=dev_d1["ov_match"][1],
            dev_low_all=dev_d1["low_n"][0],
            dev_low_e2=dev_d1["low_n"][1],
            dev_em_all=dev_d1["e_match"][0],
            dev_em_e2=dev_d1["e_match"][1],
            val_ov_all=val_d1["ov_match"][0],
            val_ov_e2=val_d1["ov_match"][1],
            val_low_all=val_d1["low_n"][0],
            val_low_e2=val_d1["low_n"][1],
            val_em_all=val_d1["e_match"][0],
            val_em_e2=val_d1["e_match"][1],
            b0_val_low_all=val_b0["low_n"][0],
            b0_val_low_e2=val_b0["low_n"][1],
            b0_val_em_all=val_b0["e_match"][0],
            b0_val_em_e2=val_b0["e_match"][1],
            val_lam_min=val_d1["lam_min"],
            val_min_bproj=val_d1["min_bproj"],
            val_below_k=val_d1["below_k"],
            val_below_mean=val_d1["below_mean"],
            val_extra_in_win_k=val_d1["extra_in_win_k"],
            b0_below_k=val_b0["below_k"],
            b0_extra_in_win_k=val_b0["extra_in_win_k"],
        ))

    print(f"Rescored {len(rows)} models. Sanity check: max_ov_drift={max_ov_drift:.2e} meV, max_b0_drift={max_b0_drift:.2e} meV", flush=True)

    csv_path = OUT_DIR / "all_models.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    PRIMARY_E2 = ("BP", "hBN", "MoS2")
    BROAD_E2 = ("AlN", "SnS2", "MgCl2", "ZrS2", "WS2", "MoSe2", "InSe", "GaS")

    def summarize_group(label, subset, k_seeds=3):
        sub = [r for r in subset if r["seed"] < k_seeds]
        if not sub:
            return None
        p_ov = min(sub, key=lambda r: r["dev_ov_all"])
        p_low = min(sub, key=lambda r: r["dev_low_all"])
        p_em = min(sub, key=lambda r: r["dev_em_all"])
        return dict(
            label=label,
            material=sub[0]["material"],
            shell=sub[0]["shell"],
            n=sub[0]["n_target"],
            off=sub[0]["target_offset"],
            nw=sub[0]["nw"],
            k_seeds=len(sub),
            b0_low_all=p_low["b0_val_low_all"],
            b0_low_e2=p_low["b0_val_low_e2"],
            b0_em_all=p_em["b0_val_em_all"],
            b0_em_e2=p_em["b0_val_em_e2"],
            ov_all=p_ov["val_ov_all"],
            ov_e2=p_ov["val_ov_e2"],
            low_all=p_low["val_low_all"],
            low_e2=p_low["val_low_e2"],
            em_all=p_em["val_em_all"],
            em_e2=p_em["val_em_e2"],
            below_k=p_em["val_below_k"],
            extra_win_k=p_em["val_extra_in_win_k"],
            b0_extra_win_k=p_em["b0_extra_in_win_k"],
            min_bproj=p_em["val_min_bproj"],
            lam_min=p_em["val_lam_min"],
        )

    def fmt_pair(v_all, v_e2):
        a = f"{v_all:7.2f}"
        b = f"{v_e2:6.2f}" if v_e2 is not None else "   -- "
        return f"{a}/{b}"

    def wl(d_all, d_e2, b_all, b_e2):
        w_a = "W" if d_all < b_all else "L"
        if d_e2 is None or b_e2 is None:
            return f"{w_a}/-"
        w_e = "W" if d_e2 < b_e2 else "L"
        return f"{w_a}/{w_e}"

    def print_table(title, groups):
        print(f"\n================ {title} ================")
        print(f"{'Group':26s} | {'Nw(off)':7s} | {'B0 low_n':14s} | {'Old ov_match':14s} {'W/L':3s} | {'New low_n':14s} {'W/L':3s} | {'Sym e_match':14s} {'W/L':3s} | {'belK':4s} {'ghK':4s} {'b0G':3s}")
        print("-" * 130)
        c_ov = [0, 0]; c_low = [0, 0]; c_em = [0, 0]
        for g in groups:
            if g is None: continue
            w_ov = wl(g["ov_all"], g["ov_e2"], g["b0_low_all"], g["b0_low_e2"])
            w_lw = wl(g["low_all"], g["low_e2"], g["b0_low_all"], g["b0_low_e2"])
            w_em = wl(g["em_all"], g["em_e2"], g["b0_em_all"], g["b0_em_e2"])
            for cnt, w in [(c_ov, w_ov), (c_low, w_lw), (c_em, w_em)]:
                cnt[1] += 1; cnt[0] += int(w[0] == "W")
                if w[2] != "-":
                    cnt[1] += 1; cnt[0] += int(w[2] == "W")
            print(f"{g['label']:26s} | {g['nw']:2d}({g['off']:2d}) | {fmt_pair(g['b0_low_all'], g['b0_low_e2'])} | {fmt_pair(g['ov_all'], g['ov_e2'])} {w_ov} | {fmt_pair(g['low_all'], g['low_e2'])} {w_lw} | {fmt_pair(g['em_all'], g['em_e2'])} {w_em} | {g['below_k']:4d} {g['extra_win_k']:4d} {g['b0_extra_win_k']:3d}")
        print(f"  TOTAL WINS vs B0: old(ov_match)={c_ov[0]}/{c_ov[1]} | new(low_n)={c_low[0]}/{c_low[1]} | sym(e_match)={c_em[0]}/{c_em[1]}")

    g_e1c = []
    for mat in ("GaN", "graphene"):
        for sh in (1, 2):
            for arm, mu in [("main", 1.0), ("control", 0.0)]:
                sub = [r for r in rows if r["exp"] == "E1c" and r["material"] == mat and r["shell"] == sh and r["b0_same_nw"] and r["weight"] == 4 and r["arm"] == arm and r["mu"] == mu]
                g_e1c.append(summarize_group(f"E1c {mat:8s} sh{sh} {arm:7s}", sub, 3))
    print_table("E1c (B0_same_nw, w=4)", g_e1c)

    g_e1e = []
    for mat in ("GaN", "graphene"):
        for sh in (1, 2):
            sub = [r for r in rows if r["exp"] == "E1e" and r["material"] == mat and r["shell"] == sh and r["b0_same_nw"] and r["weight"] == 4 and r["mu"] == 0.1]
            g_e1e.append(summarize_group(f"E1e {mat:8s} sh{sh} mu0.1", sub, 3))
    print_table("E1e (B0_same_nw, w=4, mu=0.1)", g_e1e)

    g_e1f = []
    for sh in (1, 2):
        for iv in (1000, 5000):
            sub = [r for r in rows if r["exp"] == "E1f" and r["material"] == "GaN" and r["shell"] == sh and r["b0_same_nw"] and r["interval"] == iv]
            g_e1f.append(summarize_group(f"E1f GaN sh{sh} K={iv}", sub, 3))
    print_table("E1f (GaN, B0_same_nw, top-3 dev pick)", g_e1f)

    g_e2a = []
    for mat in PRIMARY_E2:
        for sh in (1, 2):
            sub = [r for r in rows if r["exp"] == "E2" and r["material"] == mat and r["shell"] == sh and r["b0_same_nw"] and r["mu"] == 0.1 and r["interval"] == 1000]
            g_e2a.append(summarize_group(f"E2a {mat:8s} sh{sh}", sub, 3))
    print_table("E2a Primary (frozen R*, B0_same_nw, top-3 dev pick)", g_e2a)

    g_e2b = []
    for mat in BROAD_E2:
        for sh in (1, 2):
            sub = [r for r in rows if r["exp"] == "E2" and r["material"] == mat and r["shell"] == sh and r["b0_same_nw"] and r["mu"] == 0.1 and r["interval"] == 1000]
            g_e2b.append(summarize_group(f"E2b {mat:8s} sh{sh}", sub, 3))
    print_table("E2b Broad (frozen R*, B0_same_nw, 3-seed dev pick)", g_e2b)

    g_e2c = []
    for mat in PRIMARY_E2:
        for sh in (1, 2):
            for tag, mu, iv in [("K_inf", 0.1, 0), ("mu0", 0.0, 1000), ("mu1", 1.0, 1000)]:
                sub = [r for r in rows if r["exp"] == "E2" and r["material"] == mat and r["shell"] == sh and r["b0_same_nw"] and r["mu"] == mu and r["interval"] == iv]
                g_e2c.append(summarize_group(f"E2c {mat:5s} sh{sh} {tag:5s}", sub, 3))
    print_table("E2c Ablation (B0_same_nw, 3-seed dev pick)", g_e2c)

    all_groups = [g for g in (g_e1c + g_e1e + g_e1f + g_e2a + g_e2b + g_e2c) if g]
    sum_path = OUT_DIR / "summary_by_group.csv"
    with sum_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_groups[0].keys()))
        w.writeheader()
        w.writerows(all_groups)
    print(f"\nSaved {csv_path} and {sum_path}", flush=True)


if __name__ == "__main__":
    main()
