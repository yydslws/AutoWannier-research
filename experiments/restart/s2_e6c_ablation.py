"""E6c: Mechanism Ablations, Dev-Grid Sparsity, and Shell-3 Scaling (WS2, BP, GaN, hBN).

Tests three key referee questions on 4 representative exact-OLPpo materials:
  1. Component ablation (Shell 1 & 2, fixed lam=1e-2):
       - J1        : band + P_n, fixed truncated B0 r(R)
       - J2-rOnly  : fixed J1 H(R), optimize r(R) only (tests joint H+r vs sequential)
       - J2-noPn   : start from C1o, joint H+r with band + optical + Omega_occ, lam=0 (isolates P_n)
       - J2-full   : full J2 (band + P_n + optical + Omega_occ + r)
  2. Dev-grid sparsity (Shell 1 & 2, lam=1e-2): 12x12 (144 pts) & 16x16 (256 pts) vs 24x24 (576 pts)
  3. Shell-3 scaling (4 materials): B0-rfull vs J1 vs J2 at R_s3 = 1.35 * R_s2 (tests whether
     Shell-1 J2 beats Shell-3 B0-rfull with far fewer hoppings).

Evaluated on shared independent final_kpts.npy (512 points) under exact OLPpo + WYS curvature.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import time

import numpy as np

from e5b_core import FixedHFitter, MaskedHermitianBasis, extract_b0_and_masks, native_ao_conn_blocks
from r2_core import AO, Model, capacity, dev_kpoints, rms
from s2_e5b_final import (
    J2_RIDGE_A,
    J2JointFitter,
    build_dev_projector_ref,
    eval_ao_truth_full,
    eval_model_wys,
    fit_j1,
    get_win_ev,
)
from s2_e6b_downstream import extract_b0_A_safe
from s2_probe import error_stats, get_tau_ao

MATS = ["WS2", "BP", "GaN", "hBN"]


def uniform_grid(nk1):
    g = np.arange(nk1) / nk1
    kx, ky = np.meshgrid(g, g, indexing="ij")
    return np.c_[kx.ravel(), ky.ravel(), np.zeros(nk1 * nk1)]


def eval_and_format(material, shell, exp_tag, nR, radius_A, r_cut, lat, hm, Am, k_final, truth_final, n, nocc, band_rel, ef):
    res = eval_model_wys(r_cut, lat, hm, Am, k_final, n, nocc, band_rel, truth_final["specs"])
    b_rms = rms(res["e"][:, :n] - truth_final["e_target"], truth_final["e_target"], ef)
    ghost = int(((res["e"] <= truth_final["e_target"][:, -1:] - 0.05).sum(axis=1) > n).sum())
    om_b = error_stats(res["omega_band"][truth_final["band_mask"]], truth_final["omega_band"][truth_final["band_mask"]])
    v2 = error_stats(res["vcv_sq"][truth_final["v2_mask"]], truth_final["vcv_sq"][truth_final["v2_mask"]])
    vw = error_stats(res["opt_flat"], truth_final["opt_ref_flat"])
    oo = error_stats(res["omega_occ"], truth_final["omega_occ"])
    return dict(
        material=material, shell=shell, variant=exp_tag, nR=nR, radius_A=round(radius_A, 3),
        band_all_meV=round(b_rms[0], 4),
        band_Ef2_meV=round(b_rms[1], 4) if b_rms[1] is not None else "",
        omega_rel_rms_pct=round(om_b["rel_rms_pct"], 4),
        omega_med_rel_pct=round(om_b["med_rel_pct"], 4),
        v2_cv_rel_rms_pct=round(v2["rel_rms_pct"], 4),
        v2_win_rel_rms_pct=round(vw["rel_rms_pct"], 4),
        omega_occ_rel_rms_pct=round(oo["rel_rms_pct"], 4),
        ghost_k=ghost,
    )


def run_ablation_case(material, shell, final_kpts_path):
    t0 = time.monotonic()
    root = Path(os.environ["AW_DATA"])
    e4 = root / "restart-e4"
    src = root / "l7-dual-36mat-20261201/runs" / material
    ao = AO(json.loads((src / "run.json").read_text())["inputs"])
    tau_ao = get_tau_ao(ao)
    n, off, nw = capacity(material)
    base = src / "all_target"
    mesh = json.loads((base / "scdm_config.json").read_text())["kmesh"]
    model_b0 = Model(base, mesh=mesh)
    conn = native_ao_conn_blocks(ao)

    c1o_dir = e4 / "fits" / material / str(shell) / "C1o"
    c1o_meta = json.loads((c1o_dir / "comparison.json").read_text())
    radius_A = float(c1o_meta["radius_A"])
    with np.load(c1o_dir / f"{c1o_meta['selected']['seed']}.npz") as f:
        r_cut = f["r"]
        h_c1o = f["h"]

    b0_rmap = {tuple(int(x) for x in rv): i for i, rv in enumerate(model_b0.r)}
    h_b0 = np.stack([model_b0.h[b0_rmap[tuple(int(x) for x in rv)]] for rv in r_cut])
    A_b0r = extract_b0_and_masks(ao, base, conn, r_cut)["A_b0r"]

    dev24 = dev_kpoints()
    k_final = np.load(final_kpts_path)
    ev_dev = ao.bands(dev24)[:, off:off + n]
    nocc = int(np.median((ao.bands(dev24[:64]) < ao.ef).sum(axis=1) - off))
    win_ev = get_win_ev(ev_dev, ao.ef)
    band_rel = np.where((np.abs(ev_dev - ao.ef) <= win_ev).any(axis=0))[0].tolist() or list(range(n))

    truth_dev = eval_ao_truth_full(ao, conn, tau_ao, dev24, off, n, nocc, band_rel, win_ev, is_graphene=False, compute_omega=True)
    pref_dev = build_dev_projector_ref(model_b0, dev24, n, nw, ao.ef, win_ev)
    truth_final = eval_ao_truth_full(ao, conn, tau_ao, k_final, off, n, nocc, band_rel, win_ev, is_graphene=False, compute_omega=True)

    lam = 1e-2
    rows = []

    # 1) J1 (lam=1e-2)
    h_j1, _ = fit_j1(r_cut, h_b0, dev24, truth_dev["e_target"], pref_dev, lam)
    rows.append(eval_and_format(material, shell, "J1-lam0.01", len(r_cut), radius_A, r_cut, ao.lat, h_j1, A_b0r, k_final, truth_final, n, nocc, band_rel, ao.ef))

    # 2) J2-rOnly (fixed J1 H, optimize r(R) only)
    basis_a = MaskedHermitianBasis(r_cut, nw, None)
    f_ronly = FixedHFitter(r_cut, ao.lat, h_j1, dev24, truth_dev, nocc, basis_a, A_b0r, is_graphene=False)
    A_ronly, _ = f_ronly.fit(f_ronly.pack_A(A_b0r), lam=J2_RIDGE_A, maxiter=1500)
    rows.append(eval_and_format(material, shell, "J2-rOnly-lam0.01", len(r_cut), radius_A, r_cut, ao.lat, h_j1, A_ronly, k_final, truth_final, n, nocc, band_rel, ao.ef))

    # 3) J2-noPn (start from C1o, lam=0 -> joint H+r without projector constraint)
    j2_fitter = J2JointFitter(r_cut, ao.lat, dev24, truth_dev, pref_dev, nocc, A_b0r, is_graphene=False)
    h_nopn, A_nopn, _ = j2_fitter.fit(h_c1o, A_b0r, lam=0.0)
    rows.append(eval_and_format(material, shell, "J2-noPn", len(r_cut), radius_A, r_cut, ao.lat, h_nopn, A_nopn, k_final, truth_final, n, nocc, band_rel, ao.ef))

    # 4) J2-full (lam=1e-2)
    h_j2, A_j2, _ = j2_fitter.fit(h_j1, A_b0r, lam=lam)
    rows.append(eval_and_format(material, shell, "J2-full-lam0.01", len(r_cut), radius_A, r_cut, ao.lat, h_j2, A_j2, k_final, truth_final, n, nocc, band_rel, ao.ef))

    # 5) Dev-grid sparsity: 12x12 and 16x16
    for nk1 in (12, 16):
        dev_sp = uniform_grid(nk1)
        tr_sp = eval_ao_truth_full(ao, conn, tau_ao, dev_sp, off, n, nocc, band_rel, win_ev, is_graphene=False, compute_omega=True)
        pr_sp = build_dev_projector_ref(model_b0, dev_sp, n, nw, ao.ef, win_ev)
        h_j1_sp, _ = fit_j1(r_cut, h_b0, dev_sp, tr_sp["e_target"], pr_sp, lam)
        j2_sp = J2JointFitter(r_cut, ao.lat, dev_sp, tr_sp, pr_sp, nocc, A_b0r, is_graphene=False)
        h_j2_sp, A_j2_sp, _ = j2_sp.fit(h_j1_sp, A_b0r, lam=lam)
        rows.append(eval_and_format(material, shell, f"J2-grid{nk1}x{nk1}-lam0.01", len(r_cut), radius_A, r_cut, ao.lat, h_j2_sp, A_j2_sp, k_final, truth_final, n, nocc, band_rel, ao.ef))

    print(f"[E6c ablation {material:5s} s{shell}] DONE in {time.monotonic()-t0:.1f}s", flush=True)
    return rows


def run_shell3_case(material, final_kpts_path):
    t0 = time.monotonic()
    root = Path(os.environ["AW_DATA"])
    e4 = root / "restart-e4"
    src = root / "l7-dual-36mat-20261201/runs" / material
    ao = AO(json.loads((src / "run.json").read_text())["inputs"])
    tau_ao = get_tau_ao(ao)
    n, off, nw = capacity(material)
    base = src / "all_target"
    mesh = json.loads((base / "scdm_config.json").read_text())["kmesh"]
    model_b0 = Model(base, mesh=mesh)
    conn = native_ao_conn_blocks(ao)

    c1o_s2 = json.loads((e4 / "fits" / material / "2" / "C1o" / "comparison.json").read_text())
    r_s2 = float(c1o_s2["radius_A"])
    # Shell 3 = 1.35 * R_s2 (guaranteed strictly larger than shell 2, within symmetric 2*kmesh FFT grid)
    m0, m1 = int(mesh[0]), int(mesh[1])
    in_fft = (np.abs(model_b0.r[:, 0]) < m0) & (np.abs(model_b0.r[:, 1]) < m1)
    r_norms = np.linalg.norm(model_b0.r @ ao.lat.T, axis=1)
    target_r3 = 1.35 * r_s2
    keep = in_fft & (r_norms <= target_r3 + 1e-8)
    if int(keep.sum()) <= int((in_fft & (r_norms <= r_s2 + 1e-8)).sum()):
        extra = np.unique(np.round(r_norms[in_fft & (r_norms > r_s2 + 1e-6)], 4))
        if len(extra) > 0:
            target_r3 = float(extra[min(2, len(extra) - 1)])
            keep = in_fft & (r_norms <= target_r3 + 1e-8)
    r_cut = model_b0.r[keep]
    h_b0 = model_b0.h[keep]
    radius_A = float(np.max(r_norms[keep]))
    A_b0r = extract_b0_A_safe(ao, base, conn, r_cut)

    dev24 = dev_kpoints()
    k_final = np.load(final_kpts_path)
    ev_dev = ao.bands(dev24)[:, off:off + n]
    nocc = int(np.median((ao.bands(dev24[:64]) < ao.ef).sum(axis=1) - off))
    win_ev = get_win_ev(ev_dev, ao.ef)
    band_rel = np.where((np.abs(ev_dev - ao.ef) <= win_ev).any(axis=0))[0].tolist() or list(range(n))

    truth_dev = eval_ao_truth_full(ao, conn, tau_ao, dev24, off, n, nocc, band_rel, win_ev, is_graphene=False, compute_omega=True)
    pref_dev = build_dev_projector_ref(model_b0, dev24, n, nw, ao.ef, win_ev)
    truth_final = eval_ao_truth_full(ao, conn, tau_ao, k_final, off, n, nocc, band_rel, win_ev, is_graphene=False, compute_omega=True)

    rows = [eval_and_format(material, 3, "B0-rfull", len(r_cut), radius_A, r_cut, ao.lat, h_b0, A_b0r, k_final, truth_final, n, nocc, band_rel, ao.ef)]
    lam = 1e-2
    h_j1, _ = fit_j1(r_cut, h_b0, dev24, truth_dev["e_target"], pref_dev, lam)
    rows.append(eval_and_format(material, 3, "J1-lam0.01", len(r_cut), radius_A, r_cut, ao.lat, h_j1, A_b0r, k_final, truth_final, n, nocc, band_rel, ao.ef))
    j2_fitter = J2JointFitter(r_cut, ao.lat, dev24, truth_dev, pref_dev, nocc, A_b0r, is_graphene=False)
    h_j2, A_j2, _ = j2_fitter.fit(h_j1, A_b0r, lam=lam)
    rows.append(eval_and_format(material, 3, "J2-full-lam0.01", len(r_cut), radius_A, r_cut, ao.lat, h_j2, A_j2, k_final, truth_final, n, nocc, band_rel, ao.ef))
    print(f"[E6c shell3   {material:5s} s3] nR={len(r_cut)} (R={radius_A:.2f}A) DONE in {time.monotonic()-t0:.1f}s", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--final-kpts", default="final_kpts.npy")
    p.add_argument("--out", default="e6c_ablation_shell3.csv")
    args = p.parse_args()

    t0 = time.monotonic()
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = []
        for m in MATS:
            for s in (1, 2):
                futs.append(ex.submit(run_ablation_case, m, s, args.final_kpts))
            futs.append(ex.submit(run_shell3_case, m, args.final_kpts))
        for f in futs:
            all_rows.extend(f.result())

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"E6c DONE in {time.monotonic()-t0:.1f}s ({len(all_rows)} rows) -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
