"""E7: one-shot sealed holdout test of the simplified recipe J1R = J1 (eigenvector-projector
constrained H fit) followed by a sequential r(R)-only fit (FixedHFitter), selected on dev only.
Pipeline otherwise identical to E6a (same baselines, same final_kpts.npy, evaluated once).

Original E6a docstring:
E6a: Frozen-Recipe Out-of-Sample Generalization on Unseen Exact-OLPpo 2D Insulators.

Zero retuning: uses the exact frozen protocol from s2_e5b_final.py (B0-rfull, C1o+r,
C1-reg, P0-P4 including Telle-Lange and Boykin R=0, J1, J2) on completely unseen
exact-OLPpo materials with pre-registered E3 shell 1/2 radii, evaluated strictly ONCE
on shared independent final_kpts.npy (512 points).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import time

J2_RIDGE_A_E7 = 1e-4  # same as s2_e5b_final.J2_RIDGE_A

import numpy as np

from e4_direct import fit_direct
from e5b_core import FixedHFitter, MaskedHermitianBasis, extract_b0_and_masks, native_ao_conn_blocks
from r2_core import AO, Model, capacity, check_kpoints, dev_kpoints, rms
from s2_e5b_final import (
    LAM_SWEEP,
    MU_SWEEP,
    J2JointFitter,
    build_dev_projector_ref,
    eval_ao_truth_full,
    eval_model_wys,
    fit_c1_reg,
    fit_j1,
    fit_local_p_arms,
    get_win_ev,
    pick_dev_selected,
)
from s2_probe import error_stats, get_tau_ao

E6A_MATS = ["HfSe2", "InTe", "MgOH2", "PtSe2", "Sb2S3", "Ti2CO2", "ZnO", "ZnPS3", "ZrNCl"]  # sealed holdout (E7)


def compute_dev_score_general(is_centro, r_cut, lat, h_blocks, A_blocks, dev, truth_dev, n, nocc, band_rel, ef):
    res = eval_model_wys(r_cut, lat, h_blocks, A_blocks, dev, n, nocc, band_rel, truth_dev["specs"])
    b_rms = rms(res["e"][:, :n] - truth_dev["e_target"], truth_dev["e_target"], ef)
    v2_err = error_stats(res["vcv_sq"][truth_dev["v2_mask"]], truth_dev["vcv_sq"][truth_dev["v2_mask"]])["rel_rms_pct"]
    opt_win_err = error_stats(res["opt_flat"], truth_dev["opt_ref_flat"])["rel_rms_pct"]
    if not is_centro:
        om_err = error_stats(res["omega_band"][truth_dev["band_mask"]], truth_dev["omega_band"][truth_dev["band_mask"]])["rel_rms_pct"]
        om_occ_err = error_stats(res["omega_occ"], truth_dev["omega_occ"])["rel_rms_pct"]
        geom_score = (om_err + v2_err + om_occ_err) / 3.0
    else:
        om_err = float("nan")
        om_occ_err = float(np.sqrt(np.mean(res["omega_occ"] ** 2)))
        geom_score = 0.5 * (v2_err + opt_win_err)
    return dict(
        dev_band_all_meV=float(b_rms[0]),
        dev_band_Ef2_meV=float(b_rms[1]) if b_rms[1] is not None else None,
        dev_om_pct=float(om_err),
        dev_om_occ_pct=float(om_occ_err),
        dev_v2_pct=float(v2_err),
        dev_opt_win_pct=float(opt_win_err),
        dev_geom_score=float(geom_score),
    )


def find_e3_radius(root, material, shell):
    e3 = root / "restart-e3"
    for sub in ("fits_e3a", "fits_e3b", "fits"):
        hits = sorted((e3 / sub).glob(f"{material}-r2-*-{shell}-4-*/result.json"))
        if hits:
            d = json.loads(hits[0].read_text())
            return float(d["radius_A"])
    raise FileNotFoundError(f"No E3 radius found for {material} shell {shell}")


def fit_c1o_3seeds(r_cut, h_b0, dev, k_chk, e_target_dev, ef):
    """Fit orthogonal C1o on dev points with 3 seeds (identical to E4a) and pick best dev RMS."""
    best_h, best_rms, best_seed = None, 1e30, -1
    phase_dev = np.exp(2j * np.pi * dev @ r_cut.T)
    n = e_target_dev.shape[1]
    for seed in range(3):
        h_try, _, res = fit_direct(r_cut, h_b0, dev, k_chk, e_target_dev, ef, False, seed)
        hk = (phase_dev @ h_try.reshape(len(r_cut), -1)).reshape(len(dev), h_try.shape[1], h_try.shape[2])
        hk = 0.5 * (hk + hk.conj().transpose(0, 2, 1))
        e_dev = np.linalg.eigvalsh(hk)[:, :n]
        r_all = rms(e_dev - e_target_dev, e_target_dev, ef)[0]
        if r_all < best_rms:
            best_rms = float(r_all)
            best_h = h_try
            best_seed = seed
    return best_h, best_rms, best_seed


def run_material_shell(material, shell, final_kpts_path, save_dir):
    t0 = time.monotonic()
    root = Path(os.environ["AW_DATA"])
    src = root / "l7-dual-36mat-20261201/runs" / material
    ao = AO(json.loads((src / "run.json").read_text())["inputs"])
    tau_ao = get_tau_ao(ao)
    n, off, nw = capacity(material)
    base = src / "all_target"
    mesh = json.loads((base / "scdm_config.json").read_text())["kmesh"]
    model_b0 = Model(base, mesh=mesh)
    conn = native_ao_conn_blocks(ao)

    radius_A = find_e3_radius(root, material, shell)
    m0, m1 = int(mesh[0]), int(mesh[1])
    in_fft = (np.abs(model_b0.r[:, 0]) < m0) & (np.abs(model_b0.r[:, 1]) < m1)
    keep = in_fft & (np.linalg.norm(model_b0.r @ ao.lat.T, axis=1) <= radius_A + 1e-8)
    r_cut = model_b0.r[keep]
    h_b0 = model_b0.h[keep]
    b0_info = extract_b0_and_masks(ao, base, conn, r_cut)
    A_b0r = b0_info["A_b0r"]

    dev = dev_kpoints()
    k_chk = check_kpoints()
    k_final = np.load(final_kpts_path)
    assert k_final.shape == (512, 3)

    ev_dev = ao.bands(dev)[:, off:off + n]
    nocc = int(np.median((ao.bands(dev[:64]) < ao.ef).sum(axis=1) - off))
    win_ev = get_win_ev(ev_dev, ao.ef)
    win_label = f"Ef+-{win_ev:g}eV"
    band_rel = np.where((np.abs(ev_dev - ao.ef) <= win_ev).any(axis=0))[0].tolist()
    if not band_rel:
        band_rel = list(range(n))

    # Detect centrosymmetry physically from exact AO dev Omega_occ (zero hardcoding!)
    truth_dev_probe = eval_ao_truth_full(
        ao, conn, tau_ao, dev, off, n, nocc, band_rel, win_ev, is_graphene=False, compute_omega=True
    )
    is_centro = float(np.sqrt(np.mean(truth_dev_probe["omega_occ"] ** 2))) < 1e-3
    truth_dev = truth_dev_probe

    print(
        f"[E7 {material:8s} s{shell}] n={n} nw={nw} nocc={nocc} win={win_label} "
        f"nR={len(r_cut)} R={radius_A:.2f}A centro={is_centro}",
        flush=True,
    )

    # 1) C1o (3 seeds on dev, identical to E4a)
    tc1 = time.monotonic()
    h_c1o, c1o_dev_band, c1o_seed = fit_c1o_3seeds(r_cut, h_b0, dev, k_chk, truth_dev["e_target"], ao.ef)
    print(f"  [{material:8s} s{shell}] C1o(best s{c1o_seed}) {time.monotonic()-tc1:5.1f}s | dev b={c1o_dev_band:.3f} meV", flush=True)

    pref_dev = build_dev_projector_ref(model_b0, dev, n, nw, ao.ef, win_ev)
    j2_fitter = J2JointFitter(r_cut, ao.lat, dev, truth_dev, pref_dev, nocc, A_b0r, is_graphene=is_centro)

    arm_models = {
        "B0-rfull": (h_b0, A_b0r),
        "C1o+r": (h_c1o, A_b0r),
    }
    meta_records = []

    # 2) C1-reg sweep
    c1reg_cands = []
    for mu in MU_SWEEP:
        tf = time.monotonic()
        h_reg, res = fit_c1_reg(r_cut, h_b0, dev, truth_dev["e_target"], pref_dev["weights"], mu)
        dt = time.monotonic() - tf
        dstat = compute_dev_score_general(is_centro, r_cut, ao.lat, h_reg, A_b0r, dev, truth_dev, n, nocc, band_rel, ao.ef)
        tag = f"C1-reg-mu{mu:g}"
        fmeta = dict(material=material, shell=shell, arm="C1-reg", tag=tag, hp=mu,
                     steps=int(res.nit), success=bool(res.success), seconds=round(dt, 2), dev_stats=dstat)
        c1reg_cands.append(dict(tag=tag, h=h_reg, A=A_b0r, dev_stats=dstat, meta=fmeta))
        arm_models[tag] = (h_reg, A_b0r)
        meta_records.append(fmeta)
        print(f"  [{material:8s} s{shell}] {tag:14s} nit={res.nit:4d} {dt:5.1f}s | dev b={dstat['dev_band_all_meV']:.3f} om_o={dstat['dev_om_occ_pct']:.2f} v2={dstat['dev_v2_pct']:.2f}", flush=True)
    sel_reg = pick_dev_selected(c1reg_cands, c1o_dev_band)
    arm_models["C1-reg-sel"] = (sel_reg["h"], sel_reg["A"])

    # 3) J1 sweep
    j1_cands, j1_h_by_lam = [], {}
    for lam in LAM_SWEEP:
        tf = time.monotonic()
        h_j1, res = fit_j1(r_cut, h_b0, dev, truth_dev["e_target"], pref_dev, lam)
        dt = time.monotonic() - tf
        dstat = compute_dev_score_general(is_centro, r_cut, ao.lat, h_j1, A_b0r, dev, truth_dev, n, nocc, band_rel, ao.ef)
        tag = f"J1-lam{lam:g}"
        fmeta = dict(material=material, shell=shell, arm="J1", tag=tag, hp=lam,
                     steps=int(res.nit), success=bool(res.success), seconds=round(dt, 2), dev_stats=dstat)
        j1_cands.append(dict(tag=tag, h=h_j1, A=A_b0r, dev_stats=dstat, meta=fmeta))
        j1_h_by_lam[lam] = h_j1
        arm_models[tag] = (h_j1, A_b0r)
        meta_records.append(fmeta)
        print(f"  [{material:8s} s{shell}] {tag:14s} nit={res.nit:4d} {dt:5.1f}s | dev b={dstat['dev_band_all_meV']:.3f} om_o={dstat['dev_om_occ_pct']:.2f} v2={dstat['dev_v2_pct']:.2f}", flush=True)
    sel_j1 = pick_dev_selected(j1_cands, c1o_dev_band)
    arm_models["J1-sel"] = (sel_j1["h"], sel_j1["A"])

    # 3b) J1R: sequential r(R)-only fit on top of each J1(lam) H  (simplified recipe, E7)
    j1r_cands = []
    basis_a = MaskedHermitianBasis(r_cut, nw, None)
    for lam in LAM_SWEEP:
        tf = time.monotonic()
        fr = FixedHFitter(r_cut, ao.lat, j1_h_by_lam[lam], dev, truth_dev, nocc, basis_a, A_b0r, is_graphene=is_centro)
        A_r, res = fr.fit(fr.pack_A(A_b0r), lam=J2_RIDGE_A_E7, maxiter=1500)
        dt = time.monotonic() - tf
        dstat = compute_dev_score_general(is_centro, r_cut, ao.lat, j1_h_by_lam[lam], A_r, dev, truth_dev, n, nocc, band_rel, ao.ef)
        tag = f"J1R-lam{lam:g}"
        nit = int(getattr(res, "nit", -1)) if res is not None else -1
        fmeta = dict(material=material, shell=shell, arm="J1R", tag=tag, hp=lam,
                     steps=nit, seconds=round(dt, 2), dev_stats=dstat)
        j1r_cands.append(dict(tag=tag, h=j1_h_by_lam[lam], A=A_r, dev_stats=dstat, meta=fmeta))
        arm_models[tag] = (j1_h_by_lam[lam], A_r)
        meta_records.append(fmeta)
        print(f"  [{material:8s} s{shell}] {tag:14s} {dt:5.1f}s | dev b={dstat['dev_band_all_meV']:.3f} om_o={dstat['dev_om_occ_pct']:.2f} v2={dstat['dev_v2_pct']:.2f}", flush=True)
    sel_j1r = pick_dev_selected(j1r_cands, c1o_dev_band)
    arm_models["J1R-sel"] = (sel_j1r["h"], sel_j1r["A"])

    # 4) J2 sweep
    j2_cands = []
    for lam in LAM_SWEEP:
        tf = time.monotonic()
        h_j2, A_j2, res = j2_fitter.fit(j1_h_by_lam[lam], A_b0r, lam)
        dt = time.monotonic() - tf
        dstat = compute_dev_score_general(is_centro, r_cut, ao.lat, h_j2, A_j2, dev, truth_dev, n, nocc, band_rel, ao.ef)
        tag = f"J2-lam{lam:g}"
        fmeta = dict(material=material, shell=shell, arm="J2", tag=tag, hp=lam,
                     steps=int(res.nit), success=bool(res.success), seconds=round(dt, 2), dev_stats=dstat)
        j2_cands.append(dict(tag=tag, h=h_j2, A=A_j2, dev_stats=dstat, meta=fmeta))
        arm_models[tag] = (h_j2, A_j2)
        meta_records.append(fmeta)
        print(f"  [{material:8s} s{shell}] {tag:14s} nit={res.nit:4d} {dt:5.1f}s | dev b={dstat['dev_band_all_meV']:.3f} om_o={dstat['dev_om_occ_pct']:.2f} v2={dstat['dev_v2_pct']:.2f}", flush=True)
    sel_j2 = pick_dev_selected(j2_cands, c1o_dev_band)
    arm_models["J2-sel"] = (sel_j2["h"], sel_j2["A"])

    # 5) P0-P4 baselines (Telle-Lange, Boykin R=0, P3-short, P3-full, P4)
    tp = time.monotonic()
    local_p = fit_local_p_arms(ao, base, conn, r_cut, h_c1o, h_b0, dev, truth_dev, nocc, is_centro)
    for pname, (hm, Am) in local_p.items():
        arm_models[pname] = (hm, Am)
    print(f"  [{material:8s} s{shell}] P0-P4 baselines done in {time.monotonic()-tp:5.1f}s", flush=True)

    # Save selected models for downstream verification
    if save_dir is not None:
        mdir = Path(save_dir) / material / str(shell)
        mdir.mkdir(parents=True, exist_ok=True)
        for tag in ("B0-rfull", "C1o+r", "C1-reg-sel", "J1-sel", "J1R-sel", "J2-sel", "P1", "P2", "P3-full", "P4"):
            hm, Am = arm_models[tag]
            np.savez_compressed(mdir / f"{tag}.npz", r=r_cut, h=hm, A=Am)

    # 6) STRICTLY ONCE-ONLY FINAL EVALUATION on shared independent final_kpts.npy
    truth_final = eval_ao_truth_full(
        ao, conn, tau_ao, k_final, off, n, nocc, band_rel, win_ev, is_graphene=is_centro, compute_omega=True
    )

    rows = []
    for arm_name, (hm, Am) in arm_models.items():
        res = eval_model_wys(r_cut, ao.lat, hm, Am, k_final, n, nocc, band_rel, truth_final["specs"])
        b_rms = rms(res["e"][:, :n] - truth_final["e_target"], truth_final["e_target"], ao.ef)
        ghost = int(((res["e"] <= truth_final["e_target"][:, -1:] - 0.05).sum(axis=1) > n).sum())

        quants = [
            ("v2_cv", res["vcv_sq"][truth_final["v2_mask"]], truth_final["vcv_sq"][truth_final["v2_mask"]], "vbm_cbm", truth_final["n_excl_v2"]),
            ("v2_win", res["opt_flat"], truth_final["opt_ref_flat"], win_label, 0),
            ("tr_g", res["trg_band"][truth_final["band_mask"]], truth_final["trg_band"][truth_final["band_mask"]], win_label, truth_final["n_excl_band"]),
            ("tr_g_occ", res["trg_occ"], truth_final["trg_occ"], "occ_all512", 0),
        ]
        if not is_centro:
            quants.insert(0, ("omega", res["omega_band"][truth_final["band_mask"]], truth_final["omega_band"][truth_final["band_mask"]], win_label, truth_final["n_excl_band"]))
            quants.insert(3, ("omega_occ", res["omega_occ"], truth_final["omega_occ"], "occ_all512", 0))
        else:
            abs_om_rms = float(np.sqrt(np.mean((res["omega_occ"] - truth_final["omega_occ"]) ** 2)))
            rows.append(dict(
                material=material, shell=shell, centro=is_centro, radius_A=round(radius_A, 4),
                model=arm_name, quantity="omega_occ_abs", window="occ_all512",
                rel_rms_pct=round(abs_om_rms, 6), rel_mae_pct=round(float(np.mean(np.abs(res["omega_occ"]))), 6),
                med_rel_pct=0.0, corr=0.0,
                band_all_meV=round(b_rms[0], 4),
                band_Ef2_meV=round(b_rms[1], 4) if b_rms[1] is not None else "",
                ghost_k=ghost, ref_rms=round(abs_om_rms, 6), n_pts=len(k_final), n_excl=0,
            ))

        for q_name, pred, ref_arr, w_tag, n_ex in quants:
            st = error_stats(pred, ref_arr)
            rows.append(dict(
                material=material, shell=shell, centro=is_centro, radius_A=round(radius_A, 4),
                model=arm_name, quantity=q_name, window=w_tag,
                rel_rms_pct=round(st["rel_rms_pct"], 4),
                rel_mae_pct=round(st["rel_mae_pct"], 4),
                med_rel_pct=round(st["med_rel_pct"], 4),
                corr=round(st["corr"], 6),
                band_all_meV=round(b_rms[0], 4),
                band_Ef2_meV=round(b_rms[1], 4) if b_rms[1] is not None else "",
                ghost_k=ghost,
                ref_rms=round(st["ref_rms"], 6),
                n_pts=st["n_pts"], n_excl=n_ex,
            ))

    meta_records.append(dict(
        material=material, shell=shell, centro=is_centro, radius_A=radius_A, nR=len(r_cut),
        selected=dict(
            C1o_seed=c1o_seed, c1o_dev_band_meV=round(c1o_dev_band, 4),
            C1_reg=sel_reg["tag"], J1=sel_j1["tag"], J1R=sel_j1r["tag"], J2=sel_j2["tag"],
        ),
        seconds=round(time.monotonic() - t0, 2),
    ))
    print(f"[E7 {material:8s} s{shell}] DONE in {time.monotonic()-t0:.1f}s ({len(rows)} rows)", flush=True)
    return rows, meta_records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--materials", nargs="+", default=E6A_MATS)
    p.add_argument("--shells", nargs="+", type=int, default=[1, 2])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--final-kpts", default="final_kpts.npy")
    p.add_argument("--out", required=True)
    p.add_argument("--meta-out", required=True)
    p.add_argument("--save-models", default="e7_models")
    args = p.parse_args()

    t0 = time.monotonic()
    tasks = [(m, s) for m in args.materials for s in args.shells]
    all_rows, all_meta = [], []
    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [(m, s, ex.submit(run_material_shell, m, s, args.final_kpts, args.save_models)) for m, s in tasks]
            n_fail = 0
            for m, s, f in futs:
                try:
                    r, mt = f.result()
                except Exception as e:  # one material must not discard the others (E7-B/C lesson)
                    n_fail += 1
                    print(f"[E7 {m} s{s}] FAILED: {type(e).__name__}: {e}", flush=True)
                    continue
                part = Path(args.out).with_name(f"{Path(args.out).stem}_{m}_s{s}.csv")
                part.parent.mkdir(parents=True, exist_ok=True)
                with part.open("w", newline="") as fp:
                    w = csv.DictWriter(fp, fieldnames=list(r[0].keys())); w.writeheader(); w.writerows(r)
                all_rows.extend(r)
                all_meta.extend(mt)
    else:
        for m, s in tasks:
            r, mt = run_material_shell(m, s, args.final_kpts, args.save_models)
            all_rows.extend(r)
            all_meta.extend(mt)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    Path(args.meta_out).write_text(json.dumps(all_meta, indent=2) + "\n")
    print(f"Wrote {len(all_rows)} rows to {out_path} in {time.monotonic()-t0:.1f}s", flush=True)
    if args.workers > 1 and len(tasks) > 1 and n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
