"""E7 recovery: E7-B/C crashed (other materials) AFTER these material/shells had saved their
dev-selected models but BEFORE the batch CSV was written. The final evaluation on final_kpts was
computed in memory but never written or inspected. Here we reload the saved (pre-evaluation)
models and run the identical once-only final evaluation. No refit/reselection of saved arms.
P0 and P3-short were not saved; they are re-fitted on dev with the same seeded code
(fit_local_p_arms); saved P1/P2/P3-full/P4 are compared to the refit as a determinism check.
Per-lambda sweep candidate rows are not recoverable (only *-sel models were saved).
"""
import argparse, csv, json, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from e5b_core import extract_b0_and_masks, native_ao_conn_blocks
from r2_core import AO, Model, capacity, dev_kpoints, rms
from s2_e5b_final import eval_ao_truth_full, eval_model_wys, fit_local_p_arms, get_win_ev
from s2_probe import error_stats, get_tau_ao
from s2_e7_holdout import compute_dev_score_general, find_e3_radius

SAVED = ("B0-rfull", "C1o+r", "C1-reg-sel", "J1-sel", "J1R-sel", "J2-sel", "P1", "P2", "P3-full", "P4")


def final_rows(material, shell, is_centro, radius_A, arm_models, ao, truth_final, k_final, n, nocc, band_rel, win_label):
    # verbatim copy of s2_e7_holdout.run_material_shell step 6 row construction
    rows = []
    for arm_name, (hm, Am, r_cut) in arm_models.items():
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
            rows.append(dict(material=material, shell=shell, centro=is_centro, radius_A=round(radius_A, 4),
                model=arm_name, quantity="omega_occ_abs", window="occ_all512",
                rel_rms_pct=round(abs_om_rms, 6), rel_mae_pct=round(float(np.mean(np.abs(res["omega_occ"]))), 6),
                med_rel_pct=0.0, corr=0.0, band_all_meV=round(b_rms[0], 4),
                band_Ef2_meV=round(b_rms[1], 4) if b_rms[1] is not None else "",
                ghost_k=ghost, ref_rms=round(abs_om_rms, 6), n_pts=len(k_final), n_excl=0))
        for q_name, pred, ref_arr, w_tag, n_ex in quants:
            st = error_stats(pred, ref_arr)
            rows.append(dict(material=material, shell=shell, centro=is_centro, radius_A=round(radius_A, 4),
                model=arm_name, quantity=q_name, window=w_tag,
                rel_rms_pct=round(st["rel_rms_pct"], 4), rel_mae_pct=round(st["rel_mae_pct"], 4),
                med_rel_pct=round(st["med_rel_pct"], 4), corr=round(st["corr"], 6),
                band_all_meV=round(b_rms[0], 4),
                band_Ef2_meV=round(b_rms[1], 4) if b_rms[1] is not None else "",
                ghost_k=ghost, ref_rms=round(st["ref_rms"], 6), n_pts=st["n_pts"], n_excl=n_ex))
    return rows


def recover(material, shell, final_kpts_path, model_dir, out_dir):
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
    dev = dev_kpoints()
    k_final = np.load(final_kpts_path)
    assert k_final.shape == (512, 3)
    ev_dev = ao.bands(dev)[:, off:off + n]
    nocc = int(np.median((ao.bands(dev[:64]) < ao.ef).sum(axis=1) - off))
    win_ev = get_win_ev(ev_dev, ao.ef)
    win_label = f"Ef+-{win_ev:g}eV"
    band_rel = np.where((np.abs(ev_dev - ao.ef) <= win_ev).any(axis=0))[0].tolist() or list(range(n))
    truth_dev = eval_ao_truth_full(ao, conn, tau_ao, dev, off, n, nocc, band_rel, win_ev, is_graphene=False, compute_omega=True)
    is_centro = float(np.sqrt(np.mean(truth_dev["omega_occ"] ** 2))) < 1e-3

    mdir = Path(model_dir) / material / str(shell)
    arm_models, checks = {}, {}
    for tag in SAVED:
        z = np.load(mdir / f"{tag}.npz")
        assert np.array_equal(z["r"], r_cut), f"{material} s{shell} {tag}: r_cut mismatch"
        arm_models[tag] = (z["h"], z["A"], z["r"])
    assert np.allclose(arm_models["B0-rfull"][0], h_b0) and np.allclose(arm_models["B0-rfull"][1], b0_info["A_b0r"])
    local_p = fit_local_p_arms(ao, base, conn, r_cut, arm_models["C1o+r"][0], h_b0, dev, truth_dev, nocc, is_centro)
    for p in ("P1", "P2", "P3-full", "P4"):
        hm, Am = local_p[p]
        checks[p] = float(max(np.abs(hm - arm_models[p][0]).max(), np.abs(Am - arm_models[p][1]).max()))
    for p in ("P0", "P3-short"):
        arm_models[p] = (*local_p[p], r_cut)
    dev_stats = {t: compute_dev_score_general(is_centro, r_cut, ao.lat, hm, Am, dev, truth_dev, n, nocc, band_rel, ao.ef)
                 for t, (hm, Am, _) in arm_models.items()}
    print(f"[E7R {material:8s} s{shell}] centro={is_centro} nocc={nocc} determinism max|refit-saved| {checks}", flush=True)

    truth_final = eval_ao_truth_full(ao, conn, tau_ao, k_final, off, n, nocc, band_rel, win_ev, is_graphene=is_centro, compute_omega=True)
    rows = final_rows(material, shell, is_centro, radius_A, arm_models, ao, truth_final, k_final, n, nocc, band_rel, win_label)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    with (out / f"e7R_{material}_s{shell}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    (out / f"e7R_{material}_s{shell}_meta.json").write_text(json.dumps(dict(
        material=material, shell=shell, centro=is_centro, radius_A=radius_A, nR=len(r_cut),
        recovered_from=str(mdir), determinism_check=checks, dev_stats=dev_stats,
        seconds=round(time.monotonic() - t0, 2)), indent=2) + "\n")
    print(f"[E7R {material:8s} s{shell}] DONE in {time.monotonic()-t0:.1f}s ({len(rows)} rows)", flush=True)
    return material, shell


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--materials", nargs="+", required=True)
    p.add_argument("--shells", nargs="+", type=int, default=[1, 2])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--final-kpts", default="final_kpts.npy")
    p.add_argument("--models", default="e7_models")
    p.add_argument("--out-dir", default="e7_results/recovered")
    a = p.parse_args()
    tasks = [(m, s) for m in a.materials for s in a.shells]
    fails = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(recover, m, s, a.final_kpts, a.models, a.out_dir): (m, s) for m, s in tasks}
        for f, (m, s) in futs.items():
            try:
                f.result()
            except Exception as e:
                fails += 1
                print(f"[E7R {m} s{s}] FAILED: {type(e).__name__}: {e}", flush=True)
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
