"""Summarize R2 pilot or full batch results from result.json files."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def summarize_pilot(pilot_dir):
    rows = []
    for p in sorted(Path(pilot_dir).glob("*/result.json")):
        d = json.loads(p.read_text())
        par = d["parameters"]
        dev = d["development"]
        rows.append(dict(
            material=par["material"],
            shell=par["shell"],
            lam_sc=par["lam_sc"],
            dev_low_all=dev["rms_meV"][0],
            dev_low_e2=dev["rms_meV"][1],
            dev_em_all=dev["rms_e_match_meV"][0],
            dev_ov_all=dev["rms_ov_match_meV"][0],
            dev_b0_all=dev["B0_meV"][0],
            dev_ghost_strict_k=dev["ghost_strict_k"],
            dev_ghost_in_win_k=dev["ghost_in_win_05_k"],
            dev_ghost_below_k=dev["ghost_below_05_k"],
            dev_sc_leak=dev["semicore_leak_mean"],
            dev_sc_max=dev.get("semicore_leak_max", 0.0),
            dev_sc_lmax=dev.get("semicore_lmax_max", 0.0),
            dev_lam_min=dev["lambda_min"],
            chk_lam_min=d["check_lambda_min"],
            active_chk=d["active_check_count"],
            steps=d["final_steps"],
            seconds=d["seconds"],
        ))
    rows.sort(key=lambda r: (r["material"], r["shell"], r["lam_sc"]))
    print("=== PILOT DEV-ONLY SUMMARY (validation untouched) ===")
    print(f"{'Mat':5s} sh {'lam_sc':>6s} | {'dev_low':>8s} {'dev_B0':>7s} {'dev_em':>7s} | {'ghStr':>5s} {'ghIn05':>6s} {'ghBel':>5s} | {'sc_mean':>9s} {'sc_lmax':>9s} {'dev_lam':>8s} {'chk_lam':>8s} {'actC':>4s} {'steps':>5s} {'sec':>5s}")
    for r in rows:
        print(f"{r['material']:5s}  {r['shell']} {r['lam_sc']:6.1f} | {r['dev_low_all']:8.2f} {r['dev_b0_all']:7.2f} {r['dev_em_all']:7.2f} | {r['dev_ghost_strict_k']:5d} {r['dev_ghost_in_win_k']:6d} {r['dev_ghost_below_k']:5d} | {r['dev_sc_leak']:9.2e} {r['dev_sc_lmax']:9.2e} {r['dev_lam_min']:8.2e} {r['chk_lam_min']:8.2e} {r['active_chk']:4d} {r['steps']:5d} {r['seconds']:5.0f}")
    return rows


def summarize_fits(fits_dir, out_csv=None):
    by_ms = defaultdict(list)
    for p in sorted(Path(fits_dir).glob("*/result.json")):
        d = json.loads(p.read_text())
        par = d["parameters"]
        by_ms[(par["material"], int(par["shell"]))].append(d)

    out_rows = []
    wins_all = tot_all = wins_e2 = tot_e2 = 0
    total_fits = total_abnormal = picked_abnormal = 0
    print(f"{'Mat':8s} sh {'mu*':>4s} s | {'devLow':>6s} {'valLow':>6s} {'B0_val':>6s} W | {'valEf2':>6s} {'B0_Ef2':>6s} W | {'valEm':>6s} {'valOv':>6s} | {'ghSt':>4s} {'gh05':>4s} {'ghBl':>4s} {'scLeak':>8s} {'valLam':>8s} {'chkLam':>8s} {'mism':>4s} {'abn':>3s} {'st':>4s}")
    for (mat, sh), items in sorted(by_ms.items()):
        n_abn = sum(1 for r in items if r.get("status") == "abnormal_kept")
        total_fits += len(items)
        total_abnormal += n_abn
        picked = min(items, key=lambda r: r["development"]["rms_meV"][0])
        p_st = picked.get("status", "ok")
        if p_st == "abnormal_kept":
            picked_abnormal += 1
        par = picked["parameters"]
        dev = picked["development"]
        val = picked["validation"]
        v_all, v_e2 = val["rms_meV"]
        b_all, b_e2 = val["B0_meV"]
        wa = v_all < b_all
        tot_all += 1; wins_all += int(wa)
        we = None
        if v_e2 is not None and b_e2 is not None:
            we = v_e2 < b_e2
            tot_e2 += 1; wins_e2 += int(we)
        e2_s = f"{v_e2:6.2f} {b_e2:6.2f} {'W' if we else 'L'}" if we is not None else "    --     -- -"
        st_short = "ABNK" if p_st == "abnormal_kept" else ("LIM" if p_st == "hit_limit" else "OK")
        print(f"{mat:8s}  {sh} {par['mu']:4.1f} {par['seed']} | {dev['rms_meV'][0]:6.2f} {v_all:6.2f} {b_all:6.2f} {'W' if wa else 'L'} | {e2_s} | {val['rms_e_match_meV'][0]:6.2f} {val['rms_ov_match_meV'][0]:6.2f} | {val['ghost_strict_k']:4d} {val['ghost_in_win_05_k']:4d} {val['ghost_below_05_k']:4d} {val['semicore_leak_mean']:8.1e} {val['lambda_min']:8.1e} {picked['check_lambda_min']:8.1e} {picked['mismatched_k']:4d} {n_abn:3d} {st_short:>4s}")
        out_rows.append(dict(
            material=mat, shell=sh, n_fits=len(items), n_abnormal=n_abn, picked_status=p_st,
            picked_mu=par["mu"], picked_seed=par["seed"], lam_sc=par["lam_sc"],
            dev_low_all=dev["rms_meV"][0], val_low_all=v_all, b0_val_all=b_all, win_all=int(wa),
            val_low_e2=v_e2, b0_val_e2=b_e2, win_e2=(int(we) if we is not None else None),
            val_em_all=val["rms_e_match_meV"][0], val_ov_all=val["rms_ov_match_meV"][0],
            val_ghost_strict_k=val["ghost_strict_k"],
            val_ghost_in_win_05_k=val["ghost_in_win_05_k"], val_ghost_below_05_k=val["ghost_below_05_k"],
            val_sc_leak=val["semicore_leak_mean"], val_sc_lmax=val.get("semicore_lmax_max", 0.0), val_lam_min=val["lambda_min"],
            chk_lam_min=picked["check_lambda_min"], mismatched_k=picked["mismatched_k"],
            min_bproj=min(val["band_projection_mean"]), seconds=picked["seconds"],
        ))
    print(f"TOTAL WINS vs B0: all={wins_all}/{tot_all}, Ef+-2={wins_e2}/{tot_e2}, combined={wins_all+wins_e2}/{tot_all+tot_e2}; fits={total_fits}, abnormal_kept={total_abnormal} (picked={picked_abnormal})")
    if out_csv and out_rows:
        p = Path(out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("pilot", "fits"))
    ap.add_argument("directory")
    ap.add_argument("--out-csv")
    a = ap.parse_args()
    if a.mode == "pilot":
        summarize_pilot(a.directory)
    else:
        summarize_fits(a.directory, a.out_csv)
