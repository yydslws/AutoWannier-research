#!/usr/bin/env python3
"""Post-processing study of target-subspace density-matrix spectral truncation
and standalone real-space Lowdin downfolding on existing Wannier90 models.

Constructs rho_target = (1 / N_k) * sum_{k on build mesh, n in T(k)} |u_nk^W><u_nk^W|
strictly on the model's uniform build mesh (never using off-grid points), computes
physical descriptors (w_retained, Delta_Q, C_PQ, C_PQ^2 / Delta_Q), routes the
adaptive reduction method, and optionally exports standalone wannier90_hr.dat
real-space Lowdin effective Hamiltonians compatible with tools/eval_offgrid.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_offgrid import invoke_julia_ao_solver
from lowdin_downfold import (
    build_target_density_matrix,
    compute_bloch_matrices,
    compute_downfold_descriptors,
    export_lowdin_hr_dat,
    load_lattice_from_input,
    lowdin_hk_list,
    select_reduction_method,
    uniform_mp_kmesh,
)
from offgrid_io import load_ao_ref_file, load_selection_kpts, parse_band_spec
from offgrid_kpoints import (
    benchmark_wannier_interp,
    eval_wannier_bands,
    generate_offgrid_kpoints,
    load_hr_dat,
    normalize_kmesh,
)
from offgrid_metrics import score_offgrid_spectra


def eval_static_lowdin(
    Hk_all: np.ndarray,
    V: np.ndarray,
    r: int,
    e0: float,
    eta_eV: float = 1e-3,
) -> Tuple[np.ndarray, float]:
    mats, min_pole = lowdin_hk_list(Hk_all, V, r, e0=e0, eta_eV=eta_eV)
    bands = np.asarray([np.linalg.eigvalsh(m) for m in mats], dtype=np.float64)
    return np.sort(bands, axis=1), min_pole


def run_study(
    model_dir: Path,
    ranks: Sequence[int],
    n_k: int = 12,
    eta_eV: float = 1e-3,
    tol_meV: float = 2.0,
    oversample: int = 1,
    export_dir: Optional[Path] = None,
    target_bands_spec: Optional[str] = None,
    target_window_spec: Optional[str] = None,
    build_ao_solver_cache: Optional[Path] = None,
    ao_ref_path: Optional[Path] = None,
    save_ao_ref: Optional[Path] = None,
) -> Dict[str, Any]:
    report = json.loads((model_dir / "report.json").read_text(encoding="utf-8"))
    scdm_cfg = json.loads((model_dir / "scdm_config.json").read_text(encoding="utf-8"))
    off_prev = json.loads((model_dir / "expB_eval_offgrid.json").read_text(encoding="utf-8"))

    kmesh = normalize_kmesh(report.get("kmesh") or scdm_cfg["kmesh"])
    ao_dir = Path(report["input"]).resolve()
    lat_cols = load_lattice_from_input(ao_dir)
    ef_eV = float(off_prev["metrics"]["ef_eV"])
    m_prev = off_prev["metrics"]
    meta_prev = off_prev["metadata"]

    target_bands = parse_band_spec(target_bands_spec) if target_bands_spec else (
        [int(b) for b in meta_prev["target_bands_1based"]] if meta_prev.get("target_bands_1based") else None
    )
    target_window = None
    if target_window_spec:
        a, b = target_window_spec.split(",", 1)
        target_window = (float(a), float(b))
    elif m_prev.get("target_mode") == "energy_window" and m_prev.get("target_window_rel_ef_eV"):
        rlo, rhi = m_prev["target_window_rel_ef_eV"]
        target_window = (ef_eV + float(rlo), ef_eV + float(rhi))

    win_abs_rho = target_window if target_window is not None else (
        ef_eV + float(m_prev["target_emin_rel_ef_eV"]),
        ef_eV + float(m_prev["target_emax_rel_ef_eV"]),
    )
    win_width_eV = max(0.0, float(win_abs_rho[1] - win_abs_rho[0]))
    e0 = 0.5 * (win_abs_rho[0] + win_abs_rho[1])

    nw, R, deg, H = load_hr_dat(model_dir / "wannier90_hr.dat")
    excl_kpts = load_selection_kpts(model_dir)
    kpts = generate_offgrid_kpoints(kmesh, n_k=n_k, exclude_kpts=excl_kpts, check_trs=True)

    nb_eval = int(report.get("effective_nb") or scdm_cfg.get("num_band") or 64)
    solve_ef = e0 if target_window is not None else None
    if ao_ref_path is not None and ao_ref_path.is_file():
        ao_ref = load_ao_ref_file(ao_ref_path, target_window_eV=target_window)
        kpts = ao_ref["kpoints"]
    else:
        ao_ref = invoke_julia_ao_solver(
            ao_dir=ao_dir, kpts=kpts, ef_eV=ef_eV, solve_ef_eV=solve_ef,
            target_window_eV=target_window, target_bands=target_bands,
            num_band=nb_eval, max_num_band=max(nb_eval * 2, 160),
            cache_dir=build_ao_solver_cache, save_ao_ref=save_ao_ref,
        )
    ao_target = ao_ref["ao_target_eV"]
    ao_full = ao_ref.get("ao_full_eV")
    n_t_hint = int(round(np.mean([len(a) for a in ao_target]))) if ao_target else 4

    build_kpts = uniform_mp_kmesh(kmesh)
    Hk_mesh = compute_bloch_matrices(R, deg, H, build_kpts)
    lam, V = build_target_density_matrix(Hk_mesh, win_abs_rho, n_target_hint=n_t_hint)

    Hk_off = compute_bloch_matrices(R, deg, H, kpts)
    base_bands = eval_wannier_bands(R, deg, H, kpts)
    base_sc = score_offgrid_spectra(kpts, ao_target, base_bands, ef_eV, target_window, ao_full_list=ao_full)
    base_interp = benchmark_wannier_interp(R, deg, H, kpts, min_bench_k=200)

    rank_results: List[Dict[str, Any]] = []
    for r_req in ranks:
        r = min(int(r_req), nw)
        if r <= 0:
            continue
        desc = compute_downfold_descriptors(Hk_mesh, lam, V, r, win_abs_rho)
        rec_method = select_reduction_method(
            desc["w_retained"], desc["delta_q_eV"], desc["c_pq_eV"],
            tol_eV=float(tol_meV) / 1000.0, win_width_eV=win_width_eV,
        )

        Vr = V[:, :r]
        H_red = np.einsum("ai,rab,bj->rij", np.conj(Vr), H, Vr, optimize=True)
        red_bands = eval_wannier_bands(R, deg, H_red, kpts)
        red_sc = score_offgrid_spectra(kpts, ao_target, red_bands, ef_eV, target_window, ao_full_list=ao_full)
        red_interp = benchmark_wannier_interp(R, deg, H_red, kpts, min_bench_k=200)

        low_bands, pole_dist = eval_static_lowdin(Hk_off, V, r, e0=e0, eta_eV=eta_eV)
        low_sc = score_offgrid_spectra(kpts, ao_target, low_bands, ef_eV, target_window, ao_full_list=ao_full)

        row: Dict[str, Any] = {
            "rank": r,
            "orig_nw": nw,
            "weight_frac": round(desc["w_retained"], 6),
            "min_retained_lambda": round(float(lam[r - 1]), 6),
            "delta_q_eV": round(desc["delta_q_eV"], 5) if math.isfinite(desc["delta_q_eV"]) else None,
            "c_pq_eV": round(desc["c_pq_eV"], 5),
            "pt2_ratio_meV": round(desc["pt2_ratio_eV"] * 1000.0, 4) if math.isfinite(desc["pt2_ratio_eV"]) else None,
            "recommended_method": rec_method,
            "trunc_rms_mev": round(float(red_sc["rms_mev"]), 4),
            "trunc_max_mev": round(float(red_sc["max_mev"]), 4),
            "trunc_sp": int(red_sc["spurious_bands"]),
            "trunc_ms": int(red_sc["missing_bands"]),
            "trunc_interp_us": round(red_interp * 1e6, 2),
            "lowdin_rms_mev": round(float(low_sc["rms_mev"]), 4),
            "lowdin_max_mev": round(float(low_sc["max_mev"]), 4),
            "lowdin_sp": int(low_sc["spurious_bands"]),
            "lowdin_ms": int(low_sc["missing_bands"]),
            "min_q_pole_dist_eV": round(pole_dist, 4) if math.isfinite(pole_dist) else None,
        }

        if export_dir is not None and r < nw:
            exp_sub = export_dir / f"r{r}_ov{oversample}"
            exp_info = export_lowdin_hr_dat(
                exp_sub, R, deg, H, V, r, kmesh, e0=e0,
                eta_eV=eta_eV, oversample=oversample, lattice_cols=lat_cols,
                src_report=report, src_scdm_cfg=scdm_cfg,
            )
            _, Re, dege, He = load_hr_dat(exp_sub / "wannier90_hr.dat")
            hr_bands = eval_wannier_bands(Re, dege, He, kpts)
            hr_sc = score_offgrid_spectra(kpts, ao_target, hr_bands, ef_eV, target_window, ao_full_list=ao_full)
            hr_interp = benchmark_wannier_interp(Re, dege, He, kpts, min_bench_k=200)
            row.update({
                "lowdin_hr_rms_mev": round(float(hr_sc["rms_mev"]), 4),
                "lowdin_hr_max_mev": round(float(hr_sc["max_mev"]), 4),
                "lowdin_hr_sp": int(hr_sc["spurious_bands"]),
                "lowdin_hr_ms": int(hr_sc["missing_bands"]),
                "lowdin_hr_interp_us": round(hr_interp * 1e6, 2),
                "lowdin_hr_bytes": exp_info["hr_bytes"],
                "lowdin_t_downfold_s": exp_info["t_downfold_s"],
                "lowdin_hr_herm_err": exp_info["max_herm_err_eV"],
                "lowdin_hr_edge_mev": exp_info["h_edge_meV"],
                "lowdin_hr_edge_ratio": exp_info["h_edge_ratio"],
                "lowdin_hr_dir": str(exp_sub),
            })
        rank_results.append(row)

    return {
        "system": meta_prev.get("system") or model_dir.name,
        "model_dir": str(model_dir),
        "orig_nw": nw,
        "kmesh": list(kmesh),
        "oversample": int(oversample),
        "n_offgrid_k": int(len(kpts)),
        "base_rms_mev": round(float(base_sc["rms_mev"]), 4),
        "base_max_mev": round(float(base_sc["max_mev"]), 4),
        "base_sp": int(base_sc["spurious_bands"]),
        "base_ms": int(base_sc["missing_bands"]),
        "base_interp_us": round(base_interp * 1e6, 2),
        "lambda_spectrum": [round(float(x), 6) for x in lam.tolist()],
        "ranks": rank_results,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="rho_target + standalone real-space Lowdin downfolding study")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--ranks", required=True)
    p.add_argument("--n-k", type=int, default=12)
    p.add_argument("--eta-eV", type=float, default=1e-3)
    p.add_argument("--tol-meV", type=float, default=2.0)
    p.add_argument("--oversample", type=int, default=1)
    p.add_argument("--export-dir", default=None)
    p.add_argument("--target-bands", default=None)
    p.add_argument("--target-window", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--ao-ref", default=None)
    p.add_argument("--save-ao-ref", default=None)
    p.add_argument("--out-json", required=True)
    p.add_argument("--out-csv", default=None)
    args = p.parse_args(argv)

    ranks = [int(x.strip()) for x in args.ranks.split(",") if x.strip()]
    res = run_study(
        Path(args.model_dir).resolve(), ranks, n_k=args.n_k, eta_eV=args.eta_eV,
        tol_meV=args.tol_meV, oversample=args.oversample,
        export_dir=Path(args.export_dir).resolve() if args.export_dir else None,
        target_bands_spec=args.target_bands, target_window_spec=args.target_window,
        build_ao_solver_cache=Path(args.cache_dir) if args.cache_dir else None,
        ao_ref_path=Path(args.ao_ref) if args.ao_ref else None,
        save_ao_ref=Path(args.save_ao_ref) if args.save_ao_ref else None,
    )
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "system", "orig_nw", "base_rms_mev", "base_interp_us", "rank",
            "weight_frac", "min_retained_lambda", "delta_q_eV", "c_pq_eV", "pt2_ratio_meV",
            "recommended_method",
            "trunc_rms_mev", "trunc_max_mev", "trunc_sp", "trunc_ms", "trunc_interp_us",
            "lowdin_rms_mev", "lowdin_max_mev", "lowdin_sp", "lowdin_ms", "min_q_pole_dist_eV",
            "lowdin_hr_rms_mev", "lowdin_hr_max_mev", "lowdin_hr_sp", "lowdin_hr_ms",
            "lowdin_hr_interp_us", "lowdin_hr_bytes", "lowdin_t_downfold_s",
            "lowdin_hr_herm_err", "lowdin_hr_edge_mev", "lowdin_hr_edge_ratio",
        ]
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in res["ranks"]:
                row = dict(r)
                row["system"] = res["system"]
                row["base_rms_mev"] = res["base_rms_mev"]
                row["base_interp_us"] = res["base_interp_us"]
                w.writerow({k: row.get(k) for k in cols})
    print(json.dumps({"system": res["system"], "orig_nw": res["orig_nw"], "base_rms_mev": res["base_rms_mev"], "ranks": res["ranks"]}, indent=2))


if __name__ == "__main__":
    main()
