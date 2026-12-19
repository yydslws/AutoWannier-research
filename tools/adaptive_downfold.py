#!/usr/bin/env python3
"""V7 Tasks 4-7 CLI: physics-guided adaptive downfolding trial-and-verify pipeline.

All routing, oversampling, truncation, and internal verification strictly use the build
mesh (and internal shifted midpoints of the parent Wannier model), NEVER off-grid AO
evaluation points.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from adaptive_downfold_core import (
    adaptive_lowdin_export,
    axis_boundary_hopping_meV,
    compute_self_energy_descriptors,
    select_best_by_total_cost,
    select_reduction_method_v7,
    total_model_cost_s,
    truncate_hr_blocks,
)
from lowdin_downfold import (
    build_target_density_matrix,
    compute_bloch_matrices,
    load_lattice_from_input,
    uniform_mp_kmesh,
)
from offgrid_io import load_ao_ref_file
from offgrid_kpoints import benchmark_wannier_interp, eval_wannier_bands, load_hr_dat, normalize_kmesh
from offgrid_metrics import score_offgrid_spectra


def _internal_midpoint_kpts(eff_mesh: Sequence[int], max_k: int = 24) -> np.ndarray:
    m = [max(1, int(x)) for x in eff_mesh]
    pts = [
        [(i + 0.5) / m[0] if m[0] > 1 else 0.0, (j + 0.5) / m[1] if m[1] > 1 else 0.0, (k + 0.5) / m[2] if m[2] > 1 else 0.0]
        for i in range(m[0]) for j in range(m[1]) for k in range(m[2])
    ]
    arr = np.asarray(pts, dtype=np.float64)
    return arr[np.linspace(0, len(arr) - 1, max_k, dtype=int)] if len(arr) > max_k else arr


def _band_rms_in_window(
    ref_eigs: np.ndarray,
    cand_eigs: np.ndarray,
    win_abs: Tuple[float, float],
    edge_pad_eV: float = 0.02,
) -> Tuple[float, int, int]:
    wlo, whi = float(win_abs[0]), float(win_abs[1])
    sq_errs: List[float] = []
    sp = ms = 0
    for i in range(len(ref_eigs)):
        r_e = ref_eigs[i][(ref_eigs[i] >= wlo) & (ref_eigs[i] <= whi)]
        c_e = cand_eigs[i][(cand_eigs[i] >= wlo) & (cand_eigs[i] <= whi)]
        if len(r_e) == 0:
            sp += len(c_e)
            continue
        if len(c_e) == len(r_e):
            sq_errs.extend(((c_e - r_e) * 1000.0) ** 2)
        else:
            c_all = cand_eigs[i]
            used = set()
            for rv in r_e:
                diffs = np.abs(c_all - rv)
                matched = False
                for idx in np.argsort(diffs):
                    if int(idx) in used:
                        continue
                    used.add(int(idx))
                    if diffs[idx] <= 0.25 and (wlo - edge_pad_eV <= c_all[idx] <= whi + edge_pad_eV):
                        sq_errs.append(float((c_all[idx] - rv) * 1000.0) ** 2)
                        matched = True
                    break
                if not matched:
                    ms += 1
            if len(c_e) > len(r_e):
                sp += len(c_e) - len(r_e)
    return (math.sqrt(sum(sq_errs) / len(sq_errs)) if sq_errs else 0.0), sp, ms


def run_adaptive_pipeline(
    model_dir: Path,
    ranks: Sequence[int],
    *,
    tol_meV: float = 2.0,
    eta_eV: float = 1e-3,
    max_ov: int = 3,
    hr_cutoff_eV: float = 0.0,
    n_query: int = 10_000,
    ao_ref_path: Optional[Path] = None,
    export_dir: Optional[Path] = None,
    extra_nonlinear_dirs: Sequence[Path] = (),
) -> Dict[str, Any]:
    report = json.loads((model_dir / "report.json").read_text(encoding="utf-8"))
    scdm_cfg = json.loads((model_dir / "scdm_config.json").read_text(encoding="utf-8"))
    off_prev = json.loads((model_dir / "expB_eval_offgrid.json").read_text(encoding="utf-8"))

    kmesh = normalize_kmesh(report.get("kmesh") or scdm_cfg["kmesh"])
    lat_cols = load_lattice_from_input(Path(report["input"]).resolve())
    ef_eV = float(off_prev["metrics"]["ef_eV"])
    m_prev, meta_prev = off_prev["metrics"], off_prev["metadata"]
    t_build_base = float(report.get("elapsed_seconds") or report.get("total_seconds") or report.get("wall_seconds") or 0.0)

    target_window = None
    if m_prev.get("target_mode") == "energy_window" and m_prev.get("target_window_rel_ef_eV"):
        rlo, rhi = m_prev["target_window_rel_ef_eV"]
        target_window = (ef_eV + float(rlo), ef_eV + float(rhi))
    win_abs = target_window if target_window is not None else (
        ef_eV + float(m_prev["target_emin_rel_ef_eV"]),
        ef_eV + float(m_prev["target_emax_rel_ef_eV"]),
    )
    e0 = 0.5 * (win_abs[0] + win_abs[1])

    nw, R, deg, H = load_hr_dat(model_dir / "wannier90_hr.dat")
    Hk_mesh = compute_bloch_matrices(R, deg, H, uniform_mp_kmesh(kmesh))
    mid_kpts = _internal_midpoint_kpts(kmesh)
    mid_ref_eigs = eval_wannier_bands(R, deg, H, mid_kpts)

    off_kpts = ao_target = ao_full = None
    if ao_ref_path is not None and ao_ref_path.is_file():
        ao_ref = load_ao_ref_file(ao_ref_path, target_window_eV=target_window)
        off_kpts, ao_target, ao_full = ao_ref["kpoints"], ao_ref["ao_target_eV"], ao_ref.get("ao_full_eV")

    n_t_hint = int(round(np.mean([len(a) for a in ao_target]))) if ao_target else 4
    lam, V = build_target_density_matrix(Hk_mesh, win_abs, n_target_hint=n_t_hint)

    def _score_off(Rb, degb, Hb):
        if off_kpts is None or ao_target is None:
            return {}
        sc = score_offgrid_spectra(off_kpts, ao_target, eval_wannier_bands(Rb, degb, Hb, off_kpts), ef_eV, target_window, ao_full_list=ao_full)
        return {"off_rms_mev": round(float(sc["rms_mev"]), 4), "off_max_mev": round(float(sc["max_mev"]), 4), "off_sp": int(sc["spurious_bands"]), "off_ms": int(sc["missing_bands"])}

    base_us = benchmark_wannier_interp(R, deg, H, mid_kpts, min_bench_k=200) * 1e6
    candidates: List[Dict[str, Any]] = [{
        "method": "original", "rank": nw, "t_build_s": t_build_base, "t_reduce_s": 0.0,
        "interp_us": round(base_us, 2), "internal_rms_mev": 0.0, "internal_sp": 0, "internal_ms": 0,
        "cost_10k_s": round(total_model_cost_s(t_build_base, 0.0, base_us * 1e-6, n_query), 3),
        **_score_off(R, deg, H),
    }]

    rank_reports: List[Dict[str, Any]] = []
    for r_req in ranks:
        r = min(int(r_req), nw)
        if r <= 0 or r >= nw:
            continue
        desc = compute_self_energy_descriptors(Hk_mesh, V, r, win_abs, e0, eta_eV=eta_eV)
        w_ret = float(np.sum(lam[:r]) / np.sum(lam)) if float(np.sum(lam)) > 0.0 else 1.0
        route = select_reduction_method_v7(
            w_ret, desc["delta_q_eV"], desc["c_pq_eV"], desc["d_pole_eV"],
            desc["delta_sigma_eV"], tol_eV=float(tol_meV) / 1000.0, eta_eV=eta_eV,
        )
        rr: Dict[str, Any] = {
            "rank": r, "w_retained": round(w_ret, 6),
            "delta_q_eV": round(desc["delta_q_eV"], 5) if math.isfinite(desc["delta_q_eV"]) else None,
            "c_pq_eV": round(desc["c_pq_eV"], 5),
            "d_pole_eV": round(desc["d_pole_eV"], 5) if math.isfinite(desc["d_pole_eV"]) else None,
            "delta_sigma_eV": round(desc["delta_sigma_eV"], 5) if math.isfinite(desc["delta_sigma_eV"]) else None,
            "route": route,
        }

        t_tr0 = time.perf_counter()
        Vr = V[:, :r]
        H_tr = np.einsum("ai,rab,bj->rij", np.conj(Vr), H, Vr, optimize=True)
        t_tr = time.perf_counter() - t_tr0
        tr_irms, tr_isp, tr_ims = _band_rms_in_window(mid_ref_eigs, eval_wannier_bands(R, deg, H_tr, mid_kpts), win_abs)
        tr_us = benchmark_wannier_interp(R, deg, H_tr, mid_kpts, min_bench_k=200) * 1e6
        tr_cand: Dict[str, Any] = {
            "method": "direct_spectral_truncation", "rank": r, "t_build_s": t_build_base,
            "t_reduce_s": round(t_tr, 4), "interp_us": round(tr_us, 2),
            "internal_rms_mev": round(tr_irms, 4), "internal_sp": tr_isp, "internal_ms": tr_ims,
            "cost_10k_s": round(total_model_cost_s(t_build_base, t_tr, tr_us * 1e-6, n_query), 3),
            **_score_off(R, deg, H_tr),
        }
        candidates.append(tr_cand)
        rr["trunc_internal_rms_mev"] = tr_cand["internal_rms_mev"]
        rr["trunc_off_rms_mev"] = tr_cand.get("off_rms_mev")

        if route in ("lowdin_realspace", "lowdin_realspace_trial") and not (tr_irms <= tol_meV and tr_isp == 0 and tr_ims == 0):
            tmp_dir = (export_dir / f"{meta_prev.get('system', model_dir.name)}_r{r}") if export_dir else (model_dir / f"_tmp_v7_lowdin_r{r}")
            exp = adaptive_lowdin_export(
                tmp_dir, R, deg, H, V, r, kmesh, win_abs, e0,
                tol_meV=tol_meV, eta_eV=eta_eV, max_ov=max_ov, hr_cutoff_eV=hr_cutoff_eV,
                lattice_cols=lat_cols, src_report=report, src_scdm_cfg=scdm_cfg,
            )
            _, Re, dege, He = load_hr_dat(tmp_dir / "wannier90_hr.dat")
            lo_irms, lo_isp, lo_ims = _band_rms_in_window(mid_ref_eigs, eval_wannier_bands(Re, dege, He, mid_kpts), win_abs)
            lo_us = benchmark_wannier_interp(Re, dege, He, mid_kpts, min_bench_k=200) * 1e6
            lo_cand: Dict[str, Any] = {
                "method": f"lowdin_ov{''.join(str(x) for x in exp['ov_axes'])}", "rank": r,
                "ov_axes": exp["ov_axes"], "nr_before": exp["nr_before"], "nr_kept": exp["nr_kept"],
                "hr_bytes": exp["hr_bytes"], "h_edge_mev": exp["h_edge_meV"],
                "t_build_s": t_build_base, "t_reduce_s": exp["t_reduce_s"], "interp_us": round(lo_us, 2),
                "internal_rms_mev": round(lo_irms, 4), "internal_sp": lo_isp, "internal_ms": lo_ims,
                "cost_10k_s": round(total_model_cost_s(t_build_base, exp["t_reduce_s"], lo_us * 1e-6, n_query), 3),
                **_score_off(Re, dege, He),
            }
            candidates.append(lo_cand)
            rr.update({
                "lowdin_ov_axes": exp["ov_axes"], "lowdin_h_edge_mev": exp["h_edge_meV"],
                "lowdin_nr_kept": exp["nr_kept"], "lowdin_hr_bytes": exp["hr_bytes"],
                "lowdin_t_reduce_s": exp["t_reduce_s"],
                "lowdin_internal_rms_mev": lo_cand["internal_rms_mev"],
                "lowdin_off_rms_mev": lo_cand.get("off_rms_mev"),
                "lowdin_off_sp": lo_cand.get("off_sp"), "lowdin_off_ms": lo_cand.get("off_ms"),
                "lowdin_interp_us": lo_cand["interp_us"],
            })
        rank_reports.append(rr)

    for nd in extra_nonlinear_dirs:
        hr_p = nd / "wannier90_hr.dat"
        if not hr_p.is_file():
            continue
        nw_n, Rn, degn, Hn = load_hr_dat(hr_p)
        n_us = benchmark_wannier_interp(Rn, degn, Hn, mid_kpts, min_bench_k=200) * 1e6
        rep_n = json.loads((nd / "report.json").read_text(encoding="utf-8")) if (nd / "report.json").is_file() else {}
        tb_n = float(rep_n.get("elapsed_seconds") or rep_n.get("total_seconds") or rep_n.get("wall_seconds") or t_build_base)
        candidates.append({
            "method": f"nonlinear_reopt:{nd.name}", "rank": nw_n,
            "t_build_s": tb_n, "t_reduce_s": 0.0, "interp_us": round(n_us, 2),
            "internal_rms_mev": 0.0, "internal_sp": 0, "internal_ms": 0,
            "cost_10k_s": round(total_model_cost_s(tb_n, 0.0, n_us * 1e-6, n_query), 3),
            **_score_off(Rn, degn, Hn),
        })

    winner = select_best_by_total_cost(candidates, tol_meV=tol_meV, n_query=n_query)
    return {
        "system": meta_prev.get("system") or model_dir.name, "orig_nw": nw, "kmesh": list(kmesh),
        "tol_meV": tol_meV, "n_query": n_query, "ranks": rank_reports, "candidates": candidates, "winner": winner,
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="V7 adaptive downfolding pipeline")
    p.add_argument("--model-dir", required=True)
    p.add_argument("--ranks", required=True)
    p.add_argument("--tol-meV", type=float, default=2.0)
    p.add_argument("--eta-eV", type=float, default=1e-3)
    p.add_argument("--max-ov", type=int, default=3)
    p.add_argument("--hr-cutoff-eV", type=float, default=0.0)
    p.add_argument("--n-query", type=int, default=10_000)
    p.add_argument("--ao-ref", default=None)
    p.add_argument("--export-dir", default=None)
    p.add_argument("--extra-nonlinear", default="")
    p.add_argument("--out-json", required=True)
    args = p.parse_args(argv)

    res = run_adaptive_pipeline(
        Path(args.model_dir).resolve(), [int(x.strip()) for x in args.ranks.split(",") if x.strip()],
        tol_meV=args.tol_meV, eta_eV=args.eta_eV, max_ov=args.max_ov,
        hr_cutoff_eV=args.hr_cutoff_eV, n_query=args.n_query,
        ao_ref_path=Path(args.ao_ref).resolve() if args.ao_ref else None,
        export_dir=Path(args.export_dir).resolve() if args.export_dir else None,
        extra_nonlinear_dirs=[Path(x.strip()).resolve() for x in args.extra_nonlinear.split(",") if x.strip()],
    )
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({"system": res["system"], "winner": res["winner"], "ranks": res["ranks"]}, indent=2))


if __name__ == "__main__":
    main()
