#!/usr/bin/env python3
"""Post-processing study of target-subspace density-matrix spectral truncation
and static Lowdin downfolding on existing Wannier90 models.

Constructs rho_target = (1 / N_k) * sum_{k on build mesh, n in T(k)} |u_nk^W><u_nk^W|
strictly on the model's uniform build mesh (never using off-grid points), diagonalizes
rho_target = V * diag(lambda) * V^dagger, and evaluates across ranks r:
  (1) Direct spectral truncation: H_red(R) = V_r^dagger H_W(R) V_r
  (2) Static Lowdin downfolding: H_eff(k) = H_PP(k) + H_PQ(k) Re[(E0 - H_QQ(k) + i*eta)^-1] H_QP(k)
both scored on independent off-grid k-points against exact AO eigenvalues.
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
from offgrid_io import load_selection_kpts, parse_band_spec
from offgrid_kpoints import (
    benchmark_wannier_interp,
    eval_wannier_bands,
    generate_offgrid_kpoints,
    load_hr_dat,
    normalize_kmesh,
)
from offgrid_metrics import score_offgrid_spectra


def uniform_mp_kmesh(kmesh: Sequence[int]) -> np.ndarray:
    n1, n2, n3 = [max(1, int(x)) for x in kmesh]
    pts = [[i / n1, j / n2, k / n3] for i in range(n1) for j in range(n2) for k in range(n3)]
    return np.asarray(pts, dtype=np.float64)


def compute_bloch_matrices(R: np.ndarray, deg: np.ndarray, H: np.ndarray, kpts: np.ndarray) -> np.ndarray:
    """Assemble Hermitian Bloch Hamiltonians H_W(k) of shape (nk, nw, nw)."""
    nw = H.shape[1]
    H_w = (H / deg[:, None, None]).reshape(len(R), nw * nw)
    phases = np.exp((2.0j * np.pi) * (np.atleast_2d(kpts) @ R.T))
    Hk = (phases @ H_w).reshape(len(kpts), nw, nw)
    return 0.5 * (Hk + np.conj(np.swapaxes(Hk, -1, -2)))


def build_target_density_matrix(
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    build_kpts: np.ndarray,
    win_abs: Tuple[float, float],
    n_target_hint: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute rho_target on `build_kpts` and return sorted eigenpairs (evals desc, V)."""
    nw = H.shape[1]
    rho = np.zeros((nw, nw), dtype=np.complex128)
    Hk_all = compute_bloch_matrices(R, deg, H, build_kpts)
    wlo, whi = float(win_abs[0]), float(win_abs[1])
    mid = 0.5 * (wlo + whi)
    for Hk in Hk_all:
        evals, vecs = np.linalg.eigh(Hk)
        mask = (evals >= wlo - 5e-3) & (evals <= whi + 5e-3)
        idx = np.where(mask)[0]
        if len(idx) == 0 and n_target_hint:
            idx = np.argsort(np.abs(evals - mid))[:n_target_hint]
        if len(idx) > 0:
            Ut = vecs[:, idx]
            rho += Ut @ np.conj(Ut.T)
    rho = 0.5 * (rho + np.conj(rho.T)) / max(1, len(Hk_all))
    lam, V = np.linalg.eigh(rho)
    order = np.argsort(lam)[::-1]
    return np.maximum(np.real(lam[order]), 0.0), V[:, order]


def eval_static_lowdin(
    Hk_all: np.ndarray,
    V: np.ndarray,
    r: int,
    e0: float,
    eta_eV: float = 1e-3,
) -> Tuple[np.ndarray, float]:
    """Evaluate static Lowdin downfolded H_eff(k) of dim r across all k-points in `Hk_all`."""
    nw = V.shape[0]
    if r >= nw:
        bands = np.linalg.eigvalsh(Hk_all)
        return bands, 0.0
    H_rot = np.einsum("ai,kab,bj->kij", np.conj(V), Hk_all, V, optimize=True)
    Hpp = H_rot[:, :r, :r]
    Hpq = H_rot[:, :r, r:]
    Hqp = H_rot[:, r:, :r]
    Hqq = H_rot[:, r:, r:]
    q_dim = nw - r
    Iq = np.eye(q_dim, dtype=np.complex128)
    bands = np.empty((len(Hk_all), r), dtype=np.float64)
    min_pole_dist = float("inf")
    for i in range(len(Hk_all)):
        qq = Hqq[i]
        q_eigs = np.linalg.eigvalsh(qq)
        if len(q_eigs) > 0:
            min_pole_dist = min(min_pole_dist, float(np.min(np.abs(q_eigs - e0))))
        D = e0 * Iq - qq
        # Hermitianized principal-value inverse: Re[(D + i*eta I)^-1] = (D^2 + eta^2 I)^-1 D
        D2 = D @ D + (eta_eV * eta_eV) * Iq
        G_real = np.linalg.solve(D2, D)
        G_real = 0.5 * (G_real + np.conj(G_real.T))
        Heff = Hpp[i] + Hpq[i] @ G_real @ Hqp[i]
        Heff = 0.5 * (Heff + np.conj(Heff.T))
        bands[i] = np.linalg.eigvalsh(Heff)
    return np.sort(bands, axis=1), min_pole_dist


def run_study(
    model_dir: Path,
    ranks: Sequence[int],
    n_k: int = 12,
    eta_eV: float = 1e-3,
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
    e0 = 0.5 * (win_abs_rho[0] + win_abs_rho[1])

    nw, R, deg, H = load_hr_dat(model_dir / "wannier90_hr.dat")
    excl_kpts = load_selection_kpts(model_dir)
    kpts = generate_offgrid_kpoints(kmesh, n_k=n_k, exclude_kpts=excl_kpts, check_trs=True)

    nb_eval = int(report.get("effective_nb") or scdm_cfg.get("num_band") or 64)
    solve_ef = e0 if target_window is not None else None
    if ao_ref_path is not None and ao_ref_path.is_file():
        from offgrid_io import load_ao_ref_file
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
    lam, V = build_target_density_matrix(R, deg, H, build_kpts, win_abs_rho, n_target_hint=n_t_hint)
    lam_sum = float(np.sum(lam)) if float(np.sum(lam)) > 0 else 1.0

    # Baseline full Wannier evaluation on same k-points
    Hk_off = compute_bloch_matrices(R, deg, H, kpts)
    base_bands = eval_wannier_bands(R, deg, H, kpts)
    base_sc = score_offgrid_spectra(kpts, ao_target, base_bands, ef_eV, target_window, ao_full_list=ao_full)
    base_interp = benchmark_wannier_interp(R, deg, H, kpts, min_bench_k=200)

    rank_results = []
    for r_req in ranks:
        r = min(int(r_req), nw)
        if r <= 0:
            continue
        Vr = V[:, :r]
        H_red = np.einsum("ai,rab,bj->rij", np.conj(Vr), H, Vr, optimize=True)
        red_bands = eval_wannier_bands(R, deg, H_red, kpts)
        red_sc = score_offgrid_spectra(kpts, ao_target, red_bands, ef_eV, target_window, ao_full_list=ao_full)
        red_interp = benchmark_wannier_interp(R, deg, H_red, kpts, min_bench_k=200)

        low_bands, pole_dist = eval_static_lowdin(Hk_off, V, r, e0=e0, eta_eV=eta_eV)
        low_sc = score_offgrid_spectra(kpts, ao_target, low_bands, ef_eV, target_window, ao_full_list=ao_full)

        weight_frac = float(np.sum(lam[:r]) / lam_sum)
        min_lam = float(lam[r - 1])
        rank_results.append({
            "rank": r,
            "orig_nw": nw,
            "weight_frac": round(weight_frac, 6),
            "min_retained_lambda": round(min_lam, 6),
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
        })

    return {
        "system": meta_prev.get("system") or model_dir.name,
        "model_dir": str(model_dir),
        "orig_nw": nw,
        "kmesh": list(kmesh),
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
    p = argparse.ArgumentParser(description="rho_target + static Lowdin spectral downfolding study")
    p.add_argument("--model-dir", required=True, help="Existing AutoWannier model directory")
    p.add_argument("--ranks", required=True, help="Comma-separated ranks, e.g. 8,12,16,24,32")
    p.add_argument("--n-k", type=int, default=12)
    p.add_argument("--eta-eV", type=float, default=1e-3)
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
            "weight_frac", "min_retained_lambda",
            "trunc_rms_mev", "trunc_max_mev", "trunc_sp", "trunc_ms", "trunc_interp_us",
            "lowdin_rms_mev", "lowdin_max_mev", "lowdin_sp", "lowdin_ms", "min_q_pole_dist_eV",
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
