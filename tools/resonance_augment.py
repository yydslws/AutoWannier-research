#!/usr/bin/env python3
"""Task 13 (research hypothesis): keep the resonance-prone directions.

When direct truncation of a parent Wannier model fails, rank the eliminated Q-space eigenstates
near the target window by (coupling to the retained space) / (distance to the window), collect
these high-risk directions from all build k-points into one k-independent operator on the
ORIGINAL Wannier basis, orthogonalise its leading eigenvectors against the retained space and add
a few of them; then apply static Lowdin. Control: plain density-matrix truncation with the same
final rank. Everything is judged on the internal reference (build points + selection k-path,
AO); no off-grid data are read.

usage: resonance_augment.py --model-dir D --ranks 40,48 --extra 2,4,8 [--export-dir X] --out-json J
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
for p in (str(TOOLS.parent), str(TOOLS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from downfold_context import load_model_context, target_density_matrix  # noqa: E402
from downfold_search import evaluate_model, lowdin_kspace_check  # noqa: E402
from adaptive_downfold_core import adaptive_lowdin_export  # noqa: E402
from offgrid_kpoints import load_hr_dat  # noqa: E402


def complete_basis(P: np.ndarray) -> np.ndarray:
    """[P, P_perp] unitary, P with orthonormal columns."""
    n = P.shape[0]
    proj = np.eye(n) - P @ P.conj().T
    w, v = np.linalg.eigh(0.5 * (proj + proj.conj().T))
    perp = v[:, w > 0.5]
    return np.hstack([P, perp])


def resonance_directions(Hk_mesh, V, r, win, *, top_per_k=4, delta_eV=0.02):
    """k-independent risk operator M = sum_k sum_j risk_j^2 |w_j><w_j|, w_j = Vq u_j (Wannier basis)."""
    nw = V.shape[0]
    Vp, Vq = V[:, :r], V[:, r:]
    M = np.zeros((nw, nw), dtype=np.complex128)
    for Hk in Hk_mesh:
        hqq = Vq.conj().T @ Hk @ Vq
        hpq = Vp.conj().T @ Hk @ Vq
        eps, u = np.linalg.eigh(0.5 * (hqq + hqq.conj().T))
        d = np.maximum(0.0, np.maximum(win[0] - eps, eps - win[1]))
        coup = np.linalg.norm(hpq @ u, axis=0)
        risk = coup / (d + delta_eV)
        for j in np.argsort(risk)[::-1][:top_per_k]:
            w = Vq @ u[:, j]
            M += (risk[j] ** 2) * np.outer(w, w.conj())
    lam, vec = np.linalg.eigh(0.5 * (M + M.conj().T))
    order = np.argsort(lam)[::-1]
    return lam[order], vec[:, order]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ranks", required=True)
    ap.add_argument("--extra", default="2,4,8")
    ap.add_argument("--tol-meV", type=float, default=2.0)
    ap.add_argument("--eta-eV", type=float, default=1e-3)
    ap.add_argument("--export-dir", default=None)
    ap.add_argument("--out-json", required=True)
    a = ap.parse_args(argv)
    ctx = load_model_context(Path(a.model_dir))
    tg = np.concatenate([t for t in ctx["build_targets"] if len(t)])
    win = ctx["win_abs"] or (float(tg.min()), float(tg.max()))
    e0 = 0.5 * (win[0] + win[1])
    lam, V = target_density_matrix(ctx["Hk_mesh"], ctx["build_targets"])
    rows = []
    for r in [int(x) for x in a.ranks.split(",")]:
        lr, vr = resonance_directions(ctx["Hk_mesh"], V, r, win)
        for x in [int(y) for y in a.extra.split(",")]:
            R = r + x
            if R >= ctx["nw"]:
                continue
            t0 = time.perf_counter()
            P = np.hstack([V[:, :r], vr[:, :x]])
            Pq, _ = np.linalg.qr(P)          # orthonormalise added directions against V_r
            V_aug = complete_basis(Pq)
            t_aug = time.perf_counter() - t0
            for tag, VV in (("densmat", V), ("resonance", V_aug)):
                k = lowdin_kspace_check(ctx, VV, R, e0, a.eta_eV)
                k.pop("t_per_k_s", None)
                row = {"r_base": r, "extra": x, "rank": R, "basis": tag, "risk_lam_top": [round(float(v), 4) for v in lr[:x]],
                       "t_basis_s": round(t_aug, 4) if tag == "resonance" else 0.0, **k}
                ok = (k["k_build_rms_mev"] <= a.tol_meV and k.get("k_sel_rms_mev", 0) <= max(a.tol_meV, 1.1 * 0)
                      and k["k_build_ms"] == 0 and k.get("k_sel_ms", 0) == 0)
                row["kspace_ok"] = bool(ok)
                if a.export_dir and k["k_build_rms_mev"] <= 2 * a.tol_meV:
                    out = Path(a.export_dir) / f"{tag}_r{R}"
                    exp = adaptive_lowdin_export(out, ctx["R"], ctx["deg"], ctx["H"], VV, R, ctx["kmesh"], win, e0,
                                                 tol_meV=a.tol_meV, eta_eV=a.eta_eV, max_ov=3, lattice_cols=ctx["lattice_cols"])
                    _, Re, de, He = load_hr_dat(out / "wannier90_hr.dat")
                    m = evaluate_model(ctx, Re, de, He)
                    row.update({"rs_ov": exp["ov_axes"], **{f"rs_{kk}": vv for kk, vv in m.items()}})
                rows.append(row)
                print(json.dumps({kk: row[kk] for kk in ("rank", "basis", "k_build_rms_mev", "k_build_sp", "k_build_ms") if kk in row}
                                 | {"k_sel": row.get("k_sel_rms_mev"), "sel_ms": row.get("k_sel_ms"), "rs_sel": row.get("rs_sel_rms_mev")}), flush=True)
    Path(a.out_json).write_text(json.dumps({"model_dir": a.model_dir, "window": win, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
