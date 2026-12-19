#!/usr/bin/env python3
"""Task 25: reduce a (possibly only partly optimised) high-dimensional model BEFORE finishing it.

From a build directory with NW columns, take the target density-matrix directions V_r (build mesh,
frozen AO targets) and form U_r = U V_r in the outer AO-eigenstate basis; complete it so that every
state of the low-dimensional frozen window (default: the target window) lies exactly in span(U_r)
(required by the job's frozen check), then write it as U_optimized.h5 for warm_start_U_path of an
NW=r build on the same eigen cache / NB.

usage: early_downfold.py --model-dir D --cache-dir C --rank r --out U_r.h5
"""
from __future__ import annotations

import argparse, json, os, sys
import h5py
import numpy as np

T = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [T, os.path.dirname(T)]
from downfold_context import load_model_context, target_density_matrix  # noqa: E402
from interp_polish import cache_energies, canon  # noqa: E402
from physics.wannier_io import read_wannier_hr  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--frozen-window", default="", help="lo,hi absolute eV; default: model target window")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    d = a.model_dir
    ctx = load_model_context(d)
    lam, V = target_density_matrix(ctx["Hk_mesh"], ctx["build_targets"])   # Julia/hr convention
    r = a.rank
    Vr = V[:, :r]
    with h5py.File(os.path.join(d, "U_optimized.h5")) as f:
        Upy = np.array(f["U_optimized"][()])                                # (nk, nw, nb) = Uf^T per k
    with h5py.File(os.path.join(d, "H_k_wann.h5")) as f:
        Hk_jl = np.conj(np.array(f["H_k_wann"][()]))
    # run order -> mesh k (to look up outer energies)
    perm = [int(np.argmin([np.linalg.norm(Hk_jl[i] - ctx["Hk_mesh"][j]) for j in range(len(ctx["build_k"]))])) for i in range(len(Hk_jl))]
    ce = cache_energies(a.cache_dir, Upy.shape[2])
    lo, hi = (tuple(float(x) for x in a.frozen_window.split(",")) if a.frozen_window else ctx["win_abs"])
    out = np.zeros((Upy.shape[0], r, Upy.shape[2]), dtype=complex)
    lost = []
    for i in range(Upy.shape[0]):
        Uf = Upy[i].T                                                        # (nb, nw), orthonormal columns
        Ur = Uf @ Vr                                                         # (nb, r)
        e = ce[canon(ctx["build_k"][perm[i]])]
        fr = np.where((e >= lo) & (e <= hi))[0]
        if len(fr) > r:
            raise SystemExit(f"k {i}: {len(fr)} frozen states > rank {r}")
        P = np.zeros((len(e), len(fr)), dtype=complex)
        P[fr, np.arange(len(fr))] = 1.0
        lost.append(float(np.linalg.norm(Ur.conj().T @ P) ** 2 / max(1, len(fr))))  # how much of the window U_r already held
        rest = Ur - P @ (P.conj().T @ Ur)
        u, s, _ = np.linalg.svd(rest, full_matrices=False)
        Un = np.hstack([P, u[:, : r - len(fr)]])
        out[i] = Un.T
    with h5py.File(a.out, "w") as f:
        f["U_optimized"] = out
    info = {"model_dir": d, "rank": r, "frozen_window": [lo, hi], "w_retained": float(np.sum(lam[:r]) / np.sum(lam)),
            "window_weight_in_Ur_mean": float(np.mean(lost)), "window_weight_in_Ur_min": float(np.min(lost))}
    json.dump(info, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
