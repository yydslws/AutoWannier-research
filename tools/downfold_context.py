#!/usr/bin/env python3
"""Parent-model context for adaptive downfolding (task 08).

Everything comes from the parent model directory (report.json, scdm_config.json,
reference.json, H_k_wann.h5, U_optimized.h5) or from explicit overrides. Independent
off-grid AO data is never read here; it is only used later for the final report.

Internal references built here:
  * build points: exact AO target energies recovered from frozen states, because a
    frozen outer state n satisfies H_k_wann v_n = E_n v_n with v_n = U[k][:, n];
  * selection points: the AO spectrum stored in reference.json (already part of the
    parent's own candidate selection, not the independent off-grid set);
  * midpoints of the build mesh: the parent model itself (only measures added error).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from lowdin_downfold import compute_bloch_matrices, load_lattice_from_input, uniform_mp_kmesh
from offgrid_kpoints import eval_wannier_bands, load_hr_dat, normalize_kmesh


def _jload(p: Path) -> Dict[str, Any]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def internal_midpoints(kmesh: Sequence[int], max_k: int = 24) -> np.ndarray:
    m = [max(1, int(x)) for x in kmesh]
    pts = [
        [(i + 0.5) / m[0] if m[0] > 1 else 0.0, (j + 0.5) / m[1] if m[1] > 1 else 0.0,
         (k + 0.5) / m[2] if m[2] > 1 else 0.0]
        for i in range(m[0]) for j in range(m[1]) for k in range(m[2])
    ]
    arr = np.asarray(pts, dtype=np.float64)
    return arr[np.linspace(0, len(arr) - 1, max_k, dtype=int)] if len(arr) > max_k else arr


def recover_build_targets(
    Hk_run: np.ndarray,
    U: np.ndarray,
    *,
    target_ids: Optional[Sequence[Sequence[int]]] = None,
    window: Optional[Tuple[float, float]] = None,
    contained_tol: float = 1e-8,
) -> Tuple[List[np.ndarray], float, int]:
    """AO target energies at build points from outer states fully inside span(U_k).

    `U` has the HDF5 layout (nk, nw, nb). `target_ids` are 1-based outer-state ids per k
    (band-index targets); otherwise every fully contained state inside `window` is a target.
    Returns (targets per run-ordered k, max eigen-residual in eV, #requested ids not contained).
    """
    out: List[np.ndarray] = []
    res_max = 0.0
    n_lost = 0
    for i in range(Hk_run.shape[0]):
        Hk = 0.5 * (Hk_run[i] + np.conj(Hk_run[i].T))
        W = U[i]
        wts = np.sum(np.abs(W) ** 2, axis=0)
        if target_ids is not None:
            want = [int(n) - 1 for n in target_ids[i]]
            n_lost += sum(1 for n in want if not (0 <= n < W.shape[1] and wts[n] > 1.0 - contained_tol))
            cand = [n for n in want if 0 <= n < W.shape[1] and wts[n] > 1.0 - contained_tol]
        else:
            cand = list(np.where(wts > 1.0 - contained_tol)[0])
        es: List[float] = []
        for n in cand:
            v = W[:, n] / np.linalg.norm(W[:, n])
            e = float(np.real(np.vdot(v, Hk @ v)))
            res_max = max(res_max, float(np.linalg.norm(Hk @ v - e * v)))
            if target_ids is not None or (window[0] <= e <= window[1]):
                es.append(e)
        out.append(np.sort(np.asarray(es, dtype=np.float64)))
    return out, res_max, n_lost


def match_run_to_mesh(eps_run: Sequence[np.ndarray], eps_mesh: Sequence[np.ndarray]) -> List[int]:
    """For each mesh point j return the run index i with the same spectrum (hr round trip is exact)."""
    perm: List[int] = []
    for em in eps_mesh:
        d = [float(np.max(np.abs(np.sort(er) - np.sort(em)))) for er in eps_run]
        perm.append(int(np.argmin(d)))
    return perm


def target_density_matrix(Hk_mesh: np.ndarray, targets: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """rho = mean_k sum_t |psi_t><psi_t| using the parent eigenvectors that match the AO targets."""
    nw = Hk_mesh.shape[1]
    rho = np.zeros((nw, nw), dtype=np.complex128)
    for Hk, tg in zip(Hk_mesh, targets):
        if len(tg) == 0:
            continue
        ev, vec = np.linalg.eigh(Hk)
        used: set = set()
        for t in tg:
            order = np.argsort(np.abs(ev - t))
            j = next(int(x) for x in order if int(x) not in used)
            used.add(j)
            rho += np.outer(vec[:, j], np.conj(vec[:, j]))
    rho = 0.5 * (rho + np.conj(rho.T)) / max(1, len(Hk_mesh))
    lam, V = np.linalg.eigh(rho)
    order = np.argsort(lam)[::-1]
    return np.maximum(np.real(lam[order]), 0.0), V[:, order]


def load_model_context(
    model_dir: Path,
    *,
    ef: Optional[float] = None,
    window: Optional[Tuple[float, float]] = None,
    kmesh: Optional[Sequence[int]] = None,
    lattice_cols: Optional[np.ndarray] = None,
    max_mid_k: int = 24,
) -> Dict[str, Any]:
    model_dir = Path(model_dir)
    rep = _jload(model_dir / "report.json")
    scdm = _jload(model_dir / "scdm_config.json")
    ref = _jload(model_dir / "reference.json")
    nw, R, deg, H = load_hr_dat(model_dir / "wannier90_hr.dat")
    km = normalize_kmesh(kmesh or rep.get("kmesh") or scdm.get("kmesh"))
    ef_v = ef if ef is not None else rep.get("fermi_energy_eV", scdm.get("fermi_level", ref.get("ef")))
    if ef_v is None:
        raise ValueError("Fermi energy not found in the model; pass --ef")
    ef_v = float(ef_v)
    ids = scdm.get("target_local_ids") if scdm.get("target_policy") == "global_band_indices" else None
    win = window
    if win is None and ids is None:
        w = rep.get("target_window_eV") or ref.get("window")
        win = (float(w[0]), float(w[1])) if w else None
    if win is None and ids is None:
        raise ValueError("Target window / band indices not found in the model; pass --window")
    mode = "band_index" if (ids is not None and window is None) else "energy_window"
    lat = lattice_cols
    if lat is None and rep.get("input"):
        lat = load_lattice_from_input(Path(rep["input"]))

    build_k = uniform_mp_kmesh(km)
    Hk_mesh = compute_bloch_matrices(R, deg, H, build_k)
    eps_mesh = [np.linalg.eigvalsh(h) for h in Hk_mesh]
    prov: Dict[str, Any] = {}
    targets: Optional[List[np.ndarray]] = None
    hk_p, u_p = model_dir / "H_k_wann.h5", model_dir / "U_optimized.h5"
    if hk_p.is_file() and u_p.is_file():
        import h5py

        with h5py.File(hk_p, "r") as f:
            Hk_run = np.array(f["H_k_wann"][()])
        with h5py.File(u_p, "r") as f:
            U = np.array(f["U_optimized"][()])
        if Hk_run.shape[0] == len(build_k) and U.shape[0] == len(build_k):
            tg_run, res, lost = recover_build_targets(
                Hk_run, U, target_ids=ids if mode == "band_index" else None, window=win)
            perm = match_run_to_mesh([np.linalg.eigvalsh(0.5 * (h + np.conj(h.T))) for h in Hk_run], eps_mesh)
            targets = [tg_run[i] for i in perm]
            prov = {"build_targets": "frozen_states(H_k_wann,U)", "eig_residual_eV": res, "ids_not_contained": lost}
    if targets is None:
        if win is None:
            raise ValueError("band-index model without H_k_wann/U: cannot recover build targets")
        targets = [e[(e >= win[0]) & (e <= win[1])] for e in eps_mesh]
        prov = {"build_targets": "parent_model_window (no H_k_wann/U)"}

    sel_k = np.asarray(ref.get("points") or [], dtype=np.float64).reshape(-1, 3)
    sel_t = ref.get("ref") or []
    sel_f = ref.get("ref_full") or None
    sel_ok = len(sel_k) > 0 and len(sel_t) == len(sel_k)
    if sel_ok and mode == "energy_window" and ref.get("window") is not None and win is not None:
        sel_ok = abs(float(ref["window"][0]) - win[0]) < 1e-6 and abs(float(ref["window"][1]) - win[1]) < 1e-6
    mid_k = internal_midpoints(km, max_mid_k)
    counts = [len(t) for t in targets]
    return {
        "model_dir": str(model_dir), "report": rep, "scdm": scdm, "nw": nw, "R": R, "deg": deg, "H": H,
        "kmesh": list(km), "ef": ef_v, "mode": mode, "win_abs": win, "lattice_cols": lat,
        "t_build_s": float(rep.get("elapsed_seconds") or 0.0),
        "build_k": build_k, "Hk_mesh": Hk_mesh, "build_targets": targets, "build_full": eps_mesh,
        "sel_k": sel_k if sel_ok else None, "sel_targets": sel_t if sel_ok else None,
        "sel_full": sel_f if sel_ok else None,
        "mid_k": mid_k, "mid_parent": eval_wannier_bands(R, deg, H, mid_k),
        "n_t_max": int(max(counts) if counts else 0), "n_t_mean": float(np.mean(counts) if counts else 0.0),
        "provenance": prov,
    }
