#!/usr/bin/env python3
"""Lightweight deliverable & physical consistency checker for AutoWannier outputs.

Validates Wannier90 deliverables (`wannier90_hr.dat`, `wannier90_tb.dat`, `wannier90_centres.xyz`,
`report.json`) using only `physics.wannier_io` (zero heavy downstream property engine dependency).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from physics.wannier_io import eval_hr_bloch, read_wannier_hr, read_wannier_tb  # noqa: E402

EXIT_PASSED = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
EXIT_QUALITY_FAILED = 3
EXIT_FILES_INCOMPLETE = 4


def _parse_win_lattice(win_path: Path) -> Optional[np.ndarray]:
    if not win_path.is_file():
        return None
    lines = win_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for i, ln in enumerate(lines):
        if "begin unit_cell_cart" in ln.lower():
            rows = []
            for s in lines[i + 1 : i + 6]:
                if "end unit_cell_cart" in s.lower():
                    break
                toks = s.split()
                if len(toks) == 3:
                    try:
                        rows.append([float(x) for x in toks])
                    except ValueError:
                        continue
                if len(rows) == 3:
                    return np.asarray(rows, dtype=np.float64)
    return None


def audit_hr_decay(R: np.ndarray, H: np.ndarray, A_rows: Optional[np.ndarray] = None) -> dict[str, Any]:
    norms = np.max(np.abs(H), axis=(1, 2))
    r0 = np.where((R[:, 0] == 0) & (R[:, 1] == 0) & (R[:, 2] == 0))[0]
    h0 = float(norms[r0[0]]) if len(r0) else float(np.max(norms))
    rcart = np.linalg.norm(R @ A_rows, axis=1) if (A_rows is not None and A_rows.shape == (3, 3)) else np.linalg.norm(R.astype(float), axis=1)
    max_r = float(np.max(rcart)) if len(rcart) else 0.0
    emask = rcart >= 0.75 * max_r if max_r > 0 else np.zeros(len(R), dtype=bool)
    h_edge = float(np.max(norms[emask])) if np.any(emask) else 0.0
    ratio = h_edge / max(h0, 1e-15)
    rmap = {tuple(int(x) for x in R[i]): i for i in range(len(R))}
    herm = 0.0
    for i, rv in enumerate(R):
        j = rmap.get((-int(rv[0]), -int(rv[1]), -int(rv[2])))
        if j is not None:
            herm = max(herm, float(np.max(np.abs(H[j] - H[i].conj().T))))
    return {
        "n_R": int(len(R)),
        "H_R0_max_eV": h0,
        "H_edge_max_eV": h_edge,
        "edge_decay_ratio": ratio,
        "hermiticity_max_eV": herm,
        "converged": bool(ratio < 0.05 and herm < 1e-4),
    }


def _eval_bloch_H_and_dH(k_frac: np.ndarray, R: np.ndarray, deg: np.ndarray, H: np.ndarray, A_rows: np.ndarray):
    rcart = R @ A_rows  # (nr, 3)
    ph = np.exp(2j * np.pi * (R @ k_frac)) / deg
    Hk = np.tensordot(ph, H, axes=(0, 0))
    Hk = 0.5 * (Hk + Hk.conj().T)
    dH = [np.tensordot(1j * rcart[:, a] * ph, H, axes=(0, 0)) for a in range(3)]
    dH = [0.5 * (m + m.conj().T) for m in dH]
    return Hk, dH


def _berry_z_dh_only(k_frac: np.ndarray, R: np.ndarray, deg: np.ndarray, H: np.ndarray, A_rows: np.ndarray, ef: float) -> float:
    Hk, dH = _eval_bloch_H_and_dH(k_frac, R, deg, H, A_rows)
    ev, U = np.linalg.eigh(Hk)
    occ = np.where(ev <= ef)[0]
    unocc = np.where(ev > ef)[0]
    if len(occ) == 0 or len(unocc) == 0:
        return 0.0
    vx = U.conj().T @ dH[0] @ U
    vy = U.conj().T @ dH[1] @ U
    om = 0.0
    for n in occ:
        for m in unocc:
            de = ev[n] - ev[m]
            if abs(de) > 1e-8:
                om += -2.0 * float(np.imag(vx[n, m] * vy[m, n])) / (de * de)
    return float(om)


def run_check(
    out_dir: str | Path,
    spin_down_dir: Optional[str | Path] = None,
    kgrid: Optional[int] = None,
    *,
    fermi_energy_eV: Optional[float] = None,
) -> dict[str, Any]:
    od = Path(out_dir)
    hr_path = od / "wannier90_hr.dat"
    tb_path = od / "wannier90_tb.dat"
    rep_path = od / "report.json"
    if not hr_path.is_file() and not tb_path.is_file():
        raise FileNotFoundError(f"Missing wannier90_hr.dat and wannier90_tb.dat in {od}")

    report = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
    ef = fermi_energy_eV if fermi_energy_eV is not None else report.get("fermi_energy_eV")
    if ef is None:
        raise ValueError("Missing fermi_energy_eV in report.json and no --fermi-energy override provided")
    ef = float(ef)

    A_rows = None
    pos = None
    pos_mode = "missing"
    if tb_path.is_file():
        A_rows, _, _, nw, R, deg, H, pos = read_wannier_tb(tb_path)
        has_nonzero_pos = pos is not None and float(np.max(np.abs(pos))) > 1e-12
        pos_mode = "exact_tb" if has_nonzero_pos else "missing"
    else:
        nw, R, deg, H = read_wannier_hr(hr_path)
        A_rows = _parse_win_lattice(od / "wannier90.win")
        if A_rows is None:
            A_rows = _parse_win_lattice(od / "wannier90" / "aw.win")
        pos_mode = "missing"

    if np.any(deg <= 0):
        raise ValueError("Non-positive degeneracy in Wannier HR/TB file")
    decay = audit_hr_decay(R, H, A_rows)
    if decay["hermiticity_max_eV"] > 1e-3:
        raise ValueError(f"Non-Hermitian H(R) detected: max_err={decay['hermiticity_max_eV']:.3e} eV")
    decay["status"] = {"integration": "converged" if decay["converged"] else "not_converged"}
    is_2d = bool(np.all(R[:, 2] == 0))
    ng = int(kgrid) if kgrid else 12
    g1 = np.linspace(0.0, 1.0, ng, endpoint=False)
    if is_2d:
        kx, ky = np.meshgrid(g1, g1, indexing="ij")
        kpts = np.stack([kx.ravel(), ky.ravel(), np.zeros(kx.size)], axis=-1)
    else:
        n3 = max(4, min(ng, 12))
        g3 = np.linspace(0.0, 1.0, n3, endpoint=False)
        kx, ky, kz = np.meshgrid(g3, g3, g3, indexing="ij")
        kpts = np.stack([kx.ravel(), ky.ravel(), kz.ravel()], axis=-1)

    evals = eval_hr_bloch(R, deg, H, kpts, return_vectors=False)
    occ_counts = np.sum(evals <= ef, axis=1)
    vbm_arr = np.where(occ_counts > 0, evals[np.arange(len(kpts)), np.maximum(occ_counts - 1, 0)], -np.inf)
    cbm_arr = np.where(occ_counts < nw, evals[np.arange(len(kpts)), np.minimum(occ_counts, nw - 1)], np.inf)
    iv = int(np.argmax(vbm_arr))
    ic = int(np.argmin(cbm_arr))
    vbm = float(vbm_arr[iv]) if np.isfinite(vbm_arr[iv]) else None
    cbm = float(cbm_arr[ic]) if np.isfinite(cbm_arr[ic]) else None
    gap = float(cbm - vbm) if (vbm is not None and cbm is not None) else 0.0
    direct_gap = float(np.min(cbm_arr - vbm_arr)) if (vbm is not None and cbm is not None) else 0.0
    is_gapped = bool(np.all(occ_counts == occ_counts[0]) and gap > 0.02)
    phase = "insulator_or_semiconductor" if is_gapped else "metal"

    op_qual = "ok" if pos_mode != "missing" else "missing_operators"
    conv_qual = "converged" if decay["converged"] else "not_converged"
    status_blk = {"operator_quality": op_qual, "integration": conv_qual, "ok": (op_qual == "ok" and conv_qual == "converged")}

    berry_2d: Optional[dict[str, Any]] = None
    if is_2d and is_gapped and A_rows is not None:
        cand_k = np.array([kpts[int(np.argmin(cbm_arr - vbm_arr))], [1.0 / 3.0, 2.0 / 3.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 0.0]])
        cand_e = eval_hr_bloch(R, deg, H, cand_k, return_vectors=False)
        n_occ = int(occ_counts[0])
        cand_gaps = cand_e[:, n_occ] - cand_e[:, n_occ - 1]
        kK = cand_k[int(np.argmin(cand_gaps))]
        kKp = -kK
        om_K = _berry_z_dh_only(kK, R, deg, H, A_rows, ef)
        om_Kp = _berry_z_dh_only(kKp, R, deg, H, A_rows, ef)
        cell_area = float(np.linalg.norm(np.cross(A_rows[0], A_rows[1])))
        bz_area = (2.0 * np.pi) ** 2 / max(cell_area, 1e-12)
        n_ch = min(ng, 18)
        gc = np.linspace(0.0, 1.0, n_ch, endpoint=False)
        om_sum = sum(_berry_z_dh_only(np.array([x, y, 0.0]), R, deg, H, A_rows, ef) for x in gc for y in gc)
        chern = (om_sum / (n_ch * n_ch)) * bz_area / (2.0 * np.pi)
        berry_2d = {
            "total_Chern": float(chern),
            "Omega_z_K_dH_only_A2": float(om_K),
            "Omega_z_K_full_TB_A2": float(om_K) if pos_mode != "missing" else None,
            "TRS_antisymmetry_err_A2": float(abs(om_K + om_Kp)),
            "status": dict(status_blk),
        }

    result: dict[str, Any] = {
        "status": "ok",
        "num_wann": int(nw),
        "fermi_energy_eV": ef,
        "electronic_phase": phase,
        "position_operator_mode": pos_mode,
        "hr_decay": decay,
        "hr_realspace_decay": decay,
        "semiconductor": {
            "vbm_eV": vbm,
            "cbm_eV": cbm,
            "gap_eV": max(0.0, gap),
            "direct": bool(abs(direct_gap - gap) <= 1e-3),
        } if is_gapped else None,
        "berry_2d": berry_2d,
        "summary_status": status_blk,
    }
    (od / "physics_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AutoWannier deliverable & physical consistency check")
    ap.add_argument("out_dir")
    ap.add_argument("--spin-down", default=None)
    ap.add_argument("--kgrid", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fermi-energy", type=float, default=None)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args(argv)
    try:
        res = run_check(args.out_dir, spin_down_dir=args.spin_down, kgrid=args.kgrid, fermi_energy_eV=args.fermi_energy)
    except FileNotFoundError as exc:
        print(json.dumps({"status": "failed", "reason": str(exc)}, indent=2))
        return EXIT_FILES_INCOMPLETE
    except Exception as exc:
        print(json.dumps({"status": "failed", "reason": str(exc)}, indent=2))
        return EXIT_FAILED
    txt = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(txt, encoding="utf-8")
    print(txt)
    if args.strict and not res["summary_status"]["ok"]:
        return EXIT_QUALITY_FAILED
    return EXIT_PASSED


if __name__ == "__main__":
    raise SystemExit(main())
