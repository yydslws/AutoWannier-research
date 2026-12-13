#!/usr/bin/env python3
"""Downstream condensed-matter physics checker for AutoWannier deliverables.

Delegates to the canonical `aw_next` physics engine while supporting standalone
invocation without PYTHONPATH (e.g., via `./autowannier check ...`).

Usage:
  autowannier check <out_dir> [--spin-down <dn_dir>] [--kgrid N] [--out <json>]
                    [--fermi-energy <eV>] [--strict]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

# Bootstrap autowannier_prototype on sys.path for standalone execution without PYTHONPATH
_REPO_ROOT = Path(__file__).resolve().parents[1]
_PROTO_DIR = _REPO_ROOT / "autowannier_prototype"
if str(_PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTO_DIR))

from aw_next.constants import E2_OVER_EPS0, HBAR2_OVER_M0  # noqa: E402
from aw_next.ir import (  # noqa: E402
    AWError,
    ERR_FILES_INCOMPLETE,
    EXIT_FAILED,
    EXIT_FILES_INCOMPLETE,
    EXIT_PASSED,
    EXIT_QUALITY_FAILED,
    EXIT_USAGE,
)
from aw_next.metrics import (  # noqa: E402
    audit_hr_decay as _audit_hr_decay_rows,
    effective_mass_at as _effective_mass_at_brows,
    fhs_chern_2d,
    kubo_berry_z,
    run_physics_check,
    wilson_loop_z2_2d,
)
from aw_next.model import WannierModel  # noqa: E402
from aw_next.status import PropertyStatus  # noqa: E402
from aw_next.wannier.export import eval_hr_bloch, read_wannier_hr, read_wannier_tb  # noqa: E402


def read_hr(hr_path: str | Path) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Read wannier90_hr.dat -> (nw, R, deg, H)."""
    return read_wannier_hr(hr_path)


def read_tb(tb_path: str | Path) -> tuple[np.ndarray, np.ndarray, float, int, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Read wannier90_tb.dat -> (A_rows, B_rows, vol, nw, R, deg, H, r_R or None)."""
    m = WannierModel.from_tb_dat(tb_path)
    return m.lattice_rows, m.rlat_rows, m.cell_volume, m.num_wann, m.R, m.deg, m.H_R, m.r_R


def eval_H_batch(k_fracs: np.ndarray, R: np.ndarray, deg: np.ndarray, H: np.ndarray, chunk: int = 2048) -> np.ndarray:
    return eval_hr_bloch(R, deg, H, k_fracs, return_vectors=False)


def eval_E_vel_batch(k_fracs: np.ndarray, R: np.ndarray, deg: np.ndarray, H: np.ndarray, A_rows: np.ndarray, chunk: int = 1024):
    from aw_next.metrics import _eval_E_vel_batch

    return _eval_E_vel_batch(k_fracs, R, deg, H, A_rows, chunk=chunk)


def audit_hr_decay(R: np.ndarray, H: np.ndarray, A_rows: np.ndarray) -> dict[str, Any]:
    return _audit_hr_decay_rows(R, H, A_rows)


def effective_mass_at(
    k0_frac: np.ndarray,
    band_idx: int,
    R: np.ndarray,
    deg: np.ndarray,
    H: np.ndarray,
    A_rows: np.ndarray,
    B_rows: np.ndarray,
    dk_cart: float = 0.01,
    dims: tuple[int, ...] = (0, 1, 2),
) -> list[Optional[float]]:
    return _effective_mass_at_brows(k0_frac, band_idx, R, deg, H, B_rows, dk_cart=dk_cart, dims=dims)


def run_check(
    out_dir: str | Path,
    spin_down_dir: Optional[str | Path] = None,
    kgrid: Optional[int] = None,
    *,
    fermi_energy_eV: Optional[float] = None,
) -> dict[str, Any]:
    return run_physics_check(
        out_dir,
        spin_down_dir=spin_down_dir,
        kgrid=kgrid,
        fermi_energy_eV=fermi_energy_eV,
    )


class _UsageArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        sys.stderr.write(f"usage error: {message}\n")
        raise SystemExit(EXIT_USAGE)


def main(argv: Optional[list[str]] = None) -> int:
    ap = _UsageArgumentParser(description="Compute downstream physical properties from an AutoWannier output directory.")
    ap.add_argument("out_dir", help="AutoWannier output directory containing wannier90_tb.dat/wannier90_hr.dat and report.json")
    ap.add_argument("--spin-down", dest="spin_down", default=None, help="Optional spin-down output dir for collinear ferromagnet")
    ap.add_argument("--kgrid", type=int, default=None, help="Override uniform BZ sampling density per axis")
    ap.add_argument("--out", default=None, help="Write JSON output path (defaults to <out_dir>/physics_check.json)")
    ap.add_argument("--fermi-energy", dest="fermi_energy", type=float, default=None, help="Explicit Fermi energy (eV) override")
    ap.add_argument("--strict", action="store_true", help="Exit 3 if any evaluated property has missing operators, non-convergence, or validation failure")
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if exc.code is not None else EXIT_USAGE

    try:
        res = run_check(
            args.out_dir,
            spin_down_dir=args.spin_down,
            kgrid=args.kgrid,
            fermi_energy_eV=args.fermi_energy,
        )
    except FileNotFoundError as exc:
        err = {"status": "files_incomplete", "error_code": ERR_FILES_INCOMPLETE, "reason": str(exc)}
        print(json.dumps(err, indent=2))
        return EXIT_FILES_INCOMPLETE
    except AWError as exc:
        rc = EXIT_FILES_INCOMPLETE if exc.code == ERR_FILES_INCOMPLETE else EXIT_FAILED
        err = {"status": "files_incomplete" if rc == EXIT_FILES_INCOMPLETE else "failed", "error_code": exc.code, "reason": str(exc)}
        print(json.dumps(err, indent=2))
        return rc
    except Exception as exc:
        err = {"status": "failed", "error_code": "ERR_RUNTIME", "reason": str(exc)}
        print(json.dumps(err, indent=2))
        return EXIT_FAILED

    out_path = args.out or os.path.join(args.out_dir, "physics_check.json")
    Path(out_path).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))

    if args.strict:
        st = PropertyStatus(**res["summary_status"])
        if not st.is_strict_ok:
            return EXIT_QUALITY_FAILED
    return EXIT_PASSED


if __name__ == "__main__":
    sys.exit(main())
