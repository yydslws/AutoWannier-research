#!/usr/bin/env python3
"""Unit tests for tools/lowdin_downfold.py: descriptors, router, and hr.dat round-trip."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lowdin_downfold import (
    compute_bloch_matrices,
    compute_downfold_descriptors,
    export_lowdin_hr_dat,
    lowdin_hk_list,
    select_reduction_method,
    uniform_mp_kmesh,
)
from offgrid_kpoints import eval_wannier_bands, load_hr_dat


class TestLowdinDownfold(unittest.TestCase):
    def _synthetic_two_block_hr(self):
        # 4-orbital 1D-periodic TB model: 2 low-energy bands near 0 eV, 2 high-energy near +2.0 eV
        R = np.array([[-1, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=np.float64)
        deg = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        H0 = np.array([
            [0.0, 0.05, 0.25, 0.0],
            [0.05, 0.1, 0.0, 0.20],
            [0.25, 0.0, 2.0, 0.1],
            [0.0, 0.20, 0.1, 2.2],
        ], dtype=np.complex128)
        H1 = np.array([
            [-0.1, 0.02, 0.03, 0.0],
            [0.02, -0.05, 0.0, 0.02],
            [0.01, 0.0, -0.2, 0.01],
            [0.0, 0.01, 0.01, -0.15],
        ], dtype=np.complex128)
        H = np.stack([H1.conj().T, H0, H1], axis=0)
        return R, deg, H

    def test_descriptors_and_path_selector(self):
        R, deg, H = self._synthetic_two_block_hr()
        mesh = [4, 1, 1]
        ks = uniform_mp_kmesh(mesh)
        Hk = compute_bloch_matrices(R, deg, H, ks)
        V = np.eye(4, dtype=np.complex128)
        lam = np.array([0.9, 0.9, 0.01, 0.005])
        desc = compute_downfold_descriptors(Hk, lam, V, r=2, win_abs=(-0.3, 0.3))
        self.assertGreater(desc["delta_q_eV"], 1.2)
        self.assertGreater(desc["c_pq_eV"], 0.2)
        self.assertAlmostEqual(
            desc["pt2_ratio_eV"], (desc["c_pq_eV"] ** 2) / desc["delta_q_eV"], places=10
        )
        # All 3 decision regimes
        self.assertEqual(
            select_reduction_method(0.999, 2.0, 0.01, tol_eV=0.002, win_width_eV=0.2),
            "direct_spectral_truncation",
        )
        self.assertEqual(
            select_reduction_method(0.99, desc["delta_q_eV"], desc["c_pq_eV"], tol_eV=0.002, win_width_eV=0.6),
            "lowdin_realspace",
        )
        self.assertEqual(
            select_reduction_method(0.95, 0.02, 0.2, tol_eV=0.002, win_width_eV=0.6),
            "nonlinear_reopt",
        )

    def test_export_lowdin_hr_roundtrip_and_hermiticity(self):
        R, deg, H = self._synthetic_two_block_hr()
        mesh = [6, 1, 1]
        ks = uniform_mp_kmesh(mesh)
        Hk = compute_bloch_matrices(R, deg, H, ks)
        V = np.eye(4, dtype=np.complex128)
        ref_mats, _ = lowdin_hk_list(Hk, V, r=2, e0=0.05, eta_eV=1e-3)
        ref_eigs = np.sort([np.linalg.eigvalsh(m) for m in ref_mats], axis=1)

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            info = export_lowdin_hr_dat(
                out_dir, R, deg, H, V, r=2, kmesh=mesh, e0=0.05,
                eta_eV=1e-3, oversample=1, lattice_cols=np.eye(3) * 5.0,
            )
            self.assertLess(info["max_herm_err_eV"], 1e-12)
            nw, Re, dege, He = load_hr_dat(out_dir / "wannier90_hr.dat")
            self.assertEqual(nw, 2)
            hr_eigs = eval_wannier_bands(Re, dege, He, ks)
            max_diff = float(np.max(np.abs(hr_eigs - ref_eigs)))
            self.assertLess(max_diff, 1e-8)


if __name__ == "__main__":
    unittest.main()
