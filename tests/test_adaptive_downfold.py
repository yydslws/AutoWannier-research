#!/usr/bin/env python3
"""Unit tests for V7 adaptive downfolding descriptors, routing, oversampling,
weak-hopping truncation, and total-cost selector."""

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

from adaptive_downfold import (
    adaptive_lowdin_export,
    axis_boundary_hopping_meV,
    compute_self_energy_descriptors,
    select_best_by_total_cost,
    select_reduction_method_v7,
    truncate_hr_blocks,
)
from lowdin_downfold import build_target_density_matrix, compute_bloch_matrices, uniform_mp_kmesh
from offgrid_kpoints import load_hr_dat


def _toy_gapped_model(kmesh=(4, 4, 1)):
    # 4x4 tight-binding model: 2 low bands near 0 eV, 2 remote bands near +1.5 eV, with coupling
    R = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    deg = np.ones(len(R), dtype=np.float64)
    H = np.zeros((len(R), 4, 4), dtype=np.complex128)
    H[0] = np.diag([-0.1, 0.1, 1.4, 1.7])
    H[0, 0, 2] = H[0, 2, 0] = 0.22
    H[0, 1, 3] = H[0, 3, 1] = 0.18
    tx = np.diag([0.05, -0.05, 0.08, -0.06])
    ty = np.diag([0.04, 0.03, -0.05, 0.04])
    H[1] = tx
    H[2] = tx.T.conj()
    H[3] = ty
    H[4] = ty.T.conj()
    ks = uniform_mp_kmesh(kmesh)
    Hk = compute_bloch_matrices(R, deg, H, ks)
    return R, deg, H, Hk


class TestAdaptiveDownfold(unittest.TestCase):
    def test_self_energy_descriptors_and_routing(self):
        R, deg, H, Hk = _toy_gapped_model()
        win = (-0.25, 0.25)
        e0 = 0.0
        lam, V = build_target_density_matrix(Hk, win)
        desc = compute_self_energy_descriptors(Hk, V, 2, win, e0)
        self.assertGreater(desc["delta_q_eV"], 0.8)
        self.assertGreater(desc["d_pole_eV"], 0.8)
        self.assertGreater(desc["c_pq_eV"], 0.01)
        self.assertGreater(desc["delta_sigma_eV"], 0.0)
        w_ret = float(np.sum(lam[:2]) / np.sum(lam))
        route = select_reduction_method_v7(
            w_ret, desc["delta_q_eV"], desc["c_pq_eV"],
            desc["d_pole_eV"], desc["delta_sigma_eV"], tol_eV=0.0005,
        )
        self.assertIn(route, ("lowdin_realspace", "lowdin_realspace_trial"))

        # Gapless (delta_q == 0) must route to nonlinear_reopt
        self.assertEqual(
            select_reduction_method_v7(0.9, 0.0, 0.2, 0.0, float("inf"), tol_eV=0.002),
            "nonlinear_reopt",
        )

    def test_anisotropic_oversampling_and_truncation(self):
        R, deg, H, Hk = _toy_gapped_model(kmesh=(4, 4, 1))
        win = (-0.25, 0.25)
        _, V = build_target_density_matrix(Hk, win)
        with tempfile.TemporaryDirectory() as td:
            res = adaptive_lowdin_export(
                Path(td) / "lo", R, deg, H, V, 2, (4, 4, 1), win, 0.0,
                tol_meV=2.0, max_ov=2, hr_cutoff_eV=1e-4,
            )
            # Vacuum axis z must stay 1
            self.assertEqual(res["ov_axes"][2], 1)
            self.assertEqual(res["eff_mesh"][2], 1)
            self.assertLessEqual(res["nr_kept"], res["nr_before"])
            self.assertLess(res["max_herm_err_eV"], 1e-9)
            nw, _, _, _ = load_hr_dat(Path(res["hr_path"]))
            self.assertEqual(nw, 2)

    def test_total_cost_selector(self):
        cands = [
            {"method": "orig", "t_build_s": 100.0, "t_reduce_s": 0.0, "interp_us": 900.0, "internal_rms_mev": 0.5, "internal_sp": 0, "internal_ms": 0},
            {"method": "lowdin_r16", "t_build_s": 100.0, "t_reduce_s": 2.0, "interp_us": 150.0, "internal_rms_mev": 1.7, "internal_sp": 0, "internal_ms": 0},
            {"method": "bad_fast", "t_build_s": 50.0, "t_reduce_s": 0.0, "interp_us": 50.0, "internal_rms_mev": 1.0, "internal_sp": 0, "internal_ms": 1},
        ]
        # At 100k queries: orig = 190 s, lowdin_r16 = 117 s; bad_fast excluded due to ms=1
        w = select_best_by_total_cost(cands, tol_meV=2.0, n_query=100_000)
        self.assertEqual(w["method"], "lowdin_r16")
        # At 100 queries: orig = 100.09 s < lowdin_r16 = 102.015 s
        w2 = select_best_by_total_cost(cands, tol_meV=2.0, n_query=100)
        self.assertEqual(w2["method"], "orig")

    def test_truncate_hr_blocks_preserves_origin(self):
        cells = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (2, 0, 0), (-2, 0, 0)]
        degs = [1] * 5
        H_R = np.zeros((5, 2, 2), dtype=np.complex128)
        H_R[0] = np.eye(2) * 1e-6
        H_R[1] = np.eye(2) * 0.01
        H_R[2] = np.eye(2) * 0.01
        H_R[3] = np.eye(2) * 1e-5
        H_R[4] = np.eye(2) * 1e-5
        c, d, h, kept = truncate_hr_blocks(cells, degs, H_R, 1e-3)
        self.assertEqual(kept, 3)
        self.assertIn((0, 0, 0), c)
        self.assertNotIn((2, 0, 0), c)


if __name__ == "__main__":
    unittest.main()
