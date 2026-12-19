#!/usr/bin/env python3
"""Unit tests for the task 08/09/11/12 downfold pieces: build-target recovery from frozen
states, rank proposal/refinement, stop rule, crossover and the query-aware winner."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
for _p in (str(REPO_ROOT), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from downfold_context import match_run_to_mesh, recover_build_targets, target_density_matrix
from downfold_search import (
    crossover_queries, incremental_cost_s, non_monotonic, propose_ranks, refine_rank,
    scratch_cost_s, select_winner, stop_before,
)


def _random_isometry(rng, nb, nw):
    q, _ = np.linalg.qr(rng.normal(size=(nb, nb)) + 1j * rng.normal(size=(nb, nb)))
    return q[:, :nw]


class TestBuildTargets(unittest.TestCase):
    def test_frozen_states_are_recovered_exactly(self):
        rng = np.random.default_rng(0)
        nb, nw, nk = 10, 6, 3
        E = [np.sort(rng.uniform(-1, 1, nb)) for _ in range(nk)]
        win = (-0.3, 0.3)
        Hk_run, U = [], []
        for e in E:
            frz = np.where((e >= win[0]) & (e <= win[1]))[0]
            # span(U) must contain the frozen states: complete them with random free directions
            free = np.setdiff1d(np.arange(nb), frz)
            W = np.zeros((nb, nw), dtype=complex)
            W[frz, : len(frz)] = np.eye(len(frz))
            rest = _random_isometry(rng, len(free), nw - len(frz))
            W[free, len(frz):] = rest
            Hk_run.append(W.conj().T @ np.diag(e) @ W)   # projected small matrix
            U.append(W.T)                                # HDF5 layout (nw, nb): column n = U[:, n]
        tg, res, lost = recover_build_targets(np.array(Hk_run), np.array(U), window=win)
        for e, t in zip(E, tg):
            np.testing.assert_allclose(t, e[(e >= win[0]) & (e <= win[1])], atol=1e-12)
        self.assertLess(res, 1e-10)
        self.assertEqual(lost, 0)
        perm = match_run_to_mesh([np.linalg.eigvalsh(h) for h in Hk_run[::-1]], [np.linalg.eigvalsh(h) for h in Hk_run])
        self.assertEqual(perm, [2, 1, 0])
        lam, V = target_density_matrix(np.array(Hk_run), tg)
        self.assertAlmostEqual(float(np.sum(lam)), float(np.mean([len(t) for t in tg])), places=10)


class TestRanksAndCost(unittest.TestCase):
    def test_propose_and_refine(self):
        lam = np.array([1.0, 1.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001] + [1e-5] * 20)
        r = propose_ranks(len(lam), 3, lam)
        self.assertEqual(r[0], 3)
        self.assertTrue(all(0 < x < len(lam) for x in r))
        self.assertEqual(r, sorted(set(r)))
        self.assertEqual(refine_rank({3: False, 12: False, 31: True, 48: True}), 21)
        self.assertIsNone(refine_rank({3: False, 4: True}))
        self.assertIsNone(refine_rank({3: False, 12: False}))
        self.assertTrue(non_monotonic({8: True, 12: False, 16: True}))
        self.assertFalse(non_monotonic({8: False, 12: True, 16: True}))

    def test_costs_stop_rule_and_crossover(self):
        direct = {"label": "direct_r32", "method": "direct", "t_reduce_s": 0.0122, "interp_us": 165.64, "feasible": True}
        lowdin = {"label": "lowdin_r16", "method": "lowdin", "t_reduce_s": 8.237, "interp_us": 77.24, "feasible": True}
        orig = {"label": "original", "method": "original", "t_reduce_s": 0.0, "interp_us": 972.66, "feasible": True}
        nl = {"label": "nl20", "method": "nonlinear_reopt", "t_reduce_s": 0.0, "t_own_build_s": 1179.64, "interp_us": 72.47, "feasible": True}
        # task-book numbers: crossover ~9.30e4 k-points, 10k -> 1.67 s vs 9.01 s
        self.assertAlmostEqual(crossover_queries(direct, lowdin) / 1e4, 9.30, places=1)
        self.assertAlmostEqual(incremental_cost_s(direct, 10_000), 1.67, places=2)
        self.assertAlmostEqual(incremental_cost_s(lowdin, 10_000), 9.01, places=2)
        c = [orig, direct, lowdin, nl]
        self.assertEqual(select_winner(c, 10_000, has_parent=True, t_parent_build=1140.2)["label"], "direct_r32")
        self.assertEqual(select_winner(c, 1_000_000, has_parent=True, t_parent_build=1140.2)["label"], "lowdin_r16")
        # from scratch the nonlinear model needs no parent but its own (longer) build
        self.assertGreater(scratch_cost_s(nl, 1_000_000, 1140.2), scratch_cost_s(lowdin, 1_000_000, 1140.2))
        # plain rule: 10k queries on direct (1.66 s) < 8 s predicted reduction -> stop
        self.assertTrue(stop_before(direct, 10_000, 8.0))
        self.assertFalse(stop_before(direct, 1_000_000, 8.0))
        # with an interpolation lower bound the rule also charges the reduced model's own queries
        self.assertTrue(stop_before(direct, 100_000, 15.0, interp_lower_bound_us=50.0))
        # nothing feasible -> keep the original
        self.assertEqual(select_winner([dict(orig, feasible=False), dict(direct, feasible=False)], 10, has_parent=True,
                                       t_parent_build=1.0)["label"], "original")


if __name__ == "__main__":
    unittest.main()
