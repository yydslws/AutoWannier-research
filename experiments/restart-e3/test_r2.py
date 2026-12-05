"""Acceptance tests for R2: grid disjointness, analytical derivatives, band reselection, and guard benchmark."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from r2_core import TAU_SC, adj, assert_grids_disjoint, check_kpoints, dev_kpoints, semicore_eigs, semicore_guard, val_kpoints
from r2_fit import active_guard_check, active_semicore_check, assign_bands, optimize


class R2Test(unittest.TestCase):
    def test_grids_pairwise_disjoint_and_sizes(self):
        k_dev = dev_kpoints(24)
        k_chk = check_kpoints(48, 24)
        k_val = val_kpoints()
        self.assertEqual(len(k_dev), 576)
        self.assertEqual(len(k_chk), 1728)
        self.assertEqual(len(k_val), 512)
        info = assert_grids_disjoint(k_dev, k_chk, k_val)
        self.assertGreater(info["dev_check"], 1e-6)
        self.assertGreater(info["dev_val"], 0.0)
        self.assertGreater(info["check_val"], 0.0)
        dev_set = {(round(float(x), 8), round(float(y), 8)) for x, y in k_dev[:, :2]}
        for pt in [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5), (round(1 / 3, 8), round(1 / 3, 8))]:
            self.assertIn(pt, dev_set)

    def test_active_guard_and_semicore_derivatives(self):
        self.assertLess(active_guard_check(), 1e-6)
        self.assertLess(active_semicore_check(), 1e-6)

    def test_periodic_check_preserves_trajectory_until_change(self):
        from scipy.optimize import rosen, rosen_der
        initial = np.array([[0, 1]])
        x0 = np.array([-1.2, 1.0])

        def run(interval, swap=False):
            trace = []
            def objective(x, fixed):
                trace.append(x.copy())
                return rosen(x), rosen_der(x)
            def select(x, fixed):
                return np.array([[1, 0]]) if swap else fixed
            with tempfile.TemporaryDirectory() as tmp:
                result = optimize(x0, initial, rosen(x0), objective, select, Path(tmp), interval)
            return trace, result

        baseline, _ = run(0)
        periodic, stable = run(3)
        np.testing.assert_array_equal(baseline, periodic)
        self.assertEqual(stable[3][0]["step"], 3)
        _, changed = run(3, True)
        self.assertEqual(changed[3][0], dict(step=3, changed_pairs=2, changed_k=1))
        self.assertTrue(changed[-1].success)
        np.testing.assert_allclose(changed[0], [1.0, 1.0], atol=1e-5)

    def test_early_convergence_restarts_after_band_change(self):
        overlaps = np.array([[[0.49, 0.51], [0.51, 0.49]], [[0.40, 0.60], [0.60, 0.40]]])
        initial = np.array([[0, 1], [0, 1]])
        expected = np.array([[0, 1], [1, 0]])

        def select(x, fixed):
            return assign_bands(overlaps.copy(), fixed)

        def objective(x, fixed):
            target = 1.0 + fixed[1, 0]
            delta = x - target
            return delta @ delta, 2.0 * delta

        x = np.array([0.0])
        with tempfile.TemporaryDirectory() as tmp:
            x, fixed, _, changes, _, steps, result = optimize(
                x, initial, objective(x, initial)[0], objective, select, Path(tmp), interval=0
            )
            with np.load(Path(tmp) / "checkpoint.npz") as checkpoint:
                np.testing.assert_array_equal(checkpoint["fixed"], expected)
                np.testing.assert_allclose(checkpoint["x"], [1.0])
        np.testing.assert_allclose(x, [2.0])
        np.testing.assert_array_equal(fixed, expected)
        self.assertEqual([c["changed_pairs"] for c in changes], [2, 0])
        self.assertTrue(result.success)
        self.assertLess(changes[0]["step"], steps)
        self.assertLess(steps, 15000)

    def test_semicore_lmax_supercell_invariant(self):
        rng = np.random.default_rng(123)
        nk, nao, nw, off = 5, 12, 5, 3
        for scale_sc, expect_zero in [(0.15, True), (0.9, False)]:
            b = rng.normal(size=(nk, nao, nw)) + 1j * rng.normal(size=(nk, nao, nw))
            b[:, :off, :] *= scale_sc
            chol = np.linalg.cholesky(adj(b) @ b)
            inv = adj(np.linalg.inv(chol))
            q1 = b @ inv
            e1, _ = semicore_eigs(q1, off)
            lmax1 = e1[:, -1]
            frob1 = e1.sum(axis=1)

            q2 = np.zeros((nk, 2 * nao, 2 * nw), dtype=complex)
            q2[:, :off, :nw] = q1[:, :off, :]
            q2[:, off:2 * off, nw:] = q1[:, :off, :]
            q2[:, 2 * off:2 * off + (nao - off), :nw] = q1[:, off:, :]
            q2[:, 2 * off + (nao - off):, nw:] = q1[:, off:, :]
            u_sc, _ = np.linalg.qr(rng.normal(size=(2 * off, 2 * off)) + 1j * rng.normal(size=(2 * off, 2 * off)))
            u_w, _ = np.linalg.qr(rng.normal(size=(2 * nw, 2 * nw)) + 1j * rng.normal(size=(2 * nw, 2 * nw)))
            q2[:, :2 * off, :] = u_sc[None] @ q2[:, :2 * off, :]
            q2 = q2 @ u_w[None]
            inv2 = np.broadcast_to(np.eye(2 * nw, dtype=complex), (nk, 2 * nw, 2 * nw)).copy()

            e2, _ = semicore_eigs(q2, 2 * off)
            lmax2 = e2[:, -1]
            frob2 = e2.sum(axis=1)
            np.testing.assert_allclose(lmax2, lmax1, atol=1e-12)
            np.testing.assert_allclose(frob2, 2.0 * frob1, atol=1e-12)

            v1, g1 = semicore_guard(q1, inv, off, lam_sc=10.0, tau_sc=TAU_SC)
            v2, g2 = semicore_guard(q2, inv2, 2 * off, lam_sc=10.0, tau_sc=TAU_SC)
            if expect_zero:
                self.assertTrue(np.all(lmax1 < TAU_SC))
                self.assertEqual(v1, 0.0)
                self.assertIsNone(g1)
                self.assertEqual(v2, 0.0)
                self.assertIsNone(g2)
            else:
                self.assertTrue(np.all(lmax1 > TAU_SC))
                self.assertGreater(v1, 0.0)
                self.assertAlmostEqual(v2, 2.0 * v1, places=10)

    def test_abnormal_termination_keeps_last_feasible_iterate(self):
        from scipy.optimize import rosen, rosen_der
        initial = np.array([[0, 1]])
        x0 = np.array([-1.2, 1.0])

        # Case 1: Genuine L-BFGS-B ABNORMAL line-search failure after making real progress
        calls = {"n": 0}
        def obj_abnormal(x, fixed):
            calls["n"] += 1
            val = float(rosen(x))
            grad = rosen_der(x)
            # After initial accepted progress, poison gradient direction to force L-BFGS-B line search ABNORMAL
            if calls["n"] > 6:
                return val, -grad
            return val, grad

        def select_noop(x, fixed):
            return fixed

        with tempfile.TemporaryDirectory() as tmp:
            x_out, fixed_out, hist, _, _, steps_out, res = optimize(
                x0, initial, float(rosen(x0)), obj_abnormal, select_noop, Path(tmp), interval=0
            )
            self.assertEqual(res.fit_status, "abnormal_kept")
            self.assertFalse(res.success)
            self.assertIn("ABNORMAL", str(res.message).upper())
            self.assertGreater(steps_out, 0)
            self.assertTrue(np.all(np.isfinite(x_out)))
            self.assertTrue(np.all(np.isfinite(res.jac)))
            self.assertLess(float(rosen(x_out)), float(rosen(x0)))
            self.assertTrue((Path(tmp) / "checkpoint.npz").exists())

        # Case 2: Abnormal exit where final iterate violates is_feasible -> falls back to last feasible iterate
        calls2 = {"n": 0}
        def obj_infeasible_end(x, fixed):
            calls2["n"] += 1
            val = float(rosen(x))
            grad = rosen_der(x)
            if calls2["n"] > 6:
                return val, -grad
            return val, grad

        with tempfile.TemporaryDirectory() as tmp:
            # Reject iterates close to the abnormal endpoint so recovery must walk back to an earlier feasible iterate
            x_out2, _, _, _, _, steps_out2, res2 = optimize(
                x0,
                initial,
                float(rosen(x0)),
                obj_infeasible_end,
                select_noop,
                Path(tmp),
                interval=0,
                is_feasible=lambda cand: bool(float(rosen(cand)) > float(rosen(x_out)) + 1e-6),
            )
            self.assertEqual(res2.fit_status, "abnormal_kept")
            self.assertGreater(float(rosen(x_out2)), float(rosen(x_out)) + 1e-6)
            self.assertLess(steps_out2, steps_out)
            self.assertTrue(np.all(np.isfinite(res2.jac)))

        # Case 3: Numerical ValueError raised during line search -> recovers last feasible iterate
        calls3 = {"n": 0}
        def obj_raises(x, fixed):
            calls3["n"] += 1
            if calls3["n"] == 6:
                raise ValueError("Singular projected basis")
            return float(rosen(x)), rosen_der(x)

        with tempfile.TemporaryDirectory() as tmp:
            x_out3, _, _, _, _, steps_out3, res3 = optimize(
                x0, initial, float(rosen(x0)), obj_raises, select_noop, Path(tmp), interval=0
            )
            self.assertEqual(res3.fit_status, "abnormal_kept")
            self.assertIn("ABNORMAL_EXCEPTION", str(res3.message))
            self.assertGreater(steps_out3, 0)
            self.assertTrue(np.all(np.isfinite(x_out3)))
            self.assertTrue(np.all(np.isfinite(res3.jac)))


if __name__ == "__main__":
    unittest.main()
