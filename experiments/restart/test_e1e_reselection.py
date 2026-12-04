import tempfile
import unittest
from pathlib import Path

import numpy as np

from e1e_fit import assign_bands, optimize


class ReselectionTest(unittest.TestCase):
    def test_periodic_check_preserves_trajectory_until_change(self):
        from scipy.optimize import rosen, rosen_der
        initial = np.array([[0, 1]])
        x0 = np.array([-1.2, 1.])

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
        self.assertEqual(stable[3][0]['step'], 3)
        _, changed = run(3, True)
        self.assertEqual(changed[3][0], dict(step=3, changed_pairs=2, changed_k=1))
        self.assertTrue(changed[-1].success)
        np.testing.assert_allclose(changed[0], [1., 1.], atol=1e-5)

    def test_early_convergence_restarts_after_band_change(self):
        # At the first k point the gain is below 0.05, at the second above.
        overlaps = np.array([[[.49, .51], [.51, .49]],
                             [[.40, .60], [.60, .40]]])
        initial = np.array([[0, 1], [0, 1]])
        expected = np.array([[0, 1], [1, 0]])

        def select(x, fixed):
            return assign_bands(overlaps.copy(), fixed)

        def objective(x, fixed):
            target = 1. + fixed[1, 0]
            delta = x - target
            return delta @ delta, 2 * delta

        x = np.array([0.])
        with tempfile.TemporaryDirectory() as tmp:
            x, fixed, _, changes, steps, result = optimize(
                x, initial, objective(x, initial)[0], objective, select, Path(tmp))
            with np.load(Path(tmp)/'checkpoint.npz') as checkpoint:
                np.testing.assert_array_equal(checkpoint['fixed'], expected)
                np.testing.assert_allclose(checkpoint['x'], [1.])
        np.testing.assert_allclose(x, [2.])
        np.testing.assert_array_equal(fixed, expected)
        self.assertEqual([c['changed_pairs'] for c in changes], [2, 0])
        self.assertTrue(result.success)
        self.assertLess(changes[0]['step'], steps)
        self.assertLess(steps, 15000)


if __name__ == '__main__':
    unittest.main()
