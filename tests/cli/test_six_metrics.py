import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCORER = Path(__file__).resolve().parents[2] / "workflow/fewband_score.py"


def score(target, energies, **opts):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ref = dict(points=[[0, 0, 0]], ref=[target], ef=0, hw=2,
                   evaluation_set="holdout")
        ref["evaluation_set"] = opts.pop("evaluation_set", "holdout")
        ref["evaluation"] = opts
        (root / "reference.json").write_text(json.dumps(ref))
        n = len(energies)
        with (root / "wannier90_hr.dat").open("w") as stream:
            stream.write(f"fixture\n{n}\n1\n1\n")
            for i in range(n):
                for j in range(n):
                    stream.write(f"0 0 0 {i+1} {j+1} {energies[i] if i == j else 0} 0\n")
        subprocess.run([sys.executable, SCORER, root], check=True)
        return json.loads((root / "metrics.json").read_text())


class Metrics(unittest.TestCase):
    def test_weight_and_units(self):
        m = score([0, 1], [.001, 1.003], energy_weights=[[-.1, .1, 3]])
        self.assertAlmostEqual(m["holdout_rmse"], math.sqrt(5))
        self.assertAlmostEqual(m["weighted_rmse"], math.sqrt(3))
        self.assertAlmostEqual(m["max_error"], 3)

    def test_duplicate_and_missing(self):
        m = score([0, 1], [.001, .002], max_match_delta_meV=10)
        self.assertEqual((m["spurious_count"], m["missing_count"]), (1, 1))
        self.assertGreater(m["holdout_rmse"], 700)
        self.assertEqual(m["coverage"], .5)
        self.assertAlmostEqual(m["matched_rms"], 1)
        self.assertIsNone(m["target_rms_meV"])

    def test_degenerate_and_selection(self):
        m = score([0, 0], [0, 0, .01], evaluation_set="selection")
        self.assertEqual(m["matched_targets"], 2)
        self.assertEqual(m["spurious_count"], 1)
        self.assertEqual(m["missing_count"], 0)
        self.assertIsNone(m["holdout_rmse"])
        self.assertEqual(m["weighted_rmse"], m["target_rms_meV"])

    def test_maximum_cardinality(self):
        m = score([0, .005], [.004, .009], max_match_delta_meV=5)
        self.assertEqual(m["matched_targets"], 2)
        self.assertEqual(m["spurious_count"], 0)

    def test_gaussian_and_eta_cbm(self):
        m = score([0, 1], [.001, 1.003], weighting="gaussian", sigma_eV=.5,
                  eta_reference="cbm", cbm_eV=1., nu_eV=0., tau_eV=.1)
        w = math.exp(-2)
        self.assertAlmostEqual(m["weighted_rmse"], math.sqrt((1 + 9*w)/(1 + w)))
        def fd(e):
            return 1 / (1 + math.exp((e - 1) / .1))
        a = math.sqrt(fd(0) * fd(.001))
        b = math.sqrt(fd(1) * fd(1.003))
        self.assertAlmostEqual(m["eta2_meV"], math.sqrt((a + 9*b)/(a + b)))

    def test_sweep_never_changes_primary(self):
        m = score([0, 1], [.01, 1.15], sensitivity_meV=[50, 100, 200])
        self.assertEqual(m["coverage"], 1)
        self.assertGreater(m["raw_rmse"], 100)
        self.assertEqual([row["coverage"] for row in m["match_sensitivity"].values()],
                         [.5, .5, 1])
        self.assertEqual(m["nu_eV"], 2.)
        self.assertEqual(m["tau_eV"], .1)

    def test_squared_cost_breaks_absolute_tie(self):
        m = score([0, .01], [.02, .03], max_match_delta_meV=100)
        self.assertAlmostEqual(m["max_matched_error"], 20)

    def test_insufficient_states(self):
        m = score([0, .01], [.001])
        self.assertIsNone(m["raw_rmse"])
        self.assertEqual(m["missing_ratio"], .5)
        self.assertEqual(m["unmatched_wannier_ratio"], 0)

    def test_threshold_boundary_and_unmatched_outside_window(self):
        m = score([1.0], [1.1, 3.0], max_match_delta_meV=100)
        self.assertEqual(m["coverage"], 1.)
        self.assertEqual(m["unmatched_wannier_ratio"], .5)
        self.assertEqual(m["spurious_count"], 0)
        self.assertEqual(m["spurious_ratio"], 0)
