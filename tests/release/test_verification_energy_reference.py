import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
spec = importlib.util.spec_from_file_location('verification_evaluator', ROOT / 'tools/verify/evaluate.py')
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
from evaluation import eta


class EnergyReferenceTests(unittest.TestCase):
    def test_window_reference_and_chemical_potential_are_distinct(self):
        class Reference:
            ef = 0.
            spinful = False

            def bands(self, ks):
                return np.tile(np.r_[np.full(12, -20.), -1., 1.], (len(ks), 1))

        class Model:
            def bands(self, ks):
                return np.tile([-1., 1.1], (len(ks), 1))

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            report = dict(MLWF_projected_gradient_inf=1e-8,
                          disentangle=dict(projector_residual=1e-8),
                          windows=dict(energy_reference_eV=-2.))
            (out / 'disentangle-report.json').write_text(json.dumps(report))
            extrema = [{'energy_eV': -1.}, {'energy_eV': 1.}]
            with patch.object(evaluator, 'AO', return_value=Reference()), \
                 patch.object(evaluator, 'Model', return_value=Model()), \
                 patch.object(evaluator, 'extrema', return_value=extrema):
                result = evaluator.evaluate(out, out, 12, 2, [[0., 0., 0.]])
            self.assertEqual(result['eta2_cut_eV'], 0.)
            self.assertAlmostEqual(result['test_eta2_meV'], eta(np.array([[-1., 1.]]), np.array([[-1., 1.1]]), 0.))
            self.assertGreater(result['test_eta2_at_physical_Ef_meV'], 100 * result['test_eta2_meV'])


if __name__ == '__main__':
    unittest.main()
