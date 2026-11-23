"""Numerical checks of the path-only crossing exclusion statistic."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('plot_final', ROOT / 'tools/plot_final_validation.py')
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)


class PathCrossingTests(unittest.TestCase):
    def data(self):
        # Both lower and upper non-target PAO bands must enter the gap test.
        target = np.tile([0., 1.], (10, 1))
        lower = np.full((10, 1), -1.)
        upper = np.full((10, 1), 2.)
        lower[0] = -.049
        lower[1] = -.050  # The threshold is strict.
        upper[2] = 1.04
        error = np.full((10, 2), .001)
        error[0] = .1
        error[2] = .01
        return dict(pao_eV=target, final_eV=target+error,
                    pao_all_eV=np.concatenate([lower, target, upper], axis=1),
                    k_fractional=np.zeros((10, 3)), distance_inv_A=np.arange(10)), dict(
                        material='synthetic', target_offset=1, target_count=2)

    def test_whole_point_mask_and_known_rms(self):
        data, record = self.data()
        row, points, _ = plot.crossing_statistics(data, record)
        self.assertEqual(row['crossing_points'], 2)
        self.assertEqual([p['path_index'] for p in points if p['crossing']], [0, 2])
        self.assertEqual(row['top_error_points'], 1)
        self.assertEqual(row['top_error_crossing_fraction'], 1)
        self.assertEqual(row['top_error_enrichment'], 5)
        self.assertAlmostEqual(row['path_RMS_meV'], np.sqrt((100**2+10**2+8)/10))
        self.assertAlmostEqual(row['path_RMS_without_crossings_meV'], 1)
        self.assertEqual(row['retained_points'], 8)

    def test_no_non_target_bands_and_all_points_excluded(self):
        data, record = self.data()
        data['pao_all_eV'] = data['pao_eV']
        record['target_offset'] = 0
        row, points, _ = plot.crossing_statistics(data, record)
        self.assertEqual(row['crossing_points'], 0)
        self.assertEqual(row['path_RMS_meV'], row['path_RMS_without_crossings_meV'])
        self.assertIsNone(row['top_error_enrichment'])
        self.assertIsNone(points[0]['nearest_target_nontarget_gap_meV'])
        data, record = self.data()
        row, _, _ = plot.crossing_statistics(data, record, threshold_meV=2000)
        self.assertEqual(row['retained_points'], 0)
        self.assertIsNone(row['path_RMS_without_crossings_meV'])


if __name__ == '__main__':
    unittest.main()
