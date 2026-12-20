import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from edge_match import decompose_edge  # noqa: E402


class TestEdgeMatch(unittest.TestCase):
    def test_true_missing_kept(self):
        # task-book example: window +-0.2, AO -0.19, 0, 0.10; model -0.19, 0 -> +0.10 is a true missing level
        d = decompose_edge([-0.19, 0.0, 0.10], [-0.19, 0.0], -0.2, 0.2, ef=0.0)
        self.assertEqual((d["miss"], d["spur"], d["cross_lo"], d["cross_hi"]), (1, 0, 0, 0))
        self.assertAlmostEqual(float(np.abs(d["errs"]).max()), 0.0)

    def test_cu4_edge_slip_is_a_crossing_not_a_287_meV_error(self):
        # Cu4 k=(0.012,0.812,0.196), energies rel. E_F, window +-0.25: AO -0.256 sits outside, the
        # model puts it at -0.249 inside; at the top one model level escapes just above the edge
        ao = [-0.256, -0.236, -0.218, -0.2, 0.104, 0.125, 0.135, 0.157, 0.167, 0.194, 0.197, 0.227, 0.246]
        w = [-0.249, -0.232, -0.219, -0.186, 0.103, 0.12, 0.127, 0.141, 0.168, 0.19, 0.2, 0.229, 0.253]
        d = decompose_edge(ao, w, -0.25, 0.25, ef=0.0)
        self.assertEqual((d["miss"], d["spur"]), (0, 0))
        self.assertEqual((d["cross_lo"], d["cross_hi"]), (1, 1))
        self.assertLess(float(np.abs(d["errs"]).max()), 20.0)
        self.assertEqual((d["strict_sp"], d["strict_ms"]), (0, 0))

    def test_ghost_in_window_is_spurious(self):
        d = decompose_edge([-0.1, 0.1], [-0.1, 0.0, 0.1], -0.2, 0.2, ef=0.0)
        self.assertEqual((d["miss"], d["spur"], d["loc_spur"]), (0, 1, 1))

    def test_far_pair_is_suspect_not_error(self):
        d = decompose_edge([-0.1, 0.05], [-0.1, 0.15], -0.2, 0.2, ef=0.0, max_in=0.05)
        self.assertEqual((d["miss"], d["spur"], d["suspect"]), (1, 1, 1))
        d30 = decompose_edge([-0.1, 0.05], [-0.1, 0.075], -0.2, 0.2, ef=0.0, max_in=0.03)
        self.assertEqual(d30["suspect"], 0)

    def test_no_outside_ao_gives_strict_result(self):
        d = decompose_edge([-0.1], [-0.1, -0.195], -0.2, 0.2, ef=0.0, ao_outside_known=False)
        self.assertEqual((d["spur"], d["cross_lo"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
