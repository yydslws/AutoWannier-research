#!/usr/bin/env python3
"""Task 06 decision rules, shaped on the Cu4Ni NB/NW history (internal selection metrics)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from capacity_decision import Trial, decide, next_nb  # noqa: E402

CU4 = dict(n_ao=7424, nf_max=33, nfz_max=72)


class TestCapacityDecision(unittest.TestCase):
    def test_r1_outer_not_bracketed(self):
        h = [Trial(128, 102, (4, 4, 4), "split", 8.7, 0, 10)]
        d = decide(h, outer_brackets=False, **CU4)
        self.assertEqual((d["action"], d["nb"], d["nw"]), ("raise_nb", 205, 102))

    def test_r2_floor(self):
        d = decide([Trial(256, 64, (4, 4, 4), "split", 30, 0, 9)], **CU4)
        self.assertEqual(d["action"], "raise_nw_floor")
        self.assertGreaterEqual(d["nw"], 73)

    def test_cu4_history(self):
        t128 = Trial(256, 128, (4, 4, 4), "split", 8.73, 0, 3)
        t160 = Trial(256, 160, (4, 4, 4), "split", 5.75, 0, 3)
        t192 = Trial(256, 192, (4, 4, 4), "split", 5.79, 0, 2)
        self.assertEqual(decide([t128], **CU4)["action"], "raise_nw")            # first step
        d = decide([t128, t160], **CU4)                                           # 128->160 helped
        self.assertEqual((d["action"], d["nw"]), ("raise_nw", 200))
        d = decide([t128, t160, t192], **CU4)                                     # 160->192 no gain
        self.assertEqual((d["action"], d["nw"]), ("probe_smaller_nw", 176))
        d = decide([t128, t160, t192], probed_back=True, **CU4)
        self.assertEqual(d["action"], "refine_kmesh")
        self.assertEqual(d["kmesh"], [5, 5, 5])

    def test_r5_tradeoff(self):
        a = Trial(256, 168, (4, 4, 4), "split", 17.7, 0, 30)
        b = Trial(256, 168, (4, 4, 4), "joint", 9.9, 60, 0)
        self.assertEqual(decide([a, b], n_ao=6487, nf_max=73, nfz_max=96)["action"], "change_strategy")

    def test_accept_and_probe(self):
        a = Trial(256, 128, (4, 4, 4), "split", 9.0, 0, 3)
        b = Trial(256, 160, (4, 4, 4), "split", 3.0, 0, 0)
        self.assertEqual(decide([a, b], **CU4)["action"], "probe_smaller_nw")
        self.assertEqual(decide([a, b], probed_back=True, **CU4)["action"], "accept")
        self.assertIsNone(next_nb(384, 7424))


if __name__ == "__main__":
    unittest.main()
