import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from metal_select import decompose_k, select  # noqa: E402


class TestDecompose(unittest.TestCase):
    W = (-0.2, 0.2)

    def test_swap_hidden_from_counts_but_not_from_max(self):
        # task-book example: AO -0.150, -0.002, 0.150; Wannier -0.150, 0.120, 0.150
        d = decompose_k([-0.15, -0.002, 0.15], [-0.15, 0.12, 0.15], *self.W)
        self.assertEqual((d["sp"], d["ms"]), (0, 0))
        self.assertAlmostEqual(float(abs(d["errs"]).max()), 122.0, places=6)
        self.assertEqual(d["large"], 1)

    def test_lost_state_counts_but_rms_zero(self):
        d = decompose_k([-0.15, -0.002, 0.15], [-0.15, 0.15], *self.W)
        self.assertEqual((d["sp"], d["ms"]), (0, 1))
        self.assertEqual(float(abs(d["errs"]).max()), 0.0)
        self.assertEqual(d["ms_core"], 1)

    def test_edge_sides(self):
        # AO level 0.19 inside the upper edge; Wannier put it at 0.21 just outside -> upper-edge missing
        d = decompose_k([-0.1, 0.19], [-0.1, 0.21], *self.W)
        self.assertEqual((d["ms"], d["ms_hi"], d["ms_lo"], d["ms_core"]), (1, 1, 0, 0))
        # Wannier level -0.19 inside, AO level -0.21 just outside -> lower-edge spurious
        d = decompose_k([-0.21, 0.0], [-0.19, 0.0], *self.W)
        self.assertEqual((d["sp"], d["sp_lo"], d["sp_core"]), (1, 1, 0))

    def test_edge_not_subtracted_without_outside_ao(self):
        d = decompose_k([0.0], [-0.19, 0.0], *self.W, ao_outside_known=False)
        self.assertEqual((d["sp"], d["sp_lo"], d["sp_core"]), (1, 0, 1))


class TestSelect(unittest.TestCase):
    def c(self, label, rms, mx, loc, core, p95=1.0, edge=0):
        return {"label": label, "rms_meV": rms, "max_meV": mx, "p95_meV": p95, "edge": edge,
                "core_defects": core, "local": {"defects": loc}}

    def test_low_rms_many_ghosts_does_not_win_alone(self):
        cands = [self.c("split", 7.1, 30, 4, 60), self.c("joint", 4.2, 25, 40, 135), self.c("v6", 5.3, 31, 10, 72)]
        r = select(cands, tol_meV=1.0)
        self.assertEqual(r["decision"], "trade_off")
        self.assertEqual(r["low_error"], "joint")
        self.assertEqual(r["low_defect"], "split")

    def test_max_error_blocks_same_counts(self):
        cands = [self.c("nw144", 24.0, 287, 0, 3), self.c("nw152", 8.1, 27, 0, 3)]
        r = select(cands, tol_meV=10.0)
        self.assertEqual(r["pareto"], ["nw152"])
        self.assertEqual(r["winner"], "nw152")


if __name__ == "__main__":
    unittest.main()
