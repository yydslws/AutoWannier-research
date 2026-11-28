import unittest
from workflow.targets import orbital_indices
from workflow.selection import frozen_indices_soc

class TestSocParityAndPairing(unittest.TestCase):
    def test_frozen_indices_soc_1_2_and_2_1_parity_loop(self):
        # Shared input with Julia tests/release/soc_scdm.jl:
        # [1, 2] group sizes inside [-6.0, 0.0] -> total 3 (odd) -> while-loop drops [2] then [1] -> []
        e_12 = [-5.0, -3.0, -2.999, 2.0, 2.001]
        kept_12 = frozen_indices_soc(e_12, -6.0, 0.0, tol=0.005)
        self.assertEqual(kept_12, [])
        self.assertEqual(len(kept_12) % 2, 0)

        # [2, 1] group sizes inside [-6.0, 0.0] -> drops [1] -> keeps [0, 1] (0-based == Julia [1, 2])
        e_21 = [-5.0, -4.999, -2.0, 2.0, 2.001]
        kept_21 = frozen_indices_soc(e_21, -6.0, 0.0, tol=0.005)
        self.assertEqual(kept_21, [0, 1])
        self.assertEqual(len(kept_21) % 2, 0)

        # Cross-boundary multiplet [-0.001, +0.001] must NOT be split
        e_cross = [-5.0, -4.999, -0.001, 0.001, 2.0]
        kept_cross = frozen_indices_soc(e_cross, -6.0, 0.0, tol=0.005)
        self.assertEqual(kept_cross, [0, 1])

    def test_soc_heterogeneous_multiatom_orbital_pairing(self):
        # Atom 0 (Bi): s, p (4 spatial -> 8 spinors: [0..3 up, 4..7 down])
        # Atom 1 (Se): s, p, d (9 spatial -> 18 spinors: [8..16 up, 17..25 down])
        types = [[0, 1], [0, 1, 2]]
        elements = [83, 34]
        idx = orbital_indices("Bi:p,Se:d", elements, types, spinful=True)
        self.assertEqual(len(idx), 16)
        self.assertEqual(len(idx) % 2, 0)
        self.assertEqual(set(idx[:6]), {1, 2, 3, 5, 6, 7})
        self.assertEqual(set(idx[6:]), {12, 13, 14, 15, 16, 21, 22, 23, 24, 25})

if __name__ == "__main__":
    unittest.main()
