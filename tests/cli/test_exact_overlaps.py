"""Unit tests for tools/exact_overlaps.py helpers (orbital order, OpenMX species parsing, angular norms)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import exact_overlaps as ex


class ExactOverlapHelpers(unittest.TestCase):
    def test_openmx_to_wiki_matches_deeph_dock(self):
        self.assertEqual(list(ex.openmx_to_wiki(0)), [0])
        self.assertEqual(list(ex.openmx_to_wiki(1)), [1, 2, 0])
        self.assertEqual(list(ex.openmx_to_wiki(2)), [2, 4, 0, 3, 1])
        self.assertEqual(list(ex.openmx_to_wiki(3)), [6, 4, 2, 0, 1, 3, 5])

    def test_species_pao_parses_definition_block(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "openmx.dat"
            p.write_text("DATA.PATH /opt/DFT_DATA19\n<Definition.of.Atomic.Species\n Sc Sc9.0-s3p2d1 Sc_PBE19\n"
                         " Cu Cu6.0H-s3p2d1 Cu_PBE19H\nDefinition.of.Atomic.Species>\n")
            t = ex.species_pao(p)
            self.assertEqual(t["Sc"], Path("/opt/DFT_DATA19/PAO/Sc9.0.pao"))
            self.assertEqual(t["Cu"], Path("/opt/DFT_DATA19/PAO/Cu6.0H.pao"))

    def test_real_harmonics_are_orthonormal(self):
        rng = np.random.default_rng(0)
        v = rng.normal(size=(200000, 3)); v /= np.linalg.norm(v, axis=1)[:, None]
        for l in range(4):
            Y = ex.angular(l, *v.T)
            gram = 4 * np.pi * (Y.T @ Y) / len(v)
            self.assertLess(np.abs(gram - np.eye(2 * l + 1)).max(), 0.03, f"l={l}")


if __name__ == "__main__":
    unittest.main()
