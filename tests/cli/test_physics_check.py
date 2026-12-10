import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write_synthetic_2d_dirac_tb(out_dir: Path):
    """Write a minimal gapped 2D honeycomb (hBN-like) tight-binding wannier90_tb.dat + report.json."""
    a = 2.50
    a1 = [a, 0.0, 0.0]
    a2 = [-0.5 * a, 0.5 * (3 ** 0.5) * a, 0.0]
    a3 = [0.0, 0.0, 20.0]
    t = -2.5
    delta = 1.0  # gap = 2 * delta = 2.0 eV at K/K'
    # R vectors: (0,0,0), (1,0,0), (-1,0,0), (0,1,0), (0,-1,0)
    R_list = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    H_blocks = {
        (0, 0, 0): [[delta, t], [t, -delta]],
        (1, 0, 0): [[0.0, t], [0.0, 0.0]],
        (-1, 0, 0): [[0.0, 0.0], [t, 0.0]],
        (0, 1, 0): [[0.0, t], [0.0, 0.0]],
        (0, -1, 0): [[0.0, 0.0], [t, 0.0]],
    }
    tb_path = out_dir / "wannier90_tb.dat"
    with open(tb_path, "w") as f:
        f.write("synthetic gapped honeycomb\n")
        for v in (a1, a2, a3):
            f.write(f" {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        f.write("2\n")
        f.write(f"{len(R_list)}\n")
        f.write(" ".join(["1"] * len(R_list)) + "\n\n")
        for R in R_list:
            f.write(f" {R[0]} {R[1]} {R[2]}\n")
            blk = H_blocks[R]
            for m in range(2):
                for n in range(2):
                    f.write(f" {m+1} {n+1} {blk[m][n]:.8f} 0.0\n")
            f.write("\n")
        for R in R_list:
            f.write(f" {R[0]} {R[1]} {R[2]}\n")
            for m in range(2):
                for n in range(2):
                    f.write(f" {m+1} {n+1} 0.0 0.0 0.0 0.0 0.0 0.0\n")
            f.write("\n")
    with open(out_dir / "report.json", "w") as f:
        json.dump({"fermi_energy_eV": 0.0, "kmesh": [6, 6, 1], "spin_mode": "spinless"}, f)


class PhysicsCheckTests(unittest.TestCase):
    def test_autowannier_check_cli_gapped_honeycomb(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            write_synthetic_2d_dirac_tb(out_dir)
            proc = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(out_dir), "--kgrid", "30"],
                capture_output=True, text=True, check=True,
            )
            res = json.loads(proc.stdout)
            self.assertEqual(res["electronic_phase"], "insulator_or_semiconductor")
            self.assertAlmostEqual(res["semiconductor"]["gap_eV"], 2.0, places=2)
            self.assertTrue(res["semiconductor"]["direct"])
            self.assertAlmostEqual(res["berry_2d"]["total_Chern"], 0.0, places=4)
            self.assertLess(res["berry_2d"]["TRS_antisymmetry_err_A2"], 1e-9)
            self.assertGreater(abs(res["berry_2d"]["Omega_z_K_dH_only_A2"]), 1.0)
            self.assertTrue((out_dir / "physics_check.json").is_file())


if __name__ == "__main__":
    unittest.main()
