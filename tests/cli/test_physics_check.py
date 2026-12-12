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

    def test_standalone_invocation_without_pythonpath(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            write_synthetic_2d_dirac_tb(out_dir)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

            # Direct python3 tools/physics_check.py without PYTHONPATH
            out_json = out_dir / "direct.json"
            proc_py = subprocess.run(
                ["python3", str(ROOT / "tools" / "physics_check.py"), str(out_dir), "--kgrid", "24", "--out", str(out_json)],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            res_py = json.loads(proc_py.stdout)
            self.assertTrue(out_json.is_file())
            self.assertEqual(res_py["electronic_phase"], "insulator_or_semiconductor")

            # ./autowannier check without PYTHONPATH
            proc_aw = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(out_dir), "--kgrid", "24"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            res_aw = json.loads(proc_aw.stdout)
            self.assertEqual(res_aw["electronic_phase"], "insulator_or_semiconductor")
            self.assertIn("summary_status", res_aw)

    def test_hr_dat_fallback_when_tb_dat_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            write_synthetic_2d_dirac_tb(out_dir)
            # Extract H(R) into wannier90_hr.dat + wannier90.win and remove wannier90_tb.dat
            tb_lines = (out_dir / "wannier90_tb.dat").read_text(encoding="utf-8").splitlines()
            a_rows = tb_lines[1:4]
            nw = int(tb_lines[4].strip())
            nr = int(tb_lines[5].strip())
            deg_line = tb_lines[6].strip()
            (out_dir / "wannier90_tb.dat").unlink()

            a = 2.50
            a1 = [a, 0.0, 0.0]
            a2 = [-0.5 * a, 0.5 * (3 ** 0.5) * a, 0.0]
            a3 = [0.0, 0.0, 20.0]
            t = -2.5
            delta = 1.0
            R_list = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
            H_blocks = {
                (0, 0, 0): [[delta, t], [t, -delta]],
                (1, 0, 0): [[0.0, t], [0.0, 0.0]],
                (-1, 0, 0): [[0.0, 0.0], [t, 0.0]],
                (0, 1, 0): [[0.0, t], [0.0, 0.0]],
                (0, -1, 0): [[0.0, 0.0], [t, 0.0]],
            }
            with open(out_dir / "wannier90_hr.dat", "w", encoding="utf-8") as f:
                f.write("synthetic hr fallback\n")
                f.write(f"{nw}\n{nr}\n{deg_line}\n")
                for R in R_list:
                    blk = H_blocks[R]
                    for n in range(nw):
                        for m in range(nw):
                            f.write(f" {R[0]} {R[1]} {R[2]} {m+1} {n+1} {blk[m][n]:.8f} 0.0\n")
            (out_dir / "wannier90.win").write_text(
                "begin unit_cell_cart\n" + "\n".join(a_rows) + "\nend unit_cell_cart\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(out_dir), "--kgrid", "24"],
                capture_output=True,
                text=True,
                check=True,
            )
            res = json.loads(proc.stdout)
            self.assertEqual(res["electronic_phase"], "insulator_or_semiconductor")
            self.assertEqual(res["position_operator_mode"], "missing")
            self.assertEqual(res["berry_2d"]["status"]["operator_quality"], "missing_operators")
            self.assertEqual(res["summary_status"]["operator_quality"], "missing_operators")
            self.assertIsNone(res["berry_2d"]["Omega_z_K_full_TB_A2"])

    def test_missing_fermi_energy_fatal_without_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            write_synthetic_2d_dirac_tb(out_dir)
            (out_dir / "report.json").unlink()

            proc_fail = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(out_dir), "--kgrid", "24"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_fail.returncode, 1)
            err = json.loads(proc_fail.stdout)
            self.assertEqual(err["status"], "failed")
            self.assertIn("fermi_energy_eV", err["reason"])

            proc_ok = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(out_dir), "--kgrid", "24", "--fermi-energy", "0.0"],
                capture_output=True,
                text=True,
                check=True,
            )
            res_ok = json.loads(proc_ok.stdout)
            self.assertEqual(res_ok["fermi_energy_eV"], 0.0)
            self.assertEqual(res_ok["electronic_phase"], "insulator_or_semiconductor")

    def test_strict_mode_exit_3_vs_default_exit_0(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) All-zero position block -> missing_operators -> default exit 0, --strict exit 3
            d_miss = Path(tmp) / "missing_pos"
            d_miss.mkdir()
            write_synthetic_2d_dirac_tb(d_miss)
            p_def = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(d_miss), "--kgrid", "24"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_def.returncode, 0)
            p_strict = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(d_miss), "--kgrid", "24", "--strict"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_strict.returncode, 3)

            # 2) Non-zero diagonal position block + non-decaying H(R) -> not_converged -> --strict exit 3
            d_nonconv = Path(tmp) / "nonconv_hr"
            d_nonconv.mkdir()
            a = 2.50
            R_list = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
            # Make edge hopping (1,0,0) larger than 0.1 * H(0)
            H_blocks = {
                (0, 0, 0): [[1.0, 0.0], [0.0, -1.0]],
                (1, 0, 0): [[0.2, 0.0], [0.0, -0.2]],
                (-1, 0, 0): [[0.2, 0.0], [0.0, -0.2]],
                (0, 1, 0): [[0.2, 0.0], [0.0, -0.2]],
                (0, -1, 0): [[0.2, 0.0], [0.0, -0.2]],
            }
            with open(d_nonconv / "wannier90_tb.dat", "w", encoding="utf-8") as f:
                f.write("non-decaying tb\n")
                f.write(f" {a:.6f} 0.0 0.0\n {-0.5*a:.6f} {0.5*3**0.5*a:.6f} 0.0\n 0.0 0.0 20.0\n")
                f.write(f"2\n{len(R_list)}\n" + " ".join(["1"] * len(R_list)) + "\n\n")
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
                            rx = (0.5 * a if (R == (0, 0, 0) and m == n == 1) else 0.0)
                            f.write(f" {m+1} {n+1} {rx:.8f} 0.0 0.0 0.0 0.0 0.0\n")
                    f.write("\n")
            (d_nonconv / "report.json").write_text(
                json.dumps({"fermi_energy_eV": 0.0, "spin_mode": "spinless"}), encoding="utf-8"
            )
            p_def2 = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(d_nonconv), "--kgrid", "24"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_def2.returncode, 0)
            res2 = json.loads(p_def2.stdout)
            self.assertEqual(res2["hr_realspace_decay"]["status"]["integration"], "not_converged")
            p_strict2 = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(d_nonconv), "--kgrid", "24", "--strict"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_strict2.returncode, 3)

    def test_missing_files_exit_4_and_invalid_cli_args_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_dir = Path(tmp) / "empty"
            empty_dir.mkdir()
            p4 = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(empty_dir)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p4.returncode, 4)

            p2 = subprocess.run(
                ["python3", str(ROOT / "tools" / "physics_check.py"), str(empty_dir), "--bogus-flag"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p2.returncode, 2)

            p2_noargs = subprocess.run(
                ["python3", str(ROOT / "tools" / "physics_check.py")],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p2_noargs.returncode, 2)

    def test_corrupted_non_hermitian_and_nonpositive_deg_exit_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) Non-Hermitian H(R)
            d_nh = Path(tmp) / "nonherm"
            d_nh.mkdir()
            write_synthetic_2d_dirac_tb(d_nh)
            txt = (d_nh / "wannier90_tb.dat").read_text(encoding="utf-8")
            # Break Hermiticity on (0,0,0) off-diagonal (1,2)
            txt_nh = txt.replace(" 1 2 -2.50000000 0.0", " 1 2 9.50000000 0.0", 1)
            (d_nh / "wannier90_tb.dat").write_text(txt_nh, encoding="utf-8")
            p_nh = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(d_nh)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_nh.returncode, 1)

            # 2) deg <= 0
            d_deg = Path(tmp) / "bad_deg"
            d_deg.mkdir()
            write_synthetic_2d_dirac_tb(d_deg)
            txt_deg = txt.replace("1 1 1 1 1", "1 0 1 1 1", 1)
            (d_deg / "wannier90_tb.dat").write_text(txt_deg, encoding="utf-8")
            p_deg = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(d_deg)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_deg.returncode, 1)

            # 3) Corrupted/truncated file
            d_cor = Path(tmp) / "corrupt"
            d_cor.mkdir()
            (d_cor / "wannier90_tb.dat").write_text("broken\n1.0 0.0 0.0\n", encoding="utf-8")
            (d_cor / "report.json").write_text(json.dumps({"fermi_energy_eV": 0.0}), encoding="utf-8")
            p_cor = subprocess.run(
                [str(ROOT / "autowannier"), "check", str(d_cor)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(p_cor.returncode, 1)


if __name__ == "__main__":
    unittest.main()
