"""CI regression lock for the frozen 38-system zero-parameter `--target auto` benchmark suite."""
from __future__ import annotations

import csv
import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = ROOT / "tests" / "data" / "blind_38_manifest.json"
RESULTS_CSV = ROOT / "docs" / "data" / "results.csv"
RUNNER_PATH = ROOT / "tools" / "run_blind_38_regression.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_blind_38_regression", RUNNER_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class ZeroParamBlind38RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        with RESULTS_CSV.open(encoding="utf-8") as _f:
            cls.csv_rows = list(csv.DictReader(_f))
        cls.runner = _load_runner()

    def test_manifest_freezes_all_38_results_csv_systems_1_to_1(self):
        self.assertEqual(self.manifest["system_count"], 38)
        self.assertEqual(len(self.manifest["systems"]), 38)
        self.assertEqual(len(self.csv_rows), 38)

        m_names = [e["system"] for e in self.manifest["systems"]]
        c_names = [r["system"] for r in self.csv_rows]
        self.assertEqual(m_names, c_names, "Frozen 38 manifest must match docs/data/results.csv 1-to-1")

        for entry, row in zip(self.manifest["systems"], self.csv_rows):
            self.assertEqual(entry["n_atoms"], int(row["n_atoms"]), entry["system"])
            self.assertEqual(entry["ao_dim"], int(row["ao_dim"]), entry["system"])
            self.assertTrue(entry["deeph_dir"], f"Missing deeph_dir for {entry['system']}")

    def test_all_38_commands_use_identical_zero_param_target_auto_flags(self):
        flag_signatures = set()
        for entry in self.manifest["systems"]:
            out_dir = Path("/tmp/blind38") / entry["system"]
            cmd = self.runner.build_blind_command(entry, out_dir)
            self.runner.validate_command_zero_param(cmd)
            # Strip executable, project, script, deeph_dir, out_dir -> remaining flags must be identical across all 38!
            flags_only = tuple(cmd[5:])
            flag_signatures.add(flags_only)

        self.assertEqual(
            len(flag_signatures),
            1,
            f"All 38 blind regression commands MUST share one identical flag set; got {len(flag_signatures)}",
        )

    def test_validator_rejects_any_manual_per_system_override(self):
        entry = self.manifest["systems"][0]
        base = self.runner.build_blind_command(entry, "/tmp/blind38/test")
        # Must reject manual --target window:... or count:...
        bad_target = list(base)
        bad_target[bad_target.index("--target") + 1] = "window:-0.5:0.5"
        with self.assertRaises(ValueError):
            self.runner.validate_command_zero_param(bad_target)

        # Must reject every forbidden tuning flag
        for flag in self.runner.FORBIDDEN_FLAGS:
            with self.assertRaises(ValueError, msg=f"Should reject {flag}"):
                self.runner.validate_command_zero_param(base + [flag, "16"])

    def test_new_modules_under_precommit_size_limit(self):
        limit = 20_480
        for rel in (
            "workflow/lcao_projectability.jl",
            "workflow/lcao_nw_ladder.jl",
            "workflow/physical_predicates.jl",
            "workflow/unsupervised_gate.jl",
            "workflow/pdwf_auto_loop.jl",
            "tools/run_blind_38_regression.py",
            "tests/test_zero_param_regression.py",
        ):
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"Missing {rel}")
            self.assertLessEqual(p.stat().st_size, limit, f"{rel} exceeds {limit} B pre-commit hook")


    def test_bilateral_fermi_eta_win_math(self):
        import sys
        sys.path.insert(0, str(ROOT / "tools"))
        from offgrid_metrics import compute_bilateral_eta_win
        # Uniform 2.0 meV shift inside [-1, 1] eV -> eta_win must equal exactly 2.0 meV
        ao = [-0.5, 0.0, 0.5]
        wn = [x + 0.002 for x in ao]
        eta = compute_bilateral_eta_win(ao, wn, -1.0, 1.0, tau_eV=0.05)
        self.assertAlmostEqual(eta, 2.0, places=4)
        # Boundary spike right at window edge (-1.0 eV) is smoothly tapered relative to interior states
        ao2 = [-1.0, 0.0, 0.0]
        wn2 = [-1.0 + 0.020, 0.001, 0.001]
        eta2 = compute_bilateral_eta_win(ao2, wn2, -1.0, 1.0, tau_eV=0.05)
        self.assertIsNotNone(eta2)
        self.assertLess(eta2, 11.5)  # raw RMS is 11.58 meV; tapered eta_win must be strictly smaller

    def test_adaptive_eta_tau_and_cross_boundary_pairing(self):
        import py_compile, sys
        import numpy as np
        sys.path.insert(0, str(ROOT / "tools"))
        from offgrid_metrics import adaptive_eta_tau, score_offgrid_spectra
        # Narrow 57 meV magic-angle moire window -> tau_eff = 5.7 meV (0.10 * W), not 50 meV
        self.assertAlmostEqual(adaptive_eta_tau(-0.0285, 0.0285), 0.0057, places=6)
        # Wide 4.0 eV metal window -> capped at 50 meV
        self.assertAlmostEqual(adaptive_eta_tau(-2.0, 2.0), 0.05, places=6)
        # Cross-boundary state slipped 0.4 meV below wlo: strict missing_bands == 1,
        # while buffered eta_win_mev pairs it across the boundary and recovers ~0.4 meV!
        kpts = np.array([[0.1, 0.2, 0.3]])
        ao_target = [[0.0001, 0.5]]
        ao_full = [[-0.5, 0.0001, 0.5, 1.5]]
        wan_full = [[-0.5, -0.0003, 0.5004, 1.5]]
        res = score_offgrid_spectra(kpts, ao_target, wan_full, ef_eV=0.0, target_window_eV=(0.0, 1.0), ao_full_list=ao_full)
        self.assertEqual(res["missing_bands"], 1)
        self.assertEqual(res["spurious_bands"], 0)
        self.assertIsNotNone(res["eta_win_mev"])
        self.assertAlmostEqual(res["eta_win_mev"], 0.4, places=3)
        # Python <= 3.11 syntax compatibility check (no nested double-quote f-strings)
        py_compile.compile(str(ROOT / "tools" / "eval_offgrid.py"), doraise=True)
        py_compile.compile(str(ROOT / "tools" / "offgrid_metrics.py"), doraise=True)

if __name__ == "__main__":
    unittest.main()
