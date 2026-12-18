"""Unit tests for Experiment B physics-target-only automation manifest, runner, and summarizer."""
from __future__ import annotations

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = ROOT / "tools" / "run_exp_b_automation.py"
MANIFEST_PATH = ROOT / "tests" / "data" / "exp_b_targets_38.json"
RESULTS_CSV = ROOT / "docs" / "data" / "results.csv"


def _load_runner():
    spec = importlib.util.spec_from_file_location("run_exp_b_automation", RUNNER_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class ExperimentBAutomationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = _load_runner()
        cls.manifest = cls.runner.load_manifest(MANIFEST_PATH)
        with RESULTS_CSV.open("r", encoding="utf-8") as fh:
            cls.csv_rows = list(csv.DictReader(fh))

    def test_file_sizes_under_precommit_limit(self):
        limit = 20_480
        for p in (MANIFEST_PATH, RUNNER_PATH, Path(__file__).resolve()):
            self.assertLessEqual(p.stat().st_size, limit, f"{p.name} exceeds {limit} B")

    def test_manifest_matches_results_csv_and_pilot_covers_all_9_categories(self):
        self.assertEqual(self.manifest["system_count"], 38)
        self.assertEqual(len(self.manifest["systems"]), 38)
        self.assertEqual(
            [e["system"] for e in self.manifest["systems"]],
            [r["system"] for r in self.csv_rows],
        )

        all_cats = {r["category"] for r in self.csv_rows}
        pilot_entries = [e for e in self.manifest["systems"] if e["pilot"]]
        self.assertEqual(len(pilot_entries), 15)
        self.assertEqual({e["category"] for e in pilot_entries}, all_cats)

        by_sys = {e["system"]: e for e in self.manifest["systems"]}
        self.assertEqual(by_sys["tMoS2_7p34"]["exp_b_target"], "count:12")
        self.assertEqual(by_sys["TBG11164"]["exp_b_target"], "count:16")
        self.assertEqual(by_sys["hBN_10x10_Vb"]["exp_b_target"], "count:5")
        self.assertEqual(by_sys["Diamond_4x4x4_NV"]["exp_b_target"], "abs-window:10.5,12.2")
        self.assertEqual(by_sys["Si_6x6x6_VSi"]["exp_b_target"], "abs-window:7.05,7.2")
        self.assertEqual(by_sys["Si_8x8x8_VSi"]["exp_b_target"], "bands:8190..8192")
        self.assertEqual(by_sys["Si_8x8x8_VSi"]["eval_target_bands"], "8190..8192")

    def test_commands_valid_and_reject_forbidden_solver_overrides(self):
        for entry in self.manifest["systems"]:
            cmd = self.runner.build_exp_b_command(entry, f"/tmp/expb/{entry['system']}")
            self.runner.validate_exp_b_command(cmd)
            self.assertNotIn("--target-window", cmd)
            self.assertIn("--tolerance-meV", cmd)

        sample = self.runner.build_exp_b_command(self.manifest["systems"][0], "/tmp/expb/test")
        for flag in self.runner.FORBIDDEN_SOLVER_FLAGS:
            with self.assertRaises(ValueError, msg=f"Must reject {flag}"):
                self.runner.validate_exp_b_command(sample + [flag, "12"])
            with self.assertRaises(ValueError, msg=f"Must reject {flag}="):
                self.runner.validate_exp_b_command(sample + [f"{flag}=12"])

        bad_auto = list(sample)
        bad_auto[bad_auto.index("--target") + 1] = "auto"
        with self.assertRaises(ValueError):
            self.runner.validate_exp_b_command(bad_auto)

    def test_pbs_generation_and_summary_metrics_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            e0 = self.manifest["systems"][0]  # TBG76
            e1 = self.manifest["systems"][1]  # TBG148

            pbs_txt = self.runner.make_pbs_script(e0, root / "TBG76", root / "pbs" / "TBG76.log")
            self.assertIn("--target count:4", pbs_txt)
            self.assertIn("--tolerance-meV 5.0", pbs_txt)
            self.assertIn("eval_offgrid.py", pbs_txt)
            self.assertIn("umask 002", pbs_txt)
            self.assertNotIn("|| true", pbs_txt)
            self.assertIn("EVAL_RC=$?", pbs_txt)

            by_sys = {e["system"]: e for e in self.manifest["systems"]}
            si8_pbs = self.runner.make_pbs_script(by_sys["Si_8x8x8_VSi"], root / "Si8", root / "pbs" / "Si8.log")
            self.assertIn("--target bands:8190..8192", si8_pbs)
            self.assertIn("--target-bands 8190..8192", si8_pbs)

            # Synthetic passed + recovered run for TBG76
            d0 = root / "TBG76"
            d0.mkdir(parents=True)
            (d0 / "report.json").write_text(
                json.dumps({
                    "status": "passed",
                    "model_dimension": 40,
                    "elapsed_seconds": e0["exp_a"]["build_time_s"] * 0.5,
                    "kmesh": [6, 6, 1],
                    "manual_solver_parameters": ["tolerance_meV"],
                    "manual_solver_parameter_count": 1,
                    "controller": {
                        "chosen_phase": "recovery_pdwf",
                        "phases_run": ["default", "recovery_pdwf"],
                    },
                }),
                encoding="utf-8",
            )
            (d0 / "expB_eval_offgrid.json").write_text(
                json.dumps({
                    "csv_row": {"rms_mev": 1.25, "max_mev": 3.1, "spurious_bands": 0, "missing_bands": 0},
                    "kpoint_audit": {"n_offgrid_k": 12, "n_excluded_selection": 10, "n_excluded_on_kmesh": 0},
                }),
                encoding="utf-8",
            )
            (root / "pbs").mkdir()
            (root / "pbs" / "TBG76.log").write_text(
                "\tMaximum resident set size (kbytes): 4194304\nFEWBAND_RC=0\n",
                encoding="utf-8",
            )

            # Synthetic failed run for TBG148 (crashed before report.json)
            (root / "pbs" / "TBG148.log").write_text(
                "ERROR: LoadError: OutOfMemoryError\n\tMaximum resident set size (kbytes): 8388608\nFEWBAND_RC=1\n",
                encoding="utf-8",
            )

            summary = self.runner.summarize_exp_b(self.manifest, root, entries=[e0, e1])
            self.assertEqual(summary["attempted"], 2)
            self.assertEqual(summary["passed"], 1)
            r0, r1 = summary["results"]
            self.assertEqual(r0["auto_recovery_count"], 1)
            self.assertAlmostEqual(r0["time_ratio"], 0.5, places=3)
            self.assertAlmostEqual(r0["peak_mem_gb"], 4.0, places=2)
            self.assertEqual(r0["manual_intervention"], "无")
            self.assertEqual(r0["n_offgrid_k"], 12)
            self.assertEqual(r0["n_excluded_selection"], 10)

            self.assertEqual(r1["status"], "failed")
            self.assertEqual(r1["manual_intervention"], "-")
            self.assertIn("OutOfMemoryError", r1["failure_reason"])
            self.assertAlmostEqual(r1["peak_mem_gb"], 8.0, places=2)

            # Report without manual_solver_parameters / count must show "-" (never "无")
            e2 = self.manifest["systems"][2]
            d2 = root / e2["system"]
            d2.mkdir(parents=True)
            (d2 / "report.json").write_text(json.dumps({"status": "quality_failed", "model_dimension": 16}), encoding="utf-8")
            s2 = self.runner.summarize_exp_b(self.manifest, root, entries=[e2])
            self.assertEqual(s2["results"][0]["manual_intervention"], "-")

            orig_read = Path.read_text
            try:
                def _deny(p, *a, **kw):
                    if p.name == "TBG148.log":
                        raise PermissionError("0600 log owned by other user")
                    return orig_read(p, *a, **kw)
                Path.read_text = _deny
                lp = self.runner._parse_pbs_log(root / "pbs" / "TBG148.log")
                self.assertEqual(lp["error_tail"], "log_unreadable_other_account")
            finally:
                Path.read_text = orig_read

            md = self.runner.format_markdown_report(summary)
            self.assertIn("| TBG76 | 2.095 | 1.250 | 40 | 40 | 0.50 | 1 | 无 |", md)
            self.assertIn("OutOfMemoryError", md)


if __name__ == "__main__":
    unittest.main()
