"""Unit tests for the diagnostic-driven closed-loop auto-tuning agent."""
import json
import sys
import tempfile
import tomllib
from unittest.mock import patch
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workflow"))
import agent_tuner


class AgentTunerTests(unittest.TestCase):
    def test_sanitize_patch_blocks_target_and_tolerance_cheating(self):
        raw = {
            "target_window_relative_eV": [-0.1, 0.1],
            "tolerance_meV": 100.0,
            "max_ghost_states": 50,
            "contract_overlaps": True,
            "virtual_norm2_threshold": 80.0,
            "kmesh": [10, 10, 10],
            "subspace_opt_optimizer": "lbfgs",
        }
        clean = agent_tuner.sanitize_patch(raw)
        self.assertNotIn("target_window_relative_eV", clean)
        self.assertNotIn("tolerance_meV", clean)
        self.assertNotIn("max_ghost_states", clean)
        self.assertEqual(clean["contract_overlaps"], True)
        self.assertEqual(clean["virtual_norm2_threshold"], 80.0)
        self.assertEqual(clean["kmesh"], [10, 10, 10])
        self.assertEqual(clean["subspace_opt_optimizer"], "lbfgs")

    def test_rules_proposes_contraction_then_relax_then_lbfgs(self):
        diag = {
            "status": "quality_failed",
            "target_rms_meV": 36.4,
            "target_max_meV": 326.7,
            "ghosts_total": 0,
            "num_band": 14,
            "num_wann": 10,
            "max_target_count": 5,
            "kmesh": [8, 8, 8],
            "ill_conditioned_virtual_excluded_bands": 16,
            "overlap_max_sv": 1.45,
            "convergence_stages": {
                "subspace_opt": {"performed": True, "converged": False, "stop_reason": "iteration_limit"}
            },
        }
        tried = set()
        # Step 1: overlap contraction + tight cut
        p1 = agent_tuner.propose_rules_action(diag, {}, tried, 5.0)
        self.assertIsNotNone(p1)
        self.assertEqual(p1[1]["contract_overlaps"], True)
        self.assertEqual(p1[1]["virtual_norm2_threshold"], 18.0)
        tried.add(agent_tuner._patch_signature(p1[1]))
        # Step 2: relax outer cut under contraction (InPd case!)
        p2 = agent_tuner.propose_rules_action(diag, {}, tried, 5.0)
        self.assertIsNotNone(p2)
        self.assertEqual(p2[1]["virtual_norm2_threshold"], 80.0)
        tried.add(agent_tuner._patch_signature(p2[1]))
        # Step 3: further relax
        p3 = agent_tuner.propose_rules_action(diag, {}, tried, 5.0)
        self.assertIsNotNone(p3)
        self.assertEqual(p3[1]["virtual_norm2_threshold"], 200.0)
        tried.add(agent_tuner._patch_signature(p3[1]))
        # Step 4: unconverged -> L-BFGS + higher budget
        p4 = agent_tuner.propose_rules_action(diag, {}, tried, 5.0)
        self.assertIsNotNone(p4)
        self.assertEqual(p4[1]["subspace_opt_optimizer"], "lbfgs")

    def test_candidate_rank_prefers_zero_ghosts_over_lower_rms(self):
        r_ghost = agent_tuner.candidate_rank({"target_rms_meV": 2.0, "ghosts_total": 1, "num_wann": 10})
        r_clean = agent_tuner.candidate_rank({"target_rms_meV": 4.5, "ghosts_total": 0, "num_wann": 12})
        self.assertLess(r_clean, r_ghost)

    def test_diagnostics_use_selection_metrics_not_holdout(self):
        report = {
            "status": "quality_failed", "target_rms_meV": 5.4, "ghosts_total": 0, "num_wann": 9,
            "tolerance_meV": 5.0, "quality": {"tolerance_meV": 5.0, "max_ghost_states": 0},
            "selection_metrics": {"target_rms_meV": 4.6, "ghosts_total": 0, "unmatched_targets": 0},
        }
        diag = agent_tuner.extract_diagnostics(report, {"target_rms_meV": 4.6})
        self.assertEqual(diag["target_rms_meV"], 4.6)
        self.assertEqual(diag["selection_status"], "passed")
        self.assertEqual(diag["holdout_status"], "quality_failed")
        self.assertEqual(diag["holdout_target_rms_meV"], 5.4)

    def test_diagnostics_without_holdout_fall_back_to_report(self):
        diag = agent_tuner.extract_diagnostics({"status": "passed", "target_rms_meV": 1.0})
        self.assertEqual(diag["selection_status"], "passed")
        self.assertEqual(diag["target_rms_meV"], 1.0)


    def test_missing_not_allowed_by_ghost_budget(self):
        report = {"quality": {"max_ghost_states": 2}, "tolerance_meV": 5,
                  "selection_metrics": {"target_rms_meV": 1, "unmatched_targets": 1}}
        self.assertEqual(agent_tuner.extract_diagnostics(report)["selection_status"], "failed")

    def test_trial_inherits_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "wannier.toml").write_text('tolerance_meV=2.0\n[evaluation]\nweighting="gaussian"\n')
            seen = []
            def run(cmd, **kwargs):
                trial = Path(cmd[cmd.index("-o")+1])
                trial.mkdir()
                seen.append(tomllib.loads(Path(cmd[cmd.index("--config")+1]).read_text()))
                (trial / "reference_selection.json").write_text('{"points":[[0,0,0]],"ref":[[0]]}')
                report = {"status":"quality_failed", "tolerance_meV":2, "target_max_meV":55,
                          "target_rms_meV":24, "ghosts_total":2,
                          "selection_metrics":{"target_rms_meV":3, "target_max_meV":4}}
                (trial / "report.json").write_text(json.dumps(report))
                return agent_tuner.subprocess.CompletedProcess(cmd, 3)
            with patch.dict(agent_tuner.os.environ, {"AW_CONFIG":str(root/"wannier.toml")}), \
                 patch.object(agent_tuner.subprocess, "run", side_effect=run), \
                 patch.object(agent_tuner, "propose_rules_action", return_value=("test", {"num_wann":4})):
                agent_tuner.main([tmp, "-o", str(root/"out"), "--max-trials", "2"])
            self.assertEqual(len(seen), 2)
            self.assertEqual(seen[0]["evaluation"], seen[1]["evaluation"])
            r = json.loads((root/"out/agent_report.json").read_text())
            self.assertEqual((r["tolerance_meV"], r["best_max_meV"], r["best_ghosts"]), (2,55,2))

if __name__ == "__main__":
    unittest.main()
