"""Regression and E2E tests for Stage 2 P0/P1/P2 hardening fixes."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "methods"))

import autowannier
import switches
from workflow import prepare as prep_mod
from workflow.configuration import SUBSPACE_OPT_KEYS, extract_subspace_opt
from tools.final.evaluate import convergence as eval_convergence, evaluate as final_evaluate


class Stage2HardeningTests(unittest.TestCase):
    def test_p0_switches_allow_all_subspace_opt_keys(self):
        cfg = {
            "methods": {"scdm_entanglement": True},
            "scdm_mu": -2.0,
            "scdm_sigma": 2.0,
            "subspace_opt_mode": "joint_manifold",
            "subspace_opt_lambda": 100.0,
            "subspace_opt_prox": 0.5,
            "subspace_opt_outer_pad_eV": 25.0,
            "subspace_opt_min_omega_i_per_wann": 0.75,
            "subspace_opt_freeze_targets_when_extra": True,
            "subspace_opt_post_mlwf": True,
            "subspace_opt_post_mlwf_iters": 500,
            "subspace_opt_post_mlwf_seconds": 60.0,
        }
        norm, enabled = switches.normalize(cfg)
        self.assertTrue(enabled)
        for k in (
            "subspace_opt_mode",
            "subspace_opt_lambda",
            "subspace_opt_prox",
            "subspace_opt_outer_pad_eV",
            "subspace_opt_min_omega_i_per_wann",
            "subspace_opt_freeze_targets_when_extra",
            "subspace_opt_post_mlwf",
            "subspace_opt_post_mlwf_iters",
            "subspace_opt_post_mlwf_seconds",
        ):
            self.assertEqual(norm[k], cfg[k])

        bad = dict(cfg, subspace_opt_mode="bogus_mode")
        with self.assertRaises(ValueError):
            switches.normalize(bad)

    def test_p0_prepare_training_forwards_subspace_opt_and_rejects_typos(self):
        pre = ROOT / "tests/MoTe2/preprocessed"
        if not pre.is_dir():
            self.skipTest("MoTe2 test fixture not present")
        base_cfg = {
            "target": {"orbitals": "Mo:d,Te:s,Te:p"},
            "kmesh": [4, 4, 1],
            "coarse_kmesh": [4, 4, 1],
        }
        # Legacy config without subspace_opt_* stays clean
        cs0, _, info0 = prep_mod.prepare_training(base_cfg, pre, "final")
        self.assertNotIn("subspace_opt", info0)
        for c in cs0:
            self.assertFalse(any(k.startswith("subspace_opt_") for k in c["config"]))

        # Config with top-level subspace_opt_* forwards to every generated candidate
        opt_cfg = dict(
            base_cfg,
            subspace_opt_mode="joint_manifold",
            subspace_opt_lambda=100.0,
            subspace_opt_prox=0.5,
            subspace_opt_outer_pad_eV=25.0,
            subspace_opt_min_omega_i_per_wann=0.75,
            subspace_opt_freeze_targets_when_extra=True,
            subspace_opt_post_mlwf=True,
            subspace_opt_iters=15,
        )
        cs1, _, info1 = prep_mod.prepare_training(opt_cfg, pre, "final")
        self.assertEqual(info1["subspace_opt"]["subspace_opt_mode"], "joint_manifold")
        self.assertGreaterEqual(len(cs1), 1)
        for c in cs1:
            self.assertEqual(c["config"]["subspace_opt_mode"], "joint_manifold")
            self.assertEqual(c["config"]["subspace_opt_lambda"], 100.0)
            self.assertEqual(c["config"]["subspace_opt_min_omega_i_per_wann"], 0.75)
            self.assertEqual(c["config"]["subspace_opt_iters"], 15)
        # Digest changes when subspace_opt_* is forwarded
        self.assertNotEqual(cs0[0]["config_sha256"], cs1[0]["config_sha256"])

        # Typo in subspace_opt_* fails loudly
        with self.assertRaises(ValueError):
            extract_subspace_opt({"subspace_opt_lmbda": 10.0})

    def test_p1_3d_offgrid_overlap_rejected_for_fine_and_coarse(self):
        # Directly test check_offgrid_points against both fine (12^3) and coarse (8^3)
        fine = [12, 12, 12]
        coarse = [8, 8, 8]
        good_q = np.array(autowannier.offgrid_kpoints(16, fine, 20261129, exclude_meshes=[coarse]))
        prep_mod.check_offgrid_points(good_q, [fine, coarse])  # should not raise

        # Point on fine mesh (including periodic image 1.0 == 0.0 mod 1)
        bad_fine = good_q.copy()
        bad_fine[3] = [1.0, 2.0 / 12.0, -3.0 / 12.0]
        with self.assertRaisesRegex(ValueError, "overlap training mesh"):
            prep_mod.check_offgrid_points(bad_fine, [fine, coarse])

        # Point NOT on 12^3, but ON coarse 8^3 -> MUST be rejected!
        bad_coarse = good_q.copy()
        bad_coarse[5] = [1.0 / 8.0, 3.0 / 8.0, 5.0 / 8.0]
        with self.assertRaisesRegex(ValueError, "overlap training mesh"):
            prep_mod.check_offgrid_points(bad_coarse, [fine, coarse])

        # Verify prepare() enforces this on 3D meshes
        class FakeAO:
            def bands(self, pts):
                return np.zeros((len(pts), 6))

        fake_info = {
            "fine_mesh": fine,
            "coarse_mesh": coarse,
            "target_offset": 0,
            "target_count": 4,
        }
        with patch.object(prep_mod, "prepare_training", return_value=([], FakeAO(), dict(fake_info))):
            _, q_out, _, info_out = prep_mod.prepare({}, Path("."), good_q, "final")
            self.assertEqual(q_out.shape, (16, 3))
            self.assertTrue(info_out["development_offgrid_checked"])
            self.assertEqual(info_out["development_offgrid_meshes"], [fine, coarse])

        with patch.object(prep_mod, "prepare_training", return_value=([], FakeAO(), dict(fake_info))):
            with self.assertRaisesRegex(ValueError, "overlap training mesh"):
                prep_mod.prepare({}, Path("."), bad_coarse, "final")

    def test_p1_two_stage_convergence_evaluator_not_masked(self):
        cfg = {"mlwf_g_tol": 1e-6}
        # Joint did NOT converge (grad=5e-3), post-MLWF DID converge (grad=2e-7)
        rep = {
            "MLWF_projected_gradient_inf": 5e-3,
            "MLWF_converged": False,
            "subspace_opt_performed": True,
            "subspace_opt_converged": False,
            "subspace_opt_projected_gradient_inf": 5e-3,
            "post_mlwf_performed": True,
            "post_mlwf_converged": True,
            "post_mlwf_projected_gradient_inf": 2e-7,
            "convergence_stages": {
                "subspace_opt": {"performed": True, "converged": False, "projected_gradient_inf": 5e-3},
                "post_mlwf": {"performed": True, "converged": True, "projected_gradient_inf": 2e-7},
            },
        }
        res = eval_convergence(rep, cfg)
        self.assertNotEqual(res["category"], "梯度达到阈值")
        self.assertFalse(res["subspace_opt_converged"])
        self.assertTrue(res["post_mlwf_converged"])
        self.assertAlmostEqual(res["subspace_opt_gradient"], 5e-3)
        self.assertAlmostEqual(res["post_mlwf_gradient"], 2e-7)

        # Even if legacy caller only had small top-level gradient, subspace_opt_projected_gradient_inf still blocks false pass
        rep_stale = dict(rep, MLWF_projected_gradient_inf=2e-7)
        res2 = eval_convergence(rep_stale, cfg)
        self.assertNotEqual(res2["category"], "梯度达到阈值")

    def test_layer7_optimizer_and_require_extra_capacity_switches(self):
        from methods import switches as sw
        from workflow import configuration as cfg_mod

        raw = {
            "methods": {"scdm_entanglement": True},
            "scdm_mu": 0.0,
            "scdm_sigma": 2.0,
            "target": {"orbitals": "Mo:d"},
            "subspace_opt_mode": "joint_manifold",
            "subspace_opt_optimizer": "cg",
            "subspace_opt_require_extra_capacity": True,
        }
        cfg, _ = sw.normalize(raw)
        self.assertEqual(cfg["subspace_opt_optimizer"], "cg")
        self.assertTrue(cfg["subspace_opt_require_extra_capacity"])
        ext = cfg_mod.extract_subspace_opt(cfg)
        self.assertEqual(ext["subspace_opt_optimizer"], "cg")
        self.assertTrue(ext["subspace_opt_require_extra_capacity"])

        raw_lbfgs = dict(raw, subspace_opt_optimizer="lbfgs", subspace_opt_require_extra_capacity=False)
        cfg2, _ = sw.normalize(raw_lbfgs)
        self.assertEqual(cfg2["subspace_opt_optimizer"], "lbfgs")
        self.assertFalse(cfg2["subspace_opt_require_extra_capacity"])

        with self.assertRaises(ValueError):
            sw.normalize(dict(raw, subspace_opt_optimizer="adam"))
        with self.assertRaises(ValueError):
            sw.normalize(dict(raw, subspace_opt_require_extra_capacity="yes"))

    def test_p0_e2e_select_forwards_subspace_opt_to_julia(self):
        pre = ROOT / "tests/MoTe2/preprocessed"
        julia = os.environ.get("AW_JULIA") or os.environ.get("AUTOWANNIER_JULIA") or "/home/public/dftcourse3/liwensheng/software/julia-1.10.13/bin/julia"
        if not pre.is_dir() or not Path(julia).exists():
            self.skipTest("MoTe2 fixture or Julia binary unavailable")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            # Trigger skipped gate (subspace_opt_min_omega_i_per_wann=999.0) AND verify E2E forwarding + P2 skipped=false
            cfg_p = td / "cfg.json"
            cfg_p.write_text(json.dumps({
                "target": {"orbitals": "Mo:d,Te:s,Te:p"},
                "kmesh": [4, 4, 1],
                "coarse_kmesh": [4, 4, 1],
                "subspace_opt_mode": "joint_manifold",
                "subspace_opt_lambda": 75.0,
                "subspace_opt_min_omega_i_per_wann": 999.0,
                "subspace_opt_iters": 5,
            }))
            q = autowannier.offgrid_kpoints(224, [4, 4, 1], 20261129)
            q_p = td / "dev.json"
            q_p.write_text(json.dumps(q))
            out = td / "run_out"
            rc = autowannier.main([
                "select", "--config", str(cfg_p), "--deeph_dir", str(pre), "--scdm_dir", str(out),
                "--development-kpoints", str(q_p), "--capacity-policy", "final",
                "--workers", "1", "--julia", str(julia),
                "--screen-iterations", "2", "--mlwf-iterations", "2",
            ])
            self.assertEqual(rc, 0)
            cands = json.loads((out / "candidates.json").read_text())
            self.assertEqual(cands[0]["config"]["subspace_opt_mode"], "joint_manifold")
            self.assertEqual(cands[0]["config"]["subspace_opt_lambda"], 75.0)
            self.assertEqual(cands[0]["config"]["subspace_opt_min_omega_i_per_wann"], 999.0)
            res = json.loads((out / "result.json").read_text())
            rec = res["selected"]["all_target"]["receipt"]
            # P2 check: gate skipped -> subspace_opt_performed MUST be False!
            self.assertEqual(rec["subspace_opt_mode"], "joint_manifold")
            self.assertTrue(rec["subspace_opt_skipped"])
            self.assertFalse(rec["subspace_opt_performed"])
            rep = json.loads((Path(rec["output"]) / "model" / "disentangle-report.json").read_text())
            self.assertTrue(rep["subspace_opt_requested"])
            self.assertTrue(rep["subspace_opt_skipped"])
            self.assertFalse(rep["subspace_opt_performed"])
            self.assertIn("convergence_stages", rep)

            # Case 2: active joint_manifold (min_omega_i_per_wann=0.0, iters=1) -> performed=True, two-stage convergence separated
            cfg_p2 = td / "cfg_active.json"
            cfg_p2.write_text(json.dumps({
                "target": {"orbitals": "Mo:d,Te:s,Te:p"},
                "kmesh": [4, 4, 1],
                "coarse_kmesh": [4, 4, 1],
                "subspace_opt_mode": "joint_manifold",
                "subspace_opt_lambda": 50.0,
                "subspace_opt_prox": 0.5,
                "subspace_opt_min_omega_i_per_wann": 0.0,
                "subspace_opt_iters": 1,
                "subspace_opt_post_mlwf": True,
                "subspace_opt_post_mlwf_iters": 5,
                "subspace_opt_post_mlwf_seconds": 30.0,
            }))
            out2 = td / "run_active"
            rc2 = autowannier.main([
                "select", "--config", str(cfg_p2), "--deeph_dir", str(pre), "--scdm_dir", str(out2),
                "--development-kpoints", str(q_p), "--capacity-policy", "final",
                "--workers", "1", "--julia", str(julia),
                "--screen-iterations", "2", "--mlwf-iterations", "2",
            ])
            self.assertEqual(rc2, 0)
            res2 = json.loads((out2 / "result.json").read_text())
            rec2 = res2["selected"]["all_target"]["receipt"]
            self.assertTrue(rec2["subspace_opt_performed"])
            self.assertFalse(rec2["subspace_opt_skipped"])
            self.assertFalse(rec2["subspace_opt_converged"])
            self.assertTrue(rec2["post_mlwf_performed"])
            self.assertFalse(rec2["converged"])  # post-MLWF never masks unconverged joint solve
            self.assertIn("convergence_stages", rec2)


if __name__ == "__main__":
    unittest.main()
