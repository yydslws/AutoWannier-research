"""Dual-endpoint L7 pipeline: the exact L6 endpoints stay in the pool at both stages (2026-12-01)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import autowannier
from tools.evaluation import normalize_mesh
from workflow import run as run_mod
from workflow.selection import SEEDS, SEARCH_SEED

L7 = {"subspace_opt_mode": "joint_manifold", "subspace_opt_keep_pre_joint": True,
      "subspace_opt_require_extra_capacity": False}
REPORT = {"Omega": 8.0, "MLWF_converged": True, "MLWF_projected_gradient_inf": 1e-7,
          "MLWF_seconds": 1.0, "MLWF_iterations_actual": 50, "MLWF_stop_reason": "optimizer_criterion",
          "orthonormality_error": 1e-12, "final_frozen_projector_error": 1e-12,
          "subspace_change_after_MLWF": 1e-12}


def _dummy_inputs(pre):
    pre.mkdir(parents=True, exist_ok=True)
    for name in ("hamiltonians_pred.h5", "overlaps.h5", "info.json", "lat.dat",
                 "rlat.dat", "site_positions.dat", "orbital_types.dat", "element.dat"):
        (pre / name).write_text("{}" if name.endswith(".json") else "0\n")


def _write(model_dir, err, report):
    model_dir = Path(model_dir); model_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("H_k_wann.h5", "U_optimized.h5", "W_AO.h5"):
        (model_dir / fn).write_text("{}")
    (model_dir / "disentangle-report.json").write_text(json.dumps(report))
    (model_dir / "err.txt").write_text(str(err))


def run_dual(td, l6_err, l7_err, fail_l7_seed=None, no_scan=False):
    """l6_err/l7_err: f(num_wann, kind, seed) -> development error (eV) of that endpoint."""
    d = Path(td)
    pre = d / "pre"; _dummy_inputs(pre)
    cfg_p = d / "cfg.json"; cfg_p.write_text(json.dumps({"target": {"orbitals": "S:s,S:p"}}))
    q_p = d / "dev.json"; q_p.write_text(json.dumps([[0.13, 0.27, 0.0]] * 224))
    out = d / "out"
    base = {"kmesh": [24, 24, 1], "num_wann": 4, "mlwf_seconds": 600.0, "mlwf_iterations": 10000000,
            "scdm_exclude_bands": 0, "spread_form": "log", **L7}
    cs = [{"id": "grid-extra0-mu0", "config": dict(base, num_wann=4), "error": None}]
    if not no_scan:
        cs.append({"id": "grid-extra1-mu0", "config": dict(base, num_wann=5), "error": None})
    q = np.tile([0.13, 0.27, 0.0], (224, 1)); ref = np.zeros((224, 4))
    info = {"L": -5.0, "U": 2.0, "fermi_level": 0.0, "target_offset": 0, "target_count": 4,
            "fine_mesh": [24, 24, 1], "coarse_mesh": [16, 16, 1], "mesh_policy": "fixed24",
            "capacity_rule": {"requested_policy": "final", "predicted_policy": "none" if no_scan else "scan",
                              "effective_policy": "none" if no_scan else "scan"}}
    calls = []

    class FakeServer:
        def __init__(self, pre_, cfg_, julia_, log_):
            self.log = Path(log_).open("w")
            self.p = type("P", (), {"poll": lambda self_: None})()

        def invoke(self, cfg, model_dir):
            seed = cfg.get("mlwf_initial_global_seed")
            coarse = tuple(cfg["kmesh"]) == (16, 16, 1)
            kind = "screen" if seed == SEARCH_SEED else "coarse" if coarse else \
                   "boot" if "mlwf_initial_ao_file" in cfg else "fine"
            dual = cfg.get("subspace_opt_mode") == "joint_manifold"
            calls.append(dict(kind=kind, dual=dual, nw=cfg["num_wann"], seed=seed))
            if dual:
                _write(cfg["pre_joint_out"], l6_err(cfg["num_wann"], kind, seed),
                       dict(REPORT, endpoint_role="pre_joint_L6"))
                if fail_l7_seed is not None and seed == fail_l7_seed:
                    return {"success": False, "error": "joint optimisation crashed"}
                _write(model_dir, l7_err(cfg["num_wann"], kind, seed),
                       dict(REPORT, subspace_opt_performed=True, subspace_opt_mode="joint_manifold"))
                return {"success": True, "report": dict(REPORT, subspace_opt_performed=True,
                                                        subspace_opt_mode="joint_manifold")}
            _write(model_dir, l6_err(cfg["num_wann"], kind, seed), REPORT)
            return {"success": True, "report": dict(REPORT)}

        def close(self):
            self.log.close()

    class FakeModel:
        def __init__(self, model_dir, mesh=12):
            self.err = float((Path(model_dir) / "err.txt").read_text())
            self.mesh = normalize_mesh(mesh)

        def bands(self, pts):
            return np.full((len(pts), 5), self.err)

    def fake_ao_prepare(src, boot_dir, tgt_mesh, source_mesh=16):
        boot_dir = Path(boot_dir); boot_dir.mkdir(parents=True, exist_ok=True)
        p = boot_dir / "initial-AO.h5"; p.write_text("seed")
        return p, {"source_mesh": source_mesh, "target_mesh": tgt_mesh}

    with patch.object(run_mod, "prepare", return_value=(cs, q, ref, info)), \
         patch.object(run_mod, "Server", FakeServer), \
         patch.object(run_mod, "Model", FakeModel), \
         patch.object(run_mod.ao_bloch_seed, "prepare", side_effect=fake_ao_prepare):
        rc = autowannier.main(["select", "--config", str(cfg_p), "--deeph_dir", str(pre), "--scdm_dir", str(out),
                               "--development-kpoints", str(q_p), "--capacity-policy", "final", "--workers", "1"])
    return rc, json.loads((out / "result.json").read_text()), calls, out


def dev(entry):
    return entry["receipt"]["development"]["all_target"]["RMS_meV"]


class DualEndpointTests(unittest.TestCase):
    def test_l6_kept_when_capacities_differ_and_l7_is_worse(self):
        # Screen: L6 prefers nw=4, L7 prefers nw=5. Confirmation: every L7 endpoint is worse.
        l6 = lambda nw, kind, seed: {4: 0.004, 5: 0.006}[nw] if kind == "screen" else (0.001 if nw == 4 else 0.002)
        l7 = lambda nw, kind, seed: {4: 0.005, 5: 0.003}[nw] if kind == "screen" else 0.009
        with tempfile.TemporaryDirectory() as td:
            rc, res, calls, out = run_dual(td, l6, l7)
        self.assertEqual(rc, 0)
        self.assertEqual(res["choices"], {"all_target": 1, "all_target_l6": 0})
        self.assertEqual(res["selected"]["all_target"]["arm"], "L6")
        self.assertEqual(res["selected"]["all_target"]["candidate_index"], 0)
        self.assertAlmostEqual(dev(res["selected"]["all_target"]), 1.0)
        self.assertEqual(dev(res["selected"]["baseline_l6"]), dev(res["selected"]["all_target"]))
        # Pools: L6(c6) pure, L6(c7) from the pre-joint snapshots, L7(c7)
        self.assertEqual([(p["arm"], p["candidate_index"]) for p in res["pools"]], [("L6", 0), ("L6", 1), ("L7", 1)])
        # Coarse runs never use joint optimisation; c6 confirmation is pure L6.
        self.assertFalse(any(c["dual"] for c in calls if c["kind"] == "coarse"))
        self.assertFalse(any(c["dual"] for c in calls if c["kind"] in ("fine", "boot") and c["nw"] == 4))
        self.assertTrue(all(c["dual"] for c in calls if c["kind"] in ("fine", "boot") and c["nw"] == 5))

    def test_l7_selected_when_better_and_ties_keep_l6(self):
        l6 = lambda nw, kind, seed: 0.002
        l7 = lambda nw, kind, seed: 0.0005 if kind == "boot" else 0.002   # ties except the bootstrap
        with tempfile.TemporaryDirectory() as td:
            rc, res, calls, out = run_dual(td, l6, l7, no_scan=True)
        self.assertEqual(rc, 0)
        self.assertEqual(res["selected"]["all_target"]["arm"], "L7")
        self.assertAlmostEqual(dev(res["selected"]["all_target"]), 0.5)
        self.assertAlmostEqual(dev(res["selected"]["baseline_l6"]), 2.0)
        l7 = lambda nw, kind, seed: 0.002   # exact tie everywhere -> L6
        with tempfile.TemporaryDirectory() as td:
            rc, res, calls, out = run_dual(td, l6, l7, no_scan=True)
        self.assertEqual(res["selected"]["all_target"]["arm"], "L6")

    def test_failed_joint_keeps_the_pre_joint_endpoint(self):
        l6 = lambda nw, kind, seed: 0.001 if seed == SEEDS[2] else 0.003
        l7 = lambda nw, kind, seed: 0.002
        with tempfile.TemporaryDirectory() as td:
            rc, res, calls, out = run_dual(td, l6, l7, fail_l7_seed=SEEDS[2], no_scan=True)
        self.assertEqual(rc, 0)
        sel = res["selected"]["all_target"]
        self.assertEqual(sel["arm"], "L6")
        self.assertEqual(sel["receipt"]["seed"], SEEDS[2])
        self.assertAlmostEqual(dev(sel), 1.0)
        l7pool = next(p for p in res["pools"] if p["arm"] == "L7")["rows"]
        self.assertTrue(l7pool[2]["failed"])


if __name__ == "__main__":
    unittest.main()
