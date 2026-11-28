"""Tests for --capacity-policy final, 5-candidate hybrid selection, and 3D mesh support."""
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import autowannier
from tools.evaluation import Model, normalize_mesh
from tools import ao_bloch_seed
from workflow import prepare as prep, run as run_mod
from workflow.selection import SEEDS, SEARCH_SEED


def _make_dummy_inputs(pre: Path):
    pre.mkdir(parents=True, exist_ok=True)
    for name in ("hamiltonians_pred.h5", "overlaps.h5", "info.json", "lat.dat",
                 "rlat.dat", "site_positions.dat", "orbital_types.dat", "element.dat"):
        (pre / name).write_text("{}" if name.endswith(".json") else "0\n")


class FinalPolicyTests(unittest.TestCase):
    def test_resolve_meshes_fixed24_and_3d_auto_dk(self):
        class _AO:
            def __init__(self, lat_cols):
                self.B = 2.0 * np.pi * np.linalg.inv(lat_cols).T

        # 2D default fixed24
        fine, coarse, pol = prep.resolve_meshes({}, _AO(np.diag([3.5, 3.5, 20.0])))
        self.assertEqual((fine, coarse, pol), ([24, 24, 1], [16, 16, 1], "fixed24"))

        # Si primitive FCC (a=5.431 A)
        a_si = 5.431
        lat_si = (a_si / 2) * np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]])
        fine, coarse, pol = prep.resolve_meshes({}, _AO(lat_si), mesh_policy="auto_dk")
        self.assertEqual((fine, coarse, pol), ([12, 12, 12], [8, 8, 8], "auto_dk"))

        # GaAs primitive FCC (a=5.653 A)
        a_gaas = 5.653
        lat_gaas = (a_gaas / 2) * np.array([[0., 1., 1.], [1., 0., 1.], [1., 1., 0.]])
        fine, coarse, pol = prep.resolve_meshes({}, _AO(lat_gaas), mesh_policy="auto_dk")
        self.assertEqual((fine, coarse, pol), ([12, 12, 12], [8, 8, 8], "auto_dk"))

        # Bulk 2H-MoS2 (a=3.16, c=12.29)
        lat_mos2 = np.array([[3.16, -1.58, 0.], [0., 3.16 * np.sqrt(3) / 2, 0.], [0., 0., 12.29]])
        fine, coarse, pol = prep.resolve_meshes({}, _AO(lat_mos2), mesh_policy="auto_dk")
        self.assertEqual((fine, coarse, pol), ([16, 16, 4], [10, 10, 4], "auto_dk"))

    def test_3d_model_and_ao_bloch_seed_exact_roundtrip(self):
        mesh = (4, 4, 4)
        onsite = np.diag([-1.2, 0.8])
        tx = np.array([[-0.2, 0.05], [0.05, 0.15]])
        tz = np.array([[0.1, -0.02], [-0.02, -0.1]])

        def hk(k):
            val = onsite.astype(complex)
            for r, t in [((1, 0, 0), tx), ((-1, 0, 0), tx), ((0, 1, 0), tx), ((0, -1, 0), tx),
                         ((0, 0, 1), tz), ((0, 0, -1), tz)]:
                val = val + t * np.exp(2j * np.pi * np.dot(k, r))
            return val

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ks = ao_bloch_seed.grid(mesh)
            with h5py.File(d / "H_k_wann.h5", "w") as f:
                f["H_k_wann"] = np.array([hk(k).T for k in ks])
            m = Model(d, mesh=mesh)
            rng = np.random.default_rng(12345)
            q = rng.random((25, 3))
            ref = np.array([np.linalg.eigvalsh(hk(k)) for k in q])
            pred = m.bands(q)
            self.assertLess(np.max(np.abs(pred - ref)), 1e-12)

            # 3D AO Bloch seed round-trip (4,4,4) -> (6,6,4)
            w_r0 = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
            w_rx = 0.2 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2)))
            w_rz = 0.15 * (rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2)))
            def wk(k):
                return (w_r0 + w_rx * np.exp(2j * np.pi * k[0]) + w_rz * np.exp(2j * np.pi * k[2]))
            w_src = np.array([wk(k) for k in ks])  # (nk, AO, nw)
            with h5py.File(d / "W_AO.h5", "w") as f:
                f["W_AO"] = w_src.transpose(0, 2, 1)
            dest, audit = ao_bloch_seed.prepare(d, d / "boot", (6, 6, 4), source_mesh=mesh)
            self.assertLess(audit["source_training_reconstruction_max"], 1e-12)
            with h5py.File(dest, "r") as f:
                w_tgt = f["W_AO_initial"][:].transpose(0, 2, 1)
            ref_tgt = np.array([wk(k) for k in ao_bloch_seed.grid((6, 6, 4))])
            self.assertLess(np.max(np.abs(w_tgt - ref_tgt)), 1e-12)

    def test_final_policy_scan_and_five_candidate_selection(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pre = d / "pre"; _make_dummy_inputs(pre)
            cfg_p = d / "cfg.json"; cfg_p.write_text(json.dumps({"target": {"orbitals": "S:s,S:p"}}))
            q_p = d / "dev.json"; q_p.write_text(json.dumps([[0.13, 0.27, 0.0]] * 224))
            out = d / "out"

            base_cfg = {
                "kmesh": [24, 24, 1], "num_wann": 4, "mlwf_seconds": 600.0, "mlwf_iterations": 10000000,
                "scdm_exclude_bands": 0, "spread_form": "log",
            }
            cs = [
                {"id": "grid-extra0-mu0", "config": dict(base_cfg, num_wann=4), "error": None},
                {"id": "grid-extra1-mu0", "config": dict(base_cfg, num_wann=5), "error": None},
            ]
            q = np.tile([0.13, 0.27, 0.0], (224, 1))
            ref = np.zeros((224, 4))
            info = {
                "L": -5.0, "U": 2.0, "fermi_level": 0.0, "target_offset": 0, "target_count": 4,
                "fine_mesh": [24, 24, 1], "coarse_mesh": [16, 16, 1], "mesh_policy": "fixed24",
                "capacity_rule": {"requested_policy": "final", "predicted_policy": "scan", "effective_policy": "scan"},
            }
            calls = []

            class FakeServer:
                def __init__(self, pre_, cfg_, julia_, log_):
                    self.log = Path(log_).open("w")
                    self.p = type("P", (), {"poll": lambda self_: None})()
                def invoke(self, cfg, model_dir):
                    model_dir = Path(model_dir); model_dir.mkdir(parents=True, exist_ok=True)
                    calls.append((tuple(cfg["kmesh"]), cfg["num_wann"], cfg.get("mlwf_initial_global_seed"),
                                  cfg.get("mlwf_initial_ao_file"), cfg["mlwf_iterations"]))
                    for fn in ("H_k_wann.h5", "U_optimized.h5", "W_AO.h5", "disentangle-report.json"):
                        (model_dir / fn).write_text("{}")
                    is_coarse = tuple(cfg["kmesh"]) == (16, 16, 1)
                    is_boot = "mlwf_initial_ao_file" in cfg
                    # Make extra1 win screen; seed 2 win coarse omega; bootstrap win dev RMS; seed 1 win fine omega
                    if cfg.get("mlwf_initial_global_seed") == SEARCH_SEED:
                        omega = 10.0; err = 0.005 if cfg["num_wann"] == 4 else 0.002
                    elif is_coarse:
                        omega = 7.0 if cfg["mlwf_initial_global_seed"] == SEEDS[1] else 9.0
                        err = 0.003
                    elif is_boot:
                        omega = 8.5; err = 0.0005
                    else:
                        omega = 8.0 if cfg["mlwf_initial_global_seed"] == SEEDS[0] else 8.8
                        err = 0.0012
                    (model_dir / "err.txt").write_text(str(err))
                    return {"success": True, "report": {
                        "Omega": omega, "MLWF_converged": True, "MLWF_projected_gradient_inf": 1e-7,
                        "MLWF_seconds": 1.0, "MLWF_iterations_actual": 50, "MLWF_stop_reason": "optimizer_criterion",
                        "orthonormality_error": 1e-12, "final_frozen_projector_error": 1e-12,
                        "subspace_change_after_MLWF": 1e-12,
                    }}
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
                rc = autowannier.main([
                    "select", "--config", str(cfg_p), "--deeph_dir", str(pre), "--scdm_dir", str(out),
                    "--development-kpoints", str(q_p), "--capacity-policy", "final",
                    "--workers", "1", "--mlwf-iterations", "77", "--screen-iterations", "33",
                ])
            self.assertEqual(rc, 0)
            res = json.loads((out / "result.json").read_text())
            self.assertEqual(res["capacity_policy"], "final")
            self.assertEqual(len(res["screen"]), 2)
            self.assertEqual(len(res["pool5"]), 5)
            # bootstrap won all_target dev RMS (0.5 meV < 1.2 meV)
            self.assertEqual(res["selected"]["all_target"]["receipt"]["source"], "bootstrap")
            self.assertAlmostEqual(res["selected"]["all_target"]["receipt"]["development"]["all_target"]["RMS_meV"], 0.5, places=6)
            # SEEDS[0] won min_omega (8.0 < 8.5)
            self.assertEqual(res["selected"]["min_omega"]["receipt"]["seed"], SEEDS[0])
            # coarse selected SEEDS[1] (Omega 7.0)
            self.assertEqual(res["coarse_selected"]["seed"], SEEDS[1])
            # bootstrap had no random seed and used mlwf_iterations=77
            boot_calls = [c for c in calls if c[3] is not None]
            self.assertEqual(len(boot_calls), 1)
            self.assertIsNone(boot_calls[0][2])
            self.assertEqual(boot_calls[0][4], 77)
            self.assertTrue((out / "all_target").is_symlink())
            self.assertTrue((out / "min_omega").is_symlink())


    def test_anisotropic_3d_axis_order_and_nyquist_weights(self):
        # Verify distinct even axes (4, 6, 2) preserve Julia/Python k-order and exact Nyquist splitting
        mesh = (4, 6, 2)
        tx = np.array([[0.3, 0.05], [0.05, -0.2]])
        ty = np.array([[-0.15, 0.08], [0.08, 0.25]])
        tz = np.array([[0.12, -0.04], [-0.04, 0.18]])
        onsite = np.diag([-1.0, 0.7])
        def hk(k):
            return (onsite
                    + tx * (np.exp(2j*np.pi*k[0]) + np.exp(-2j*np.pi*k[0]))
                    + ty * (np.exp(2j*np.pi*k[1]) + np.exp(-2j*np.pi*k[1]))
                    + tz * (np.exp(2j*np.pi*k[2]) + np.exp(-2j*np.pi*k[2])))
        ks = ao_bloch_seed.grid(mesh)
        # Verify exact outer-to-inner loop order (kx, ky, kz) matching kmesh.jl:constructmeshkpts
        self.assertEqual(len(ks), 48)
        self.assertTrue(np.allclose(ks[0], [0.0, 0.0, 0.0]))
        self.assertTrue(np.allclose(ks[1], [0.0, 0.0, 0.5]))
        self.assertTrue(np.allclose(ks[2], [0.0, 1/6, 0.0]))
        self.assertTrue(np.allclose(ks[12], [0.25, 0.0, 0.0]))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            with h5py.File(d / "H_k_wann.h5", "w") as f:
                f["H_k_wann"] = np.array([hk(k).T for k in ks])
            m = Model(d, mesh=mesh)
            # Check total Nyquist weight conservation on R=(0,0,0) and off-grid eigenvalues
            rng = np.random.default_rng(777)
            q = rng.random((30, 3))
            ref = np.array([np.linalg.eigvalsh(hk(k)) for k in q])
            pred = m.bands(q)
            self.assertLess(np.max(np.abs(pred - ref)), 1e-12)


if __name__ == "__main__":
    unittest.main()
