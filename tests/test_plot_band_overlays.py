"""Unit tests for tools/plot_band_overlays.py (reuses physics.wannier_io)."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from physics.wannier_io import eval_hr_bloch, write_wannier_hr
from tools import plot_band_overlays as pbo


def _make_toy_hr(model_dir: Path, ef: float = 5.0) -> Path:
    """Create a 2-band tight-binding wannier90_hr.dat via physics.wannier_io."""
    ks = np.array([[i / 2.0, j / 2.0, 0.0] for i in range(2) for j in range(2)], dtype=np.float64)
    H_k = []
    for kx, ky, _ in ks:
        c = np.cos(2 * np.pi * kx) + np.cos(2 * np.pi * ky)
        H_k.append(np.array([[ef - 0.10 + 0.05 * c, 0.02], [0.02, ef + 0.10 - 0.04 * c]], dtype=np.complex128))
    hr_path = model_dir / "wannier90_hr.dat"
    write_wannier_hr(hr_path, H_k, ks, (2, 2, 1))
    return hr_path


def _write_csv(csv_path: Path, rows: list[dict[str, str]]) -> None:
    cols = ["system", "category", "n_atoms", "ao_dim", "wannier_dim", "compression_ratio",
            "h_version", "target_bands", "target_bandwidth_ev", "build_kmesh", "n_offgrid_k",
            "rms_mev", "p95_mev", "max_mev", "spurious_bands", "missing_bands", "data_dir", "status"]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


class TestPlotBandOverlays(unittest.TestCase):
    def test_reuses_physics_wannier_io(self) -> None:
        self.assertIs(pbo.read_wannier_hr, sys.modules["physics.wannier_io"].read_wannier_hr)
        self.assertIs(pbo.eval_hr_bloch, sys.modules["physics.wannier_io"].eval_hr_bloch)

    def test_format_helpers_and_ylim(self) -> None:
        self.assertEqual(pbo.format_tick_label("G"), r"$\Gamma$")
        self.assertEqual(pbo.format_tick_label("K"), "K")
        self.assertEqual(pbo.format_mev(0.0), "0.0000")
        self.assertEqual(pbo.format_mev(0.0475), "0.0475")
        self.assertEqual(pbo.format_mev(3.458), "3.46")
        self.assertEqual(pbo.format_mev(28.14), "28.1")
        y0, y1 = pbo.compute_ylim((-0.01, 0.01))
        self.assertLess(y0, -0.02)
        self.assertGreater(y1, 0.02)

    def test_kpath_plus_offgrid_and_offgrid_sorted_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            m_kp = root / "m_kp"
            m_og = root / "m_og"
            ev_dir = root / "evals"
            out_dir = root / "out"
            for d in (m_kp, m_og, ev_dir):
                d.mkdir(parents=True)

            ef = 5.0
            hr1 = _make_toy_hr(m_kp, ef=ef)
            hr2 = _make_toy_hr(m_og, ef=ef)
            _, R, deg, H_R = pbo.read_wannier_hr(hr1)

            # High-symmetry k-path reference.json for m_kp
            kp_pts = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
            s_dist = [0.0, 0.25, 0.5, 1.0]
            e_kp = eval_hr_bloch(R, deg, H_R, kp_pts)
            (m_kp / "reference.json").write_text(json.dumps({
                "path_name": "2D_hex_G-M-G", "points": kp_pts.tolist(), "s_dist": s_dist,
                "tick_positions": [0.0, 0.5, 1.0], "tick_labels": ["G", "M", "G"],
                "ref_full": e_kp.tolist(), "ef": ef, "true_ef": ef,
            }), encoding="utf-8")

            # Off-grid ao_ref.json + eval_offgrid.json for both models
            og_kpts = np.array([[0.13, 0.27, 0.0], [0.37, 0.11, 0.0], [0.41, 0.39, 0.0]])
            e_og = eval_hr_bloch(R, deg, H_R, og_kpts)
            for name, mdir, rms_val in (("ToyKpath", m_kp, 0.12), ("ToyDefect", m_og, 0.0)):
                ao_p = ev_dir / f"{name}.ao_ref.json"
                ao_p.write_text(json.dumps({"kpoints": og_kpts.tolist(), "ao_full_eV": e_og.tolist(), "ef_eV": ef}), encoding="utf-8")
                (ev_dir / f"{name}.eval_offgrid.json").write_text(json.dumps({
                    "metadata": {"system": name, "data_dir": str(mdir)},
                    "ao_reference": {"source": str(ao_p)},
                    "metrics": {"ef_eV": ef, "rms_mev": rms_val, "target_window_rel_ef_eV": [-0.2, 0.2]},
                }), encoding="utf-8")
            # Add a stale competing eval JSON with different RMS to verify tie-breaker
            (ev_dir / "ToyKpath_stale.eval_offgrid.json").write_text(json.dumps({
                "metadata": {"system": "ToyKpath", "data_dir": str(m_kp)},
                "ao_reference": {"source": str(ev_dir / "ToyKpath.ao_ref.json")},
                "metrics": {"ef_eV": ef, "rms_mev": 99.9, "target_window_rel_ef_eV": [-2.0, 2.0]},
            }), encoding="utf-8")

            csv_path = root / "results.csv"
            _write_csv(csv_path, [
                {"system": "ToyKpath", "category": "2D_moire", "n_atoms": "100", "ao_dim": "1000", "wannier_dim": "2",
                 "compression_ratio": "500.0", "h_version": "v1", "target_bands": "2 bands", "target_bandwidth_ev": "0.2",
                 "build_kmesh": "2x2x1", "n_offgrid_k": "3", "rms_mev": "0.1200", "p95_mev": "0.1500", "max_mev": "0.2000",
                 "spurious_bands": "0", "missing_bands": "0", "data_dir": str(m_kp), "status": "evaluated"},
                {"system": "ToyDefect", "category": "2D_defect", "n_atoms": "200", "ao_dim": "2000", "wannier_dim": "2",
                 "compression_ratio": "1000.0", "h_version": "v1", "target_bands": "2 bands", "target_bandwidth_ev": "0.2",
                 "build_kmesh": "2x2x1", "n_offgrid_k": "3", "rms_mev": "0.0000", "p95_mev": "0.0000", "max_mev": "0.0000",
                 "spurious_bands": "0", "missing_bands": "0", "data_dir": str(m_og), "status": "evaluated"},
            ])

            rc = pbo.main(["--csv", str(csv_path), "--out-dir", str(out_dir), "--eval-search-root", str(ev_dir), "--dpi", "100"])
            self.assertEqual(rc, 0)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["n_systems"], 2)
            by_name = {s["system"]: s for s in manifest["systems"]}
            self.assertEqual(by_name["ToyKpath"]["plot_mode"], "kpath_plus_offgrid")
            self.assertEqual(by_name["ToyKpath"]["target_window_rel_ef_eV"], [-0.2, 0.2])
            self.assertEqual(by_name["ToyDefect"]["plot_mode"], "offgrid_sorted")
            for s in manifest["systems"]:
                self.assertTrue(Path(s["png_path"]).is_file())
                self.assertGreater(Path(s["png_path"]).stat().st_size, 1000)
            self.assertIn("2D_moire", manifest["summary_grids"])
            self.assertTrue(Path(manifest["summary_grids"]["2D_moire"]).is_file())

            # Test --system filter
            out2 = root / "out_single"
            rc2 = pbo.main(["--csv", str(csv_path), "--system", "ToyDefect", "--out-dir", str(out2),
                            "--eval-search-root", str(ev_dir), "--no-grids", "--dpi", "100"])
            self.assertEqual(rc2, 0)
            m2 = json.loads((out2 / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m2["n_systems"], 1)
            self.assertEqual(m2["summary_grids"], {})

    def test_kpath_csv_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "m_csv"
            mdir.mkdir()
            ef = 5.0
            hr = _make_toy_hr(mdir, ef=ef)
            _, R, deg, H_R = pbo.read_wannier_hr(hr)
            pts = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])
            eigs = eval_hr_bloch(R, deg, H_R, pts)
            ao_csv = root / "dense.csv"
            with ao_csv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["k_idx", "tag", "s_dist", "kx", "ky", "kz", "on_6x6_mesh", "ao_b0", "ao_b1"])
                for i, (tag, sd, om) in enumerate([("G_start", 0.0, 1), ("mid", 0.25, 0), ("M", 0.5, 1)]):
                    w.writerow([i, tag, sd, pts[i, 0], pts[i, 1], 0.0, om, eigs[i, 0], eigs[i, 1]])
            row = {"system": "ToyCSV", "category": "2D_moire", "n_atoms": "1000", "ao_dim": "10000", "wannier_dim": "2",
                   "compression_ratio": "5000.0", "n_offgrid_k": "1", "rms_mev": "0.05", "p95_mev": "0.05",
                   "max_mev": "0.05", "spurious_bands": "0", "missing_bands": "0", "data_dir": str(mdir)}
            ev_doc = {"metrics": {"ef_eV": ef, "target_emin_rel_ef_eV": -0.15, "target_emax_rel_ef_eV": 0.15}}
            ent = pbo.plot_system_overlay(row, None, ev_doc, ao_csv, root / "toy_csv.png", dpi=100)
            self.assertEqual(ent["plot_mode"], "kpath_csv_offgrid")
            self.assertEqual(ent["n_kpath_ao"], 3)
            self.assertTrue((root / "toy_csv.png").is_file())


    def test_wannier_kpath_plus_offgrid_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "m_moire_nog"
            mdir.mkdir()
            ef = 8.25
            hr = _make_toy_hr(mdir, ef=ef)
            _, R, deg, H_R = pbo.read_wannier_hr(hr)
            kpts = np.array([[0.11, 0.23, 0.0], [0.37, 0.19, 0.0], [0.43, 0.41, 0.0]])
            eigs = eval_hr_bloch(R, deg, H_R, kpts)
            ao_json = root / "ToyMoire.ao_ref.json"
            ao_json.write_text(json.dumps({"kpoints": kpts.tolist(), "ao_full_eV": eigs.tolist(), "ef_eV": ef}), encoding="utf-8")
            row = {"system": "ToyMoire", "category": "2D_moire", "n_atoms": "76", "ao_dim": "988", "wannier_dim": "2",
                   "compression_ratio": "494.0", "n_offgrid_k": "3", "rms_mev": "0.12", "p95_mev": "0.15",
                   "max_mev": "0.20", "spurious_bands": "0", "missing_bands": "0", "data_dir": str(mdir)}
            ev_doc = {"metrics": {"ef_eV": ef, "target_window_rel_ef_eV": [-0.3, 0.3]}}
            ent = pbo.plot_system_overlay(row, None, ev_doc, ao_json, root / "toy_moire.png", dpi=100)
            self.assertEqual(ent["plot_mode"], "wannier_kpath_plus_offgrid")
            self.assertEqual(ent["n_kpath_ao"], 0)
            self.assertEqual(ent["n_offgrid_k"], 3)
            self.assertTrue((root / "toy_moire.png").is_file())


    def test_match_eval_json_by_data_dir_and_rms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dd = "/tmp/fake/Diamond_4x4x4_NV"
            (root / "Diamond_4x4x4_NV.eval_offgrid.json").write_text(json.dumps(
                {"metadata": {"system": "Diamond_4x4x4_NV", "data_dir": dd}, "metrics": {"rms_mev": 40.15}}), "utf-8")
            (root / "Diamond_4x4x4_NV_ingap.eval_offgrid.json").write_text(json.dumps(
                {"metadata": {"system": "Diamond_4x4x4_NV_ingap", "data_dir": dd}, "metrics": {"rms_mev": 1.3029}}), "utf-8")
            idx = pbo.index_eval_jsons([root])
            ep, ed = pbo.match_eval_json({"system": "Diamond_4x4x4_NV", "data_dir": dd, "rms_mev": "1.3029"}, idx)
            self.assertIsNotNone(ep)
            self.assertEqual(ep.name, "Diamond_4x4x4_NV_ingap.eval_offgrid.json")
            self.assertAlmostEqual(ed["metrics"]["rms_mev"], 1.3029, places=4)


if __name__ == "__main__":
    unittest.main()
