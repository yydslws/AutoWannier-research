#!/usr/bin/env python3
"""Unit tests for tools/bench_perf.py."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_perf as bp
import eval_offgrid as eo


def _write_synthetic_hr_dat(path: Path, nw: int = 4) -> None:
    """Write a Hermitian 2D nearest-neighbor wannier90_hr.dat for testing."""
    r_vecs = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    nr = len(r_vecs)
    rng = np.random.default_rng(42)
    h0 = rng.normal(size=(nw, nw))
    h0 = 0.5 * (h0 + h0.T)
    hx = rng.normal(scale=0.1, size=(nw, nw)) + 1j * rng.normal(scale=0.05, size=(nw, nw))
    hy = rng.normal(scale=0.1, size=(nw, nw)) + 1j * rng.normal(scale=0.05, size=(nw, nw))
    mats = [h0, hx, hx.conj().T, hy, hy.conj().T]

    lines = [
        "synthetic test wannier90_hr.dat\n",
        f"{nw}\n",
        f"{nr}\n",
        " ".join(["1"] * nr) + "\n",
    ]
    for r, mat in zip(r_vecs, mats):
        for n in range(nw):
            for m in range(nw):
                val = mat[m, n]
                lines.append(
                    f"{r[0]:5d}{r[1]:5d}{r[2]:5d}{m+1:5d}{n+1:5d}{val.real:14.8f}{val.imag:14.8f}\n"
                )
    path.write_text("".join(lines), encoding="utf-8")


class TestBenchPerf(unittest.TestCase):
    def test_band_path_200_shapes_and_endpoints(self) -> None:
        p2 = bp.generate_band_path_200("hex2d", 200)
        self.assertEqual(p2.shape, (200, 3))
        np.testing.assert_allclose(p2[0], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(p2[-1], [0.0, 0.0, 0.0])

        p3 = bp.generate_band_path_200("cubic3d", 200)
        self.assertEqual(p3.shape, (200, 3))
        np.testing.assert_allclose(p3[0], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(p3[-1], [0.5, 0.0, 0.0])

    def test_dos_kmesh_counts(self) -> None:
        g = bp.generate_dos_kmesh([10, 10, 1])
        self.assertEqual(g.shape, (100, 3))
        self.assertTrue(np.all(g[:, 2] == 0.0))
        g3 = bp.generate_dos_kmesh([4, 4, 4])
        self.assertEqual(g3.shape, (64, 3))

    def test_trs_kmesh_counts(self) -> None:
        self.assertEqual(bp.count_trs_kmesh_points([6, 6, 1]), (4, 16))
        self.assertEqual(bp.count_trs_kmesh_points([3, 3, 1]), (1, 4))
        self.assertEqual(bp.count_trs_kmesh_points([3, 3, 3]), (1, 13))
        self.assertEqual(bp.count_trs_kmesh_points([4, 4, 1]), (4, 6))

    def test_time_v_and_pbs_mem_parsers(self) -> None:
        sample = """
\tCommand being timed: "python test.py"
\tUser time (seconds): 12.34
\tSystem time (seconds): 1.23
\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:05.50
\tMaximum resident set size (kbytes): 2097152
"""
        parsed = bp.parse_time_v_stderr(sample)
        self.assertAlmostEqual(parsed["max_rss_gb"], 2.0, places=6)
        self.assertAlmostEqual(parsed["wall_s"], 65.5, places=6)
        self.assertAlmostEqual(parsed["user_s"], 12.34, places=6)

        self.assertAlmostEqual(bp.parse_pbs_mem_to_gb("1048576kb"), 1.0, places=6)
        self.assertAlmostEqual(bp.parse_pbs_mem_to_gb("22.84gb"), 22.84, places=6)
        self.assertAlmostEqual(bp.parse_pbs_mem_to_gb("512mb"), 0.5, places=6)

    def test_speedup_and_breakeven_formulas(self) -> None:
        t_ao = bp.estimate_cold_ao_task_time(200, ao_load_s=5.0, ao_first_k_s=15.0, ao_steady_k_s=10.0)
        self.assertAlmostEqual(t_ao, 5.0 + 15.0 + 199 * 10.0, places=6)
        sp = bp.compute_task_speedups(
            t_ao_total_s=t_ao,
            t_w_total_s=0.3,
            t_build_s=100.0,
            t_ao_per_k_s=10.0,
            t_w_per_k_s=0.001,
        )
        self.assertAlmostEqual(sp["speedup_post"], t_ao / 0.3, places=6)
        self.assertAlmostEqual(sp["speedup_total"], t_ao / 100.3, places=6)
        self.assertAlmostEqual(sp["nk_breakeven"], 100.0 / (10.0 - 0.001), places=6)

        t_ao_g = bp.estimate_cold_ao_task_time(
            1, ao_load_s=2.0, ao_first_k_s=20.0, ao_steady_k_s=15.0, is_gamma_only=True, ao_gamma_s=5.0
        )
        self.assertAlmostEqual(t_ao_g, 7.0, places=6)
        sp_g = bp.compute_task_speedups(t_ao_g, 0.05, 500.0, 15.0, 0.0005)
        self.assertLess(sp_g["speedup_total"], 1.0)
        self.assertGreater(sp_g["speedup_post"], 100.0)

    def test_hr_loader_and_batched_eval_match_eval_offgrid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hr = Path(td) / "wannier90_hr.dat"
            _write_synthetic_hr_dat(hr, nw=6)
            nw1, R1, d1, H1 = bp.load_hr_dat_fast(hr)
            nw2, R2, d2, H2 = eo.load_hr_dat(hr)
            self.assertEqual(nw1, nw2)
            np.testing.assert_allclose(R1, R2)
            np.testing.assert_allclose(d1, d2)
            np.testing.assert_allclose(H1, H2)

            kpts = bp.generate_band_path_200("hex2d", 200)
            e1 = bp.eval_wannier_batched(R1, d1, H1, kpts, batch_size=37)
            e2 = eo.eval_wannier_bands(R2, d2, H2, kpts)
            np.testing.assert_allclose(e1, e2, atol=1e-12)

    def test_warm_vs_cold_report_reconstruction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            rep = {
                "elapsed_seconds": 510.0,
                "reference_seconds": 10.0,
                "overlap_seconds": 1.0,
                "kmesh": [6, 6, 1],
                "input_dimension": 100000,
                "num_wann": 32,
            }
            (mdir / "report.json").write_text(json.dumps(rep), encoding="utf-8")
            ao_bench = {
                "status": "ok",
                "ao_load_s": 5.0,
                "ao_gamma_s": 10.0,
                "ao_first_general_k_s": 120.0,
                "ao_steady_general_k_s": 100.0,
                "peak_mem_gb": 30.0,
            }
            info = bp.extract_build_info_from_report(mdir, ao_bench=ao_bench)
            self.assertTrue(info["was_warm_cache_report"])
            self.assertEqual(info["source"], "reconstructed_single_node_cold")
            self.assertAlmostEqual(info["build_time_s"], 2165.0, places=6)

            rep["elapsed_seconds"] = 2100.0
            rep["reference_seconds"] = 1600.0
            (mdir / "report.json").write_text(json.dumps(rep), encoding="utf-8")
            info2 = bp.extract_build_info_from_report(mdir, ao_bench=ao_bench)
            self.assertFalse(info2["was_warm_cache_report"])
            self.assertEqual(info2["source"], "existing_cold_report")
            self.assertAlmostEqual(info2["build_time_s"], 2100.0, places=6)

    def test_cold_wannier_subprocess_and_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            hr = td_p / "wannier90_hr.dat"
            _write_synthetic_hr_dat(hr, nw=4)
            w1 = bp.run_wannier_task_cold(hr, "T1", crystal="hex2d", n_path=50, threads=1)
            self.assertEqual(w1["status"], "ok")
            self.assertEqual(w1["n_k"], 50)
            self.assertGreater(w1["t_total_cold_s"], 0.0)
            self.assertIsNotNone(w1["peak_mem_gb"])

            w3 = bp.run_wannier_task_cold(hr, "T3", threads=1)
            self.assertEqual(w3["status"], "ok")
            self.assertEqual(w3["n_k"], 1)

            fake = {
                "schema_version": "perf_bench_v1",
                "system": "MoS2_8x8_Vs",
                "n_atoms": 191,
                "ao_dim": 2867,
                "wannier_dim": 16,
                "compression_ratio": 179.19,
                "file_sizes": {"hs_total_mb": 28.5, "hr_dat_mb": 0.35},
                "deeph_umm_inference": {"time_s": 33.1, "status": "recorded"},
                "ao_benchmark": {"status": "ok", "ao_steady_general_k_s": 2.5},
                "build_benchmark": {"build_time_s": 120.0},
                "peak_memory_gb": {"ao_gb": 1.2, "build_gb": 1.5, "wannier_gb": 0.1},
                "tasks": {
                    "T1": {"n_k": 200, "t_w_per_k_s": 1e-4, "speedup_post": 5000.0, "speedup_total": 4.1, "nk_breakeven": 48.0},
                    "T3": {"n_k": 1, "t_w_per_k_s": 1e-4, "speedup_post": 100.0, "speedup_total": 0.015, "nk_breakeven": 48.0},
                },
                "results_csv_metrics": {"system": "MoS2_8x8_Vs", "ao_time_per_k_s": 2.5},
            }
            (td_p / "MoS2_8x8_Vs.json").write_text(json.dumps(fake), encoding="utf-8")
            out_j = td_p / "perf_bench_summary.json"
            out_m = td_p / "summary.md"
            agg = bp.aggregate_results(td_p, out_j, out_m, query_pbs=False)
            self.assertEqual(agg["n_systems"], 1)
            self.assertTrue(out_m.exists())
            self.assertIn("MoS2_8x8_Vs", out_m.read_text(encoding="utf-8"))



    def test_hamiltonian_h5_and_toml_section_rewrite(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "hamiltonian.h5").write_bytes(b"0" * 1024)
            (d / "overlap.h5").write_bytes(b"1" * 2048)
            fs = bp.measure_file_sizes(d, None)
            self.assertEqual(fs["h_file"], "hamiltonian.h5")
            self.assertEqual(fs["hs_total_bytes"], 3072)

        raw = "fermi_energy_eV = 8.0\nexport_wannier90 = false\n\n[subspace]\nmax_iters = 500\n"
        out = bp.rewrite_toml_for_cold_build(raw, Path("/tmp/fresh_cache"))
        lines = out.splitlines()
        cache_idx = next(i for i, l in enumerate(lines) if l.startswith("eigen_cache_dir ="))
        sec_idx = next(i for i, l in enumerate(lines) if l.strip() == "[subspace]")
        self.assertLess(cache_idx, sec_idx)
        self.assertIn("export_wannier90 = true", lines)


    def test_report_cache_stats_cold_and_peak_rss_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            rep = {
                "elapsed_seconds": 800.0,
                "reference_seconds": 176.0,
                "overlap_seconds": 9.4,
                "kmesh": [4, 4, 4],
                "input_dimension": 6643,
                "num_wann": 6,
                "cache_stats": {"eigen_misses": 50, "eigen_hits": 8},
                "peak_julia_rss_bytes": int(6.0 * (1024 ** 3)),
            }
            (mdir / "report.json").write_text(json.dumps(rep), encoding="utf-8")
            ao_bench = {
                "status": "ok",
                "ao_load_s": 5.0,
                "ao_gamma_s": 20.0,
                "ao_first_general_k_s": 25.0,
                "ao_steady_general_k_s": 21.0,
                "peak_mem_gb": 3.5,
            }
            info = bp.extract_build_info_from_report(mdir, ao_bench=ao_bench)
            self.assertFalse(info["was_warm_cache_report"])
            self.assertEqual(info["source"], "existing_cold_report")
            self.assertAlmostEqual(info["build_time_s"], 800.0, places=6)
            self.assertAlmostEqual(info["peak_mem_gb"], 6.0, places=4)

if __name__ == "__main__":
    unittest.main()
