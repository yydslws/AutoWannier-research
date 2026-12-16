#!/usr/bin/env python3
"""Unit tests for tools/audit_perf_provenance.py."""

from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import audit_perf_provenance as ap


class TestAuditPerfProvenance(unittest.TestCase):
    def test_parse_time_v_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "time_v.txt"
            p.write_text(
                "\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:02:03\n"
                "\tMaximum resident set size (kbytes): 4194304\n"
                "\tExit status: 0\n",
                encoding="utf-8",
            )
            w, rss, rc = ap.parse_time_v_file(p)
            self.assertAlmostEqual(w, 3723.0)
            self.assertAlmostEqual(rss, 4.0)
            self.assertEqual(rc, 0)

    def test_cache_freshness_detects_cold_vs_warm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cdir = td_p / "cache"
            cdir.mkdir()
            rep_p = td_p / "report.json"
            rep = {"elapsed_seconds": 300.0, "cache": str(cdir)}
            rep_p.write_text(json.dumps(rep), encoding="utf-8")
            now = rep_p.stat().st_mtime

            # Cold: h5 created during run
            f1 = cdir / "k1.h5"
            f1.write_bytes(b"x")
            os.utime(f1, (now - 50, now - 50))
            res_cold = ap.inspect_cache_freshness(rep_p, rep)
            self.assertTrue(res_cold["is_empty_cache_cold"])
            self.assertEqual(res_cold["pre_existing"], 0)

            # Warm: h5 pre-existed 1 hour earlier
            f2 = cdir / "k0.h5"
            f2.write_bytes(b"y")
            os.utime(f2, (now - 3600, now - 3600))
            res_warm = ap.inspect_cache_freshness(rep_p, rep)
            self.assertFalse(res_warm["is_empty_cache_cold"])
            self.assertEqual(res_warm["pre_existing"], 1)

    def test_annotate_summary_separates_measured_extrapolated_reconstructed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            sample = {
                "systems": [
                    {
                        "system": "TBG1084", "n_atoms": 1084, "ao_dim": 14092, "wannier_dim": 32, "compression_ratio": 440.38,
                        "file_sizes": {"hs_total_mb": 180.3, "hr_dat_mb": 3.19},
                        "deeph_umm_inference": {"time_s": 191.2, "status": "recorded"},
                        "ao_benchmark": {"ao_steady_general_k_s": 38.17, "n_general_k_measured": 3},
                        "build_benchmark": {"build_time_s": 3154.0, "peak_mem_gb": 7.67},
                        "peak_memory_gb": {"ao_gb": 5.82, "build_gb": 7.67, "wannier_gb": 0.06},
                        "tasks": {
                            "T1": {"n_k": 200, "t_ao_total_s": 7646.9, "t_w_total_cold_s": 0.12, "t_w_per_k_s": 9e-5},
                            "T2": {"n_k": 14400, "t_ao_total_s": 549613.0, "t_w_total_cold_s": 1.15, "t_w_per_k_s": 7.5e-5},
                        },
                        "results_csv_metrics": {"system": "TBG1084", "interp_time_per_k_s": 9e-5},
                    },
                    {
                        "system": "hBN_72x72_Vb", "n_atoms": 10367, "ao_dim": 134771, "wannier_dim": 12, "compression_ratio": 11230.9,
                        "file_sizes": {"hs_total_mb": 1455.8, "hr_dat_mb": 0.14},
                        "deeph_umm_inference": {"time_s": 4565.2, "status": "recorded"},
                        "ao_benchmark": {"ao_steady_general_k_s": 708.94, "n_general_k_measured": 2},
                        "build_benchmark": {"build_time_s": 4812.68, "report_elapsed_s": 4812.68, "peak_mem_gb": 29.05},
                        "peak_memory_gb": {"ao_gb": 29.05, "build_gb": 29.05, "wannier_gb": 0.05},
                        "tasks": {
                            "T1": {"n_k": 200, "t_ao_total_s": 141800.9, "t_w_total_cold_s": 0.0127, "t_w_per_k_s": 3e-5},
                            "T3": {"n_k": 1, "t_ao_total_s": 311.77, "t_w_total_cold_s": 0.0188, "t_w_per_k_s": 3.2e-4},
                        },
                        "results_csv_metrics": {"system": "hBN_72x72_Vb", "interp_time_per_k_s": 3e-5},
                    },
                ]
            }
            inp = td_p / "in.json"
            out_j = td_p / "out.json"
            out_m = td_p / "out.md"
            inp.write_text(json.dumps(sample), encoding="utf-8")
            ann = ap.annotate_perf_bench_summary(inp, out_j, out_m)

            s0, s1 = ann["systems"]
            self.assertEqual(s0["build_benchmark"]["provenance"], ap.MEASURED)
            self.assertEqual(s0["tasks"]["T1"]["provenance"]["t_ao_total"], "外推(3k)")
            self.assertEqual(s0["tasks"]["T1"]["provenance"]["speedup_total"], ap.EXTRAPOLATED)

            self.assertEqual(s1["build_benchmark"]["provenance"], ap.RECONSTRUCTED)
            self.assertAlmostEqual(s1["build_benchmark"]["build_time_s"], 6460.68, places=2)
            self.assertEqual(s1["tasks"]["T3"]["provenance"]["t_ao_total"], ap.MEASURED)
            self.assertEqual(s1["tasks"]["T3"]["provenance"]["speedup_post"], ap.MEASURED)
            self.assertEqual(s1["tasks"]["T3"]["provenance"]["speedup_total"], ap.RECONSTRUCTED)
            self.assertIn("[重构]", out_m.read_text(encoding="utf-8"))

    def test_audit_csv_uses_fresh_override_and_recon(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            csv_p = td_p / "results.csv"
            with csv_p.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=["system", "ao_time_per_k_s", "build_time_s", "interp_time_per_k_s", "peak_mem_gb", "data_dir"])
                w.writeheader()
                w.writerow({"system": "GaP_4x4x4", "ao_time_per_k_s": "7.27", "build_time_s": "882.34", "interp_time_per_k_s": "0.0001", "peak_mem_gb": "7.91", "data_dir": ""})
                w.writerow({"system": "MoS2_58x58_VS", "ao_time_per_k_s": "1569.62", "build_time_s": "", "interp_time_per_k_s": "0.00001", "peak_mem_gb": "11.93", "data_dir": ""})

            runs = td_p / "runs"
            (runs / "GaP_4x4x4" / "model").mkdir(parents=True)
            (runs / "GaP_4x4x4" / "model" / "report.json").write_text(json.dumps({"elapsed_seconds": 321.5, "reference_seconds": 95.0}), encoding="utf-8")
            (runs / "GaP_4x4x4" / "model" / "wannier90_hr.dat").write_text("stub", encoding="utf-8")
            (runs / "GaP_4x4x4" / "time_v.txt").write_text("\tMaximum resident set size (kbytes): 6291456\n\tExit status: 0\n", encoding="utf-8")

            res = ap.audit_csv_rows(csv_p, cold_runs_dir=runs)
            self.assertEqual(res["counts"]["measured_cold"], 1)
            self.assertEqual(res["counts"]["reconstructed_cold"], 1)
            self.assertEqual(res["counts"]["unresolved"], 0)
            self.assertEqual(res["counts"]["patches_count"], 2)


if __name__ == "__main__":
    unittest.main()
