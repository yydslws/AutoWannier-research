"""Unit tests for tools/eval_offgrid.py and tools/update_results_csv.py."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import eval_offgrid as eo
import update_results_csv as urc


def _write_synthetic_2band_hr(path: Path, eps: tuple[float, float] = (1.0, 2.0), t: float = -0.25) -> None:
    """Write a 2-band 2D square-lattice tight-binding wannier90_hr.dat.

    Exact dispersion: E_b(k) = eps[b] + 2*t*(cos(2*pi*kx) + cos(2*pi*ky)).
    """
    r_vecs = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    nw = 2
    nr = len(r_vecs)
    lines = [
        "synthetic 2-band tight binding",
        str(nw),
        str(nr),
        " ".join(["1"] * nr),
    ]
    for r in r_vecs:
        for n in range(1, nw + 1):
            for m in range(1, nw + 1):
                re = 0.0
                if r == (0, 0, 0) and m == n:
                    re = eps[m - 1]
                elif r != (0, 0, 0) and m == n:
                    re = t
                lines.append(f"{r[0]:5d} {r[1]:5d} {r[2]:5d} {m:5d} {n:5d} {re:16.10f} {0.0:16.10f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestOffGridKPoints(unittest.TestCase):
    def test_is_on_kmesh_2d_and_3d(self):
        self.assertTrue(eo.is_on_kmesh([0.0, 0.0, 0.0], (6, 6, 1)))
        self.assertTrue(eo.is_on_kmesh([1.0 / 3.0, 1.0 / 3.0, 0.0], (6, 6, 1)))
        self.assertTrue(eo.is_on_kmesh([-1.0 / 6.0, 5.0 / 6.0, 0.0], (6, 6, 1)))
        self.assertFalse(eo.is_on_kmesh([0.1, 0.2, 0.0], (6, 6, 1)))
        self.assertFalse(eo.is_on_kmesh([1.0 / 3.0, 1.0 / 3.0, 0.0], (4, 4, 1)))
        self.assertTrue(eo.is_on_kmesh([0.25, 0.5, 0.75], (4, 4, 4)))
        self.assertFalse(eo.is_on_kmesh([0.25, 0.5, 0.125], (4, 4, 4)))

    def test_generate_offgrid_zero_overlap_random_and_halton(self):
        kmesh = (6, 6, 1)
        excl = np.array([
            [0.123456, 0.234567, 0.0],
            [0.333333, 0.0, 0.0],
            [0.41, 0.19, 0.0],
        ])
        for mode in ("random", "halton"):
            kpts1 = eo.generate_offgrid_kpoints(kmesh, n_k=15, exclude_kpts=excl, mode=mode, seed=1234)
            kpts2 = eo.generate_offgrid_kpoints(kmesh, n_k=15, exclude_kpts=excl, mode=mode, seed=1234)
            self.assertEqual(kpts1.shape, (15, 3))
            np.testing.assert_allclose(kpts1, kpts2)
            # Non-periodic z axis must remain 0.0
            np.testing.assert_allclose(kpts1[:, 2], 0.0)
            for k in kpts1:
                self.assertFalse(eo.is_on_kmesh(k, kmesh))
                self.assertFalse(eo.is_excluded_kpoint(k, excl, check_trs=True))

    def test_filter_offgrid_excludes_mesh_selection_trs_and_duplicates(self):
        kmesh = (4, 4, 1)
        sel = np.array([[0.15, 0.35, 0.0]])
        cands = np.array([
            [0.0, 0.0, 0.0],         # on build mesh
            [0.25, 0.5, 0.0],        # on build mesh
            [0.15, 0.35, 0.0],       # exact selection overlap
            [0.85, 0.65, 0.0],       # TRS (-k mod 1) overlap with selection
            [0.11, 0.29, 0.0],       # valid off-grid
            [0.11, 0.29, 0.0],       # duplicate
            [0.37, 0.61, 0.0],       # valid off-grid
        ])
        kept, audit = eo.filter_offgrid_kpoints(cands, kmesh, exclude_kpts=sel, check_trs=True, strict=False)
        self.assertEqual(kept, [4, 6])
        self.assertEqual(audit["n_excluded_build_mesh"], 2)
        self.assertEqual(audit["n_excluded_selection"], 2)
        self.assertEqual(audit["n_excluded_duplicate"], 1)
        self.assertEqual(audit["n_offgrid_k"], 2)

        with self.assertRaises(ValueError):
            eo.filter_offgrid_kpoints(cands, kmesh, exclude_kpts=sel, check_trs=True, strict=True)


class TestMatchingAndScoring(unittest.TestCase):
    def test_match_1to1_agrees_with_linear_sum_assignment(self):
        rng = np.random.default_rng(7)
        for m, n in [(4, 10), (8, 8), (6, 4), (16, 32)]:
            ao = np.sort(rng.normal(0.0, 1.0, size=m))
            wan = np.sort(rng.normal(0.0, 1.0, size=n))
            i_dp, j_dp = eo.match_1to1_order_preserving(ao, wan)
            cost = np.abs(ao[:, None] - wan[None, :])
            i_ls, j_ls = linear_sum_assignment(cost)
            self.assertEqual(len(i_dp), min(m, n))
            self.assertTrue(np.all(np.diff(i_dp) > 0))
            self.assertTrue(np.all(np.diff(j_dp) > 0))
            self.assertAlmostEqual(
                float(np.sum(np.abs(ao[i_dp] - wan[j_dp]))),
                float(np.sum(cost[i_ls, j_ls])),
                places=12,
            )

    def test_no_global_energy_shift_and_ef_zero(self):
        kpts = np.array([[0.11, 0.22, 0.0], [0.33, 0.44, 0.0]])
        ao = [[8.10, 8.20, 8.30, 8.40], [8.15, 8.25, 8.35, 8.45]]
        # Constant +50 meV shift must NOT be removed
        wan = [[x + 0.050 for x in row] for row in ao]
        res1 = eo.score_offgrid_spectra(kpts, ao, wan, ef_eV=8.30)
        res2 = eo.score_offgrid_spectra(kpts, ao, wan, ef_eV=0.0)

        self.assertFalse(res1["global_energy_shift_applied"])
        self.assertEqual(res1["energy_zero"], "E_F")
        self.assertAlmostEqual(res1["rms_mev"], 50.0, places=6)
        self.assertAlmostEqual(res1["p95_mev"], 50.0, places=6)
        self.assertAlmostEqual(res1["max_mev"], 50.0, places=6)
        self.assertAlmostEqual(res1["mean_signed_err_mev"], 50.0, places=6)
        self.assertAlmostEqual(res1["target_bandwidth_ev"], 0.35, places=6)
        self.assertAlmostEqual(res1["target_emin_rel_ef_eV"], -0.20, places=6)
        self.assertAlmostEqual(res1["target_emax_rel_ef_eV"], 0.15, places=6)
        # Error metrics & bandwidth are invariant to choice of energy zero E_F
        self.assertAlmostEqual(res1["rms_mev"], res2["rms_mev"], places=6)
        self.assertAlmostEqual(res1["target_bandwidth_ev"], res2["target_bandwidth_ev"], places=6)

    def test_spurious_and_missing_bands_band_index_mode(self):
        kpts = np.array([[0.13, 0.27, 0.0], [0.41, 0.19, 0.0]])
        # k0: 1 spurious ghost inside [0.0, 0.30] at 0.15; 1 remote state outside at 1.0 (not spurious)
        # k1: only 2 Wannier bands for 4 AO targets -> 2 missing bands
        ao = [[0.0, 0.10, 0.20, 0.30], [0.0, 0.10, 0.20, 0.30]]
        wan = [[0.0, 0.10, 0.15, 0.20, 0.30, 1.00], [0.0, 0.10]]
        res = eo.score_offgrid_spectra(kpts, ao, wan, ef_eV=0.15, target_window_eV=None)
        self.assertEqual(res["spurious_bands"], 1)
        self.assertEqual(res["spurious_k_points"], 1)
        self.assertEqual(res["missing_bands"], 2)
        self.assertAlmostEqual(res["rms_mev"], 0.0, places=6)

    def test_window_mode_symmetric_spurious_and_boundary_diagnostic(self):
        kpts = np.array([[0.13, 0.27, 0.0]])
        win = (1.0, 2.0)
        ao_target = [[1.20, 1.80]]
        # Inside [1.0, 2.0], w_in has 4 bands (1.20, 1.50, 1.80, 1.995) vs 2 AO targets -> spurious_bands == 2
        # (1.995 is also flagged in boundary_crossing_states diagnostic, NOT subtracted from spurious_bands)
        ao_full = [[0.50, 1.20, 1.80, 2.01]]
        wan = [[0.50, 1.20, 1.50, 1.80, 1.995, 2.50]]
        res = eo.score_offgrid_spectra(
            kpts, ao_target, wan, ef_eV=1.5, target_window_eV=win, ao_full_list=ao_full
        )
        self.assertEqual(res["matching_window_policy"], "strict_target_window")
        self.assertEqual(res["spurious_bands"], 2)
        self.assertEqual(res["boundary_crossing_states"], 1)
        self.assertEqual(res["missing_bands"], 0)
        self.assertAlmostEqual(res["rms_mev"], 0.0, places=6)

    def test_escaped_wannier_bands_report_missing_even_when_nw_ge_ntarget(self):
        # Regression test: wannier_dim (6) >= n_target (3), but 2 Wannier bands escape outside [1.0, 2.0].
        # Out-of-window Wannier states MUST NEVER match target AO states -> missing_bands must be 2!
        kpts = np.array([[0.13, 0.27, 0.0], [0.41, 0.19, 0.0]])
        win = (1.0, 2.0)
        ao_target = [[1.20, 1.50, 1.80], [1.20, 1.80]]
        # k0: only 1 Wannier state inside [1.0, 2.0] (1.50); 5 others sit outside -> missing_k0 = 2, spurious_k0 = 0
        # k1: 3 Wannier states inside [1.0, 2.0] vs 2 AO targets -> missing_k1 = 0, spurious_k1 = 1
        wan = [
            [0.20, 0.80, 1.50, 2.30, 2.80, 3.50],
            [0.40, 1.20, 1.55, 1.80, 2.60, 3.10],
        ]
        res = eo.score_offgrid_spectra(kpts, ao_target, wan, ef_eV=1.5, target_window_eV=win)
        self.assertEqual(res["missing_bands"], 2)
        self.assertEqual(res["missing_k_points"], 1)
        self.assertEqual(res["spurious_bands"], 1)
        self.assertEqual(res["spurious_k_points"], 1)
        self.assertEqual(res["n_matched_states"], 3)
        self.assertAlmostEqual(res["rms_mev"], 0.0, places=6)

        # Also verify band_index mode rejects far-escaped Wannier bands even when nw >= n_target
        ao_bi = [[0.0, 0.10, 0.20, 0.30]]
        wan_bi = [[0.0, 0.10, 0.20, 1.50]]  # nw=4 == n_target, but 4th band escaped far outside
        res_bi = eo.score_offgrid_spectra(kpts[:1], ao_bi, wan_bi, ef_eV=0.15, target_window_eV=None)
        self.assertEqual(res_bi["missing_bands"], 1)
        self.assertEqual(res_bi["n_matched_states"], 3)


class TestEndToEndAndCSV(unittest.TestCase):
    def test_hr_dat_and_end_to_end_cli_and_csv_upsert(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            model_dir = tmp / "synth_model"
            model_dir.mkdir()
            hr_path = model_dir / "wannier90_hr.dat"
            _write_synthetic_2band_hr(hr_path, eps=(1.0, 2.0), t=-0.25)

            # Verify exact analytical dispersion
            nw, R, deg, H = eo.load_hr_dat(hr_path)
            self.assertEqual(nw, 2)
            ktest = np.array([[0.13, 0.29, 0.0], [0.41, 0.07, 0.0]])
            ew = eo.eval_wannier_bands(R, deg, H, ktest)
            for idx, k in enumerate(ktest):
                disp = -0.5 * (np.cos(2 * np.pi * k[0]) + np.cos(2 * np.pi * k[1]))
                expected = np.sort([1.0 + disp, 2.0 + disp])
                np.testing.assert_allclose(ew[idx], expected, atol=1e-12)

            # Create report.json, reference.json, and precomputed AO reference JSON
            (model_dir / "report.json").write_text(json.dumps({
                "kmesh": [4, 4, 1],
                "fermi_energy_eV": 1.5,
                "input_dimension": 200,
                "num_wann": 2,
                "elapsed_seconds": 100.0,
                "peak_julia_rss_bytes": int(4.5 * (1024 ** 3)),
                "manual_solver_parameters": [],
            }), encoding="utf-8")
            (model_dir / "reference.json").write_text(json.dumps({
                "points": [[0.10, 0.20, 0.0], [0.0, 0.0, 0.0]],
            }), encoding="utf-8")

            # AO reference with 1 on-mesh point, 1 selection point, and 10 off-grid points (+2 meV diff)
            off_ks = eo.generate_offgrid_kpoints((4, 4, 1), n_k=10, exclude_kpts=np.array([[0.10, 0.20, 0.0]]), seed=99)
            all_ks = np.vstack([[[0.0, 0.0, 0.0], [0.10, 0.20, 0.0]], off_ks])
            ao_e = (eo.eval_wannier_bands(R, deg, H, all_ks) - 0.002).tolist()
            ao_ref_path = tmp / "ao_ref.json"
            ao_ref_path.write_text(json.dumps({
                "kpoints": all_ks.tolist(),
                "ao_target_eV": ao_e,
                "ao_full_eV": ao_e,
                "ao_time_per_k_s": 10.0,
                "n_ao": 200,
                "n_atoms": 20,
                "solver_backend": "synthetic",
            }), encoding="utf-8")

            out_json = model_dir / "eval_offgrid.json"
            csv_path = tmp / "results.csv"

            rc = eo.main([
                "--model-dir", str(model_dir),
                "--ao-ref", str(ao_ref_path),
                "--system", "Synth2D",
                "--category", "2D_test",
                "--h-version", "synth_v1",
                "--out-json", str(out_json),
                "--update-csv", str(csv_path),
            ])
            self.assertEqual(rc, 0)
            res = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(res["kpoint_audit"]["n_excluded_build_mesh"], 1)
            self.assertEqual(res["kpoint_audit"]["n_excluded_selection"], 1)
            self.assertEqual(res["metrics"]["n_offgrid_k"], 10)
            self.assertAlmostEqual(res["metrics"]["rms_mev"], 2.0, places=4)
            self.assertEqual(res["metrics"]["spurious_bands"], 0)
            self.assertEqual(res["metrics"]["missing_bands"], 0)

            # Validate CSV header & values
            self.assertEqual(urc.validate_csv(csv_path), [])
            rows = urc.load_csv(csv_path)
            self.assertEqual(len(rows), 1)
            r0 = rows[0]
            self.assertEqual(r0["system"], "Synth2D")
            self.assertEqual(r0["ao_dim"], "200")
            self.assertEqual(r0["wannier_dim"], "2")
            self.assertEqual(r0["compression_ratio"], "100.00")
            self.assertEqual(r0["build_kmesh"], "4x4x1")
            self.assertEqual(r0["n_offgrid_k"], "10")
            self.assertEqual(r0["rms_mev"], "2.0000")
            self.assertTrue(float(r0["speedup_post"]) > 100.0)
            self.assertAlmostEqual(float(r0["nk_breakeven"]), 10.0, places=1)

            # Upsert preserving manual fields when omitted
            rc2 = urc.main([
                "--csv", str(csv_path),
                "--eval-json", str(out_json),
                "--manual-tuning", "custom_kmesh",
                "--status", "verified",
                "--validate",
            ])
            self.assertEqual(rc2, 0)
            # Re-upsert without manual overrides: should preserve custom_kmesh & verified
            urc.upsert_rows(csv_path, [{"system": "Synth2D", "rms_mev": 1.5, "ao_dim": 200, "wannier_dim": 2}])
            r1 = urc.load_csv(csv_path)[0]
            self.assertEqual(r1["manual_tuning"], "custom_kmesh")
            self.assertEqual(r1["status"], "verified")
            self.assertEqual(r1["category"], "2D_test")
            self.assertEqual(r1["rms_mev"], "1.5000")



    def test_invoke_julia_ao_solver_spec_and_solve_ef(self):
        from unittest import mock

        captured = {}
        def fake_run(cmd, check=True):
            spec_path = Path(cmd[3])
            out_path = Path(cmd[4])
            captured["spec"] = json.loads(spec_path.read_text(encoding="utf-8"))
            out_path.write_text(json.dumps({
                "kpoints": [[0.11, 0.22, 0.0]],
                "ao_target_eV": [[1.0, 2.0]],
                "ao_full_eV": [[1.0, 2.0]],
                "ao_time_per_k_s": 0.5,
                "n_ao": 100,
                "n_atoms": 10,
                "solver_backend": "mock",
            }), encoding="utf-8")

        with mock.patch("eval_offgrid.subprocess.run", side_effect=fake_run):
            res = eo.invoke_julia_ao_solver(
                ao_dir=Path("/tmp/fake_ao"),
                kpts=np.array([[0.11, 0.22, 0.0]]),
                ef_eV=8.9,
                solve_ef_eV=8.4,
                target_window_eV=(8.3, 8.5),
                num_band=48,
            )
        self.assertEqual(captured["spec"]["ef"], 8.9)
        self.assertEqual(captured["spec"]["solve_ef"], 8.4)
        self.assertEqual(captured["spec"]["target_window"], [8.3, 8.5])
        self.assertEqual(res["n_ao"], 100)



    def test_json_ao_ref_rewindowing_and_default_speedup_nk(self):
        self.assertEqual(eo.DEFAULT_SPEEDUP_NK, 200)
        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "ao_ref.json"
            jpath.write_text(json.dumps({
                "kpoints": [[0.11, 0.22, 0.0]],
                "ao_target_eV": [[1.0, 2.0]],
                "ao_full_eV": [[0.5, 1.0, 1.5, 2.0, 2.5]],
            }), encoding="utf-8")
            ref = eo.load_ao_ref_file(jpath, target_window_eV=(0.9, 1.6))
            self.assertEqual(ref["ao_target_eV"], [[1.0, 1.5]])

    def test_warm_cache_build_time_gating(self):
        rep_warm1 = {"input_dimension": 145132, "solver_precision": {"kpoints_solved": 0}, "elapsed_seconds": 506.65}
        rep_warm2 = {"input_dimension": 145132, "cache": "/tmp/c", "solve_seconds": 6.7, "elapsed_seconds": 506.65}
        rep_cold = {"input_dimension": 2048, "cache": "/tmp/c", "solve_seconds": 220.0, "elapsed_seconds": 880.0}
        self.assertTrue(eo.is_warm_cache_report(rep_warm1, ao_time_per_k_s=493.0))
        self.assertTrue(eo.is_warm_cache_report(rep_warm2, ao_time_per_k_s=493.0))
        self.assertFalse(eo.is_warm_cache_report(rep_cold, ao_time_per_k_s=5.0))

    def test_validate_csv_rejects_pbs_parent_shell_rss_for_large_ao(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "results.csv"
            base = {
                "system": "TBG1084_test",
                "category": "moire_flat_band",
                "ao_dim": 14092,
                "wannier_dim": 24,
                "peak_mem_gb": 0.013,
                "status": "verified",
            }
            urc.upsert_rows(csv_path, [base])
            errs = urc.validate_csv(csv_path)
            self.assertEqual(len(errs), 1)
            self.assertIn("implausible peak_mem_gb", errs[0])

            # Valid kernel MaxRSS for ao_dim >= 1000 passes
            base_ok = dict(base, peak_mem_gb=6.12)
            urc.upsert_rows(csv_path, [base_ok], preserve_manual=False)
            self.assertEqual(urc.validate_csv(csv_path), [])

            # Empty peak_mem_gb for ao_dim >= 1000 is allowed (pending measurement)
            base_empty = dict(base, peak_mem_gb=None)
            urc.upsert_rows(csv_path, [base_empty], preserve_manual=False)
            self.assertEqual(urc.validate_csv(csv_path), [])

            # Small ao_dim < 1000 is not gated by the 0.05 GB floor
            small = dict(base, system="Small_test", ao_dim=200, peak_mem_gb=0.02)
            urc.upsert_rows(csv_path, [small], preserve_manual=False)
            self.assertEqual(urc.validate_csv(csv_path), [])

    def test_defect_extract_live_eval_defect_filter(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ao_dir, mdir = root / "ao", root / "m"
            ao_dir.mkdir(); mdir.mkdir()
            _write_synthetic_2band_hr(mdir / "wannier90_hr.dat", eps=(5.10, 5.20), t=0.0)
            (mdir / "report.json").write_text(json.dumps({"execution_mode": "defect-extract", "fermi_energy_eV": 5.0, "kmesh": [2, 2, 2], "parameters": {"kmesh": [2, 2, 2], "num_band": 16}}))
            (mdir / "defect_extract_report.json").write_text(json.dumps({"defect_center_cart_A": [10.0, 10.0, 10.0], "n_defect_states": 2, "defect_energies_gamma_eV": [5.15, 5.15]}))
            (mdir / "defect_overlay.csv").write_text("k_index,band_index,E_ao_eV,E_wann_eV\n0,1,5.10,5.10\n0,2,5.20,5.20\n")
            cap = {}
            def _fake(**kw):
                cap.update(kw); nk = len(kw["kpts"])
                return {"n_ao": 200, "ao_target_eV": [[5.10, 5.20]] * nk, "ao_full_eV": [[4.5, 5.1, 5.2, 5.8]] * nk, "ao_time_per_k_s": 0.5, "defect_subspace_continuity": {"isolated": True, "min_subspace_sv": 0.99}}
            out_json = root / "eval.json"
            with mock.patch.object(eo, "invoke_julia_ao_solver", side_effect=_fake):
                rc = eo.main(["--model-dir", str(mdir), "--ao-dir", str(ao_dir), "--n-k", "3", "--no-trs-exclude", "--out-json", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertIsNone(cap["target_window_eV"])
            self.assertAlmostEqual(cap["solve_ef_eV"], 5.15, places=6)
            self.assertEqual(cap["defect_filter"], {"defect_center_cart_A": [10.0, 10.0, 10.0], "n_defect_states": 2, "defect_energy_envelope_eV": [5.10, 5.20], "defect_energies_gamma_eV": [5.15, 5.15]})
            res = json.loads(out_json.read_text())
            self.assertEqual((res["metrics"]["missing_bands"], res["metrics"]["spurious_bands"]), (0, 0))
            self.assertTrue(res["ao_reference"]["defect_subspace_continuity"]["isolated"])

    def test_spin_channel_normalization_and_report_autodetect(self):
        from unittest import mock
        self.assertEqual(eo.normalize_spin_channel("up"), "up")
        self.assertEqual(eo.normalize_spin_channel("dn"), "dn")
        self.assertEqual(eo.normalize_spin_channel("down"), "dn")
        self.assertEqual(eo.normalize_spin_channel("DOWN"), "dn")
        self.assertIsNone(eo.normalize_spin_channel(None))

        p = eo.build_arg_parser()
        self.assertEqual(p.parse_args(["--spin-channel", "dn"]).spin_channel, "dn")
        self.assertEqual(p.parse_args(["--spin-channel", "down"]).spin_channel, "down")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ao_dir, mdir = root / "ao", root / "m"
            ao_dir.mkdir(); mdir.mkdir()
            _write_synthetic_2band_hr(mdir / "wannier90_hr.dat", eps=(-0.5, 0.5), t=0.0)
            (mdir / "report.json").write_text(json.dumps({
                "fermi_energy_eV": 0.0,
                "kmesh": [2, 2, 2],
                "target_window_eV": [-1.0, 1.0],
                "spin_channel": "dn",
            }))
            cap = {}
            def _fake(**kw):
                cap.update(kw); nk = len(kw["kpts"])
                return {"n_ao": 36, "ao_target_eV": [[-0.5, 0.5]] * nk, "ao_full_eV": [[-0.5, 0.5]] * nk, "ao_time_per_k_s": 0.01}
            out_json = root / "eval.json"
            with mock.patch.object(eo, "invoke_julia_ao_solver", side_effect=_fake):
                rc = eo.main(["--model-dir", str(mdir), "--ao-dir", str(ao_dir), "--n-k", "3", "--no-trs-exclude", "--out-json", str(out_json)])
            self.assertEqual(rc, 0)
            self.assertEqual(cap["spin_channel"], "dn")
            with mock.patch.object(eo, "invoke_julia_ao_solver", side_effect=_fake):
                rc2 = eo.main(["--model-dir", str(mdir), "--ao-dir", str(ao_dir), "--spin-channel", "down", "--n-k", "3", "--no-trs-exclude", "--out-json", str(out_json)])
            self.assertEqual(rc2, 0)
            self.assertEqual(cap["spin_channel"], "dn")


if __name__ == "__main__":
    unittest.main()
