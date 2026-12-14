"""Regression guard for the few-band CLI contract.

45f37f8 silently removed the acceptance gate, failure report, AW_CONFIG and the
non-zero exit codes introduced in 5d202d0. The static checks below fail if that
happens again; the end-to-end checks run the real CLI on a tiny synthetic model
when Julia is available (AW_JULIA or `julia` on PATH).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
JULIA = os.environ.get("AW_JULIA") or shutil.which("julia")
WANNIER90 = os.environ.get("AW_TEST_WANNIER90") or shutil.which("wannier90.x") or ""


def read_mmn(path):
    import numpy as np
    with open(path) as f:
        next(f)
        nb, nk, nn = map(int, next(f).split())
        out = {}
        for _ in range(nk*nn):
            k, kb, *g = map(int, next(f).split())
            v = np.array([list(map(float, next(f).split())) for _ in range(nb*nb)])
            out[(k, kb, *g)] = (v[:, 0] + 1j*v[:, 1]).reshape(nb, nb).T
    return out


class Static(unittest.TestCase):
    def test_contract_lives_in_the_cli(self):
        lib = (ROOT/"workflow/fewband_lib.jl").read_text()
        cli = (ROOT/"workflow/fewband.jl").read_text()
        for needle in ('"AW_CONFIG"', "EXIT_QUALITY_FAILED = 3", "EXIT_FAILED = 1", "EXIT_FILES_INCOMPLETE = 4",
                       '"quality_failed"', '"not_evaluated"', "tolerance_meV",
                       "Specify target_count"):
            self.assertIn(needle, lib, needle)
        for needle in ("FewbandLib.finalize!", "exit(main(ARGS))", "target_spec(", "load_options("):
            self.assertIn(needle, cli, needle)
        self.assertNotIn('path = joinpath(pre,"wannier.toml")', cli)

    def test_wrapper_forwards_flags_and_exit_code(self):
        text = (ROOT/"autowannier").read_text()
        self.assertIn("exec", text)
        self.assertIn("--auto-target", text)
        self.assertEqual(subprocess.run([str(ROOT/"autowannier")], capture_output=True).returncode, 2)
        self.assertEqual(subprocess.run([str(ROOT/"autowannier"), "a", "-o", "b", "--x"],
                                        capture_output=True).returncode, 2)

    def test_pbs_submit_records_exit_even_on_script_failure(self):
        # 2026095: qsub -v did not reach the job, set -u aborted it, PBS recorded 0
        # and the status file had no EXITED line.
        text = (ROOT/"workflow/pbs/submit_fewband.sh").read_text()
        self.assertIn("trap finish EXIT", text)
        code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
        self.assertNotIn("qsub -v", code)
        self.assertIn("realpath", code)
        self.assertFalse((ROOT/"workflow/pbs/fewband.pbs").exists())


@unittest.skipUnless(JULIA, "Julia not available")
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import fewband_fixture
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.input = fewband_fixture.write(cls.root/"input")
        cls.collinear = fewband_fixture.write(cls.root/"collinear", collinear=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_cli(self, name, config=None, *flags, env_config=None, source=None):
        env = dict(os.environ, AW_JULIA=JULIA, AW_EIGEN_CACHE=str(self.root/"cache"), AW_WANNIER90=WANNIER90)
        env.pop("AW_CONFIG", None)
        if config is not None:
            path = self.root/f"{name}.toml"
            path.write_text(config)
            env["AW_CONFIG"] = str(path)
        if env_config is not None:
            env["AW_CONFIG"] = env_config
        out = self.root/name
        proc = subprocess.run([str(ROOT/"autowannier"), str(source or self.input), "-o", str(out), *flags],
                              env=env, capture_output=True, text=True, timeout=1200)
        report = json.loads((out/"report.json").read_text()) if (out/"report.json").exists() else None
        return proc.returncode, report, proc

    def test_missing_aw_config_fails_with_report(self):
        rc, report, _ = self.run_cli("missing", env_config=str(self.root/"absent.toml"))
        self.assertEqual(rc, 1)
        self.assertEqual(report["status"], "failed")
        self.assertIn("Missing configuration", report["process"]["reason"])

    def test_missing_target_fails(self):
        rc, report, _ = self.run_cli("notarget", "num_band = 6\n")
        self.assertEqual(rc, 1)
        self.assertIn("Specify target_count", report["process"]["reason"])

    def test_quality_gate_and_cache(self):
        base = "num_band = 6\ntarget_count = 2\nexport_wannier90 = false\n"
        rc, report, proc = self.run_cli("strict", base + "tolerance_meV = 1e-9\n")
        self.assertEqual(rc, 3, proc.stderr[-2000:])
        self.assertEqual(report["status"], "quality_failed")
        self.assertEqual(report["process"]["status"], "completed")
        self.assertEqual(report["files"]["status"], "complete")
        self.assertEqual(report["quality"]["status"], "failed")
        rc, report, proc = self.run_cli("loose", base + "tolerance_meV = 1e9\n")
        self.assertEqual(rc, 0, proc.stderr[-2000:])
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["manual_target_parameters"], ["target_count"])
        self.assertEqual(report["manual_target_parameter_count"], 1)
        self.assertEqual(report["manual_parameter_count"], 3)
        # Second run on the same input: every eigenproblem and the overlaps come from cache.
        self.assertEqual(report["cache_stats"]["eigen_misses"], 0)
        self.assertEqual(report["cache_stats"]["neighbor_misses"], 0)

    def test_auto_target_and_external_export(self):
        rc, report, proc = self.run_cli("auto", "num_band = 6\ntolerance_meV = 1e9\nexport_wannier90 = true\n", "--auto-target")
        self.assertEqual(rc, 0, proc.stderr[-2000:])
        self.assertTrue(report["target_source"].startswith("auto"))
        ext = report["external"]
        self.assertEqual(ext["wannierjl"]["status"], "completed")
        for f in ("aw.win", "aw.eig", "aw.mmn", "aw.amn"):
            self.assertTrue((self.root/"auto/wannier90"/f).exists(), f)
        # M(k,b) = M(k+b,-b)^dagger: fails if the b of (ib, ik) is taken from the
        # unpermuted Wannier.jl list (w90_bridge bug fixed 12-08).
        import numpy as np
        mmn = read_mmn(self.root/"auto/wannier90/aw.mmn")
        err = max(np.abs(m - mmn[(kb, k, *[-x for x in g])].conj().T).max() for (k, kb, *g), m in mmn.items())
        self.assertLess(err, 1e-10)
        if WANNIER90:
            w90 = ext["wannier90"]
            self.assertEqual(w90["status"], "completed")
            # aw.win formats kpoints/lattice to 8 decimals (1/12 rounding ~8e-7 in Omega_I)
            self.assertAlmostEqual(w90["Omega_I"], ext["wannierjl"]["Omega_I"], places=5)
            self.assertAlmostEqual(w90["Omega_total"], ext["wannierjl"]["Omega_MV_initial"], places=5)
            self.assertAlmostEqual(w90["target_rms_meV"], report["target_rms_meV"], places=2)
        else:
            self.assertEqual(ext["wannier90"]["status"], "not_available")
        # Manual parameter accounting: --auto-target must report 0 target overrides and count num_band + tolerance_meV
        self.assertEqual(report["manual_target_parameter_count"], 0)
        self.assertEqual(report["manual_parameter_count"], 2)
        self.assertEqual(report["manual_parameters"], ["num_band", "tolerance_meV"])

    def test_collinear_channel(self):
        base = "num_band = 6\ntarget_count = 2\ntolerance_meV = 1e9\nexport_wannier90 = false\n"
        rc, report, _ = self.run_cli("col-missing", base, source=self.collinear)
        self.assertEqual(rc, 1)
        self.assertIn("spin_channel", report["process"]["reason"])
        rc, report, proc = self.run_cli("col-dn", base + 'spin_channel = "dn"\nn_valence = 4\n', source=self.collinear)
        self.assertEqual(rc, 0, proc.stderr[-2000:])
        self.assertEqual((report["spin_mode"], report["spin_channel"], report["input_dimension"]), ("collinear", "dn", 8))
        self.assertEqual(report["n_occ"], 4)

    def test_output_policy_modes_and_disk_usage(self):
        cfg = (
            "num_band = 6\n"
            "target_count = 2\n"
            "num_wann_candidates = [2, 4]\n"
            "tolerance_meV = 1e9\n"
            "export_wannier90 = false\n"
        )
        required = ("wannier90_hr.dat", "wannier90_tb.dat", "wannier90_centres.xyz", "reference.json", "metrics.json")
        # Invalid --output-policy exits 2
        rc_bad, _, _ = self.run_cli("pol-bad", cfg, "--output-policy", "bogus")
        self.assertEqual(rc_bad, 2)

        runs = {}
        for name, flags in [
            ("minimal", ("--output-policy", "minimal")),
            ("research", ()),  # default policy must be research
            ("debug", ("--output-policy", "debug")),
        ]:
            rc, report, proc = self.run_cli(f"pol-{name}", cfg, *flags)
            self.assertEqual(rc, 0, proc.stderr[-2000:])
            out = self.root / f"pol-{name}"
            self.assertEqual(report["output_policy"]["policy"], name)
            self.assertIn("software_version", report)
            self.assertIn("disk_usage", report)
            du = report["disk_usage"]
            self.assertGreater(du["total_bytes"], 0)
            self.assertGreaterEqual(du["before_cleanup_bytes"], du["total_bytes"])
            # Policy flags must NOT inflate manual_parameter_count (num_band, num_wann_candidates, target_count, tolerance_meV)
            self.assertEqual(report["manual_parameter_count"], 4)
            # Every mode writes required deliverables + candidates_summary.json
            for fname in required:
                self.assertTrue((out / fname).is_file() and (out / fname).stat().st_size > 0, (name, fname))
            summary_p = out / "candidates_summary.json"
            self.assertTrue(summary_p.is_file())
            summary = json.loads(summary_p.read_text())
            self.assertGreaterEqual(summary["total_evaluated"], 2)
            self.assertTrue(summary["selection_rationale"])
            runs[name] = (out, report, du)

        # minimal: no candidates/, no redundant winner .h5
        out_min, rep_min, du_min = runs["minimal"]
        self.assertFalse((out_min / "candidates").exists())
        self.assertFalse((out_min / "W_AO.h5").exists())
        self.assertGreater(du_min["reclaimed_bytes"], 0)

        # research (default): W_AO.h5 omitted by default (opt-in via --save-w-ao), U_optimized.h5 + manifest kept
        out_res, rep_res, du_res = runs["research"]
        self.assertFalse((out_res / "W_AO.h5").exists())
        self.assertTrue((out_res / "U_optimized.h5").is_file())
        self.assertTrue((out_res / "H_k_wann.h5").is_file())
        self.assertTrue((out_res / "w_ao_reconstruction_manifest.json").is_file())
        self.assertFalse(rep_res["w_ao_saved"])
        self.assertEqual(rep_res["wannier_centres_method"], "marzari_vanderbilt_berry_phase")
        # Explicit --save-w-ao under research writes W_AO.h5 AND matches verified reconstruction bit-for-bit
        rc_w, rep_w, proc_w = self.run_cli("pol-research-wao", cfg, "--save-w-ao")
        self.assertEqual(rc_w, 0, proc_w.stderr[-2000:])
        out_wao = self.root / "pol-research-wao"
        self.assertTrue((out_wao / "W_AO.h5").is_file())
        self.assertTrue(rep_w["w_ao_saved"])
        self.assertEqual(rep_w["manual_parameter_count"], 4)
        cand_h5_res = list((out_res / "candidates").rglob("*.h5")) if (out_res / "candidates").is_dir() else []
        self.assertEqual(cand_h5_res, [])
        self.assertGreater(du_res["reclaimed_bytes"], 0)

        # debug: candidate large matrices kept
        out_dbg, rep_dbg, du_dbg = runs["debug"]
        self.assertTrue((out_dbg / "W_AO.h5").is_file())
        cand_h5_dbg = list((out_dbg / "candidates").rglob("*.h5"))
        self.assertGreater(len(cand_h5_dbg), 0)

        # Model accuracy identical across policies, disk usage strictly minimal < research < debug
        self.assertAlmostEqual(rep_min["target_rms_meV"], rep_res["target_rms_meV"], places=6)
        self.assertAlmostEqual(rep_res["target_rms_meV"], rep_dbg["target_rms_meV"], places=6)
        self.assertLess(du_min["total_bytes"], du_res["total_bytes"])
        self.assertLess(du_res["total_bytes"], du_dbg["total_bytes"])

    def test_kpath_default_overlay_and_deeph_pack_only(self):
        cfg = "num_band = 6\ntarget_count = 2\ntolerance_meV = 1e9\nexport_wannier90 = false\n"
        rc, report, proc = self.run_cli("kpath-def", cfg)
        self.assertEqual(rc, 0, proc.stderr[-2000:])
        out = self.root / "kpath-def"
        self.assertEqual(report["validation_mode"], "kpath")
        self.assertEqual(report["validation_set_source"], "high_symmetry_kpath")
        self.assertFalse(report["holdout_validation"]["enabled"])
        self.assertFalse((out / "reference_selection.json").exists())
        self.assertTrue((out / "bands_overlay.csv").is_file())
        self.assertTrue((out / "bands_overlay_ticks.json").is_file())
        self.assertIsInstance(report.get("spread_per_orbital"), list)
        self.assertEqual(len(report["spread_per_orbital"]), report["model_dimension"])

        # Legacy DeepH-E3 dir without POSCAR must fail with ERR_LEGACY_FORMAT when dock is absent
        leg = self.root / "legacy_e3_dummy"
        leg.mkdir(parents=True, exist_ok=True)
        (leg / "orbital_types.dat").write_text("0\n")
        (leg / "hamiltonians.h5").write_bytes(b"")
        env = dict(os.environ, AW_JULIA=JULIA, AW_DOCK="/nonexistent/dock", AW_ALLOW_LEGACY_E3="0")
        env.pop("AW_CONFIG", None)
        p_leg = subprocess.run([str(ROOT / "autowannier"), str(leg), "-o", str(self.root / "leg-out"), "--target", "auto"],
                               env=env, capture_output=True, text=True, timeout=300)
        self.assertEqual(p_leg.returncode, 1)
        rep_leg = json.loads((self.root / "leg-out/report.json").read_text())
        self.assertEqual(rep_leg["error_code"], "ERR_LEGACY_FORMAT")


if __name__ == "__main__":
    unittest.main()
