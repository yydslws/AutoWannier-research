"""Anti-regression tests for active docs, CSV sync, refuted claims, and size cap."""
import csv
import re
import unittest
from pathlib import Path

from tools.check_repository import check_links

ROOT = Path(__file__).resolve().parents[1]
STATUS_MD = ROOT / "docs/STATUS.md"
PERF_MD = ROOT / "docs/PERFORMANCE.md"
ROADMAP_MD = ROOT / "docs/roadmap.md"
RESULTS_CSV = ROOT / "docs/data/results.csv"
SIZE_LIMIT_BYTES = 20480

# Refuted legacy claims that must never re-enter active summary docs.
FORBIDDEN_PATTERNS = [
    (r"63\.4\s*%", "Refuted Phase B TBG11164 -63.4% off-grid RMS (21 spurious bands)"),
    (r"TBG11164_smooth", "Refuted Phase B TBG11164_smooth model"),
    (r"hBN.{0,30}(6x6|6×6|36\s*块)", "Superseded hBN 72x72 6x6 tiling result"),
    (r"wave3.{0,40}(精确保持|不变|unchanged)", "Refuted wave3 '4 flat bands unchanged' claim"),
]

# Obsolete priority-tier phrasing that must not re-enter docs/roadmap.md.
FORBIDDEN_ROADMAP_PATTERNS = [
    (r"\bPriority\s*[123]\b", "Obsolete Priority 1/2/3 tiering in docs/roadmap.md"),
    (r"三级优先级", "Obsolete 3-level priority tiering in docs/roadmap.md"),
]

ACTIVE_DOCS = [
    "README.md",
    "AGENTS.md",
    "docs/STATUS.md",
    "docs/PERFORMANCE.md",
    "docs/roadmap.md",
    "docs/workflow.md",
    "docs/architecture.md",
    "docs/version-map.md",
    "docs/testing.md",
    "docs/experiment-index.md",
    "docs/multi-agent/parallel-dev.md",
    "methods/README.md",
]

PERF_BENCH_SYSTEMS = [
    "TBG1084",
    "TBG3676",
    "TBG11164",
    "tMoS2_2p88",
    "hBN_72x72_Vb_5x5",
    "MoS2_8x8_Vs",
    "Si_4x4x4_VSi",
    "Si_6x6x6_VSi",
    "Al_5x5x5_VAl",
]


def _load_csv_rows():
    with RESULTS_CSV.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class DocsConsistencyTests(unittest.TestCase):
    def test_status_matches_results_csv(self):
        status_text = STATUS_MD.read_text(encoding="utf-8")
        rows = _load_csv_rows()
        self.assertGreater(len(rows), 0, "docs/data/results.csv must not be empty")

        mismatches = []
        for row in rows:
            system = row["system"]
            match = re.search(rf"^\| `{re.escape(system)}`.*$", status_text, re.M)
            if not match:
                mismatches.append(f"Missing row in docs/STATUS.md: {system}")
                continue
            line = match.group(0)
            checks = [
                ("n_atoms", f"{int(row['n_atoms']):,}"),
                ("ao_dim", f"{int(row['ao_dim']):,}"),
                ("wannier_dim", f"→ {row['wannier_dim']}（"),
                ("compression_ratio", f"{float(row['compression_ratio']):,.2f}×"),
                ("build_kmesh", f"`{row['build_kmesh']}`"),
                ("n_offgrid_k", f"| {row['n_offgrid_k']} |"),
                ("rms/p95/max", f"`{row['rms_mev']}` / `{row['p95_mev']}` / `{row['max_mev']}`"),
                ("spurious/missing", f"| {row['spurious_bands']} / {row['missing_bands']} |"),
                ("peak_mem_gb", f"| {row['peak_mem_gb']} |"),
                ("h_version", f"`{row['h_version']}`"),
                ("target_bands", f"`{row['target_bands']}`"),
                ("target_bandwidth_ev", f"(`{float(row['target_bandwidth_ev']):.4f}`)"),
            ]
            for field, expected in checks:
                if expected not in line:
                    mismatches.append(f"{system} [{field}]: expected {expected!r}")

        self.assertEqual(mismatches, [], "\n".join(mismatches))

    def test_cross_doc_row_counts_match_results_csv(self):
        n = len(_load_csv_rows())
        for path, label in (
            (STATUS_MD, "docs/STATUS.md"),
            (PERF_MD, "docs/PERFORMANCE.md"),
            (ROADMAP_MD, "docs/roadmap.md"),
        ):
            text = path.read_text(encoding="utf-8")
            self.assertRegex(
                text,
                rf"(?:\*\*{n}\s*项\*\*|\*\*{n}/{n}\*\*|{n}/{n}\s*(?:项|体系|`build_time_s`))",
                f"{label} does not cite the current results.csv row count ({n})",
            )
            # Ensure stale "N/N" counts for the full CSV table did not linger
            for m in re.finditer(r"(\d+)/(\d+)\s*(?:项|体系|`build_time_s`)", text):
                a, b = int(m.group(1)), int(m.group(2))
                if a == b and a >= 25:
                    self.assertEqual(
                        a,
                        n,
                        f"{label} cites stale full-table count {a}/{b} (expected {n}/{n})",
                    )

    def test_roadmap_has_no_obsolete_priority_tiers(self):
        text = ROADMAP_MD.read_text(encoding="utf-8")
        hits = []
        for pattern, reason in FORBIDDEN_ROADMAP_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                hits.append(f"{reason} (matched /{pattern}/)")
        self.assertEqual(hits, [], "\n".join(hits))

    def test_status_and_perf_forbid_refuted_conclusions(self):
        hits = []
        for doc in (STATUS_MD, PERF_MD):
            text = doc.read_text(encoding="utf-8")
            for pattern, reason in FORBIDDEN_PATTERNS:
                if re.search(pattern, text, re.IGNORECASE):
                    hits.append(f"{doc.name}: {reason} (matched /{pattern}/)")
        self.assertEqual(hits, [], "\n".join(hits))

    def test_performance_doc_labels_measured_vs_extrapolated(self):
        perf_text = PERF_MD.read_text(encoding="utf-8")
        self.assertIn("[实测]", perf_text)
        self.assertIn("[外推]", perf_text)
        self.assertIn("[重构]", perf_text)
        for sys_name in PERF_BENCH_SYSTEMS:
            match = re.search(rf"^\| `{re.escape(sys_name)}`.*$", perf_text, re.M)
            self.assertIsNotNone(match, f"Missing perf row in docs/PERFORMANCE.md: {sys_name}")
            if sys_name in ("TBG3676", "TBG11164"):
                self.assertIn("[重构]", match.group(0), f"{sys_name} t_build must be labeled [重构]")
            elif sys_name == "hBN_72x72_Vb_5x5":
                self.assertIn("[实测]", match.group(0), f"{sys_name} t_build must be labeled [实测]")

    def test_active_docs_under_hook_size_limit(self):
        oversized = []
        for rel in ACTIVE_DOCS:
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"Missing active doc: {rel}")
            sz = p.stat().st_size
            if sz > SIZE_LIMIT_BYTES:
                oversized.append(f"{rel}: {sz} B > {SIZE_LIMIT_BYTES} B")
        self.assertEqual(oversized, [], "\n".join(oversized))

    def test_no_broken_links_in_active_docs(self):
        active_docs = [ROOT / "README.md", ROOT / "AGENTS.md"]
        for base in (ROOT / "docs", ROOT / "methods"):
            if base.exists():
                active_docs.extend(sorted(base.rglob("*.md")))
        errors = list(check_links(ROOT, active_docs))
        self.assertEqual(errors, [], "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
