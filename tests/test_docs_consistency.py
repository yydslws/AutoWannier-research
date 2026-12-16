"""Anti-regression tests keeping docs/STATUS.md synced with docs/data/results.csv."""
import csv
import re
import unittest
from pathlib import Path

from tools.check_repository import check_links

ROOT = Path(__file__).resolve().parents[1]
STATUS_MD = ROOT / "docs/STATUS.md"
RESULTS_CSV = ROOT / "docs/data/results.csv"

# Refuted legacy claims that must never re-enter docs/STATUS.md.
FORBIDDEN_PATTERNS = [
    (r"63\.4\s*%", "Refuted Phase B TBG11164 -63.4% off-grid RMS (21 spurious bands)"),
    (r"TBG11164_smooth", "Refuted Phase B TBG11164_smooth model"),
    (r"hBN.{0,30}(6x6|6×6|36\s*块)", "Superseded hBN 72x72 6x6 tiling result"),
    (r"wave3.{0,40}(精确保持|不变|unchanged)", "Refuted wave3 '4 flat bands unchanged' claim"),
]


class DocsConsistencyTests(unittest.TestCase):
    def test_status_matches_results_csv(self):
        status_text = STATUS_MD.read_text(encoding="utf-8")
        with RESULTS_CSV.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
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

    def test_status_forbids_refuted_conclusions(self):
        status_text = STATUS_MD.read_text(encoding="utf-8")
        hits = []
        for pattern, reason in FORBIDDEN_PATTERNS:
            if re.search(pattern, status_text, re.IGNORECASE):
                hits.append(f"{reason} (matched /{pattern}/)")
        self.assertEqual(hits, [], "\n".join(hits))

    def test_no_broken_links_in_active_docs(self):
        active_docs = [ROOT / "README.md", ROOT / "AGENTS.md"]
        for base in (ROOT / "docs", ROOT / "methods"):
            if base.exists():
                active_docs.extend(sorted(base.rglob("*.md")))
        errors = list(check_links(ROOT, active_docs))
        self.assertEqual(errors, [], "\n".join(errors))


if __name__ == "__main__":
    unittest.main()
