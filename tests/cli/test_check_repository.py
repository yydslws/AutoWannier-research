"""Small repository fixtures, independent of the Julia runtime."""
import tempfile
import unittest
from pathlib import Path

from tools.check_repository import check_experiments, check_links


class RepositoryChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.exp = self.root / "experiments/sample"
        self.exp.mkdir(parents=True)
        (self.root / "tools").mkdir()
        (self.root / "tools/experiment-artifacts.txt").write_text("sample/before.json\n")
        (self.exp / "before.json").write_text("{}")

    def issues(self):
        return list(check_experiments(self.root, {"sample"}))

    def test_existing_and_new_files(self):
        (self.exp / "run.py").touch()
        (self.exp / "configs").mkdir()
        (self.exp / "configs/demo.json").write_text("{}")
        self.assertEqual(self.issues(), [])
        for name in ("result.json", "dump.npz", "plot.png", "data.h5"):
            (self.exp / name).touch()
        self.assertEqual(len(self.issues()), 4)

    def test_missing_and_unknown(self):
        (self.exp / "before.json").unlink()
        (self.exp.parent / "new-group").mkdir()
        self.assertEqual(len(self.issues()), 2)
        self.assertTrue(any("Missing registered artifact" in issue for issue in self.issues()))

    def test_nested_links_images_and_fragments(self):
        doc = self.exp / "README.md"
        (self.root / "a b.md").write_text("# ZrS2 复现（12）\n")
        (self.exp / "image.png").touch()
        doc.write_text("[title](../../a%20b.md#zrs2-复现12) ![](image.png)\n"
                       "[remote](https://example.org/) [cluster](/home/public/data)\n"
                       "```md\n[example](absent.md)\n```\n")
        self.assertEqual(list(check_links(self.root, [doc])), [])
        doc.write_text("[bad](../../a%20b.md#missing) ![](missing.png) [bad](lost.md)")
        errors = list(check_links(self.root, [doc]))
        self.assertEqual(len(errors), 3)
        self.assertIn("Broken heading", errors[0])
