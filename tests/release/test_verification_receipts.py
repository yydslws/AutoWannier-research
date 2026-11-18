import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools' / 'verify'))
from receipts import nonspin_reference


class ReceiptTests(unittest.TestCase):
    def test_sibling_receipt_preserves_failed_convergence(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / 'nonspin'
            (folder / 'model').mkdir(parents=True)
            (folder / 'result.json').write_text(json.dumps({'converged': False}))
            reference = folder / 'model' / 'W_AO.h5'
            reference.write_bytes(b'test fixture')
            receipt, actual = nonspin_reference(root)
            self.assertFalse(receipt['converged'])
            self.assertEqual(actual, reference)
            reference.unlink()
            with self.assertRaises(FileNotFoundError):
                nonspin_reference(root)


if __name__ == '__main__':
    unittest.main()
