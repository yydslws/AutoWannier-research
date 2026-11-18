"""Read verification receipts without inferring convergence from output existence."""
import json
from pathlib import Path


def nonspin_reference(data):
    folder = Path(data) / 'nonspin'
    receipt = json.loads((folder / 'result.json').read_text())
    reference = folder / 'model' / 'W_AO.h5'
    if not reference.is_file():
        raise FileNotFoundError(reference)
    return receipt, reference
