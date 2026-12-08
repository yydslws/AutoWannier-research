"""Compare the written Fourier model to independent shifted-mesh references."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

out = Path(sys.argv[1])
data = json.loads((out / "reference.json").read_text())
with (out / "wannier90_hr.dat").open() as stream:
    next(stream)
    nw, nr = int(next(stream)), int(next(stream))
    weights = np.fromstring(" ".join(next(stream) for _ in range((nr+14)//15)), sep=" ")
    rows = np.loadtxt(stream).reshape(nr, nw, nw, 7)
cells = rows[:, 0, 0, :3]
h = (rows[..., 5] + 1j*rows[..., 6]).transpose(0, 2, 1)
errors = []
ghosts = missing = 0
for k, target in zip(data["points"], data["ref"]):
    phase = np.exp(2j*np.pi*(cells @ k))/weights
    energies = np.linalg.eigvalsh(np.einsum("r,rij->ij", phase, h))
    diff = np.subtract.outer(target, energies)
    i, j = linear_sum_assignment(np.abs(diff))
    errors.extend(diff[i,j]*1000)
    missing += len(target)-len(i)
    if data["hw"] is None:
        inside = (energies >= min(target)) & (energies <= max(target))
    else:
        inside = abs(energies-data["ef"]) <= data["hw"]
    ghosts += np.count_nonzero(inside) - np.count_nonzero(inside[j])
metrics = dict(validation_points=len(data["points"]), matched_targets=len(errors),
               unmatched_targets=missing, target_rms_meV=float(np.sqrt(np.mean(np.square(errors)))) if errors and not missing else None,
               target_max_meV=float(np.max(np.abs(errors))) if errors and not missing else None,
               excess_window_states=int(ghosts),
               ghost_interval="target_energy_span_at_k" if data["hw"] is None else "specified_window")
(out / "metrics.json").write_text(json.dumps(metrics))
