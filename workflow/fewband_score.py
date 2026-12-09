"""Compare the written Fourier model to independent shifted-mesh references."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

out = Path(sys.argv[1])
data = json.loads((out / "reference.json").read_text())
hr_name = sys.argv[2] if len(sys.argv) > 2 else "wannier90_hr.dat"
with (out / hr_name).open() as stream:
    next(stream)
    nw, nr = int(next(stream)), int(next(stream))
    weights = np.fromstring(" ".join(next(stream) for _ in range((nr+14)//15)), sep=" ")
    rows = np.loadtxt(stream).reshape(nr, nw, nw, 7)
cells = rows[:, 0, 0, :3]
h = (rows[..., 5] + 1j*rows[..., 6]).transpose(0, 2, 1)
errors = []
gap_pairs = []
ghosts = missing = index_ghosts = 0
for point, (k, target) in enumerate(zip(data["points"], data["ref"])):
    phase = np.exp(2j*np.pi*(cells @ k))/weights
    energies = np.linalg.eigvalsh(np.einsum("r,rij->ij", phase, h))
    diff = np.subtract.outer(target, energies)
    i, j = linear_sum_assignment(np.abs(diff))
    errors.extend(diff[i,j]*1000)
    missing += len(target)-len(i)
    win = data.get("window")
    if win is None and data["hw"] is not None:
        win = [data["ef"] - data["hw"], data["ef"] + data["hw"]]
    if win is None:
        if data.get("reference_gaps") and data["reference_gaps"][point] is not None and len(j) == len(target):
            lo, hi = min(j), max(j)
            if lo > 0 and hi + 1 < nw:
                gap_pairs.append([data["reference_gaps"][point],
                                  [energies[lo]-energies[lo-1], energies[hi+1]-energies[hi]]])
        unmatched = np.ones(len(energies), dtype=bool)
        unmatched[j] = False
        index_ghosts += np.count_nonzero(unmatched & (energies >= min(target)) & (energies <= max(target)))
        continue
    ghosts += np.count_nonzero((energies >= win[0]) & (energies <= win[1])) - sum(
        (energies[j] >= win[0]) & (energies[j] <= win[1]))
has_win = (data.get("window") is not None) or (data["hw"] is not None)
metrics = dict(validation_points=len(data["points"]), matched_targets=len(errors),
               unmatched_targets=missing, target_rms_meV=float(np.sqrt(np.mean(np.square(errors)))) if errors and not missing else None,
               target_max_meV=float(np.max(np.abs(errors))) if errors and not missing else None,
               unmatched_inside_target_span=int(index_ghosts) if not has_win else None,
               excess_window_states=int(ghosts) if has_win else None)
if gap_pairs and len(gap_pairs) == len(data["points"]):
    reference, model = np.min(np.asarray(gap_pairs), axis=0)
    metrics["minimum_direct_gap_absolute_errors_meV"] = (1000*np.abs(reference-model)).tolist()
if "mesh" in data:
    # The HR writer stores the exact WS degeneracy for each lattice vector.
    boundary = weights > 1
    metrics["boundary_hopping_meV"] = (float(np.max(
        np.linalg.norm(h[boundary], axis=(1, 2)))) * 1000 if boundary.any() else 0.)
(out / "metrics.json").write_text(json.dumps(metrics))
