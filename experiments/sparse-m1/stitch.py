"""Stitch directed core rows, verify coverage, then restore Hermiticity."""
import json
import os
import shutil
from pathlib import Path

import h5py
import numpy as np
from chunk_mem_probe import build_chunk, parse_poscar, run_case, write_poscar
from structure import bilayer


def tiles(cell, frac, divisions):
    for i in range(divisions):
        for j in range(divisions):
            yield build_chunk(cell, frac, (i/divisions, (i+1)/divisions),
                              (j/divisions, (j+1)/divisions), 13.)


def stats(delta):
    return dict(rms_meV=float(np.sqrt(np.mean(delta**2))*1000),
                max_meV=float(np.max(abs(delta))*1000))


root = Path.cwd()
ref = Path(os.environ["DEEPH_REF_1084"])
cell, frac = parse_poscar(ref/"POSCAR")
# Keep the full cell's image convention when mapping chunk pairs.
with h5py.File(ref/"hamiltonian_pred.h5") as f:
    pairs = f["atom_pairs"][:]
    bounds = f["chunk_boundaries"][:]
    shape = f["chunk_shapes"][:]
    original = f["entries"][:]
index = {tuple(key): i for i, key in enumerate(pairs)}
assembled = np.empty_like(original)
seen = set()
records = []
for number, (box, xyz, meta, core, _) in enumerate(tiles(cell, frac, 2)):
    path = root/f"POSCAR-{number}"
    write_poscar(path, "TBG1084", box, xyz)
    rec, pred = run_case(f"tile{number}", root, root/"basis", path)
    records.append(rec)
    with h5py.File(pred) as f:
        offsets = f["chunk_boundaries"][:]
        entries = f["entries"][:]
        for t, (rx, ry, rz, a, b) in enumerate(f["atom_pairs"][:]):
            if not core[a]:
                continue
            assert (rx, ry, rz) == (0, 0, 0)
            i, x, y = meta[a]
            j, u, v = meta[b]
            k = index[(u-x, v-y, 0, i, j)]
            assert k not in seen
            seen.add(k)
            assembled[bounds[k]:bounds[k+1]] = entries[offsets[t]:offsets[t+1]]
assert len(seen) == len(pairs)
raw = stats(assembled-original)
for k, (x,y,z,i,j) in enumerate(pairs):
    rev = index[(-x,-y,-z,j,i)]
    if rev < k:
        continue
    a = assembled[bounds[k]:bounds[k+1]].reshape(shape[k])
    b = assembled[bounds[rev]:bounds[rev+1]].reshape(shape[rev])
    avg = (a + b.T.conj())/2
    a[:] = avg
    b[:] = avg.T.conj()
out = root/"stitched"
out.mkdir(exist_ok=True)
for name in ("info.json","POSCAR","overlap.h5"):
    (out/name).symlink_to(ref/name)
shutil.copyfile(ref/"hamiltonian_pred.h5", out/"pending.h5")
with h5py.File(out/"pending.h5","r+") as f:
    f["entries"][:] = assembled
(out/"pending.h5").rename(out/"hamiltonian_pred.h5")
cell2, atoms = bilayer(18,17)
cell[:2,:2] = cell2
assert len(atoms) == 3676
old = json.loads((root/"probe-result.json").read_text())
cases = [r for r in old["cases"] if r.get("float_type")=="fp32"] + records
sizes = [r["n_atoms"] for r in cases]
mem = np.polyfit(sizes,[r["infer"]["max_rss_kb"]*1024/1e9 for r in cases],1)
wall = np.polyfit(sizes,[r["infer"]["wall_seconds"]+r["overlap"]["wall_seconds"] for r in cases],1)
for div in range(2,10):
    sizes2 = [len(t[2]) for t in tiles(cell,np.array(atoms),div)]
    peak = float(max(np.polyval(mem,sizes2)))
    if peak <= 70:
        break
else:
    raise ValueError("No tiling under estimated 70 GB")
(root/"matrix-result.json").write_text(json.dumps(dict(raw=raw, hermitian=stats(assembled-original),
    pairs=len(seen), tiles=records, forecast3676=dict(blocks=div**2, atoms=sizes2,
    peak_GB=peak, sequential_seconds=float(sum(np.polyval(wall,sizes2))))),indent=2))
