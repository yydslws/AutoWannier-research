"""Audit archived development endpoints on the registered two-dimensional meshes."""
import json
import itertools
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from evaluation import AO, Model

def read(path):
    return json.loads(path.read_text())

def audit(folder):
    info = read(folder / "run.json")
    nx, ny, nz = info["fine_mesh"]
    assert nz == 1 and all(n >= 8 and n % 2 == 0 for n in (nx, ny))
    points = [(i/nx, j/ny, 0) for i, j in itertools.product(range(nx), range(ny)) if i%2 or j%2]
    target = info["config"]["target"]
    start, count = target["offset"], target["count"]
    reference = AO(info["inputs"]).bands(points)[:, start:start+count]
    rows = []
    for screen in sorted((folder/"screen").glob("[0-9][0-9]")):
        cfg = read(screen/"config.json")
        nw = cfg["num_wann"]
        paths = [screen/"receipt.json"]
        for stage in ("bootstrap", "confirmation"):
            paths.extend(sorted((folder/stage).rglob("receipt.json")))
        for p in paths:
            if p.parent.name.endswith("-l6"):
                continue
            rc = read(p)
            if rc.get("failed") or not (p.parent/"config.json").exists():
                continue
            c = read(p.parent/"config.json")
            if any(c.get(k) != cfg.get(k) for k in ("num_wann","kmesh","scdm_mu","scdm_sigma","subspace_opt_mode")):
                continue
            if rc.get("converged"):
                break
        else:
            p = screen/"receipt.json"
            rc = read(p)
        model = p.parent/"model"
        if not (model/"H_k_wann.h5").exists():
            rows.append(dict(nw=nw,converged=False))
            continue
        with h5py.File(model/"H_k_wann.h5") as f:
            sub = f["H_k_wann"][:].reshape(nx,ny,nw,nw)[::2,::2]
        with TemporaryDirectory() as tmp:
            with h5py.File(Path(tmp)/"H_k_wann.h5","w") as f:
                f["H_k_wann"] = sub.reshape(-1,nw,nw)
            pred = Model(tmp,mesh=(nx//2,ny//2,1)).bands(points)[:,:count]
        dev = rc["development"]
        rows.append(dict(nw=nw,mesh=[nx,ny,1],receipt=str(p.relative_to(folder)),converged=rc["converged"],
                         self_meV=float(1000*np.sqrt(np.mean((pred-reference)**2))),
                         development=[dev[k]["RMS_meV"] if dev[k] else None for k in ("all_target","Ef_pm2")],
                         stages=rc["convergence_stages"]))
    return rows

if __name__ == "__main__":
    base = Path(sys.argv[1])
    print(json.dumps({n:audit(base/n) for n in "BP hBN GaN GaS InSe GaSe GaTe InTe InS".split()},indent=2))
