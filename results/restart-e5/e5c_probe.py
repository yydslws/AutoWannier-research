"""Cell-averaged smooth-window density in the symmetric Lowdin basis."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import erfc
from r2_core import AO, capacity, dev_kpoints, matrices

root = Path(os.environ["AW_DATA"]) / "l7-dual-36mat-20261201/runs"
for material in "BP GaN GaS InSe MoS2 WS2 graphene hBN GeS WSe2 MgOH2".split():
    src = root / material
    config = json.loads((src / "all_target/scdm_config.json").read_text())
    ao = AO(json.loads((src / "run.json").read_text())["inputs"])
    n, offset, archived = capacity(material)
    targets = []
    excluded = []
    rho = np.zeros_like(ao.h[0])
    grid = dev_kpoints()
    for batch in np.array_split(grid, 24):
        for h, s in zip(*matrices(ao, batch)):
            e, c = eigh(h, s)
            d, u = eigh(s)
            q = (u * np.sqrt(d)) @ (u.conj().T @ c)
            weights = erfc((e - config["scdm_mu"]) / config["scdm_sigma"]) / 2
            weights[:offset] = 0
            rho += (q * weights) @ q.conj().T / len(grid)
            excluded.append(q[:,:offset])
            targets.append(q[:, offset:offset+n])
    spectrum, vectors = eigh(rho)
    targets = np.array(targets)
    minima = []
    for width in range(n, min(n+6,len(spectrum))+1):
        overlap = vectors[:, -width:].conj().T @ targets
        minima.append(float(np.linalg.svd(overlap, compute_uv=False)[:, -1].min()))
    sc = vectors[:,-n:].conj().T @ np.array(excluded)
    intrusion=float(np.max(np.linalg.svd(sc,compute_uv=False))**2) if offset else 0.0
    print(json.dumps(dict(material=material,n=n,archived=archived,sigma=minima,
                          max_semicore_weight=intrusion,spectrum=spectrum[::-1].tolist())),flush=True)
