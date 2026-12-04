"""Material-held-out ridge regression on four pre-joint subspace descriptors."""
import itertools
import json
import os
import sys
from pathlib import Path
import h5py
import numpy as np
from window_capacity import window_margin, select_tier
from tools.evaluation import AO, read_complex

root = Path(os.environ["AW_DATA"]) / "l7-dual-36mat-20261201/runs"
rows = []
for name in "BP hBN GaN GaS InSe GaSe GaTe InTe InS".split():
    d = root / name
    run = json.loads((d / "run.json").read_text())
    mesh = run["fine_mesh"]
    ks = list(itertools.product(*(np.arange(n)/n for n in mesh)))
    energies = AO(run["inputs"]).bands(ks)
    end = run["target_offset"] + run["target_count"]
    gap = np.min(energies[:, end] - energies[:, end-1])
    for idx in range(5):
        p = d / "screen" / f"{idx:02d}"
        r = json.loads((p / "receipt.json").read_text())
        if r["failed"]:
            continue
        cfg = json.loads((p / "config.json").read_text())
        pre = p.with_name(p.name+"-l6") / "model"
        sc = json.loads((pre / "disentangle-report.json").read_text())["scdm"]
        sigma = np.sqrt(max(0, np.min(sc["gram_eigenvalues"])))
        with h5py.File(pre / "U_optimized.h5") as f:
            u = read_complex(f["U_optimized"])
        # Fixed-subspace MLWF gauge rotations preserve target projector weights.
        first = run["target_offset"] - cfg["scdm_exclude_bands"]
        target = u[:, :, first:first+run["target_count"]]
        residual = max(0., 1.-np.sum(abs(target)**2)/(len(u)*run["target_count"]))
        available = (energies[:,cfg["scdm_exclude_bands"]:] <=
                     energies[:,end-1,None]+cfg["subspace_opt_outer_pad_eV"]).sum(axis=1)
        features = [float(gap), window_margin(available, cfg["num_wann"], spinor=run["spinful"], input_spinful=run["spinful"]), float(sigma), residual]
        rms = [v and v["RMS_meV"] for v in (r["development"][k] for k in ("all_target","Ef_pm2"))]
        rows.append(dict(name=name,tier=idx+1,features=features,rms=rms))
selected = {}
for name in sorted({r["name"] for r in rows}):
    train = [r for r in rows if r["name"] != name]
    test = [r for r in rows if r["name"] == name]
    x = np.array([r["features"] for r in train])
    y = np.log([r["rms"][0] for r in train])
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale==0] = 1
    z = (x-mean)/scale
    beta = np.linalg.solve(z.T@z+np.eye(z.shape[1]),z.T@(y-y.mean()))
    for r in test:
        r["held_out_log_prediction"] = float(((r["features"]-mean)/scale)@beta+y.mean())
        r["score"] = r["held_out_log_prediction"]
    selected[name] = select_tier(test, int(os.environ.get("AW_MIN_MARGIN", 1)))
Path(sys.argv[1]).write_text(json.dumps(dict(rows=rows,selected=selected),indent=2,allow_nan=False)+"\n")
