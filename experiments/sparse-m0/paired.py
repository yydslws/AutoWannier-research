"""Development-only M0 checks for identical-basis alignment and HR interpolation."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from tools.evaluation import Model

root = Path(__file__).resolve().parents[2]
material = sys.argv[1]
material_root = Path(os.environ["AW_DATA"]) / "large-system-compare-20261202" / material
pre = Path(json.loads((material_root / "settings.json").read_text())["source"]) / "preprocessed"
ef = json.loads((pre / "info.json").read_text())["fermi_level"]


def run(solver, basis):
    env = dict(os.environ, AW_M0_PAIR="1")
    if solver != "pilot":
        env.update(AW_SINGLE_K_PEAK=Path("pilot-rss.txt").read_text(),
                   AW_TIMING_FILE=str(Path(f"{solver}-{basis}.phases.json").resolve()), AW_PHASE_RSS="1")
    subprocess.run([env["AW_JULIA"], f"--project={root}", str(root/"experiments/sparse-m0/run.jl"),
                    material, solver, basis], env=env, check=True)


rng = np.random.default_rng(12062026)
points = np.column_stack([rng.random((24, 2)), np.zeros(24)])
dev = Path(os.environ["AW_DATA"]) / "sparse-m0-1206" / material / "dev-ref.json"
if not dev.exists():
    Path("dev-points.json").write_text(json.dumps(points.tolist()))
    subprocess.run([os.environ["AW_JULIA"],f"--project={root}",str(root/"experiments/sparse-m0/run.jl"),
                    material,"reference","dual","dev-points.json","dev-ref.json"],check=True)
    dev = Path("dev-ref.json")
truth = np.array(json.loads(dev.read_text()))
report = {}
run("pilot", "mulliken")
for basis in ("mulliken", "pao"):
    bands = {}
    for solver in ("sparse_interior", "dense_interior"):
        run(solver, basis)
        out = Path(f"{solver}-{basis}/8")
        bands[solver] = Model(out, mesh=(4,4,1)).bands(points)
        if solver == "sparse_interior":
            lines = (out / "wannier_hr.dat").read_text().splitlines()
            nw, nr = map(int, lines[1:3])
            end = 3+(nr+14)//15
            deg = np.array(" ".join(lines[3:end]).split(),float)
            rows = np.loadtxt(lines[end:]).reshape(nr,nw*nw,7)
            r = rows[:,0,:3]
            h = (rows[:,:,5]+1j*rows[:,:,6]).reshape(nr,nw,nw).transpose(0,2,1)
            hk = np.einsum("kr,rij->kij",np.exp(2j*np.pi*points@r.T)/deg,h)
            check = np.max(abs(np.linalg.eigvalsh(hk) - bands[solver]))
            if check > 1e-9:
                raise ValueError(f"HR round trip difference {check} eV")
            report[basis] = dict(hr_max_eV=float(check))
    report[basis]["same_basis_max_meV"] = float(1e3*np.max(abs(bands["sparse_interior"]-bands["dense_interior"])))
    error = (bands["sparse_interior"]-truth)*1e3
    report[basis]["dev_target_rms_meV"] = float(np.sqrt(np.mean(error**2)))
    near = abs(truth-ef)<=2
    report[basis]["dev_near_rms_meV"] = float(np.sqrt(np.mean(error[near]**2))) if near.any() else None
    Path("paired.json").write_text(json.dumps(report,indent=2))
