import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tools.evaluation import Model

root = Path(__file__).resolve().parents[2]
material = sys.argv[1]
ef_dir = Path(os.environ["AW_DATA"]) / "large-system-compare-20261202" / material
pre = Path(json.loads((ef_dir / "settings.json").read_text())["source"]) / "preprocessed"
ef = json.loads((pre / "info.json").read_text())["fermi_level"]
mesh = [4, 4, 1]


def run(solver, basis, *args):
    subprocess.run([os.environ["AW_JULIA"], f"--project={root}",
                    str(Path(__file__).with_name("run.jl")), material, solver, basis, *args], check=True)


def reference(label, seed, count):
    rng = np.random.default_rng(seed)
    points = np.column_stack([rng.random((count, 2)), np.zeros(count)])
    path = Path(f"{label}-points.json")
    path.write_text(json.dumps(points.tolist()))
    ref = Path(f"{label}-ref.json")
    run("reference", "dual", str(path), str(ref))
    return points, np.array(json.loads(ref.read_text()))


def predict(folder, points):
    bands = Model(folder, mesh=mesh).bands(points)
    ids = np.sort(np.argsort(abs(bands - ef), axis=1, kind="stable")[:, :8], axis=1)
    return np.take_along_axis(bands, ids, axis=1)


def score(ref, pred):
    diff = 1000 * (pred - ref)
    near = abs(ref - ef) <= 2
    return dict(target_meV=float(np.sqrt(np.mean(diff**2))),
                near_meV=float(np.sqrt(np.mean(diff[near]**2))) if near.any() else None,
                near_count=int(near.sum()), total_count=ref.size)


start = time.monotonic()
run("sparse_interior", "dual")
model_seconds = time.monotonic() - start
points, ref = reference("dev", 12062026, 24)
base = Path("sparse_interior-dual")
if material == "TBG76":
    alignment = {}
    for basis in ["dual", "lowdin"]:
        run("dense_interior", basis)
        for n in [8, 12]:
            a = predict(base / str(n), points)
            b = predict(Path(f"dense_interior-{basis}") / str(n), points)
            alignment[f"{basis}-{n}"] = dict(**score(b, a), max_meV=float(np.max(abs(a-b))*1000))
    Path("alignment.json").write_text(json.dumps(alignment, indent=2))
else:
    selected = {}
    development = {}
    for role, endpoint in [("joint", ""), ("scdm", "scdm")]:
        scores = {n: score(ref, predict(base / str(n) / endpoint, points)) for n in range(8, 17)}
        development[role] = scores
        selected[role] = min(scores, key=lambda n: scores[n]["target_meV"])
    record = dict(selected=selected, development=development, model_seconds=model_seconds,
                  seconds_through_selection=time.monotonic()-start)
    Path("selection.json").write_text(json.dumps(record, indent=2))
    test, truth = reference("independent", 202612061, 32)
    record["independent"] = {role: score(truth, predict(base / str(selected[role]) / endpoint, test))
                             for role, endpoint in [("joint", ""), ("scdm", "scdm")]}
    record["total_seconds"] = time.monotonic()-start
    Path("result.json").write_text(json.dumps(record, indent=2))
