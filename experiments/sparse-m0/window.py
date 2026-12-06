"""Fixed-window benchmark with one-to-one spectral matching and explicit coverage."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from tools.evaluation import Model

material = sys.argv[1]
large = material == "TBG1084"
mesh = int(os.environ["AW_FIXED_MESH"])
halfwidth = float(os.environ.get("AW_FIXED_HALFWIDTH", "0.5"))
skip_align = os.environ.get("AW_FIXED_SKIP_ALIGN", "0") == "1"
root = Path(__file__).resolve().parents[2]
pre = Path(os.environ["AW_FIXED_INPUT"])


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False))


def run(solver, *args):
    tag = args[0] if args else solver
    env = dict(os.environ, AW_PHASE_RSS="1", AW_TIMING_FILE=str(Path(tag + ".phases.json").resolve()))
    subprocess.run([env["AW_JULIA"], f"--project={root}", str(Path(__file__).with_name("run.jl")),
                    material, solver, "dual", *args], env=env, check=True)


def reference(label, count, seed):
    rng = np.random.default_rng(seed)
    points = np.column_stack((rng.random((count, 2)), np.zeros(count)))
    path = label + "-points.json"
    dest = label + "-ref.json"
    save(path, points.tolist())
    run("reference", path, dest)
    return points, json.loads(Path(dest).read_text())


def errors(ref, pred, ef, width):
    squared = []
    total = 0
    for truth, model in zip(ref, pred):
        truth = np.asarray(truth)
        target = truth[abs(truth-ef) <= width]
        total += len(target)
        diff = (target[:, None] - model) * 1000
        r, c = linear_sum_assignment(diff**2)
        squared.extend(diff[r, c]**2)
    rms = float(np.sqrt(np.mean(squared))) if squared else None
    return dict(rms_meV=rms if len(squared) == total else None, matched_rms_meV=rms,
                matched=len(squared), total=total)


def predict(folder, points):
    return Model(folder, mesh=(mesh, mesh, 1)).bands(points)


def score(ref, pred, ef):
    scores = {"target": errors(ref, pred, ef, halfwidth)}
    if all(min(row) < ef - 2 and max(row) > ef + 2 for row in ref):
        scores["Ef2"] = errors(ref, pred, ef, 2.)
    else:
        scores["Ef2"] = {"rms_meV": None, "reason": "reference does not cover Ef±2 eV"}
    return scores


start = time.monotonic()
run("sparse_interior")
build_seconds = time.monotonic() - start
base = Path("sparse_interior-dual")
candidates = sorted(int(p.name) for p in base.iterdir() if p.is_dir())
timing = json.loads((base / "timing.json").read_text()) if (base / "timing.json").exists() else None
ef = (json.loads(Path("neutrality.json").read_text())["ef"] if large else
      json.loads((pre/"info.json").read_text())["fermi_level"])
points, ref = reference("dev", 6 if large else 24, 12062026)
if material == "TBG76" and not skip_align:
    run("dense_interior")
    alignment = {}
    for n in candidates:
        a = predict(base/str(n), points)
        b = predict(Path("dense_interior-dual")/str(n), points)
        delta = (a-b)*1000
        alignment[n] = dict(all_rms_meV=float(np.sqrt(np.mean(delta**2))),
                            all_max_meV=float(np.max(abs(delta))), sparse=score(ref,a,ef),
                            dense=score(ref,b,ef))
    save("alignment.json", alignment)
else:
    endpoints = {"joint": "", "scdm": "scdm"}
    development = {}
    selected = {}
    for role, end in endpoints.items():
        scores = {n: score(ref, predict(base/str(n)/end, points), ef) for n in candidates}
        development[role] = scores
        valid = [n for n in candidates if scores[n]["target"]["rms_meV"] is not None]
        if not valid:
            save("incomplete-dev.json", development)
            raise ValueError("No candidate covers all development targets")
        selected[role] = min(valid, key=lambda n: scores[n]["target"]["rms_meV"])
    record = dict(selected=selected, development=development, ef=ef, frozen_halfwidth=halfwidth,
                  mesh=mesh, build_seconds=build_seconds,
                  seconds_through_selection=time.monotonic()-start, timing=timing)
    save("selection.json", record)
    points, ref = reference("independent", 8 if large else 32, int(os.environ.get("AW_TEST_SEED", "202612062")))
    record["independent"] = {role: score(ref, predict(base/str(selected[role])/end, points), ef)
                             for role, end in endpoints.items()}
    record["total_seconds"] = time.monotonic()-start
    save("result.json", record)
