import os
import sys
from pathlib import Path

import numpy as np
from tools.evaluation import AO, Model
from workflow.run import Server
from workflow.selection import load, dump, metrics

name, method, weight, tier = sys.argv[1:5]
check = "--check" in sys.argv
src = Path(os.environ["AW_DATA"]) / "l7-dual-36mat-20261201/runs" / name
run = load(src / "run.json")
cfg_path = src / "screen" / f"{int(tier)-1:02d}" / "config.json"
cfg = load(cfg_path)
cfg.pop("pre_joint_out", None)
cfg.update(use_MLWF=False, subspace_opt_keep_pre_joint=False,
           subspace_opt_iters=1 if check else 400, subspace_opt_post_mlwf=False,
           subspace_opt_checkpoints=True, subspace_opt_checkpoint_iters=[50,100,200,400],
           check_extra_gradient=check)
ref = np.load(src / "development-reference.npz")
if method == "I1":
    mesh = np.array(cfg["kmesh"])
    points = np.random.default_rng(20261204).random((32, 3))
    points[:, mesh == 1] = 0
    delta = points[:, None, :] - ref["k"][None, :, :]
    assert np.min(np.linalg.norm(delta - np.rint(delta), axis=2)) > 1e-10
    assert np.all(np.max(abs(points*mesh-np.rint(points*mesh)),axis=1)>1e-10)
    offset = run["target_offset"]
    targets = AO(run["inputs"]).bands(points)[:,offset:offset+run["target_count"]]
    cfg.update(probe_points=points.tolist(), probe_target_energies=targets.tolist(),
               probe_mse_weight=float(weight))
elif method == "I5":
    cfg["hamiltonian_smoothness_weight"] = float(weight)
else:
    raise ValueError(method)
out = Path.cwd() / os.environ["PBS_JOBID"] / name / (method+"-"+weight) / tier
out.mkdir(parents=True)
server = Server(run["inputs"], cfg_path, os.environ["AW_JULIA"], out/"solver.log")
try:
    answer = server.invoke(cfg,out/"model")
finally:
    server.close()
if not answer["success"]:
    if name == "GaN" and tier == "2" and "Frozen decomposition" in answer["error"]:
        dump(out/"failure.json",answer)
        sys.exit(0)
    raise RuntimeError(answer["error"])
if check:
    errors = [float(line.split()[-1]) for line in (out/"solver.log").read_text().splitlines()
              if "EXTRA_GRADIENT_RELATIVE_ERROR" in line]
    assert len(errors)==3 and max(errors)<1e-5, errors
    print(method, errors)
    sys.exit(0)
steps = answer["report"]["subspace_opt_iterations"]
result = {}
for step in [50,100,200,400]:
    folder = out/"model"/"checkpoints"/(str(step) if step<=steps else "joint")
    predicted = Model(folder,mesh=cfg["kmesh"]).bands(ref["k"])[:,:run["target_count"]]
    result[str(step)] = dict(actual_steps=min(steps,step),development=metrics(ref["reference"],predicted,cfg["fermi_level"]))
result["endpoint"] = load(out/"model"/"checkpoints/joint/stats.json")
result["stop_reason"] = answer["report"]["subspace_opt_stop_reason"]
dump(out/"development.json",result)
