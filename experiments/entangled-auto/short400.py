import json
import os
from pathlib import Path
import numpy as np
from tools.evaluation import Model
from workflow.run import Server
from workflow.selection import metrics, dump, load

root = Path(os.environ["AW_DATA"]) / "l7-dual-36mat-20261201/runs"
for name in "BP hBN GaN GaS InSe GaSe GaTe InTe InS".split():
    src = root / name
    run = load(src / "run.json")
    out = Path.cwd() / os.environ["PBS_JOBID"] / name
    out.mkdir(parents=True)
    ref = np.load(src / "development-reference.npz")
    server = Server(run["inputs"], src/"screen/00/config.json", os.environ["AW_JULIA"],out/"solver.log")
    try:
        for idx in range(5):
            cfg = load(src/"screen"/f"{idx:02d}"/"config.json")
            cfg.pop("pre_joint_out", None)
            cfg.update(use_MLWF=False,subspace_opt_keep_pre_joint=False,
                       subspace_opt_iters=400,subspace_opt_post_mlwf=False,
                       subspace_opt_checkpoints=True,subspace_opt_checkpoint_iters=[50,100,200,400])
            model = out / str(idx+1)
            answer = server.invoke(cfg,model)
            if not answer["success"]:
                if name=="GaN" and idx==1 and "Frozen decomposition" in answer["error"]:
                    dump(model/"failure.json",answer)
                    continue
                raise RuntimeError(answer["error"])
            steps = answer["report"]["subspace_opt_iterations"]
            records = {}
            for step in (50,100,200,400):
                folder = model/"checkpoints"/str(step)
                if not folder.exists():
                    if steps>=step:
                        raise ValueError(f"Missing checkpoint {folder}")
                    folder = model/"checkpoints/joint"
                pred = Model(folder,mesh=cfg["kmesh"]).bands(ref["k"])[:,:run["target_count"]]
                records[step] = dict(actual_steps=min(step,steps),development=metrics(ref["reference"],pred,cfg["fermi_level"]),seconds=load(folder/"stats.json")["seconds"])
            dump(model/"development.json",records)
    finally:
        server.close()
