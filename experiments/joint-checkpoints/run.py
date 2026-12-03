"""Score matched joint-optimizer checkpoints on the archived development reference."""
import json
import os
import sys
from pathlib import Path

import numpy as np

from tools.evaluation import Model
from workflow.run import Server
from workflow.selection import metrics


def read(path):
    return json.loads(path.read_text())


def main():
    root, material, optimizer = sys.argv[1:]
    source = Path(root) / material
    old = source / "ours"
    cfg_file = old / "confirmation/grid-extra6-mu0/config.json"
    cfg = read(cfg_file)
    assert cfg["num_wann"] == {"TBG76": 310, "TBG148": 598, "Si63": 258}[material]
    assert optimizer in ("cg", "lbfgs")
    cfg.update(use_MLWF=False, subspace_opt_optimizer=optimizer,
               subspace_opt_seconds=3600.0, subspace_opt_checkpoints=True,
               subspace_opt_keep_pre_joint=False)
    out = Path.cwd() / "model"
    if out.exists():
        raise FileExistsError(out)
    pre = Path(read(source / "settings.json")["source"]) / "preprocessed"
    server = Server(pre, cfg_file, os.environ["AW_JULIA"], "solver.log")
    try:
        answer = server.invoke(cfg, out)
        if not answer["success"]:
            raise RuntimeError(answer["error"])
    finally:
        server.close()
    r = answer["report"]
    if not r["subspace_opt_performed"] or not r["post_mlwf_performed"]:
        raise RuntimeError("Incomplete joint or post-MLWF endpoint")
    dev = np.load(old / "development-reference.npz")
    ref = dev["reference"]
    rows = {}
    for folder in sorted((out / "checkpoints").iterdir()) + [out]:
        if folder == out:
            row = dict(spread=r["Omega"], projected_gradient_inf=r["post_mlwf_projected_gradient_inf"],
                       seconds=r["subspace_opt_seconds"] + r["post_mlwf_seconds"])
            label = "post_mlwf"
        else:
            row = read(folder / "stats.json")
            label = folder.name
        model = Model(folder, mesh=cfg["kmesh"])
        pred = np.concatenate([model.bands(q)[:, :ref.shape[1]]
                               for q in np.array_split(dev["k"], 14)])
        row["development"] = metrics(ref, pred, cfg["fermi_level"])
        rows[label] = row
        Path("development.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
