from pathlib import Path
import json, os
import numpy as np
from workflow.run import Server
from workflow.selection import metrics
from tools.evaluation import Model
old=Path("/home/public/dftcourse3/liwensheng/autowannier-data/large-system-compare-20261202/speed-stop100-r1-qr/TBG76/ours")
load=lambda p: json.loads(p.read_text())
cfg=load(old/"bootstrap/run/config.json")
cfg.update(resume_pre_joint=str(old/"bootstrap/run-l6/model"),subspace_opt_keep_pre_joint=False)
info=load(old/"run.json")
path=Path("resume-config.json")
path.write_text(json.dumps(cfg))
server=Server(info["inputs"],path,os.getenv("AW_JULIA","julia"),"solver.log")
try:
    reply=server.invoke(cfg,Path("model").resolve())
finally:
    server.close()
if not reply["success"]: raise RuntimeError(reply)
r=reply["report"]
for key in ("orthonormality_error","final_frozen_projector_error"):
    if not 0<=r[key]<1e-8: raise ValueError((key,r[key]))
if not np.isfinite([r["Omega"],r["MLWF_projected_gradient_inf"]]).all(): raise ValueError("Invalid diagnostics")
ref=np.load(old/"development-reference.npz")
pred=Model(Path("model"),mesh=cfg["kmesh"]).bands(ref["k"])[:,:ref["reference"].shape[1]]
scores=metrics(ref["reference"],pred,info["fermi_level"])
if not np.isfinite(scores["all_target"]["RMS_meV"]): raise ValueError(scores)
Path("dev-score.json").write_text(json.dumps(dict(development=scores,solver_seconds=reply["seconds"])))
