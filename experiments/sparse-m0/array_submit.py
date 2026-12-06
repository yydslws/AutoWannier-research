"""Submit one k per PBS array subjob, then a dependent Wannier assembly job."""
import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument("input", type=Path)
parser.add_argument("config", type=Path)
parser.add_argument("assembly_pbs", type=Path, help="PBS script invoking the solver with this input and config")
args = parser.parse_args()
cfg = json.loads(args.config.read_text())
mesh = cfg["kmesh"]
points = [[i/n for i,n in zip(ijk,mesh)] for ijk in itertools.product(*(range(n) for n in mesh))]
root = Path(__file__).resolve().parents[2]
out = Path(tempfile.mkdtemp(prefix="k-shards-",dir=Path.cwd()))
request = out/"request.json"
request.write_text(json.dumps(dict(input=str(args.input.resolve()),points=points,
                                   ef=cfg["fermi_level"],nb=cfg.get("num_band",32))))
env = dict(os.environ,CODE=str(root),REQUEST=str(request),AW_K_SHARDS=str(out))
job = subprocess.check_output(["qsub","-J",f"1-{len(points)}%8","-v","CODE,REQUEST",
                               str(Path(__file__).with_name("karray.pbs"))],env=env,text=True).strip()
print(job,flush=True)
subprocess.run(["qsub","-W",f"depend=afterok:{job}","-v","AW_K_SHARDS",str(args.assembly_pbs)],env=env,check=True)
