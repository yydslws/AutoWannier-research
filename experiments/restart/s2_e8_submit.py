"""Submit from restart-s2 on w003. Its scheduler wrapper drops qsub -v assignments."""
from pathlib import Path
import subprocess
import sys

BATCHES = {"hBN-dev": "DEV_PAIR=hBN:WS2", "GaN-dev": "DEV_PAIR=GaN:HfS2",
           "PtS2-dev": "DEV_PAIR=PtS2:ZrSe2", **{m: f"MAT={m}" for m in ("MoS74","TBG76","ZnPS3")}}
template = Path(__file__).with_name("s2_e8.pbs").read_text()
for name in sys.argv[1:] or BATCHES:
    script = template.replace("if [[ -n", BATCHES[name] + "\nif [[ -n")
    path = Path("e8_code") / f"run-{name}.pbs"
    path.write_text(script)
    print(name, subprocess.check_output(["qsub","-N",f"E8-{name}",str(path)], text=True).strip(),flush=True)
