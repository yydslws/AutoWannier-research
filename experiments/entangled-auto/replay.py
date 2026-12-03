"""Run the timed training-mesh selector on the twelve registered materials."""
import json
import os
import select
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ["AW_DATA"])
NAMES = "BP hBN GaN GaS InSe GaSe GaTe InTe InS TBG76 TBG148 Si63".split()


def read(path):
    return json.loads(path.read_text())


def run(name):
    folder = DATA / "l7-dual-36mat-20261201/runs" / name
    if not folder.exists():
        folder = DATA / "large-system-compare-20261202" / name / "ours"
    info = read(folder / "run.json")
    receipt = read(folder / "result.json")["selected"]["all_target"]["receipt"]
    cfg = Path(receipt["output"]) / "config.json"
    assert read(cfg)["kmesh"] == info["fine_mesh"]
    req = dict(config=str(cfg), pre=info["inputs"], L=info["L"], U=info["U"])
    args = ["julia", "--project="+str(HERE.parents[1]), str(HERE/"survey.jl")]
    rows = []
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as proc:
        if proc.stdout.readline().strip() != b"READY":
            raise RuntimeError("Julia did not initialize")
        start = time.monotonic()
        proc.stdin.write((json.dumps(req)+"\n").encode())
        status = "timeout"
        while time.monotonic()-start < 60:
            if not select.select([proc.stdout], [], [], max(0,60-(time.monotonic()-start)))[0]:
                break
            line = proc.stdout.readline().strip()
            if line == b"DONE":
                status = "complete"
                break
            if not line:
                raise RuntimeError("worker exited for "+name)
            if line.startswith(b"{"):
                rows.append(json.loads(line))
        elapsed = time.monotonic()-start
        if status == "timeout":
            proc.kill()
    return dict(status=status,seconds=round(elapsed,2),rows=rows)


if __name__ == "__main__":
    for name in NAMES:
        result = run(name)
        Path(name+".json").write_text(json.dumps(result))
        print(name,result["status"],len(result["rows"]),flush=True)
