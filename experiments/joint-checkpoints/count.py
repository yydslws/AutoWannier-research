"""Replay the count rule from training inputs and compare archived fine-mesh development scores."""
import json
import os
import select
import subprocess
import time
from pathlib import Path

import numpy as np
from workflow.targets import orbital_indices
from workflow.selection import choose_error


def read(path):
    return json.loads(path.read_text())


def score(receipt):
    dev = receipt["development"]
    return [dev[k]["RMS_meV"] if dev[k] else None for k in ("all_target", "Ef_pm2")]


def compare_score(folder, mesh, row):
    if row.get("extra") is None:
        return
    wanted = row["n"] + row["extra"]
    if wanted == row["best"]:
        row.update(chosen=row["reference"], score_stage="原选中终点")
        return
    for stages in (("confirmation", "bootstrap"), ("screen",)):
        rows = []
        for stage in stages:
            for path in (folder/stage).rglob("receipt.json"):
                cfg_path = path.parent/"config.json"
                if not cfg_path.exists():
                    continue
                cfg = read(cfg_path)
                if cfg["num_wann"] == wanted and cfg["kmesh"] == mesh:
                    rows.append(read(path))
        index = choose_error(rows, "all_target")
        if index is not None:
            row.update(chosen=score(rows[index]), score_stage="细网格筛选" if stages==("screen",) else "确认")
            return


def run():
    data = Path(os.environ["AW_DATA"])
    small = data / "l7-dual-36mat-20261201"
    big = data / "large-system-compare-20261202"
    registry = read(small / "materials.json")["materials"]
    gaps = read(data / "l7-gap-36mat-20261201/predictions.json")
    materials = [m for m, v in registry.items() if v["set"] == "original26"]
    output = Path("count-results.json")
    results = read(output) if output.exists() else {}
    worker = None
    here = Path(__file__).resolve().parent
    for m in materials + ["TBG76", "TBG148", "Si63"]:
        if m in results:
            continue
        folder = small / "runs" / m if m in materials else big / m / "ours"
        info = read(folder / "run.json")
        gap = gaps[m]["gap_eV"] if m in materials else read(folder / "capacity-decision.json")["isolation_gap_eV"]
        selected = read(folder / "result.json")["selected"]["all_target"]["receipt"]
        best_config = read(Path(selected["output"]) / "config.json")
        n = info["target_count"]
        row = dict(gap=gap, n=n, best=best_config["num_wann"], reference=score(selected))
        results[m] = row
        if gap > 0.3:
            row.update(extra=0, seconds=0.0)
        else:
            if worker is None:
                worker = subprocess.Popen([os.environ["AW_JULIA"], "--project="+str(here.parents[1]),
                                           str(here/"count.jl")], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, text=True)
                if worker.stdout.readline().strip() != "READY":
                    raise RuntimeError("Count worker failed to initialize")
            start = time.monotonic()
            pre = Path(info["inputs"])
            types = [list(map(int,l.split())) for l in (pre/"orbital_types.dat").read_text().splitlines()]
            ids = orbital_indices(info["config"]["projection_orbitals"], np.loadtxt(pre/"element.dat",dtype=int,ndmin=1),types)
            request = dict(config=str(Path(selected["output"])/"config.json"), pre=str(pre),
                           orbitals=[int(i)+1 for i in ids])
            worker.stdin.write(json.dumps(request)+"\n")
            worker.stdin.flush()
            if select.select([worker.stdout],[],[],max(0,59.8-(time.monotonic()-start)))[0]:
                row.update(json.loads(worker.stdout.readline()))
            else:
                worker.kill()
                worker.wait()
                worker = None
                row.update(error="60 s deadline")
            row["seconds"] = round(time.monotonic()-start,2)
        compare_score(folder, info["fine_mesh"], row)
        Path("count-results.json").write_text(json.dumps(results,indent=2))
        print(m,row.get("extra"),row.get("error"),row.get("seconds"),flush=True)
    if worker:
        worker.stdin.close()
        worker.wait()


if __name__ == "__main__":
    run()
