import json
from pathlib import Path
import numpy as np, h5py


def read(p):
    return json.loads(p.read_text())


root = Path.home() / "liwensheng/autowannier-data"
rows = {}
for name in "BP hBN GaN GaS InSe GaSe GaTe InTe InS TBG76 TBG148 Si63".split():
    large = name in ("TBG76", "TBG148", "Si63")
    d = root / (
        "large-system-compare-20261202/" + name + "/ours"
        if large
        else "l7-dual-36mat-20261201/runs/" + name
    )
    run = read(d / "run.json")
    points = []
    for i in range(5):
        e = d / "screen" / (str(i) if large else "%02d" % i)
        if i == 0:
            r = read(e / "model/disentangle-report.json")["scdm"]
            g = np.sqrt(np.maximum(0, np.min(r["gram_eigenvalues"], axis=1)))
            with h5py.File(e / "model/W_AO.h5") as h:
                n = h["W_AO"].shape[-1]
            t = run["target_count"]
            f = [
                t / n,
                np.mean([k["frozen_count"] for k in r["frozen"]]) / t,
                *np.quantile(g, [0, 0.1, 0.5]),
                sum(v > 1 for v in run["fine_mesh"]),
                int(run["spinful"]),
            ]
        receipt = e / "receipt.json"
        score = read(receipt).get("development") if receipt.exists() else None
        points.append(
            [
                score[k]["RMS_meV"]
                for k in ("all_target", "Ef_pm2")
                if k in score and score[k]
            ]
            if score
            else []
        )
    ref = min((p for p in points if p), key=lambda p: p[0])

    def passed(p):
        return bool(p) and all(
            p[j] <= max(ref[j] * 1.2, ref[j] + 0.5)
            for j in range(1 if name == "hBN" else 2)
        )

    flags = list(map(passed, points))
    rows[name] = dict(
        features=list(map(float, f)),
        scores=points,
        passed=flags,
        label=flags.index(True) + 1,
    )
for name, row in rows.items():
    names = [n for n in rows if n != name]
    x = np.array([rows[n]["features"] for n in names])
    s = x.std(0)
    s[s == 0] = 1
    inds = np.argsort(np.linalg.norm((x - row["features"]) / s, axis=1), kind="stable")[
        :3
    ]
    neighbors = [names[i] for i in inds]
    pred = int(np.median([rows[n]["label"] for n in neighbors]))
    row.update(neighbors=neighbors, pred=pred, success=row["passed"][pred - 1])
print(json.dumps(rows, indent=2, allow_nan=False))
