"""Summarize complete selections, with exact archived development endpoint checks."""
import json
import math
from pathlib import Path

from replay import DATA, NAMES, read


def rms(receipt):
    dev = receipt["development"]
    return [dev[k]["RMS_meV"] if dev[k] else None for k in ("all_target", "Ef_pm2")]


def match(folder, reference_config, candidate):
    wanted = dict(reference_config, scdm_mu=candidate["mu"], scdm_sigma=candidate["sigma"],
                  num_wann=candidate["nw"])
    for stage in ("confirmation", "bootstrap", "screen"):
        for path in sorted((folder/stage).rglob("config.json")):
            cfg = read(path)
            if not all(math.isclose(cfg.get(key,math.inf), wanted[key],rel_tol=1e-12,abs_tol=1e-12)
                       for key in ("scdm_mu","scdm_sigma")):
                continue
            if any(cfg.get(key) != wanted.get(key) for key in cfg.keys() | wanted.keys()
                   if key not in ("scdm_mu","scdm_sigma")):
                continue
            report = path.parent/"model/disentangle-report.json"
            receipt = path.parent/"receipt.json"
            if not report.exists() or not receipt.exists():
                continue
            selected = read(report)["scdm"]["selected"]
            if selected["columns"] == candidate["columns"] and not read(receipt).get("failed"):
                return {"development_RMS_meV":rms(read(receipt)), "receipt":str(receipt)}
    return None


def summarize(name):
    folder = DATA/"l7-dual-36mat-20261201/runs"/name
    if not folder.exists():
        folder = DATA/"large-system-compare-20261202"/name/"ours"
    ref = read(folder/"result.json")["selected"]["all_target"]["receipt"]
    cfg = read(Path(ref["output"])/"config.json")
    trial = read(Path(name+".json"))
    rows = trial["rows"]
    default = [r for r in rows if r["shift"] == -0.1 and r["scale"] == 0.2]
    def pick(subset):
        return min((r["feasible"] for r in subset if r["feasible"]),
                   key=lambda row:row["spread"],default=None)
    done = trial["status"] == "complete"
    picks = dict(main=pick(rows) if done else None,
                 raw=max((r["raw"] for r in rows),key=lambda row:row["s"]) if done else None,
                 default=pick(default) if len(default) == 5 else None)
    budgets = {}
    for key, candidate in picks.items():
        if candidate is None:
            continue
        nx,ny,nz = cfg["kmesh"]
        x, rem = divmod(candidate["anchor"]-1,ny*nz)
        y,z = divmod(rem,nz)
        candidate["anchor_fractional"] = [x/nx,y/ny,z/nz]
        hit = match(folder,cfg,candidate)
        if hit:
            candidate.update(hit)
        else:
            budgets[key] = sum(cfg.get(k,0) for k in ("mlwf_seconds","subspace_opt_seconds",
                                                        "subspace_opt_post_mlwf_seconds"))/3600
    return dict(seconds=trial["seconds"],status=trial["status"],completed=len(rows),
                default_completed=len(default),feasible=sum(bool(r["feasible"]) for r in rows),
                reference=rms(ref),picks=picks,optimizer_budget_node_hours=budgets)


if __name__ == "__main__":
    print(json.dumps({m:summarize(m) for m in NAMES},indent=2))
