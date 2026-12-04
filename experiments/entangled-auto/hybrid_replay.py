"""Replay saved development checkpoints with held-out tier predictions."""
import argparse
import json
from pathlib import Path


def replay(folder, predictions, k, min_margin):
    checkpoints = {i: json.loads((folder / str(i) / "development.json").read_text())
                   for i in range(1, 6)}

    def rank(tiers, step):
        return sorted(tiers, key=lambda i: checkpoints[i][step]["development"]["all_target"]["RMS_meV"])

    def seconds(tier, step):
        return checkpoints[tier][step]["seconds"]

    total = sum(seconds(i, "400") for i in checkpoints)

    def result(tier, cost):
        metrics = checkpoints[tier]["400"]["development"]
        near = metrics["Ef_pm2"]
        return dict(tier=tier, all=metrics["all_target"]["RMS_meV"],
                    near=near and near["RMS_meV"], seconds=cost, percent=100*cost/total)

    eligible = sorted((r for r in predictions if r["features"][1] >= min_margin),
                      key=lambda r: r["held_out_log_prediction"])
    shortlist = [r["tier"] for r in eligible[:k]]
    top = rank(shortlist, "100")[0]
    hybrid_cost = sum(seconds(i, "100") for i in shortlist) + seconds(top, "400") - seconds(top, "100")
    pair = rank(checkpoints, "50")[:2]
    winner = rank(pair, "100")[0]
    race_cost = (sum(seconds(i, "50") for i in checkpoints)
                 + sum(seconds(i, "100") - seconds(i, "50") for i in pair)
                 + seconds(winner, "400") - seconds(winner, "100"))
    return dict(shortlist=shortlist, hybrid=result(top, hybrid_cost), race=result(winner, race_cost),
                best=result(rank(checkpoints, "400")[0], total))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--top-k", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--min-margin", type=int, default=1)
    args = parser.parse_args()
    rows = json.loads(args.predictions.read_text())["rows"]
    output = {}
    for folder in sorted(args.job.iterdir()):
        if len(list(folder.glob("*/development.json"))) == 5:
            output[folder.name] = replay(folder, [r for r in rows if r["name"] == folder.name],
                                         args.top_k, args.min_margin)
    print(json.dumps(output, indent=2))
