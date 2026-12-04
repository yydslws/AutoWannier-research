import json, math
from pathlib import Path


def fit(rows, meta):
    tables = {n: {} for n in meta}
    for row in rows:
        a = min(row["ao"])
        l = min(row["link"])
        tables[row["name"]][row["tier"]] = [a, l, min(a, l)]
    thresholds = {0, 1}
    gains = {0}
    for entries in tables.values():
        for i, (_, _, s) in entries.items():
            thresholds.update([s, math.nextafter(s, math.inf)])
            if i - 1 in entries:
                prev = entries[i - 1][2]
                if prev > 0:
                    gain = (s - prev) / prev
                    if gain >= 0:
                        gains.add(math.nextafter(gain, math.inf))
    best = -1
    for cutoff in sorted(thresholds):
        for tol in sorted(gains):
            picks = {}
            for name, entries in tables.items():
                pick = 5
                for i, (_, _, s) in sorted(entries.items()):
                    prev = entries.get(i - 1, [0, 0, 0])[2]
                    if s >= cutoff or (prev > 0 and (s - prev) / prev < tol):
                        pick = i
                        break
                picks[name] = pick
            count = sum(
                meta[n]["passed"][i - 1] and i in tables[n] for n, i in picks.items()
            )
            if count > best:
                best = count
                result = dict(
                    count=count, threshold=cutoff, relative_gain=tol, picks=picks
                )
    return dict(
        rule="Use min of the two worst singular values. Compare consecutive available tier numbers only. If neither condition triggers, choose tier 5. Maximize development successes, breaking ties by ascending cutoff then gain threshold.",
        worst_by_tier=tables,
        **result,
    )


if __name__ == "__main__":
    import sys

    rows = [json.loads(line) for line in open(sys.argv[1]) if line.startswith("{")]
    meta = json.load(open(sys.argv[2]))
    assert len({(r["name"], r["tier"]) for r in rows}) == len(rows) == 59
    print(json.dumps(fit(rows, meta), indent=2))
