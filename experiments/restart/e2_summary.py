"""Report complete seed groups and independently available first-three E2 decisions."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from e1e_summary import write_csv
from e2 import ARMS, BROAD, PRIMARY, capacity, grid


def read(task, fits, n, nw):
    material, shell, extra, seed, arm = task
    mu, interval = ARMS[arm]
    key = f'{material}-main-{extra}-{shell}-4-{seed}-{mu}-K{interval}'
    path = fits/key/'result.json'
    if not path.exists():
        return None
    r = json.loads(path.read_text())
    dev, val = r['development'], r['validation']
    if r['B0_nw'] != nw or r['B0_same_nw'] != (n+extra == nw) or r['final_steps'] > 15000:
        raise ValueError(f'{key}: orbital count or step limit mismatch')
    all_b0, window_b0 = val['B0_meV']
    return dict(material=material, shell=shell, nw=n+extra, arm=arm, seed=seed,
                dev=dev['rms_meV'][0], val=val['rms_meV'][0], ef2=val['rms_meV'][1],
                b0=all_b0, b0_ef2=window_b0, mismatch=r['mismatched_k'],
                changes=sum(c['changed_pairs'] > 0 for c in r['reselections']),
                fixed_dev=r['dev_fixed_meV'], top=val['band_projection_mean'][-1],
                lambda_min=val['lambda_min'], seconds=r['seconds'])


def stats(rows, expected):
    out = dict(completed=len(rows), expected=expected)
    first = sorted((r for r in rows if r['seed'] < 3), key=lambda r: r['seed'])
    if len(first) == 3:
        best = min(first, key=lambda r: r['dev'])
        out.update(selected_seed=best['seed'], selected_dev=best['dev'], selected_val=best['val'],
                   selected_ef2=best['ef2'], b0=best['b0'], b0_ef2=best['b0_ef2'],
                   all_win=int(best['val'] < best['b0']), selected_gap=best['val']-best['dev'],
                   ef2_win=None if best['ef2'] is None else int(best['ef2'] < best['b0_ef2']))
    if len(rows) == expected:
        vals = [r['val'] for r in rows]
        window = [r['ef2'] for r in rows if r['ef2'] is not None]
        out.update(val_median=median(vals), val_max=max(vals), iqr=float(np.ptp(np.percentile(vals,[25,75]))),
                   wins=sum(r['val'] < r['b0'] for r in rows), ef2_median=median(window) if window else None,
                   gap_median=median(r['val']-r['dev'] for r in rows),
                   top_min=min(r['top'] for r in rows), lambda_min_median=median(r['lambda_min'] for r in rows),
                   mismatch_total=sum(r['mismatch'] for r in rows), changes_total=sum(r['changes'] for r in rows),
                   seconds_mean=mean(r['seconds'] for r in rows))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('group', choices='abc')
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    seeds, groups = [], []
    for material in BROAD if args.group == 'b' else PRIMARY:
        n, nw = capacity(material)
        for shell in (1, 2):
            bins = {}
            group = dict(material=material, shell=shell, b0_nw=nw)
            for task in grid(args.group, material, shell):
                _, _, extra, seed, arm = task
                label = ('same' if n+extra == nw else 'plus2') + '_' + arm
                rows = bins.setdefault(label, [])
                row = read(task, Path('fits'), n, nw)
                if row is None:
                    if not args.partial:
                        raise FileNotFoundError(str(task))
                    continue
                rows.append(row)
                seeds.append(row)
            for label, rows in bins.items():
                group.update({label+'_'+k:v for k,v in stats(rows, 8 if args.group=='a' else 3).items()})
            groups.append(group)
    prefix = Path('summary')/('E2'+args.group+('-partial' if args.partial else ''))
    prefix.mkdir(parents=True, exist_ok=True)
    keys = dict.fromkeys(k for g in groups for k in g)
    write_csv(prefix/'groups.csv', [{k:g.get(k) for k in keys} for g in groups])
    if seeds:
        write_csv(prefix/'seeds.csv', seeds)


if __name__ == '__main__':
    main()
