"""Summarize one complete E1d batch against the frozen E1c main table."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    for name in ('fits', 'e1c_table', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.e1c_table.open() as handle:
        old = {(r['material'], r['arm'], int(r['shell']), int(r['nw']), int(r['weight']),
                float(r['mu'])): r for r in csv.DictReader(handle)}
    groups = defaultdict(list)
    for path in args.fits.glob('*/result.json'):
        r = json.loads(path.read_text())
        p = r['parameters']
        nw = len(r['validation']['band_projection_mean'])+p['extra']
        groups[p['material'], p['shell'], nw, p['weight'], p['mu'], p['epsilon']].append(r)
    if len(groups)!=96:
        raise ValueError(f'Expected 96 groups, got {len(groups)}')
    rows, wins = [], defaultdict(list)
    for (material, shell, nw, w, mu, eps), runs in sorted(groups.items()):
        if sorted(r['parameters']['seed'] for r in runs)!=[0, 1, 2]:
            raise ValueError('Incomplete seed group')
        row = dict(material=material, shell=shell, nw=nw, weight=w, mu=mu, epsilon=eps,
                   seeds=3, hit_limit=sum(r['hit_limit'] for r in runs),
                   min_k_lambda_min_median=median(r['development']['lambda_min'] for r in runs),
                   validation_min_band_mean_median=median(min(r['validation']['band_projection_mean']) for r in runs))
        drops = [r['relative_loss_drop'] for r in runs if r['loss_window_steps']==1000]
        row.update(full_loss_windows=len(drops), relative_loss_drop_median=median(drops) if drops else None)
        for i, metric in enumerate(('all', 'ef2')):
            vals = [r['validation'] for r in runs]
            row[metric+'_meV'] = median(v['rms_meV'][i] for v in vals)
            row['B0_'+metric+'_meV'] = median(v['B0_meV'][i] for v in vals)
            for arm in ('main', 'control'):
                ref = old.get((material, arm, shell, nw, w, mu if arm=='main' else 0.))
                row['e1c_'+arm+'_'+metric+'_meV'] = ref['validation_original8_'+metric+'_meV_median'] if ref else None
            if all(r['B0_same_nw'] for r in runs):
                wins[material, shell, metric].append(median(v['rms_meV'][i]-v['B0_meV'][i] for v in vals))
        rows.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/'main_table.csv', rows)
    write_csv(args.output/'stop_loss.csv', [dict(material=m, shell=s, metric=metric, groups=len(d),
              wins=sum(x<0 for x in d), ties=sum(x==0 for x in d), losses=sum(x>0 for x in d))
              for (m, s, metric), d in sorted(wins.items())])


if __name__ == '__main__':
    main()
