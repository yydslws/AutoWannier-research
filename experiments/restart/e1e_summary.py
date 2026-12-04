"""Summarize one complete E1e batch against the frozen E1c and E1d tables."""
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
    for name in ('fits', 'e1c_table', 'e1d_table', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.e1c_table.open() as handle:
        old = {(r['material'], r['arm'], int(r['shell']), int(r['nw']), int(r['weight']),
                float(r['mu'])): r for r in csv.DictReader(handle)}
    with args.e1d_table.open() as handle:
        previous = {(r['material'], int(r['shell']), int(r['nw']), int(r['weight']), float(r['mu'])): r
                    for r in csv.DictReader(handle) if float(r['epsilon']) == .0001}
    groups = defaultdict(list)
    for path in args.fits.glob('*/result.json'):
        r = json.loads(path.read_text())
        p = r['parameters']
        nw = len(r['validation']['band_projection_mean'])+p['extra']
        groups[p['material'], p['shell'], nw, p['weight'], p['mu']].append(r)
    if len(groups)!=72:
        raise ValueError(f'Expected 72 groups, got {len(groups)}')
    rows, wins = [], defaultdict(list)
    for (material, shell, nw, w, mu), runs in sorted(groups.items()):
        if sorted(r['parameters']['seed'] for r in runs)!=[0, 1, 2]:
            raise ValueError('Incomplete seed group')
        row = dict(material=material, shell=shell, nw=nw, weight=w, mu=mu, epsilon=.001,
                   seeds=3, hit_limit=sum(r['hit_limit'] for r in runs),
                   min_k_lambda_min_median=median(r['development']['lambda_min'] for r in runs),
                   validation_min_band_mean_median=median(min(r['validation']['band_projection_mean']) for r in runs))
        warm = [json.loads((Path(r['fidelity_result'])/'result.json').read_text())['validation']
                for r in runs]
        changes = [sum(change['changed_pairs'] for change in r['reselections']) for r in runs]
        row.update(B0_nw=runs[0]['B0_nw'], radius_A=runs[0]['radius_A'],
                   min_band_mean_worst=min(min(r['validation']['band_projection_mean']) for r in runs),
                   min_point_overlap_worst=min(r['validation']['overlap_min'] for r in runs),
                   changed_pairs_total=sum(changes), changed_pairs_median=median(changes),
                   exact_limit=sum(r['final_steps']==15000 for r in runs),
                   exceeded_limit=sum(r['final_steps']>15000 for r in runs),
                   healthy=sum(r['development']['lambda_min']>=1e-3 for r in runs))
        drops = [r['relative_loss_drop'] for r in runs if r['loss_window_steps']==1000]
        row.update(full_loss_windows=len(drops), relative_loss_drop_median=median(drops) if drops else None)
        for i, metric in enumerate(('all', 'ef2')):
            vals = [r['validation'] for r in runs]
            row[metric+'_meV'] = median(v['rms_meV'][i] for v in vals)
            row['B0_'+metric+'_meV'] = median(v['B0_meV'][i] for v in vals)
            for arm in ('main', 'control'):
                ref = old.get((material, arm, shell, nw, w, mu if arm=='main' else 0.))
                row['e1c_'+arm+'_'+metric+'_meV'] = ref['validation_original8_'+metric+'_meV_median'] if ref else None
            row['stage2_worse_'+metric] = sum(v['rms_meV'][i] > start['rms_meV'][i]
                                             for v, start in zip(vals, warm))
            for prior_mu in (1, 10):
                ref = previous[material, shell, nw, w, prior_mu]
                row[f'e1d_mu{prior_mu}_{metric}_meV'] = ref[metric+'_meV']
                row[f'e1c_main_mu{prior_mu}_{metric}_meV'] = ref['e1c_main_'+metric+'_meV']
            if all(r['B0_same_nw'] for r in runs):
                wins[material, shell, mu, metric].append(median(v['rms_meV'][i]-v['B0_meV'][i] for v in vals))
        rows.append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/'main_table.csv', rows)
    write_csv(args.output/'stop_loss.csv', [dict(material=m, shell=s, mu=mu, metric=metric, groups=len(d),
              wins=sum(x<0 for x in d), ties=sum(x==0 for x in d), losses=sum(x>0 for x in d))
              for (m, s, mu, metric), d in sorted(wins.items())])


if __name__ == '__main__':
    main()
