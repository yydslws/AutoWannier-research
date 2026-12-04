"""Build E1f's 96-seed table and 12 grouped rows from the batch directory."""
import argparse
import itertools
import json
import os
from pathlib import Path
from statistics import mean, median

import numpy as np

from e1c_fit import AO, sample
from e1e_fit import endpoint
from e1e_summary import write_csv


def collect(base, legacy_only):
    src = base/'l7-dual-36mat-20261201/runs/GaN'
    meta = json.loads((src/'run.json').read_text())
    sl = slice(meta['target_offset'], meta['target_offset'] + meta['target_count'])
    ao = AO(meta['inputs'])
    data = sample(ao)
    seeds, groups = [], []
    for shell, extra, interval in itertools.product((1, 2), (2, 4), (0, 1000, 5000)):
        rows = []
        for seed in range(8):
            key = f'GaN-main-{extra}-{shell}-4-{seed}-0.1'
            legacy = interval == 0 and seed < 3
            if legacy_only and not legacy:
                continue
            folder = base/'restart-e1e/fits'/key if legacy else Path('fits')/f'{key}-K{interval}'
            result = json.loads((folder/'result.json').read_text())
            if legacy:
                with np.load(folder/'model.npz') as model:
                    result.update(endpoint(data, model['r'], model['c'], sl, ao.ef, model['fixed']))
            dev, val = result['development'], result['validation']
            assert np.isclose(dev['rms_meV'][0], result['dev_rematched_meV'])
            assert result['final_steps'] <= 15000
            row = dict(shell=shell, nw=8+extra, K=interval or 'inf', seed=seed,
                       dev_meV=dev['rms_meV'][0], val_meV=val['rms_meV'][0],
                       val_ef2_meV=val['rms_meV'][1], val_top_projection=val['band_projection_mean'][-1],
                       val_lambda_min=val['lambda_min'], dev_lambda_min=dev['lambda_min'],
                       seconds=result['seconds'], mismatch_k=result['mismatched_k'],
                       dev_fixed_meV=result['dev_fixed_meV'],
                       changes=sum(c['changed_pairs'] > 0 for c in result['reselections']))
            rows.append(row)
            seeds.append(row)
        if legacy_only:
            continue
        best = min(rows, key=lambda r: r['dev_meV'])
        values = [r['val_meV'] for r in rows]
        b0 = 17.9 if shell == 1 else 7.5
        groups.append(dict(shell=shell, nw=8+extra, K=interval or 'inf',
                           val_meV_median=median(values), val_meV_max=max(values),
                           val_meV_iqr=float(np.diff(np.percentile(values, [25, 75]))[0]),
                           wins=sum(v < b0 for v in values), B0_meV=b0,
                           selected_seed=best['seed'], selected_dev_meV=best['dev_meV'],
                           selected_val_meV=best['val_meV'], selected_ef2_meV=best['val_ef2_meV'],
                           val_minus_dev_median=median(r['val_meV']-r['dev_meV'] for r in rows),
                           ef2_median=median(r['val_ef2_meV'] for r in rows),
                           top_projection_worst=min(r['val_top_projection'] for r in rows),
                           val_lambda_min_median=median(r['val_lambda_min'] for r in rows),
                           dev_lambda_min_median=median(r['dev_lambda_min'] for r in rows),
                           mismatched_k_total=sum(r['mismatch_k'] for r in rows),
                           change_events_total=sum(r['changes'] for r in rows),
                           seconds_mean=mean(r['seconds'] for r in rows)))
    return seeds, groups


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--legacy-only', action='store_true')
    args = parser.parse_args()
    seeds, groups = collect(Path(os.environ['AW_DATA']), args.legacy_only)
    output = Path('summary')
    output.mkdir(exist_ok=True)
    write_csv(output/('legacy.csv' if args.legacy_only else 'seeds.csv'), seeds)
    if groups:
        write_csv(output/'groups.csv', groups)
