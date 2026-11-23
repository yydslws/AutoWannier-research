"""Compare a fresh select result to a development-only campaign completion.

Reads saved development receipts only. Never reads coordinates, reference arrays,
or holdout scores. Small CSV output is suitable for an experiment README.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.configuration import active_config
from workflow.selection import digest


def compare(fresh, historical, tolerance_meV=1e-6):
    new=json.loads(Path(fresh).read_text())
    old=json.loads(Path(historical).read_text())
    screen=new['screen'];oldscreen=old['search']
    if len(screen)!=14 or len(oldscreen)!=14:
        raise ValueError('Incomplete screening')
    for a,b in zip(screen,oldscreen):
        if a['label']!=b['label'] or a['failed']!=b['failed']:
            raise ValueError('Candidate identity or construction status changed')
        if a.get('config_sha256')!=b.get('config_sha256'):
            # Schema cleanup may remove ignored historical fields. Verify each
            # receipt hash against its original config before comparing active inputs.
            configs=[]
            for row in (a,b):
                path=Path(row['output'])/'config.json'
                cfg=json.loads(path.read_text())
                if digest(cfg)!=row['config_sha256']:
                    raise ValueError('Receipt configuration hash mismatch')
                configs.append(active_config(cfg))
            if configs[0]!=configs[1]:
                raise ValueError('Candidate effective config changed')
    table=[]
    for metric,selected in new['selected'].items():
        previous=old['selected'][metric]
        if selected['failed']!=previous['failed'] or selected.get('candidate_id')!=previous.get('candidate_id'):
            raise ValueError('Selected candidate changed')
        if selected['failed']:
            continue
        a,b=selected['receipt'],previous['receipt']
        if a['seed']!=b['seed'] or a['converged']!=b['converged']:
            raise ValueError('Selected seed / convergence changed')
        for error in ('all_target','Ef_pm2','outside_Ef_pm2'):
            x,y=a['development'][error],b['development'][error]
            if (x is None)!=(y is None):
                raise ValueError('Metric applicability changed')
            if x is None:continue
            delta=x['RMS_meV']-y['RMS_meV']
            if abs(delta)>tolerance_meV:
                raise ValueError(f'Development error mismatch: {metric}/{error}: {delta} meV')
            table.append(dict(path=metric,candidate=selected['candidate_id'],seed=a['seed'],
                metric=error,historical_dev_RMS_meV=y['RMS_meV'],reproduced_dev_RMS_meV=x['RMS_meV'],
                delta_meV=delta,converged=a['converged']))
    return table


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fresh_result');p.add_argument('historical_development_complete')
    p.add_argument('output_csv');p.add_argument('--tolerance-meV',type=float,default=1e-6)
    args=p.parse_args()
    rows=compare(args.fresh_result,args.historical_development_complete,args.tolerance_meV)
    if not rows:raise ValueError('No valid selected endpoint to compare')
    with Path(args.output_csv).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    print(f'PASS: 14 candidate config hashes/statuses, both choices/seeds/convergence, {len(rows)} development metrics')

if __name__=='__main__':main()
