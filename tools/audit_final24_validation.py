"""Audit saved development and holdout caches without interpolation or reference solves."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pathlib import Path
import numpy as np
from tools.final24_validation import now
from workflow.selection import load,dump,digest,metrics,choose_omega,choose_error,SEEDS
from workflow.run import sha
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
b=parser.parse_args().output;reg=load(b/'registration.json');f=load(b/'freeze.json');score=load(b/'holdout/results.json');audits=[];attempts=[]
for p,expected in f['files'].items():assert sha(p)==expected,p
assert sha(b/'freeze.json')==score['freeze_sha256'];assert sha(b/'holdout/points.json')==score['points_sha256']
q=np.array(load(b/'holdout/points.json'));assert q.shape==(1000,3)
for m,meta in reg['materials'].items():
 folder=b/'runs'/m;result=load(folder/'result.json');p=load(folder/'prediction.json');cs=load(folder/'candidates.json');choices=load(folder/'choices.json')['indices'];devref=np.load(folder/'development-reference.npz')['reference']
 assert result['scan']==p['scan']==(p['highest_target_band_mean']<.25)
 assert [c['config']['num_wann']-meta['target_count'] for c in cs]==([0,1,2,4,6] if p['scan'] else [0])
 for metric,i in choices.items():
  if p['scan']:assert i==choose_error(result['screen'],metric)
 for group in result['confirmations'].values():
  assert [r['seed'] for r in group]==SEEDS
  for s in result['selected'].values():
   if not s['failed'] and s['receipt']['output'] in [r['output'] for r in group]:assert s['receipt']==group[choose_omega(group)]
 allrows=result['screen']+[r for rows in result['confirmations'].values() for r in rows]
 assert sum(r['total_seconds'] for r in allrows)==result['total_attempt_seconds']
 for r in allrows:
  attempts.append(dict(material=m,**r))
  if 'output' not in r:continue
  dest=Path(r['output']);cfg=load(dest/'config.json');assert digest(cfg)==r['config_sha256']
  if not r['failed']:
   for name,expected in r['endpoint_sha256'].items():assert sha(dest/'model'/name)==expected
   assert metrics(devref,np.load(dest/'development.npz')['prediction'],cfg['fermi_level'])==r['development']
 row=score['materials'][m];cache=np.load(b/'holdout'/f'{m}.npz');np.testing.assert_array_equal(cache['k'],q);ref=cache['reference'];ef=meta['config']['fermi_level']
 for method in ['new','baseline']:
  for metric,s in row[method].items():
   if s['failed']:continue
   pred=cache[f'{method}_{metric}'];o,n=s['offset'],s['count'];assert metrics(ref[:,o:o+n],pred[:,:n],ef)==s['metrics']
 for metric,c in row['common'].items():
  if c['failed']:continue
  o,n=c['offset'],c['count']
  for method in ['new','baseline']:
   s=row[method][metric];pred=cache[f'{method}_{metric}'][:,o-s['offset']:o-s['offset']+n]
   assert metrics(ref[:,o:o+n],pred,ef)==c[method]
 audits.append(dict(material=m,development_and_once_score_verified=True))
dump(b/'final-audit.json',dict(checked_utc=now(),freeze_sha256=sha(b/'freeze.json'),holdout_results_sha256=sha(b/'holdout/results.json'),
 verified_frozen_files=len(f['files']),materials=audits,attempts=len(attempts),failed=sum(r['failed'] for r in attempts),
 selected_unconverged={metric:[m for m,v in f['materials'].items() if not v['new']['selected'][metric]['failed'] and not v['new']['selected'][metric]['receipt']['converged']] for metric in ['all_target','Ef_pm2']},
 reinterpolated=False,reference_bands_recomputed=False))
print('ALL AUDITS PASSED',len(audits),'materials',len(attempts),'attempts',len(f['files']),'frozen files')
print('Selected unconverged',load(b/'final-audit.json')['selected_unconverged'])
