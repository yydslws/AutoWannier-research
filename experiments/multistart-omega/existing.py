import json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
D=Path(__file__).resolve().parent;REPO=D.parent.parent/'AutoWannier';DEST=REPO/'experiments/multistart-omega'
sources=['experiments/auto-rule/results.json','experiments/auto-rule/diagnostics-results.json','experiments/anchor-sensitivity/results.json']
rows=[];excluded=[];hashes={}
for src in sources:
 p=REPO/src;hashes[src]=hashlib.sha256(p.read_bytes()).hexdigest();data=json.loads(p.read_text())
 for key,r in data['receipts'].items():
  if src.endswith('/auto-rule/results.json'):
   m,mesh,arm,seed=key.split('/');config=f'{m}/{mesh}/{arm}';mesh=int(mesh)
  else:
   config,seed=key.split('/');m=r['material'];reg=data.get('registration')
   if reg is None:reg=json.loads((p.parent/'registration.json').read_text())
   mesh=reg['jobs'][config]['mesh']
  if r['failed'] or 'Omega' not in r or 'metrics' not in r:
   excluded.append(dict(source=src,key=key,material=m,reason=r.get('error','no usable endpoint')));continue
  rows.append(dict(source=src,key=key,material=m,mesh=mesh,config=config,seed=int(seed),Omega=r['Omega'],RMS_meV=r['metrics']['all_target']['RMS_meV'],converged=r['converged']))
def stat(rr):
 x=np.array([r['Omega'] for r in rr]);y=np.array([r['RMS_meV'] for r in rr]);rho=float(spearmanr(x,y).statistic) if len(rr)>1 and np.ptp(x)>0 and np.ptp(y)>0 else None
 return dict(n=len(rr),spearman=rho,converged=sum(r['converged'] for r in rr),Omega_min=float(min(x)),Omega_max=float(max(x)),RMS_min=float(min(y)),RMS_max=float(max(y)))
materials={m:stat([r for r in rows if r['material']==m]) for m in ['ZrS2','GaS','MoTe2','MoS2','SnSe2']}
strata={}
for r in rows:strata.setdefault(r['config'],[]).append(r)
strata={k:stat(rr) for k,rr in strata.items()}
result=dict(source_sha256=hashes,rows=rows,excluded=excluded,by_material=materials,by_config=strata,definition='Spearman over all usable existing endpoints by material, including original A/B, both grids, fixed-anchor diagnostics and all anchor-sensitivity endpoints. No reruns; failed construction has no Omega/error and is excluded; source/key is unique endpoint identity. Config strata provided to expose pooling confounds.')
(DEST/'existing-endpoints.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
(D/'existing-endpoints.json').write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
print(json.dumps(materials,indent=2));print('usable',len(rows),'excluded',len(excluded),flush=True)
