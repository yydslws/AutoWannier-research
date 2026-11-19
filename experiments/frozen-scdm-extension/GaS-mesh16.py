"""Fixed 16x16 GaS continuation; no retuning and no new holdout claim."""
import importlib.util,json,os,sys,subprocess,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('extension_run',Path(__file__).with_name('run.py'));r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
B=r.BASE/'GaS-mesh16';B.mkdir(exist_ok=True)
def prepare():
 r.validate('GaS');cfg=json.loads((r.BASE/'runs/GaS/frozen/config.json').read_text());cfg['kmesh']=[16,16,1]
 for arm in ('direct','frozen'):
  c=dict(cfg,scdm_frozen=arm=='frozen',use_MLWF=False)
  result=r.solve('GaS',c,B/arm)
  if result is None:raise RuntimeError('Construction failed')
 request=dict(pre=str(r.inputs('GaS')),source=str(B/'frozen'))
 r.dump(B/'request.json',request)
def seed(seed):
 d=B/f'mlwf-{seed}';t=time.monotonic()
 with (B/f'mlwf-{seed}.log').open('w') as log:
  try:rc=subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),str(Path(__file__).with_name('fixed-mlwf.jl')),str(B/'request.json'),'midpoint',str(seed),str(d)],stdout=log,stderr=subprocess.STDOUT,timeout=900).returncode
  except subprocess.TimeoutExpired:rc=124
 r.dump(B/f'mlwf-{seed}.receipt.json',dict(returncode=rc,seconds=time.monotonic()-t))
 if rc:raise RuntimeError('MLWF run failed: '+str(seed))
def evaluate():
 q=np.array(json.loads((ROOT/'experiments/frozen-scdm-extension/configs/holdout-kpoints.json').read_text()))
 # This is the same already-opened holdout; grid points are checked explicitly.
 grid=np.array([[i/16,j/16,0.] for i in range(16) for j in range(16)])
 assert min(np.linalg.norm(grid-k,axis=1).min() for k in q)>1e-10
 ao=r.AO(r.inputs('GaS'));ref=ao.bands(q)[:,12:28];rows=[]
 for arm in ['direct','frozen']+[f'mlwf-{seed}' for seed in range(2026111941,2026111944)]:
  d=B/arm;report=json.loads((d/'disentangle-report.json').read_text())
  rows.append(dict(arm=arm,metrics=r.metrics(ref,r.Model(d,mesh=16).bands(q),ao.ef),diagnostics=report))
 r.dump(B/'results.json',rows)
 print(json.dumps([dict(arm=x['arm'],metrics=x['metrics'],gradient=x['diagnostics'].get('MLWF_projected_gradient_inf')) for x in rows],indent=2))
if sys.argv[1]=='prepare':prepare()
elif sys.argv[1]=='evaluate':evaluate()
else:seed(int(sys.argv[1]))
