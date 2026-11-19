"""Freeze then evaluate the unchanged 12-grid models on newly registered points."""
import hashlib,json,os,sys,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
B=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119';OUT=B/'final-holdout'
HERE=Path(__file__).parent;MANIFEST=HERE/'configs/formal-models.json';POINTS=HERE/'configs/formal-holdout.json'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
TARGETS={'ZrS2':(4,14),'MoTe2':(16,11),'GaS':(12,16),'MoS2':(6,11),'SnSe2':(5,12)}
def register():
 if MANIFEST.exists() or POINTS.exists():raise ValueError('Refuse to replace registration')
 models={};files={}
 for m in TARGETS:
  cases=[dict(arm=arm,relative_path=str(Path('runs')/m/arm)) for arm in ['direct','frozen']]
  for seed in range(2026111941,2026111944):
   if m=='ZrS2' and seed==2026111943:continue
   d=Path('mlwf')/m/str(seed)
   if m=='GaS' and seed!=2026111941:d=Path('exact-mlwf')/f'GaS-midpoint-{str(seed)[-2:]}'
   cases.append(dict(arm='MLWF',seed=seed,relative_path=str(d)))
  for case in cases:
   d=B/case['relative_path'];case['sha256']={n:sha(d/n) for n in ['config.json','H_k_wann.h5','W_AO.h5','U_optimized.h5','disentangle-report.json']}
   c=json.loads((d/'config.json').read_text());assert c['kmesh']==[12,12,1]
  receipt=B/'receipts'/f'{m}.json';r=json.loads(receipt.read_text())
  for n,h in r['sha256'].items():assert sha(Path(r['path'])/n)==h
  models[m]=dict(cases=cases,input_receipt=r,input_receipt_sha256=sha(receipt),target_offset=TARGETS[m][0],target_count=TARGETS[m][1])
 old=[]
 def walk(v):
  if isinstance(v,list):
   if len(v)==3 and all(type(x) in (int,float) for x in v):old.append(v)
   else:
    for x in v:walk(x)
  elif isinstance(v,dict):
   for x in v.values():walk(x)
 for p in (ROOT/'experiments').rglob('*.json'):
  try:walk(json.loads(p.read_text()))
  except (ValueError,UnicodeDecodeError):pass
 for mesh in [12,16]:old.extend(itertools.product(np.arange(mesh)/mesh,np.arange(mesh)/mesh,[0.]))
 old=np.array(old);rng=np.random.default_rng(2026111961);points=[]
 while len(points)<1000:
  k=np.r_[rng.random(2),0.]
  if np.linalg.norm(old-k,axis=1).min()>1e-10:points.append(k.tolist())
 dump(POINTS,points);dump(MANIFEST,dict(seed=2026111961,points_sha256=sha(POINTS),number=1000,old_triples_checked=len(old),materials=models))
 print('Registered 1000 points and',sum(len(m['cases']) for m in models.values()),'models')
def evaluate():
 if OUT.exists():raise ValueError('Refuse to reopen formal holdout')
 manifest=json.loads(MANIFEST.read_text());assert sha(POINTS)==manifest['points_sha256']
 # Complete verification before any reference/model is evaluated.
 for m,r in manifest['materials'].items():
  for n,h in r['input_receipt']['sha256'].items():assert sha(Path(r['input_receipt']['path'])/n)==h
  for case in r['cases']:
   for n,h in case['sha256'].items():assert sha(B/case['relative_path']/n)==h
 OUT.mkdir();dump(OUT/'opened.json',dict(manifest_sha256=sha(MANIFEST),points_sha256=sha(POINTS),code_commit=os.popen('git rev-parse HEAD').read().strip()))
 q=np.array(json.loads(POINTS.read_text()));results={}
 for m,r in manifest['materials'].items():
  ao=AO(r['input_receipt']['path']);o=r['target_offset'];n=r['target_count'];ref=ao.bands(q)[:,o:o+n];results[m]=[]
  for case in r['cases']:
   d=B/case['relative_path'];report=json.loads((d/'disentangle-report.json').read_text())
   assert report['orthonormality_error']<1e-8 and report.get('final_frozen_projector_error',0)<1e-8
   row=dict(arm=case['arm'],seed=case.get('seed'),metrics=metrics(ref,Model(d,mesh=12).bands(q),ao.ef),
    converged=report.get('MLWF_converged'),gradient=report.get('MLWF_projected_gradient_inf'))
   results[m].append(row);dump(OUT/'results.json',results)
  print(m,[(r['arm'],r['seed'],[r['metrics'][k]['RMS_meV'] for k in ['all_target','Ef_pm2','outside_Ef_pm2']]) for r in results[m]],flush=True)
if __name__=='__main__':register() if sys.argv[1]=='register' else evaluate()
