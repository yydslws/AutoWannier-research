"""Frozen hybrid endpoint selection and exclusive fresh holdout scoring."""
import argparse,copy,csv,os,sys,time
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump,valid,choose_error,choose_omega
from workflow.run import ROOT,sha
from tools.final24_validation import baseline_attempts
from tools.wannier_mesh_bootstrap import solve
from tools.evaluation import AO,Model
SEED=2026112619007319
DATA=Path('/home/public/dftcourse3/liwensheng/autowannier-data')
def register(out):
 out.mkdir(exist_ok=False);boot=DATA/'wannier-bootstrap-dev-20261126';reg=load(boot/'expansion-registration.json');old=load(DATA/'final24-rule-validation-20261125/registration.json');materials={}
 for m,v in reg['materials'].items():
  r=load(boot/'materials'/m/'result.json');coarse=[x for x in r['coarse'] if valid(x)];source=min(coarse,key=lambda x:x['Omega']) if coarse else None
  fine=r.get('fine');rerun=source is not None and source['output']!=r.get('coarse_selected',{}).get('output')
  materials[m]=dict(**v,coarse=r['coarse'],source=source,fine=None if rerun else fine,rerun=rerun,historical=old['materials'][m]['baseline'],development_points=old['materials'][m]['development_points'],target_offset=old['materials'][m]['target_offset'],target_count=old['materials'][m]['target_count'])
 dump(out/'registration.json',dict(materials=materials,seed=SEED,protocol_sha256=sha(ROOT/'experiments/final-validation/final-hybrid-rule/README.md'),protocol_commit='6a648b3',development_only=True))
def run(out):
 for m,v in load(out/'registration.json')['materials'].items():
  if not v['rerun']:continue
  ref=DATA/'wannier-bootstrap-dev-20261126/materials'/m/'development-reference.npz'
  r=solve(v['inputs'],v['config'],out/'rerun'/m,ref,v['source']['output'])
  dump(out/'rerun'/m/'result.json',r)
def freeze(out):
 assert not (out/'freeze.json').exists() and not (out/'holdout').exists()
 reg=load(out/'registration.json');files={str(out/'registration.json'):sha(out/'registration.json')};entries={}
 def record(p,h=None):
  p=Path(p);s=sha(p);assert h is None or s==h;files[str(p)]=s
 def endpoint(r):
  p=Path(r['output']);record(p/'config.json')
  if not r['failed']:
   for n,h in r['endpoint_sha256'].items():record(p/'model'/n,h)
 if (out/'source-sha256.json').exists():
  for name,h in load(out/'source-sha256.json').items():record(out/'source'/name,h)
 record(ROOT/'experiments/final-validation/final-hybrid-rule/README.md',reg['protocol_sha256'])
 for m,v in reg['materials'].items():
  coarse_valid=[r for r in v['coarse'] if valid(r)]
  expected_source=min(coarse_valid,key=lambda r:r['Omega']) if coarse_valid else None
  assert expected_source==v['source']
  fine=load(out/'rerun'/m/'result.json') if v['rerun'] else v['fine'];pool=list(v['baseline_seeds'])+([fine] if fine else []);usable=[r for r in pool if valid(r)];assert usable
  # Check same physical configuration; initialization fields alone may differ.
  for r in pool:
   endpoint(r);c=load(Path(r['output'])/'config.json');c.pop('mlwf_initial_global_seed',None);seedfile=c.pop('mlwf_initial_ao_file',None)
   if seedfile:record(seedfile)
   assert c==v['config']
  for r in v['coarse']:
   endpoint(r);c=load(Path(r['output'])/'config.json');c.pop('mlwf_initial_global_seed',None);assert c==dict(v['config'],kmesh=[16,16,1])
  if fine and valid(fine):
   init=load(Path(fine['output'])/'seed-provenance.json');assert init['source']==v['source']['output']
   record(Path(fine['output'])/'seed-provenance.json');record(Path(fine['output'])/'seed/initial-AO.h5',init['seed_sha256'])
  selected=dict(development=usable[choose_error(usable,'all_target')],omega=usable[choose_omega(usable)],baseline=v['historical']['selected']['all_target']['receipt'])
  for r in selected.values():endpoint(r)
  for n,h in v['input_sha256'].items():record(Path(v['inputs'])/n,h)
  original_path=DATA/'final24-rule-validation-20261125/runs'/m/'result.json';record(original_path);original=load(original_path);screen=original['screen'];attempts=screen+v['baseline_seeds']+v['coarse']+([fine] if fine else [])
  unique={r.get('output',f'failed-screen-{i}'):r for i,r in enumerate(attempts)};historical=baseline_attempts(v['historical']);assert all('total_seconds' in r for r in historical)
  entries[m]=dict(selected=selected,pool=pool,coarse_source=v['source'],new_total_seconds=sum(r['total_seconds'] for r in unique.values()),new_mlwf_seconds=sum(r.get('mlwf_seconds',0) for r in unique.values()),
     baseline_total_seconds=sum(r['total_seconds'] for r in historical),baseline_mlwf_seconds=sum(r.get('mlwf_seconds',0) for r in historical),attempt_count=len(unique),development_scores={k:r['development'] for k,r in selected.items()})
 dump(out/'freeze.json',dict(files=files,materials=entries,holdout_generated=False))
def score(out):
 reg=load(out/'registration.json');fr=load(out/'freeze.json')
 for p,h in fr['files'].items():assert sha(p)==h
 hdir=out/'holdout';hdir.mkdir(exist_ok=False);dump(hdir/'opened.json',dict(once_only=True,freeze_sha256=sha(out/'freeze.json'),started=time.time()))
 q=np.c_[np.random.Generator(np.random.PCG64(reg['seed'])).random((1000,2)),np.zeros(1000)]
 for n in [16,24]:assert not np.any(np.all(np.isclose(q[:,:2]*n,np.round(q[:,:2]*n),atol=1e-10,rtol=0),axis=1))
 for v in reg['materials'].values():assert not np.any(np.all(np.isclose(q[:,None,:2],np.array(v['development_points'])[None,:,:2],atol=1e-10,rtol=0),axis=2))
 dump(hdir/'points.json',q.tolist());rows={}
 from workflow.selection import metrics
 for m,v in reg['materials'].items():
  t=time.monotonic();ao=AO(v['inputs']);ref=ao.bands(q);cache={};saved=dict(k=q,reference=ref);row={};selected=fr['materials'][m]['selected'];cfgs={k:load(Path(r['output'])/'config.json') for k,r in selected.items()}
  lo=max(c['common_target_offset'] for c in cfgs.values());hi=min(c['common_target_offset']+c['common_target_count'] for c in cfgs.values());assert hi>lo
  for method,r in selected.items():
   c=cfgs[method];o,n=c['common_target_offset'],c['common_target_count'];p=r['output']
   if p not in cache:cache[p]=Model(Path(p)/'model',mesh=c['kmesh'][0]).bands(q)
   pred=cache[p];saved[method]=pred
   row[method]=dict(output=p,Omega=r['Omega'],converged=r['converged'],nw=c['num_wann'],offset=o,count=n,full=metrics(ref[:,o:o+n],pred[:,:n],ao.ef),common=metrics(ref[:,lo:hi],pred[:,lo-o:hi-o],ao.ef))
  row['common_offset']=lo;row['common_count']=hi-lo;row['scoring_seconds']=time.monotonic()-t
  np.savez_compressed(hdir/f'{m}.npz',**saved);dump(hdir/'materials'/f'{m}.json',row);rows[m]=row;print(m,'scored once',flush=True)
 for p,h in fr['files'].items():assert sha(p)==h
 dump(hdir/'results.json',dict(materials=rows,once_only=True,points_sha256=sha(hdir/'points.json'),freeze_sha256=sha(out/'freeze.json')))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['register','run','freeze','score']);p.add_argument('--output',type=Path,required=True);a=p.parse_args();globals()[a.action](a.output)
