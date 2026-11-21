"""Freeze all endpoints before the single formal scoring pass; refuse reopening."""
from pathlib import Path
import json,hashlib,sys,itertools,os
import numpy as np
import h5py
D=Path(__file__).resolve().parent;reg=json.loads((D/'registration.json').read_text());ROOT=Path(reg['original_solver']);sys.path.insert(0,str(ROOT/'tools'));from evaluation import AO,Model,read_complex
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'));from run import metrics
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def main():
 out=D/'formal-evaluation';assert not out.exists(),'Refuse reopening formal evaluation'
 assert len(reg['jobs'])==120
 frozen={};pairs={}
 # No holdout coordinate/reference loading until all preflight checks finish.
 for key,j in reg['jobs'].items():
  p=D/'runs'/key;r=json.loads((p/'report.json').read_text());cfg=json.loads((p/'config.json').read_text());assert cfg==j['config']
  assert r['form']==j['form']
  frozen[key]={fn:sha(p/fn) for fn in ['report.json','config.json','initial-gauge.h5','U_optimized.h5','H_k_wann.h5','W_AO.h5'] if (p/fn).exists()}
  if r['failed']:continue
  assert r['subspace_change']<1e-8 and r['frozen_projector_error']<1e-8 and r['final']['orthonormality_error']<1e-8
  with h5py.File(p/'initial-gauge.h5') as f:Q=read_complex(f['Q']).T
  pair=(j['material'],j['arm'],j['seed'],j['mesh']);pairs.setdefault(pair,[]).append((j['form'],Q,r['scdm']['selected']['columns'],r['scdm']['anchor_point']))
  mesh=j['mesh'];model=Model(p,mesh=mesh);ks=np.array(list(itertools.product(np.arange(mesh)/mesh,np.arange(mesh)/mesh,[0.])))
  with h5py.File(p/'H_k_wann.h5') as f:h=read_complex(f['H_k_wann']).transpose(0,2,1)
  delta=float(np.max(abs(model.bands(ks)-np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2))));assert delta<1e-9
  frozen[key]['training_roundtrip_eV']=delta
 for pair,values in pairs.items():
  assert len(values)==2 and {x[0] for x in values}=={'log','standard'}
  assert np.array_equal(values[0][1],values[1][1]) and values[0][2:]==values[1][2:]
 for m,meta in reg['materials'].items():
  for fn,h in meta['input_sha256'].items():assert sha(Path(meta['inputs'])/fn)==h
 assert sha(reg['point_file'])==reg['point_sha256']
 out.mkdir();dump(out/'opened.json',dict(registration_sha256=sha(D/'registration.json'),point_sha256=reg['point_sha256'],solver_commit=json.loads((D/'source.json').read_text())['commit'],endpoints=frozen,paired_gauges_verified=len(pairs),preflight_passed=True))
 q=np.array(json.loads(Path(reg['point_file']).read_text()));assert q.shape==(1000,3)
 rows=[]
 for m,meta in reg['materials'].items():
  ao=AO(meta['inputs']);allref=ao.bands(q)
  for key,j in reg['jobs'].items():
   if j['material']!=m:continue
   p=D/'runs'/key;r=json.loads((p/'report.json').read_text());row=dict(key=key,material=m,mesh=j['mesh'],arm=j['arm'],form=j['form'],seed=j['seed'],failed=r['failed'],construction_success=r['construction_success'],error=r.get('error'))
   if not r['failed']:
    cfg=j['config'];o=cfg['common_target_offset'];n=cfg['common_target_count'];a=r['final'];gradient=a['log_gradient'] if j['form']=='log' else a['full_gradient'];me=metrics(allref[:,o:o+n],Model(p,mesh=j['mesh']).bands(q)[:,:n],ao.ef)
    row.update(metrics=me,gradient=gradient,converged=gradient<=1e-6,Omega=a['Omega'],Omega_log=a['Omega_log'],min_N=a['global_min_abs_Nnn'],small_N_count=a['total_count_below_1e_minus6'],seconds=r['seconds'],stop=r['stop'],iterations=r['iterations'],anchor=r['scdm']['anchor_point'],columns=r['scdm']['selected']['columns'])
   rows.append(row);dump(out/'results.json',dict(rows=rows,complete=False))
  print('scored',m,flush=True)
 for key,files in frozen.items():
  for fn,h in files.items():
   if fn!='training_roundtrip_eV':assert sha(D/'runs'/key/fn)==h
 dump(out/'results.json',dict(rows=rows,complete=True));dump(out/'complete.json',dict(run_count=120,point_count=1000,results_sha256=sha(out/'results.json'),original_endpoints_unchanged=True))
 print('PASS one formal evaluation',len(rows),flush=True)
if __name__=='__main__':main()
