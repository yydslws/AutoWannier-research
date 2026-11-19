"""Reproduce the already-opened ZrS2 D scores; never select or retune models."""
import itertools,json,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
B=Path(os.environ['AW_DATA'])/'meta-agent-short-20261119'
r=json.loads((HERE/'configs/ZrS2.json').read_text());c=r['config'];offset=c['common_target_offset'];n=c['common_target_count']
assert (offset,n)==(4,14)
ao=AO(r['inputs']);q=np.array(json.loads((HERE/'configs/blind-kpoints.json').read_text()));ref=ao.bands(q)
train=np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.])));rt=ao.bands(train)
stored=json.loads((B/'blind-results.json').read_text());rows=[]
for seed in [2026111901,2026111902,2026111903]:
 d=B/'runs/ZrS2'/str(seed)/'D';record=json.loads((d/'complete.json').read_text());w=record['winner'];cfg=w['config']
 assert cfg['scdm_exclude_bands']==offset and cfg.get('scdm_frozen_prefix',0)==0
 row=dict(search_seed=seed,action=w['action_id'],num_wann=cfg['num_wann'],mu=w['theta'][0],sigma=w['theta'][1],frozen_relative_eV=w['theta'][2:],pool=cfg['scdm_column_pool'],target_raw_1based=[offset+1,offset+n],initializations=[])
 for init in [2026111911,2026111912,2026111913]:
  out=d/f'repeat-{init}';model=Model(out);pred=model.bands(q);pt=model.bands(train)
  assert pred.shape==(len(q),cfg['num_wann'])
  diff=1000*(pred[:,:n]-ref[:,offset:offset+n]);lo=pt[:,0]-rt[:,offset]
  report=json.loads((out/'disentangle-report.json').read_text());old=next(x for x in stored if x['material']=='ZrS2' and x['arm']=='D' and x['search_seed']==seed and x['init_seed']==init)
  rms=float(np.sqrt(np.mean(diff**2)));assert abs(rms-old['metrics']['all_target']['RMS_meV'])<1e-9
  row['initializations'].append(dict(init_seed=init,blind_all14_RMS_meV=rms,blind_Efpm2_RMS_meV=old['metrics']['Ef_pm2']['RMS_meV'],per_band_RMS_meV=np.sqrt(np.mean(diff**2,axis=0)).tolist(),first_model_minus_raw5_train_min_eV=float(min(lo)),training_RMS_meV=float(1000*np.sqrt(np.mean((pt[:,:n]-rt[:,offset:offset+n])**2))),frozen_projector_error=report['final_frozen_projector_error'],orthogonality_error=report['orthonormality_error']))
 rows.append(row)
result=dict(target='raw AO bands 5..18 inclusive (14), model bands 1..14; no matching, shifts or discarded bands',reference_sha256=r['input_sha256'],rows=rows)
dump(B/'ZrS2-winner-audit.json',result)
print(json.dumps(result,indent=2))
