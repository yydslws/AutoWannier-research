"""Freeze both rules from 256 training points only, before any model optimization."""
from pathlib import Path
import sys,json
import numpy as np
import scipy.linalg as la
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B/'source'))
from workflow.prepare import prepare_training,TRAIN
from workflow.selection import load,dump,digest
from workflow.run import sha

def main(m):
 out=B/'predictions'/f'{m}.json';assert not out.exists()
 dft=load(B/'dft'/m/'result.json');assert not dft['failed']
 pre=Path(dft['inputs']);config=B/'configs'/f'{m}.json'
 for f,h in dft['input_sha256'].items():assert sha(pre/f)==h
 cs,ao,info=prepare_training(load(config),pre,'auto')
 band=info['target_offset']+info['target_count']-1;ids=info['capacity_rule']['AO_indices_0based'];values=[];norm=0.;residual=0.
 for k in TRAIN:
  phase=np.exp(2j*np.pi*ao.r@k);h,s=[np.einsum('r,rij->ij',phase,a) for a in (ao.h,ao.s)];h=(h+h.conj().T)/2;s=(s+s.conj().T)/2
  e,c=la.eigh(h,s,subset_by_index=[band,band]);sv,su=la.eigh(s);z=(su*np.sqrt(sv))@su.conj().T@c
  norm=max(norm,float(abs(np.sum(abs(z)**2)-1)));residual=max(residual,float(np.max(abs(h@c-s@c*e))))
  values.append(float(np.sum(abs(z[ids])**2)))
 values=np.array(values);mean=float(values.mean());minimum=float(values.min())
 assert abs(mean-info['capacity_rule']['highest_target_band_mean'])<1e-12
 assert norm<1e-10 and residual<1e-10
 rules={'rule1':dict(statistic='mean',value=mean,threshold=.25,predicted_policy='scan' if mean<.25 else 'none'),'rule2':dict(statistic='mesh minimum',value=minimum,threshold=.1,predicted_policy='scan' if minimum<.1 else 'none')}
 result=dict(**info,rules=rules,highest_target_band_min=minimum,config_sha256=sha(config),development_read=False,holdout_read=False,input_sha256=dft['input_sha256'],candidate_ids=[c['id'] for c in cs],candidates_sha256=digest(cs),checks=dict(lowdin_normalization_max=norm,eigen_residual_max=residual,mean_reproduction_abs=abs(mean-info['capacity_rule']['highest_target_band_mean'])))
 dump(out,result);np.savez_compressed(B/'predictions'/f'{m}-training.npz',k=TRAIN,highest_band_projectability=values)
 print(m,json.dumps(rules),flush=True)
if __name__=='__main__':main(sys.argv[1])
