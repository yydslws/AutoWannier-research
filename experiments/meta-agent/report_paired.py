"""Evaluate all six paired endpoints together using historical points only."""
import itertools,json,os
from pathlib import Path
import h5py
import numpy as np
import scipy.linalg as la
from metrics import AO,Model,compare
from evaluation import read_complex
from prepare import dump,digest

base=Path(os.environ['AW_DATA'])/'meta-agent/overlap-investigation';out=base/'paired-fixed-window';inputs=base.parent/'inputs/ZrS2'
if (out/'results.json').exists():raise SystemExit('Preserve existing report')
seeds=[2026111911,2026111912,2026111913]
for seed in seeds:
 for mode in ['midpoint','exact']:
  if not (out/str(seed)/mode/'receipt.json').exists():raise SystemExit('Pair incomplete: '+str(seed)+' '+mode)
# Finalist fingerprint precondition before historical scoring; this is not a new blind evaluation.
frozen={}
for seed in seeds:
 for mode in ['midpoint','exact']:
  folder=out/str(seed)/mode
  for name in ['receipt.json','H_k_wann.h5','W_AO.h5','disentangle-report.json']:
   p=folder/name
   if p.exists():frozen[str(p)]=digest(p)
dump(out/'model-freeze.json',dict(files=frozen,new_blind_opened=False))
ao=AO(inputs);plan=json.loads((base/'github-reference/ablation-b3b1ef9/plan.json').read_text())
points=dict(training_mesh=np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.]))),
 legacy_development=np.array(plan['kpoints']['train']),legacy_test=np.array(plan['kpoints']['test']))
refs={name:ao.bands(k)[:,4:18] for name,k in points.items()}
states=[]
for k in points['training_mesh']:
 phase=np.exp(2j*np.pi*(ao.r@k));h=np.einsum('r,rij->ij',phase,ao.h);s=np.einsum('r,rij->ij',phase,ao.s)
 h=(h+h.conj().T)/2;s=(s+s.conj().T)/2;e,c=la.eigh(h,s);states.append((h,s,e,c))
rows=[]
for seed in seeds:
 row=dict(seed=seed,modes={});hashes=[]
 for mode in ['midpoint','exact']:
  folder=out/str(seed)/mode;receipt=json.loads((folder/'receipt.json').read_text())
  if not receipt['success']:
   row['modes'][mode]=dict(failed=True,error=receipt.get('error'));continue
  r=json.loads((folder/'disentangle-report.json').read_text())
  hashes.append((r['subspace_initialization_sha256'],r['initialization_sha256'],r['mask_sha256']))
  model=Model(folder,mesh=12)
  metrics={name:compare(refs[name],model.bands(k),ao.ef) for name,k in points.items()}
  with h5py.File(folder/'W_AO.h5') as f:w=read_complex(f['W_AO']).transpose(0,2,1)
  pop=[];orth=[];ritz=[]
  for wi,(h,s,e,c) in zip(w,states):
   pop.append(np.sum(abs(c.conj().T@s@wi)**2,axis=1))
   orth.append(float(np.max(abs(wi.conj().T@s@wi-np.eye(14)))))
   proj=wi.conj().T@h@wi;ritz.append(la.eigvalsh((proj+proj.conj().T)/2))
  if max(orth)>1e-5:raise ValueError('Non-orthogonal fitted model')
  ritz_metrics=compare(refs['training_mesh'],np.array(ritz),ao.ef)
  if abs(ritz_metrics['all_target']['RMS_meV']-metrics['training_mesh']['all_target']['RMS_meV'])>1e-5:
   raise ValueError('Exported spectrum mismatch')
  row['modes'][mode]=dict(failed=False,metrics=metrics,gradient=r['MLWF_projected_gradient_inf'],
   smv_residual=r['disentangle']['projector_residual'],mlwf_converged=r['MLWF_projected_gradient_inf']<=1e-6,
   smv_converged=r['disentangle']['projector_residual']<=1e-7,Omega=r['Omega'],
   SMV_seconds=r['SMV_seconds'],MLWF_seconds=r['MLWF_seconds'],
   per_target_band_mean_coverage=np.mean(pop,axis=0)[4:18].tolist(),max_metric_orthogonality_error=max(orth),
   freeze_projector_error=r['freeze_projector_error'],H_sha256=digest(folder/'H_k_wann.h5'))
 if len(hashes)==2 and hashes[0]!=hashes[1]:raise ValueError('Paired initializations/masks differ')
 row['paired_initialization_verified']=len(hashes)==2;rows.append(row)
summary={}
for mode in ['midpoint','exact']:
 good=[r['modes'][mode] for r in rows if not r['modes'][mode]['failed']]
 summary[mode]=dict(completed=len(good),failed=3-len(good),mlwf_strict=sum(r['mlwf_converged'] for r in good),
   smv_strict=sum(r['smv_converged'] for r in good),scores={})
 for name in points:
  values=[r['metrics'][name]['all_target']['RMS_meV'] for r in good]
  near=[r['metrics'][name]['Ef_pm2']['RMS_meV'] for r in good]
  summary[mode]['scores'][name]=dict(all_median_meV=float(np.median(values)) if len(good)==3 else None,
   all_range_meV=[min(values),max(values)] if values else None,near_median_meV=float(np.median(near)) if len(good)==3 else None)
result=dict(summary=summary,rows=rows,new_blind_opened=False,plan_sha256=digest(Path(__file__).parent/'PAIRED-PLAN.md'),
 note='Independent fixed-window overlap diagnostic, not formal agent success; all three seeds retained; no selection')
dump(out/'results.json',result);print(json.dumps(summary,indent=2))
