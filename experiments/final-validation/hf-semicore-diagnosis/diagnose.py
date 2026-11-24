"""Read only existing training/development data and saved model endpoints. No MLWF."""
from pathlib import Path
import sys,json,hashlib,csv
import numpy as np
B=Path(__file__).resolve().parent;D=B.parent;R=D/'no-scan-dev-20261124';C=D/'ao-target-coverage-20261123'
sys.path.insert(0,'/home/public/dftcourse3/liwensheng/AutoWannier')
from tools.evaluation import Model
load=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[];summary=[];hashes={}
for m in ['HfS2','HfSe2','ZrS2','ZrSe2']:
 for path in [R/m/'run.json',R/m/'result.json',R/m/'development-reference.npz',C/f'{m}.json',C/f'{m}-weights.npz',R/'projectability-training'/f'{m}-projectability.npz',D/'metal-d-chalcogen-sp-dev-20261124'/m/'result.json']:
  hashes[str(path)]=sha(path)
 run=load(R/m/'run.json');assert load(C/f'{m}.json')['input_sha256']==run['input_sha256'];res=load(R/m/'result.json');fixed=res['selected'];n=run['target_count'];o=run['target_offset'];ef=run['fermi_level']
 for f,h in run['input_sha256'].items():
  p=Path(run['inputs'])/f;assert sha(p)==h;hashes[str(p)]=h
 refdata=np.load(R/m/'development-reference.npz');q=refdata['k'];ref=refdata['reference'];assert len(q)==224
 pred=np.load(Path(fixed['output'])/'development-prediction.npz')['prediction']
 sel=load(D/'metal-d-chalcogen-sp-dev-20261124'/m/'result.json')['selected']['all_target'];scan=sel['receipt'];cfg=load(Path(scan['output'])/'config.json');assert (cfg['common_target_offset'],cfg['common_target_count'])==(o,n)
 for endpoint in [fixed,scan]:
  for f,h in endpoint['endpoint_sha256'].items():
   p=Path(endpoint['output'])/'model'/f;assert sha(p)==h;hashes[str(p)]=h
 sp=Model(Path(scan['output'])/'model',mesh=16).bands(q)[:,:n]
 a=(1000*(pred-ref))**2;b=(1000*(sp-ref))**2;delta=a.sum(axis=0)-b.sum(axis=0);pos=np.maximum(delta,0)
 energies=np.load(C/f'{m}-weights.npz')['energies'];pp=np.load(R/'projectability-training'/f'{m}-projectability.npz')['projectability'];assert energies.shape[0]==256
 gap=float(energies[:,o].min()-energies[:,o-1].max());direct=energies[:,o]-energies[:,o-1]
 for j in range(n):
  rows.append(dict(material=m,target_band=j+1,absolute_PAO_band=o+j+1,no_scan_RMS_meV=float(np.sqrt(a[:,j].mean())),scan_RMS_meV=float(np.sqrt(b[:,j].mean())),excess_MSE_meV2=float(delta[j]/len(q)),positive_excess_fraction=float(pos[j]/pos.sum()) if pos.sum()>0 else 0,projectability_mean=float(pp[:,j].mean()),projectability_min=float(pp[:,j].min())))
 summary.append(dict(material=m,target_offset=o,target_count=n,training_points=256,development_points=224,no_scan_RMS_meV=float(np.sqrt(a.mean())),scan_RMS_meV=float(np.sqrt(b.mean())),bottom1_positive_excess_fraction=float(pos[:1].sum()/pos.sum()) if pos.sum()>0 else None,bottom2_positive_excess_fraction=float(pos[:2].sum()/pos.sum()) if pos.sum()>0 else None,bottom3_positive_excess_fraction=float(pos[:3].sum()/pos.sum()) if pos.sum()>0 else None,highest_excluded_top_relative_Ef_eV=float(energies[:,o-1].max()-ef),lowest_target_bottom_relative_Ef_eV=float(energies[:,o].min()-ef),global_semicore_target_gap_eV=gap,min_direct_gap_eV=float(direct.min()),bottom_projectability_mean=float(pp[:,0].mean()),bottom_projectability_min=float(pp[:,0].min()),frozen_bounds=load(R/m/'config.json')['scdm_frozen_bounds'],scan_candidate=sel['candidate_id'],no_scan_endpoint=fixed['output'],scan_endpoint=scan['output']))
 print(json.dumps(summary[-1]),flush=True)
with (B/'per-band.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(B/'diagnosis.json').write_text(json.dumps(dict(materials=summary,hashes=hashes,holdout_accessed=False,new_MLWF=False),indent=2,allow_nan=False)+'\n')
