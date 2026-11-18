"""Common evaluator for main/fix/release, including each variant's exported Fourier model."""
from pathlib import Path
import sys,json,itertools
import numpy as np,h5py
import scipy.linalg as la
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluation import AO,Model,band_errors,extrema,gap_and_mass_errors

def read(x):
 a=x[()];return a['r']+1j*a['i'] if a.dtype.names else a
class Exported:
 def __init__(self,path):
  with h5py.File(path) as f:
   self.r=read(f['R']);self.h=read(f['HR']).transpose(0,2,1);self.s=read(f['SR']).transpose(0,2,1)
 def bands(self,ks):
  phase=np.exp(2j*np.pi*np.asarray(ks)@self.r.T);h=np.einsum('kr,rij->kij',phase,self.h);s=np.einsum('kr,rij->kij',phase,self.s)
  return np.array([la.eigvalsh((a+a.conj().T)/2,(b+b.conj().T)/2) for a,b in zip(h,s)])
def evaluate(pre,out,offset,nw,ks,isolated=False):
 out=Path(out);ao=AO(pre)
 if isolated:
  model=Exported(out/'model.h5');r=json.loads((out/'report.json').read_text())
 else:
  r=json.loads((out/'disentangle-report.json').read_text());mesh=int(r.get('verification_mesh',[12])[0]) if 'verification_mesh' in r else 12
  model=Model(out,mesh=mesh);r.update(converged=r['MLWF_projected_gradient_inf']<=1e-5 and r['disentangle']['projector_residual']<=1e-6,gradient_inf=r['MLWF_projected_gradient_inf'])
 reference=ao.bands(ks)[:,offset:offset+nw];pred=model.bands(ks)
 # Benchmark M2 and round13 define eta2 relative to the automatic window's
 # reference (the mesh VBM), which need not equal the DFT chemical potential.
 cut=r.get('windows',{}).get('energy_reference_eV',ao.ef)+2.
 r.update(band_errors(reference,pred,cut))
 r['eta2_cut_eV']=cut
 r['test_eta2_at_physical_Ef_meV']=band_errors(reference,pred,ao.ef+2.)['eta2_meV']
 r['test_eta2_meV']=r.pop('eta2_meV');r['test_eta_meV']=r.pop('eta_meV');r['offgrid_all_max_meV']=r.pop('offgrid_max_meV');mask=abs(reference-ao.ef)<=2.;r['offgrid_Ef_pm2_max_meV']=float(1000*np.max(abs(pred-reference)[mask])) if np.any(mask) else None
 # Full-valence SMV targets contain the first conduction bands: gap has both modeled edges.
 if not isolated:
  occupied=46 if ao.spinful and offset==28 else 26 if ao.spinful else 23 if offset==16 else 13
  iv=occupied-offset-1
  if iv+1>=nw:raise ValueError('No model conduction band for a gap comparison')
  re=extrema(ao,occupied-1,occupied);me=extrema(model,iv,iv+1)
  gap=lambda e:e[1]['energy_eV']-e[0]['energy_eV']
  r.update(gap_error_meV=abs(gap(me)-gap(re))*1000,AO_gap_eV=gap(re),model_gap_eV=gap(me),gap_reference_extrema=re,gap_model_extrema=me)
 if isolated and (Path(pre)/'openmx.Band').exists():
  lines=(Path(pre)/'openmx.Band').read_text().splitlines();i=3+int(lines[2]);path=[]
  while i<len(lines):
   if not lines[i].strip():i+=1;continue
   path.append(list(map(float,lines[i].split()[1:4])));i+=2
  rr=ao.bands(path)[:,offset:offset+nw];pp=model.bands(path)
  r['path_RMS_meV']=float(1000*np.sqrt(np.mean((rr-pp)**2)))
 r.update(evaluation_complete=True,target_offset=offset,target_bands=nw,test_points=ks)
 (out/'evaluation.json').write_text(json.dumps(r,indent=2,allow_nan=False));return r
if __name__=='__main__':
 c=json.loads(Path(sys.argv[1]).read_text());print(json.dumps(evaluate(**c)))
