from pathlib import Path
import json,os,time,itertools
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
import numpy as np, scipy.linalg as la, h5py,itertools
from scipy.optimize import minimize,linear_sum_assignment
from scipy.special import expit

def read_complex(x):
 z=x[:];return z['r']+1j*z['i'] if z.dtype.names else z
class AO:
 def __init__(self,pre):
  pre=Path(pre);self.pre=pre;types=[list(map(int,s.split())) for s in (pre/'orbital_types.dat').read_text().splitlines()];self.types=types
  self.spinful=json.loads((pre/'info.json').read_text()).get('isspinful',False);self.counts=[sum(2*l+1 for l in t)*(1+self.spinful) for t in types];off=np.r_[0,np.cumsum(self.counts)];n=off[-1];H={};S={}
  with h5py.File(pre/'hamiltonians_pred.h5') as hf,h5py.File(pre/'overlaps.h5') as sf:
   for key in hf:
    v=json.loads(key);r=tuple(v[:3]);i,j=np.array(v[3:])-1
    if r not in H:H[r]=np.zeros((n,n),complex);S[r]=np.zeros((n,n),complex)
    H[r][off[i]:off[i+1],off[j]:off[j+1]]=read_complex(hf[key]);ss=read_complex(sf[key]);ss=la.block_diag(ss,ss) if self.spinful else ss;S[r][off[i]:off[i+1],off[j]:off[j+1]]=ss
  self.r=np.array(list(H));self.h=np.array(list(H.values()));self.s=np.array([S[r] for r in H]);self.B=np.loadtxt(pre/'rlat.dat');self.lat=np.loadtxt(pre/'lat.dat');self.ef=json.loads((pre/'info.json').read_text())['fermi_level']
 def bands(self,K):
  K=np.atleast_2d(K);out=[]
  for batch in np.array_split(K,max(1,len(K)//128)):
   hh=np.einsum('kr,rij->kij',np.exp(2j*np.pi*batch@self.r.T),self.h);ss=np.einsum('kr,rij->kij',np.exp(2j*np.pi*batch@self.r.T),self.s)
   out.extend(la.eigvalsh((h+h.conj().T)/2,(s+s.conj().T)/2) for h,s in zip(hh,ss))
  return np.array(out)
def normalize_mesh(mesh):
 if isinstance(mesh,(int,np.integer)):
  m=int(mesh)
  if m<=0:raise ValueError(f'Mesh must be positive: {mesh}')
  return (m,m,1)
 t=tuple(int(x) for x in mesh)
 if len(t)!=3 or any(x<=0 for x in t):raise ValueError(f'Invalid 3D mesh: {mesh}')
 return t

class Model:
 def __init__(self,out,correct=True,key='H_k_wann',filename='H_k_wann.h5',mesh=12):
  nx,ny,nz=normalize_mesh(mesh);nk=nx*ny*nz;dims=(nx,ny,nz)
  self.correct=correct;self.mesh=dims;out=Path(out)
  ks=np.array(list(itertools.product(np.arange(nx)/nx,np.arange(ny)/ny,np.arange(nz)/nz)))
  r=np.array(list(itertools.product(np.arange(nx)-nx//2,np.arange(ny)-ny//2,np.arange(nz)-nz//2)))
  self.r=[];self.h=[];self.s=[]
  with h5py.File(out/filename) as f:h=read_complex(f[key]).transpose(0,2,1)
  if (out/'S_k_wann.h5').exists():
   with h5py.File(out/'S_k_wann.h5') as f:s=read_complex(f['S_k_wann']).transpose(0,2,1)
  else:s=np.tile(np.eye(h.shape[1]),(nk,1,1))
  fw=np.exp(-2j*np.pi*r@ks.T)/nk;hr=np.einsum('rk,kij->rij',fw,h);sr=np.einsum('rk,kij->rij',fw,s)
  for rv,hv,sv in zip(r,hr,sr):
   images=list(itertools.product(*[[-v,v] if correct and dims[d]>1 and dims[d]%2==0 and v==-dims[d]//2 else [v] for d,v in enumerate(rv)]))
   for rr in images:self.r.append(rr);self.h.append(hv/len(images));self.s.append(sv/len(images))
  self.r=np.array(self.r);self.h=np.array(self.h);self.s=np.array(self.s)
 def bands(self,K):
  K=np.atleast_2d(K);out=[]
  for batch in np.array_split(K,max(1,len(K)//256)):
   phase=np.exp(2j*np.pi*batch@self.r.T);hh=np.einsum('kr,rij->kij',phase,self.h);ss=np.einsum('kr,rij->kij',phase,self.s)
   out.extend(la.eigvalsh((h+h.conj().T)/2 if self.correct else h,(s+s.conj().T)/2) for h,s in zip(hh,ss))
  return np.array(out)
def eta(ref,pred,cut):
 w=np.sqrt(expit((cut-ref)/.1)*expit((cut-pred)/.1));return float(1000*np.sqrt(np.sum(w*(pred-ref)**2)/w.sum()))
def extrema(model,iv,ic):
 grid=np.array(list(itertools.product(np.arange(36)/36,np.arange(36)/36,[0.])));en=model.bands(grid);out=[]
 for band,sgn in [(iv,-1),(ic,1)]:
  starts=np.argsort(sgn*en[:,band])[:6];candidates=[]
  for idx in starts:
   fit=minimize(lambda x:sgn*model.bands([[x[0],x[1],0]])[0,band],grid[idx,:2],method='Nelder-Mead',options=dict(xatol=1e-9,fatol=1e-10,maxiter=160))
   candidates.append((float(fit.fun),[float(x%1) for x in fit.x]+[0.]))
  energy,k=min(candidates,key=lambda v:v[0]);out.append(dict(energy_eV=sgn*energy,k=k))
 return out

def curvature(model,band,k,B):
 values={}
 # h in inverse Angstrom; B includes 2pi and is column-oriented.
 for h in [.01,.005,.0025]:
  masses=[];curve=[];e0=model.bands([k])[0,band]
  for direction in np.eye(3)[:2]:
   dk=np.linalg.solve(B,direction*h);ep=model.bands([np.array(k)+dk])[0,band];em=model.bands([np.array(k)-dk])[0,band];c=float((ep-2*e0+em)/h**2);curve.append(c);masses.append(float(7.619964231073853/c) if abs(c)>1e-12 else None)
  values[str(h)]=dict(curvature_eV_A2=curve,signed_mass_m_e=masses)
 return values


def band_errors(reference,prediction,cut):
 err=1000*(np.asarray(prediction)-np.asarray(reference))
 return dict(eta_meV=float(np.sqrt(np.mean(err**2))),eta2_meV=eta(reference,prediction,cut),offgrid_max_meV=float(np.max(abs(err))))

def gap_and_mass_errors(reference,model,ref_iv,model_iv,B):
 re=extrema(reference,ref_iv,ref_iv+1);me=extrema(model,model_iv,model_iv+1)
 gap=lambda e:e[1]['energy_eV']-e[0]['energy_eV']
 rc=[curvature(reference,b,x['k'],B) for b,x in zip([ref_iv,ref_iv+1],re)]
 mc=[curvature(model,b,x['k'],B) for b,x in zip([model_iv,model_iv+1],me)]
 errors=[]
 for a,b in zip(rc,mc):
  errors.append([abs(y/x-1) if x is not None and y is not None and x!=0 else None for x,y in zip(a['0.0025']['signed_mass_m_e'],b['0.0025']['signed_mass_m_e'])])
 return dict(gap_error_meV=1000*abs(gap(me)-gap(re)),reference_extrema=re,model_extrema=me,reference_curvatures=rc,model_curvatures=mc,mass_relative_errors=errors)

def truncation_cost(R,H,ks,reference,tolerance_meV=10.,lattice=None,threshold_eV=1e-6):
 """Round11 complete +/-R shells and actual magnitude pruning.
 lattice contains row-oriented direct vectors (Angstrom); None uses lattice units.
 reference may be either DFT target bands or this model's full bands.
 """
 R=np.asarray(R);H=np.asarray(H);ks=np.asarray(ks);reference=np.asarray(reference)
 if threshold_eV<0:raise ValueError('Negative amplitude threshold')
 index={tuple(r):j for j,r in enumerate(R)}
 if any(tuple(-r) not in index for r in R):raise ValueError('R and -R must both be present')
 H=np.array([(h+H[index[tuple(-r)]].conj().T)/2 for r,h in zip(R,H)])
 shell=np.round(np.linalg.norm(R if lattice is None else R@np.asarray(lattice),axis=1),9)
 pruned=np.where(abs(H)>threshold_eV,H,0);phase=np.exp(2j*np.pi*ks@R.T)
 acc=np.zeros((len(ks),H.shape[1],H.shape[2]),complex);count=0;rows=[]
 for radius in sorted(set(shell.tolist())):
  mask=shell==radius
  acc+=np.einsum('kr,rij->kij',phase[:,mask],pruned[mask],optimize=True)
  count+=int(np.count_nonzero(abs(pruned[mask])>threshold_eV))
  pred=np.linalg.eigvalsh((acc+acc.conj().transpose(0,2,1))/2)[:,:reference.shape[1]]
  error=float(1000*np.sqrt(np.mean((pred-reference)**2)))
  rows.append(dict(radius=float(radius),elements=count,RMS_meV=error))
 good=[j for j,row in enumerate(rows) if row['RMS_meV']<=tolerance_meV]
 first=good[0] if good else None
 stable=next((j for j in good if all(row['RMS_meV']<=tolerance_meV for row in rows[j:])),None)
 return dict(reachable=first is not None,cost=rows[first]['elements'] if first is not None else None,required_radius=rows[first]['radius'] if first is not None else None,stable_cost=rows[stable]['elements'] if stable is not None else None,curve=rows,threshold_eV=threshold_eV,radius_unit='lattice' if lattice is None else 'Angstrom')
