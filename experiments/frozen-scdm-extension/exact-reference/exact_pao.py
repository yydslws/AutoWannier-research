"""Finite-b PAO quadrature; no DFT. Coordinates Angstrom, radial grids Bohr.
Requires NumPy, SciPy, h5py. PAO paths and species are explicit; no server paths.
"""
from pathlib import Path
import os,hashlib
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np,scipy.interpolate as si,numpy.polynomial.legendre as leg,h5py,json,ast,time,argparse
BOHR=.529177210903
def spinful_setting(config):
 info=Path(config['deeph_dir'])/'info.json'
 physical=json.loads(info.read_text()).get('isspinful',False) if info.is_file() else None
 requested=config.get('spinful',physical if physical is not None else False)
 if physical is not None and requested != physical:
  raise ValueError('spinful conflicts with info.json isspinful')
 return bool(requested)

def cache_metadata(config):
 pre=Path(config['deeph_dir'])
 digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 return {'version':1,'spinful':spinful_setting(config),'kmesh':config['kmesh'],
         'species':config['species'],'quadrature':config.get('quadrature',[240,140,48]),
         'files':{name:digest(pre/name) for name in ['lat.dat','rlat.dat','site_positions.dat','orbital_types.dat','overlaps.h5']},
         'pao_sha256':{name:digest(path) for name,path in config['pao_files'].items()}}
def load(spec,counts):
 text=(DB/PAO_NAMES[spec]).read_text();out=[]
 for l,nmul in list(enumerate(counts)):
  lines=text.split(f'<pseudo.atomic.orbitals.L={l}\n')[1].split(f'pseudo.atomic.orbitals.L={l}>')[0];x=np.loadtxt(lines.splitlines());out.append((l,x[:,1],x[:,2:2+nmul],si.CubicSpline(x[:,1],x[:,2:2+nmul],axis=0,extrapolate=True)))
 return out
def orbitals(points,species):
 r=np.linalg.norm(points,axis=1);rr=np.maximum(r,1e-30);x,y,z=(points/rr[:,None]).T
 angular=[np.ones((len(r),1))/np.sqrt(4*np.pi),np.sqrt(3/(4*np.pi))*np.c_[x,y,z],np.c_[np.sqrt(5/(16*np.pi))*(3*z*z-1),np.sqrt(15/(16*np.pi))*(x*x-y*y),np.sqrt(15/(4*np.pi))*x*y,np.sqrt(15/(4*np.pi))*x*z,np.sqrt(15/(4*np.pi))*y*z]]
 out=[]
 for l,grid,values,spline in RAD[species]:
  v=spline(np.clip(r,grid[0],grid[-1]));v[r>(CUTOFFS[species]+.5)]=0
  for j in range(v.shape[1]):out.append(v[:,j,None]*angular[l])
 return np.concatenate(out,axis=1)

def nodes(d,nz,nrho,nphi):
 distance=np.linalg.norm(d);axis=d/distance if distance>1e-12 else np.array([0.,0.,1.]);aux=np.array([0.,0.,1.]) if abs(axis[2])<.9 else np.array([1.,0.,0.]);u=np.cross(axis,aux);u/=np.linalg.norm(u);v=np.cross(axis,u)
 if distance>=2*RC:return np.empty((0,3)),np.empty(0)
 g,w=leg.leggauss(nz);height=RC-distance/2;zz=g*height;wz=w*height
 g,w=leg.leggauss(nrho);tmax=np.maximum(0,RC**2-(np.abs(zz)+distance/2)**2);tt=(g[None,:]+1)*tmax[:,None]/2;wt=w[None,:]*tmax[:,None]/4
 phi=(np.arange(nphi)+.5)*2*np.pi/nphi;directions=np.cos(phi)[:,None]*u+np.sin(phi)[:,None]*v
 xyz=(zz[:,None,None,None]*axis+np.sqrt(tt)[:,:,None,None]*directions[None,None,:,:]).reshape(-1,3)
 weight=np.broadcast_to((wz[:,None]*wt)[:,:,None]*2*np.pi/nphi,(nz,nrho,nphi)).reshape(-1)
 return xyz,weight

def block(key,quality=(100,60,32),bs=None):
 r=np.array(key[:3]);i,j=np.array(key[3:])-1;d=pos[j]+lat@r-pos[i];x,w=nodes(d,*quality)
 if not len(w):return np.zeros((1 if bs is None else len(bs),COUNTS[i],COUNTS[j]),complex)
 left=orbitals(x+d/2,i);right=orbitals(x-d/2,j)
 if bs is None:return (left.T@(w[:,None]*right))[None,:,:]
 out=[]
 for b in bs:out.append(left.T@((w*np.exp(-1j*(x@b)))[:,None]*right)*np.exp(-1j*b@(pos[i]+d/2)))
 return np.array(out)

def overlaps():
 with h5py.File(PRE/'overlaps.h5') as f:return {tuple(ast.literal_eval(k)):f[k][:] for k in f}

def validate(quality,selection=None):
 ref=overlaps();keys=list(ref) if selection is None else selection;rows=[];start=time.time()
 for count,k in enumerate(keys):
  got=block(k,quality)[0].real;s=ref[k];diff=got-s;scale=max(float(np.max(abs(s))),1e-12);mask=abs(s)>1e-5
  rows.append(dict(key=list(k),max_abs=float(np.max(abs(diff))),block_relative=float(np.max(abs(diff))/scale),element_relative_gt1e5=float(np.max(abs(diff[mask]/s[mask]))) if mask.any() else 0.,mixed_tolerance_ratio=float(np.max(abs(diff)/(1e-6+1e-3*abs(s)))),norm=float(np.linalg.norm(diff)),max_ref=scale))
  if count%10==0:print('validation',count,len(keys),rows[-1],flush=True)
 result=dict(quality=quality,blocks=len(rows),max_absolute=max(r['max_abs'] for r in rows),max_block_relative=max(r['block_relative'] for r in rows),max_element_relative_absS_gt1e5=max(r['element_relative_gt1e5'] for r in rows),passed=all(r['mixed_tolerance_ratio']<1 for r in rows),absolute_tolerance=1e-6,relative_tolerance=1e-3,seconds=time.time()-start,rows=rows)
 return result
class OpenMXRadial:
 def __init__(self,g,v,l):self.g=g;self.v=v;self.l=l
 def __call__(self,r):
  g,v=self.g,self.v;m=np.searchsorted(g,r,side='left');m=np.clip(m,2,len(g)-2)
  h1=g[m-1]-g[m-2];h2=g[m]-g[m-1];h3=g[m+1]-g[m];f1=v[m-2];f2=v[m-1];f3=v[m];f4=v[m+1]
  g1=(f3-f2)*(h1/h2/(h1+h2))[:,None]+(f2-f1)*(h2/h1/(h1+h2))[:,None]
  g2=(f4-f3)*(h2/h3/(h2+h3))[:,None]+(f3-f2)*(h3/h2/(h2+h3))[:,None]
  t=((r-g[m-1])/h2)[:,None];h=h2[:,None]
  return (2*t**3-3*t*t+1)*f2+(t**3-2*t*t+t)*h*g1+(-2*t**3+3*t*t)*f3+(t**3-t*t)*h*g2



def initialize(config):
 global PRE,DB,PAO_NAMES,cfg,RC,lat,pos,RAD,COUNTS,OFF,CUTOFFS
 cfg=config;PRE=Path(config['deeph_dir']);DB=Path('.')
 PAO_NAMES={k:str(Path(v).resolve()) for k,v in config['pao_files'].items()}
 types=[list(map(int,l.split())) for l in (PRE/'orbital_types.dat').read_text().splitlines()]
 assert len(types)==len(config['species'])
 RAD=[load(sp,[tt.count(l) for l in range(max(tt)+1)]) for sp,tt in zip(config['species'],types)]
 CUTOFFS=[max(g[-1] for l,g,v,interp in rr) for rr in RAD];RC=max(CUTOFFS)+.5
 RAD=[[(l,g,v,OpenMXRadial(g,v,l)) for l,g,v,_ in rr] for rr in RAD]
 COUNTS=[sum(2*l+1 for l in tt) for tt in types];OFF=np.r_[0,np.cumsum(COUNTS)]
 lat=np.loadtxt(PRE/'lat.dat')/BOHR;pos=np.loadtxt(PRE/'site_positions.dat',ndmin=2).T/BOHR

def spin_diagonal(data,counts):
 """Lift arbitrary leading axes in atom-local [up, down] AO order."""
 off=np.r_[0,np.cumsum(counts)]
 assert data.shape[-2:]==(off[-1],off[-1])
 full=np.zeros((*data.shape[:-2],2*off[-1],2*off[-1]),dtype=data.dtype)
 for i,ni in enumerate(counts):
  for j,nj in enumerate(counts):
   aa=data[...,off[i]:off[i+1],off[j]:off[j+1]]
   for spin in [0,1]:full[...,2*off[i]+spin*ni:2*off[i]+(spin+1)*ni,2*off[j]+spin*nj:2*off[j]+(spin+1)*nj]=aa
 return full

def produce(config):
 out=Path(config['exact_cache'])
 if out.exists():
  raise FileExistsError('Exact cache already exists; choose a new exact_cache path')
 spinful=spinful_setting(config)
 initialize(config);mesh=config['kmesh'];nx,ny,nz=mesh
 assert nz==1,'Exact generator currently supports 2D cells only'
 B=np.loadtxt(PRE/'rlat.dat');steps=np.array([[1/nx,0,0],[0,1/ny,0],[-1/nx,0,0],[0,-1/ny,0],[1/nx,1/ny,0],[-1/nx,-1/ny,0]])
 if abs(B[:,0]@B[:,1])<1e-10:steps=steps[:4]
 elif np.linalg.norm(B@steps[4])>np.linalg.norm(B@np.array([1/nx,-1/ny,0])):steps[4:]=[[1/nx,-1/ny,0],[-1/nx,1/ny,0]]
 bs=steps@B.T;sel=[0,1] if len(bs)==4 else [0,1,4];positive=np.r_[np.zeros((1,3)),bs[sel]*BOHR]
 refs=overlaps();rs=sorted(set(k[:3] for k in refs));rmap={r:i for i,r in enumerate(rs)};data=np.zeros((len(bs),len(rs),OFF[-1],OFF[-1]),complex)
 bzero=np.zeros((len(rs),OFF[-1],OFF[-1]),complex)
 seen=set();audit=[];quality=tuple(config.get('quadrature',[240,140,48]));start=time.time()
 for key,sref in refs.items():
  if key in seen:continue
  rev=tuple(-np.array(key[:3]))+(key[4],key[3]);seen.update([key,rev])
  got=block(key,quality,positive);diff=got[0].real-sref;mask=abs(sref)>1e-5
  audit.append(dict(key=key,max_absolute=float(abs(diff).max()),block_relative=float(abs(diff).max()/max(abs(sref).max(),1e-12)),element_relative=float(abs(diff[mask]/sref[mask]).max()) if mask.any() else 0,mixed_tolerance_ratio=float(np.max(abs(diff)/(1e-6+1e-3*abs(sref))))))
  vals=np.zeros((len(bs),*got.shape[1:]),complex)
  for q,p in enumerate(sel):vals[p]=got[q+1];vals[{0:2,1:3,4:5}[p]]=got[q+1].conj()
  i,j=np.array(key[3:])-1;data[:,rmap[key[:3]],OFF[i]:OFF[i+1],OFF[j]:OFF[j+1]]=vals
  bzero[rmap[key[:3]],OFF[i]:OFF[i+1],OFF[j]:OFF[j+1]]=got[0]
  if rev!=key:
   bzero[rmap[rev[:3]],OFF[j]:OFF[j+1],OFF[i]:OFF[i+1]]=got[0].conj().T
   vrev=vals.transpose(0,2,1)*np.exp(1j*(bs*BOHR)@(lat@np.array(key[:3])))[:,None,None]
   data[:,rmap[rev[:3]],OFF[j]:OFF[j+1],OFF[i]:OFF[i+1]]=vrev
 # A different PAO basis can have the same dimensions. Never publish an
 # integral cache unless its zero-b limit reproduces the supplied AO metric.
 if not audit or any(row['mixed_tolerance_ratio']>=1 for row in audit):
  raise ValueError('b=0 PAO audit failed (atol=1e-6, rtol=1e-3); check PAOs or increase quadrature')
 out.parent.mkdir(parents=True,exist_ok=True)
 # Explicit spin duplication in the site's local spin-block order.
 if spinful:
  data=spin_diagonal(data,COUNTS);bzero=spin_diagonal(bzero,COUNTS)
 with h5py.File(out,'w') as f:
  f['R']=rs;f['b']=bs;f['I_re']=data.real;f['I_im']=data.imag
  f['I0_re']=bzero.real;f['I0_im']=bzero.imag
  f['metadata_json']=json.dumps(cache_metadata(config),sort_keys=True)
 report=dict(algorithm='finite-b PAO quadrature with OpenMX four-point radial interpolation',quadrature=quality,seconds=time.time()-start,b0=audit,config=config)
 out.with_suffix('.json').write_text(json.dumps(report,indent=2))
 return report

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args()
 report=produce(json.loads(Path(args.config).read_text()));print(json.dumps({k:v for k,v in report.items() if k!='b0'}))
