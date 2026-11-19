"""Generate non-data-dependent shell catalogs, configs and sealed blind coordinates."""
import hashlib,itertools,json,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
B=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119'
for m,nw in [('ZrS2',14),('GaS',16)]:
 p=B/'runs'/m/'frozen/config.json';cfg=json.loads(p.read_text());pre=Path(json.loads((B/'receipts'/f'{m}.json').read_text())['path'])
 types=[list(map(int,s.split())) for s in (pre/'orbital_types.dat').read_text().splitlines()];els=np.loadtxt(pre/'element.dat',dtype=int);groups={};index=1
 for atom,(el,tt) in enumerate(zip(els,types)):
  radial={}
  for l in tt:
   r=radial.get(l,0)+1;radial[l]=r;key=f'Z{el}-l{l}-r{r}'
   groups.setdefault(key,[]).extend(range(index,index+2*l+1));index+=2*l+1
 full=list(range(1,index));actions=[dict(id='baseline',num_wann=nw,pool=full,removed=[],kind='baseline')]
 for n in [nw,nw+3,nw+6]:
  if n!=nw:actions.append(dict(id=f'all-n{n}',num_wann=n,pool=full,removed=[],kind='capacity'))
  for key,ids in sorted(groups.items()):
   pool=sorted(set(full)-set(ids))
   if len(pool)>=n:actions.append(dict(id=f'without-{key}-n{n}',num_wann=n,pool=pool,removed=ids,kind='orbital_pool'))
 cfg.update(scdm_frozen_bounds=[-2.,2.],scdm_column_pool=full,use_MLWF=False)
 dump(HERE/'configs'/f'{m}.json',dict(config=cfg,inputs=str(pre),input_sha256={n:sha(pre/n) for n in ['hamiltonians_pred.h5','overlaps.h5','lat.dat','rlat.dat','site_positions.dat','orbital_types.dat','element.dat','info.json']},shells=groups,actions=actions))
old=[]
def walk(v):
 if isinstance(v,list):
  if len(v)==3 and all(type(x) in (int,float) for x in v):old.append(v)
  else:
   for x in v:walk(x)
 elif isinstance(v,dict):
  for x in v.values():walk(x)
for p in (ROOT/'experiments').rglob('*.json'):
 if p.name=='blind-kpoints.json':continue
 try:walk(json.loads(p.read_text()))
 except (ValueError,UnicodeDecodeError):pass
for mesh in [12,16]:old.extend(itertools.product(np.arange(mesh)/mesh,np.arange(mesh)/mesh,[0.]))
rng=np.random.default_rng(2026111971);old=np.mod(np.array(old),1);points=[]
while len(points)<1000:
 k=np.r_[rng.random(2),0.];d=np.abs(old-k);d=np.minimum(d,1-d)
 if np.linalg.norm(d,axis=1).min()>1e-10:points.append(k.tolist())
dump(HERE/'configs/blind-kpoints.json',points)
dump(HERE/'configs/registration.json',dict(seed=2026111971,old_triples_checked=len(old),files={p.name:sha(p) for p in (HERE/'configs').glob('*.json') if p.name!='registration.json'},summary_sha256=sha(HERE/'SUMMARY.md')))
