import hashlib,itertools,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+"\n")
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
rng=np.random.default_rng(2026111972);old=np.mod(np.array(old),1);points=[]
while len(points)<1000:
 k=np.r_[rng.random(2),0.];d=np.abs(old-k);d=np.minimum(d,1-d)
 if np.linalg.norm(d,axis=1).min()>1e-10:points.append(k.tolist())
dump(HERE/'configs/blind-kpoints.json',points)
dump(HERE/'configs/registration.json',dict(seed=2026111972,old_triples_checked=len(old),files={p.name:sha(p) for p in (HERE/'configs').glob('*.json') if p.name!='registration.json'},summary_sha256=sha(HERE/'SUMMARY.md')))
