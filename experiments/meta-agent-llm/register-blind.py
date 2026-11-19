"""Generate fresh points once; explicitly exclude every earlier blind point."""
import itertools
from common import *
assert not (HERE/'configs/registration.json').exists()
old=[]
def walk(v):
 if isinstance(v,list):
  if len(v)==3 and all(type(x) in (int,float) for x in v):old.append(v)
  else:
   for x in v:walk(x)
 elif isinstance(v,dict):
  for x in v.values():walk(x)
for p in (ROOT/'experiments').rglob('*.json'):
 if p==HERE/'configs/blind-kpoints.json':continue
 try:walk(json.loads(p.read_text()))
 except (ValueError,UnicodeDecodeError):pass
for mesh in [12,16]:
 old.extend(itertools.product(np.arange(mesh)/mesh,np.arange(mesh)/mesh,[0.]))
 old.extend(itertools.product((np.arange(mesh)+.5)/mesh,(np.arange(mesh)+.5)/mesh,[0.]))
old=np.unique(np.mod(np.array(old),1),axis=0);points=[];rng=np.random.default_rng(2026111973)
while len(points)<1000:
 k=np.r_[rng.random(2),0.];d=np.abs(old-k);d=np.minimum(d,1-d)
 if np.linalg.norm(d,axis=1).min()>1e-10 and all(np.linalg.norm(np.minimum(abs(k-np.array(v)),1-abs(k-np.array(v))))>1e-10 for v in points):points.append(k.tolist())
dump(HERE/'configs/blind-kpoints.json',points)
dump(HERE/'configs/registration.json',dict(seed=2026111973,excluded_unique_points=len(old),files={p.name:sha(p) for p in (HERE/'configs').glob('*.json') if p.name!='registration.json'},summary_sha256=sha(HERE/'SUMMARY.md'),prompt_sha256=sha(HERE/'prompt.txt')))
