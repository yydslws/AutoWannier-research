"""Check finite-R support and local receipt of matched radial files, no integrations."""
import argparse
import itertools
import json
import os
from pathlib import Path
import numpy as np
from exact_preflight import load_archive
from prepare import dump,digest

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise SystemExit('Refusing overwrite')
base=Path(os.environ['AW_DATA'])/'meta-agent/overlap-investigation'
cfg=json.loads((base/'pao-audit/radial.json').read_text())['config']
m=load_archive(base/'github-reference/archive/exact-pao/exact_pao.py');m.initialize(cfg);refs=m.overlaps()
cut=[]
for rr in m.RAD:
    cut.append(max(float(g[np.any(abs(v)>1e-10,axis=1)][-1]) for l,g,v,f in rr))
missing=[];checked=0;inverse=np.linalg.inv(m.lat);ranges=[]
for i in range(3):
 for j in range(3):
    distance=cut[i]+cut[j];frac=inverse@(m.pos[j]-m.pos[i])
    bound=np.ceil(np.linalg.norm(inverse,axis=1)*distance+abs(frac)).astype(int)
    ranges.append(dict(atom_pair=[i+1,j+1],integer_bounds=bound.tolist()))
    for r in itertools.product(*(range(-int(n),int(n)+1) for n in bound)):
        d=float(np.linalg.norm(m.pos[j]+m.lat@np.array(r)-m.pos[i]))
        if d>=distance:continue
        checked+=1;key=tuple(r)+(i+1,j+1)
        if key not in refs:missing.append(dict(key=list(key),distance_bohr=d))
dump(a.output,dict(radial_value_threshold=1e-10,nonzero_sample_cutoff_bohr=cut,checked_supported_blocks=checked,
    missing_blocks=missing,total_supplied_blocks=len(refs),enumeration_bounds=ranges,
    pao_sha256={s:digest(Path(f)) for s,f in cfg['pao_files'].items()},
    provenance_note='Zr7.0 was copied separately; local SHA recorded; no original remote before/after SHA receipt for that one file',
    limitations=['Support is defined by the supplied radial grid at 1e-10 amplitude; not a rigorous continuous interpolant tail bound',
                 'Full b=0 integral audit provides a separate metric-identity check']))
print(a.output,'supported blocks',checked,'missing',len(missing))
