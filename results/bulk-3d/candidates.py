import json,re
from pathlib import Path
import numpy as np
from workflow.targets import minimal_valence_orbitals, orbital_indices
b=Path('bulk-literature-20261201')
reg=json.loads((b/'dft-registration.json').read_text())['materials']
out=[]
for m in 'AgSc AlRe2 Au2Y B2Hf BiNa S2Ta FLi BrLi CaI2 Na2Se HLi O2Pb2'.split():
 d=b/'dft'/m;p=d/'preprocessed'
 if not json.loads((d/'result.json').read_text())['ok']:continue
 z=np.loadtxt(p/'element.dat',dtype=int,ndmin=1)
 types=[list(map(int,x.split())) for x in (p/'orbital_types.dat').read_text().splitlines()]
 spec=minimal_valence_orbitals(z,types)
 raw=(d/'raw/openmx.out').read_text(errors='replace')
 part=raw.split('Chemical Potential (Hartree) =')[-1]
 ef=float(part.split()[0]); counts=[]; vb=[];cb=[]
 for block in re.split(r'kloop=\s*\d+',part)[1:]:
  vals=[float(x) for x in re.findall(r'^\s*\d+\s+([-+\d.]+)\s+[-+\d.]+\s*$',block.split('*******')[0],re.M)]
  if vals:
   occ=[x for x in vals if x<=ef]; emp=[x for x in vals if x>ef]
   if occ and emp:counts.append(len(occ));vb.append(max(occ));cb.append(min(emp))
 gap=(min(cb)-max(vb))*27.211386 if counts and len(set(counts))==1 else 0
 lat=np.loadtxt(p/'lat.dat').T;frac=np.loadtxt(p/'site_positions.dat',ndmin=2).T@np.linalg.inv(lat)
 out.append(dict(material=m,natoms=len(z),metal=(gap<=.05) if counts else None,gap=gap,scf_mesh=reg[m]['scf_kgrid'],proposed_orbitals=spec,proposed_target_count=len(orbital_indices(spec,z,types)),cell=[lat.tolist(),frac.tolist(),z.tolist()]))
print(json.dumps(out))
