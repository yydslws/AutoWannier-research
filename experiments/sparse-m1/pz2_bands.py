import json
from pathlib import Path

import numpy as np

ef=json.loads(Path("neutrality.json").read_text())["ef"]
records=[json.loads(Path(f"bands{halo}.json").read_text()) for halo in [18,22]]
report={}
for width in (.5,2.):
    differences=[]
    for a,b in zip(*records):
        energy=np.array(a["energies"])
        indices=np.flatnonzero(abs(energy-ef)<=width)
        other=indices+a["first_index"]-b["first_index"]
        assert len(indices) and np.all((other>=0)&(other<len(b["energies"])))
        differences.extend(1000*(np.array(b["energies"])[other]-energy[indices]))
    d=np.array(differences)
    report[str(width)]=dict(count=len(d),shift_meV=d.mean(),rms_meV=np.mean(d*d)**.5,
                            centered_rms_meV=np.std(d),max_meV=np.max(abs(d)))
Path("bands-result.json").write_text(json.dumps(report,indent=2))
