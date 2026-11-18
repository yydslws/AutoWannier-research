"""Preserve task3a's explicit empty-Ef-window fallback and success criteria."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from evaluation import AO,Model
pre,out,points=map(Path,sys.argv[1:]);cfg=json.loads((out/'scdm_config.json').read_text());r=json.loads((out/'progress.json').read_text())
ks=json.loads(points.read_text());ref=AO(pre).bands(ks)[:,1:4];pred=Model(out,mesh=12).bands(ks);error=1000*(pred-ref)
mask=abs(ref-cfg['fermi_level'])<=2;fallback=not mask.any()
if fallback:mask=np.ones_like(ref,dtype=bool)
r.update(Ef_window_fallback=fallback,RMS_meV=float(np.sqrt(np.mean(error**2))),max_meV=float(abs(error).max()),Ef_pm2_RMS_meV=float(np.sqrt(np.mean(error[mask]**2))))
r['scientific_success']=r['gradient_inf']<=1e-4 and r['RMS_meV']<=10 and r['max_meV']<=50 and r['unitarity_error']<1e-6
(out/'evaluation-historical.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps({k:r[k] for k in ('RMS_meV','max_meV','Ef_window_fallback','gradient_inf','scientific_success')}))
