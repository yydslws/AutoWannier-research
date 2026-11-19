"""Pre-run audit of the original fixed window and previously quoted singular values."""
import itertools,json,os
from pathlib import Path
import numpy as np
from metrics import AO
from prepare import dump,digest

base=Path(os.environ['AW_DATA'])/'meta-agent/overlap-investigation'
incoming=base/'incoming-pao-models-20261119-101405'
old=incoming/'source/share/lws/projects/autowannier/control/ablation-20261111/outputs/T2-ZrS2-search-202611113/36035/t0082'
r=json.loads((old/'report.json').read_text());w=r['windows']
ao=AO(base.parent/'inputs/ZrS2');ks=np.array(list(itertools.product(np.arange(12)/12,np.arange(12)/12,[0.])))
e=ao.bands(ks);rows=[]
for band in range(4,18):
    active=(e[:,band]>w['outer'][0])&(e[:,band]<=w['outer'][1]+1e-10)
    energy_frozen=active&(e[:,band]<=w['frozen_upper_eV'])
    removed=np.array([band+1 in ids for ids in w['capacity_removed_1based']])
    frozen=energy_frozen&~removed
    rows.append(dict(AO_band_zero_based=band,target_band_1based=band-3,energy_min_eV=float(e[:,band].min()),
        energy_max_eV=float(e[:,band].max()),active_points=int(active.sum()),energy_frozen_points=int(energy_frozen.sum()),
        actual_frozen_points=int(frozen.sum()),total_points=len(ks)))
output=base/'paired-window-check.json'
if output.exists():raise SystemExit('Preserve existing precheck')
dump(output,dict(windows=w,per_band=rows,model_H_sha256=digest(old/'H_k_wann.h5'),
    explanations=['Outside frozen but inside outer means representable but unconstrained; it does not mathematically force nonzero error',
      'Previous ~3.2 was the default-window pilot fitted subspace; 1.0223 is the historical auto-window winner fitted subspace',
      'Full AO midpoint maximum is 3.4177; ideal common eigenband subspace maximum is 1.01364, distinct again'],
    blind_opened=False))
for row in rows[-3:]:print(row)
print('frozen upper',w['frozen_upper_eV'],'outer',w['outer'])
