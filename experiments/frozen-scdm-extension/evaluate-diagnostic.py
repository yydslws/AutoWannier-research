"""Development-only sensitivity summary; never reads held-out points."""
import json,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
base=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119'
points=np.array(json.loads((ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json').read_text()))
ao=AO(Path(os.environ['AW_DATA'])/'scdm-entanglement/inputs/ZrS2');ref=ao.bands(points)[:,4:18]
for arm in sys.argv[1:]:
    out=base/arm;d=json.loads((out/'diagnosis.json').read_text());baseline=Model(out/'baseline').bands(points)
    d['baseline_development']=metrics(ref,baseline,ao.ef)
    for p in d['perturbations']:
        predicted=Model(out/p['id']).bands(points)
        p['development']=metrics(ref,predicted,ao.ef)
        upstream=out/p['id'].replace('gauge-','upstream-')
        if upstream.exists():p['upstream_development']=metrics(ref,Model(upstream).bands(points),ao.ef)
        p['development_prediction_change_max_meV']=float(np.max(abs(predicted-baseline))*1000)
    dump(out/'development-sensitivity.json',d)
    print(arm,'baseline',d['baseline_development'])
    for amp in [1e-14,1e-12,1e-10,1e-8]:
        rows=[r for r in d['perturbations'] if r['amplitude']==amp]
        print(amp,max(r['development_prediction_change_max_meV'] for r in rows),[r['development']['Ef_pm2']['RMS_meV'] for r in rows])
