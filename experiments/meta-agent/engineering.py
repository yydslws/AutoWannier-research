"""MoTe2-only objective/export consistency smoke; no blind points or formal evidence."""
import json
import os
from pathlib import Path
import numpy as np
from metrics import development
from prepare import ROOT,dump
from search import invoke

base=Path(os.environ['AW_DATA'])/'meta-agent'
out=base/'engineering'/'common-objective-MoTe2'
cfg=json.loads((ROOT/'experiments/window-search/configs/MoTe2-auto.json').read_text())
cfg.update(window_search='de',window_search_evaluations=4,window_search_population=4,
    window_search_objective='common_target_rms',registered_model_offset=16,
    common_target_offset=16,common_target_count=11,near_guard_meV=1e6,
    window_search_defer_test=True,mlwf_seconds=40,mlwf_f_tol=0,
    mlwf_initial_global_seed=2026111911,window_search_seed=2026111901,
    window_search_continue_on_failure=True)
r=invoke(cfg,base/'inputs/MoTe2',out,1500)
if r['returncode']:raise SystemExit('Engineering objective solve failed; preserve process receipt')
m=development('MoTe2',base/'inputs/MoTe2',out,np.array(cfg['window_search_train_kpoints']),16)
score=r['report']['history'][-1]['best_train_eta2_meV']
error=abs(score-m['all_target']['RMS_meV'])
dump(out/'objective-check.json',dict(engineering_only=True,split='development',
    driver_meV=score,exported_model_meV=m['all_target']['RMS_meV'],difference_meV=error,metrics=m))
if error>1e-5:raise SystemExit('Driver/exported-model common objective mismatch')
print('Objective/export consistency passed:',score,'meV; engineering only')
