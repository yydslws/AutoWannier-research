"""Audit search-only invariants without opening blind coordinates."""
import json,os
from pathlib import Path
B=Path(os.environ['AW_DATA'])/'meta-agent-short-20261119/runs'
for material in ['ZrS2','GaS']:
 for seed in [2026111901,2026111902,2026111903]:
  for arm in ('A','A+','B','C','D'):
   d=B/material/str(seed)/arm;selection=json.loads((d/'winner-selection.json').read_text());progress=json.loads((d/'search-progress.json').read_text())
   assert selection['attempts']==len(progress['events'])<=24
   assert selection['search_seconds']<1260
   winner=selection['winner'];assert winner is not None and winner['qualified']
   if arm in 'AB':assert winner['config']['num_wann']==(14 if material=='ZrS2' else 16)
   if arm!='A':assert winner['metrics']['Ef_pm2']['RMS_meV']<=selection['near_guard']
   if arm in 'CD':
    for stage in range(3):
     proposal=json.loads((d/f'proposal-{stage}.json').read_text());assert proposal['observation']['split']=='development'
     action=proposal['action']
     assert all(e['config']['scdm_column_pool']==action['pool'] and e['config']['num_wann']==action['num_wann'] for e in progress['events'] if e['stage']==stage)
   assert all(e['config']['use_MLWF'] and e['config']['mlwf_iterations']==40 and e['config']['mlwf_seconds']==15. for e in progress['events'])
   if arm=='A+':
    assert selection['attempts']==3
    assert sorted(e['config']['num_wann'] for e in progress['events'])==[14,17,20] if material=='ZrS2' else sorted(e['config']['num_wann'] for e in progress['events'])==[16,19,22]
   # No optimizer/candidate record carries blind metrics or coordinates.
   assert 'blind' not in progress
print('All 30 search selections satisfy fixed objective, guards, parameter pools and candidate budgets')
