"""One-shot progress inspection; never reads blind coordinates or changes jobs."""
import json,os
from pathlib import Path
b=Path(os.environ['AW_DATA'])/'meta-agent-long-20261119'
for m in ['ZrS2','GaS']:
 for s in [2026111901,2026111902,2026111903]:
  d=b/'runs'/m/str(s);parts=[]
  for a in ['B','E']:
   p=d/a/'search-progress.json'
   r=json.loads(p.read_text()) if p.exists() else {};events=r.get('events',[]);receipts=len(list((d/a).glob('candidate-*/init-*/receipt.json')))
   parts.append(f"{a}:{len(events)}/6 candidates,{receipts}/18 receipts,{sum(x['invalid'] for x in events)}invalid")
  print(m,s,'; '.join(parts))
p=b.parent/'meta-agent-llm-20261119/api/ledger.json'
if p.exists():
 r=json.loads(p.read_text());print('API total calls',len(r['calls']),'upper USD',r['charged_upper_usd'])
for p in sorted(b.glob('*.exit')):print(p.name,p.read_text().strip())
