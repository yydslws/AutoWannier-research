"""Lock a uniform cap only after both materials ran the same final pilot cap."""
import json
import os
from pathlib import Path
from prepare import dump,digest

base=Path(os.environ.get('AW_META_ROOT',str(Path(os.environ['AW_DATA'])/'meta-agent')))
output=base/'cap-receipt.json'
if output.exists():raise SystemExit('Cap already frozen; refusing to replace')
summaries={m:json.loads((base/'pilot'/m/'summary.json').read_text()) for m in ['ZrS2','GaS']}
cap=max(s['selected_seconds'] or 0 for s in summaries.values())
if cap not in (40,120,300):raise SystemExit('Pilot incomplete')
for m,s in summaries.items():
    results=[r for r in s['results'] if r['limit_seconds']==cap]
    if len(results)!=6 or s['mlwf_seconds']!=cap:
        raise SystemExit(f'{m} needs explicit pilot.py {m} --resume --minimum-cap {cap} before uniform cap freeze')
    if cap<300 and sum(r.get('mlwf_converged',False) for r in results)<5:
        raise SystemExit('Pilot requires next registered cap')
dump(output,dict(selected_seconds=cap,budget_per_arm_seconds=3600*(cap+40)/80,
    summary_sha256={m:digest(base/'pilot'/m/'summary.json') for m in summaries},
    strict_mlwf={m:sum(r.get('mlwf_converged',False) for r in s['results'] if r['limit_seconds']==cap) for m,s in summaries.items()},
    total_per_material=6))
print(output)
