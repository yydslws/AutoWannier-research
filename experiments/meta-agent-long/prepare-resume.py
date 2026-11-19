"""Preserve engineering outage records; resume only slots with NO API proposal."""
from common import *
import shutil,time
assert not (BASE/'freeze.json').exists()
api=BASE.parent/'meta-agent-llm-20261119/api';ledger=json.loads((api/'ledger.json').read_text());tags={r['tag'] for r in ledger['calls']}
queue=BASE/'api-queue'
# Cancel requests that were never processed; retain requests and cancellation evidence.
for req in queue.glob('*.request.json'):
 rid=req.name.split('.')[0]
 if (queue/(rid+'.response.json')).exists():continue
 r=json.loads(req.read_text());assert r['tag'] not in tags, 'A billed/inflight call must not be retried'
 dump(queue/(rid+'.cancel.json'),dict(reason='Broker outage recovery: original request never sent to API',time=time.time()))
for m in ['ZrS2','GaS']:
 for seed in SEARCH:
  d=BASE/'runs'/m/str(seed)/'E';r=json.loads((d/'complete.json').read_text());events=r['events'];first=next((i for i,e in enumerate(events) if e['error']=='API broker heartbeat expired'),None)
  if first is None:continue
  backup=d/'engineering-broker-outage';backup.mkdir(exist_ok=False)
  for filename in ['complete.json','search-progress.json']:shutil.copy2(d/filename,backup/filename)
  for e in events[first:]:
   assert e['error']=='API broker heartbeat expired' and e['config'] is None
   assert f"long/{m}/{seed}/E/{e['index']}" not in tags
   assert all(x['failed'] and x['seconds']>=0 for x in e['receipts'])
   (d/f"candidate-{e['index']}").rename(backup/f"candidate-{e['index']}")
   p=d/f"observation-{e['index']}.json"
   if p.exists():p.rename(backup/p.name)
  kept=events[:first];winner=min((e for e in kept if e['qualified']),key=lambda e:e['aggregate']['all_target_RMS_meV'],default=None)
  # Preserve total local overhead and waiting costs, including the outage.
  checkpoint=dict(events=kept,charged_seconds=r['charged_seconds'],api_seconds=r['api_seconds'],near_guard=r['near_guard'],winner=winner,outage_slots=list(range(first,6)),outage_backup=str(backup))
  dump(d/'resume-checkpoint.json',checkpoint);(d/'complete.json').unlink();dump(d/'search-progress.json',dict(events=kept,charged_seconds=r['charged_seconds'],api_seconds=r['api_seconds']))
  (d.parent/'complete.json').rename(backup/'run-complete.json');print(m,seed,'resume',first,'..5')
