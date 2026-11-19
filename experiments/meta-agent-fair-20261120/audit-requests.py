"""Audit actual serialized requests; no blind data or historical recipe is read."""
from common import *
expected={'material','search_seed','split','physical_Ef','legal_space','near_Ef_guard_meV','history','remaining_candidates','remaining_science_seconds','shell_projection','semicore_projection','semicore_energy_min','semicore_energy_max'}
api=BASE.parent/'meta-agent-llm-20261119/api';ledger=json.loads((api/'ledger.json').read_text());calls=[x for x in ledger['calls'] if x['tag'].startswith('fair20261120/')];assert len(calls)==30
seen=set();hashes={}
for row in calls:
 path=api/f"{row['index']:04d}/request.json";body=json.loads(path.read_text());hashes[str(path)]=sha(path)
 assert body['model']=='gpt-6.1-sol' and body['reasoning']['effort']=='medium' and body['store'] is False
 assert 'previous_response_id' not in body and 'conversation' not in body
 messages=body['input'];assert len(messages)==2 and messages[0]==dict(role='system',content=(HERE/'prompt.txt').read_text())
 payload=json.loads(messages[1]['content']);assert set(payload)==expected
 _,m,s,arm,index=row['tag'].split('/');index=int(index);assert arm=='E' and payload['material']==m and payload['search_seed']==int(s)
 assert payload['split']=='development' and payload['remaining_candidates']==6-index and len(payload['history'])==index
 assert [e['index'] for e in payload['history']]==list(range(index))
 observation=BASE/'runs'/m/s/arm/f'observation-{index}.json';assert payload==json.loads(observation.read_text())
 assert row['tag'] not in seen;seen.add(row['tag'])
dump(BASE/'request-audit.json',dict(passed=True,calls=len(calls),request_hashes=hashes,scope='No known recipe/prior metrics fields or cross-search history; independent Responses calls. Common baseline retained.'))
print('Actual request information-isolation audit passed: 30 calls')
