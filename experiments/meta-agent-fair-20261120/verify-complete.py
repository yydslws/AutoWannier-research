"""Scientific receipts, not PBS success dependencies, authorize blind opening."""
from common import *
for m in ['ZrS2','GaS']:
    for seed in SEARCH:
        for arm in ARMS:
            p=BASE/'runs'/m/str(seed)/arm/'complete.json'
            r=json.loads(p.read_text())
            assert r['attempts']==6 and len(r['events'])==6
            assert r['charged_seconds']==10800 and not r['budget_exceeded']
            for e in r['events']:
                assert [x['seed'] for x in e['receipts']]==INIT
                for x in e['receipts']:
                    if x['failed']:assert x.get('failure'), 'Failure reason required'
                    else:
                        assert x['timing']['status']=='success'
                        phases={v['name'] for v in x['timing']['phases']}
                        assert {'module_loading','input_io_and_assembly','mlwf','output_io'}<=phases
        dump(BASE/'runs'/m/str(seed)/'complete.json',dict(material=m,seed=seed,arms=ARMS))
    r=json.loads((BASE/'reference'/m/'complete.json').read_text())
    assert [x['seed'] for x in r['receipts']]==INIT
dump(BASE/'verification.json',dict(passed=True,code_inputs='registered',candidates=72,initializations=216))
