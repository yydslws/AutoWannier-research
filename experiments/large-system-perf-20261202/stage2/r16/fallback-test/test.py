import importlib, json
from pathlib import Path
from types import SimpleNamespace
w=importlib.import_module('workflow.run')
root=Path(__file__).resolve().parents[1]
base=root.parents[2]/'l7-dual-36mat-20261201'
entry=json.loads((base/'materials.json').read_text())['materials']['BP']
prepare=w.prepare
def one_candidate(*args, **kwargs):
    cs,q,ref,info=prepare(*args,**kwargs)
    c=next(c for c in cs if c['config']['num_wann']==info['target_count']+1)
    c['config']['subspace_opt_optimizer']='invalid_fallback_test'
    return [c],q,ref,info
w.prepare=one_candidate
out=root/'fallback-test'/'run'
rc=w.run(SimpleNamespace(config=str(base/'configs/BP.json'),deeph_dir=entry['inputs'],scdm_dir=str(out),development_kpoints=entry['dev_kpoints'],julia=None,workers=1,capacity_policy='single_stage'))
row=json.loads((out/'screen/0-fallback/receipt.json').read_text())
assert row['joint_attempt']['error'] and row['rule']=='fallback_mlwf_only' and row['failed'] is False
print(json.dumps({k:row[k] for k in ['rule','failed']}), row['joint_attempt']['error'],flush=True)
raise SystemExit(rc)
