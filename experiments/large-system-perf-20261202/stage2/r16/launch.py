import json, sys
from types import SimpleNamespace
from pathlib import Path
from workflow.run import run
r=Path(__file__).resolve().parent
base=r.parents[2]
m=sys.argv[1]
bulk=sys.argv[2]=='bulk'
b=base/('bulk-literature-20261201/wannier-sample' if bulk else 'l7-dual-36mat-20261201')
registry=json.loads((b/('registry.json' if bulk else 'materials.json')).read_text())
entry=registry['materials'][m]
out=r/('bulk-PtS2' if m=='PtS2' and bulk else m)
sys.exit(run(SimpleNamespace(config=entry['config'] if bulk else str(b/'configs'/f'{m}.json'),
    deeph_dir=entry['inputs'],scdm_dir=str(out),development_kpoints=entry['dev_kpoints'],
    julia=None,workers=1,capacity_policy='single_stage',mesh_policy='auto_dk' if bulk else None)))
