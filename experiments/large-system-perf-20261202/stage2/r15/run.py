import ast, json, os, sys, time
from pathlib import Path
import numpy as np
from workflow.run import Server
from tools.evaluation import AO
from tools.external_baselines import energy_zero
out=Path.cwd()
cfg=json.loads((out/'config.json').read_text())
meta=json.loads((out/'source.json').read_text())
pre=Path(meta['entry']['inputs'])
start=time.monotonic()
s=Server(pre,out/'config.json',os.environ['AW_JULIA'],out/'solver.log')
try:
    ans=s.invoke(cfg,out/'model',timeout=42000)
finally:
    s.close()
elapsed=time.monotonic()-start
if not ans['success']: raise RuntimeError(ans.get('error'))
# Reuse the original scorer definitions without executing their batch entry points.
def definitions(path):
    tree=ast.parse(path.read_text())
    tree.body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.Import,ast.ImportFrom))]
    scope={'__file__':str(path)}
    exec(compile(tree,str(path),'exec'),scope)
    return scope
score=definitions(Path(meta['bulk'])/'score.py')['score']
points=definitions(Path(meta['registry']).parent/'score.py')['points']
e=meta['entry']
dev=np.asarray(json.loads(Path(e['dev_kpoints']).read_text()))
args=(meta['seed'],dev)
q=points(*args,(e['kmesh'],e['coarse_kmesh'])) if meta['m']=='InP' else points(*args)
ao=AO(pre)
full=ao.bands(q)
o,n=meta['offset'],meta['count']
metrics=score(out/'model',cfg['kmesh'],q,full[:,o:o+n],n,ao,energy_zero(full,ao.ef)[0])
(out/'result.json').write_text(json.dumps(dict(metrics=metrics,num_wann=cfg['num_wann'],solver_wall_s=elapsed,wall_s=time.monotonic()-start,report=ans['report']),indent=2))
