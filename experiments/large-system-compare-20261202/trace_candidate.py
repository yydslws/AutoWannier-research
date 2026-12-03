from pathlib import Path
import os, json, subprocess, sys
from workflow.prepare import prepare
from verify_scf import verify

d=Path(sys.argv[1]).resolve()
def load(p):
    return json.loads(p.read_text())
src=Path(load(d/'settings.json')['source'])
verify(src/'raw')
pre=src/'preprocessed'
if d.name=='TBG76':
    cfg=load(d/'ours/coarse/grid-extra0-mu0/config.json')
else:
    config=load(d/'config.json')
    cs,_,_,info=prepare(config,pre,load(d/'dev.json'),'final',mesh_policy=None,screen_seconds=1800.,screen_iterations=10000000)
    cfg=dict(next(c['config'] for c in cs if c['id']=='grid-extra0-mu0'))
    cfg.update(kmesh=info['coarse_mesh'],mlwf_seconds=10800.,mlwf_iterations=10000000)
    cfg={k:v for k,v in cfg.items() if not k.startswith('subspace_opt_') and k not in ('pre_joint_out','mlwf_initial_ao_file')}
p=d/'trace-config.json'
p.write_text(json.dumps(cfg))
request=json.dumps(dict(config=cfg,out=str(d/'trace-model')))
proc=subprocess.run([os.environ['AW_JULIA'],'--project=code','trace.jl',str(pre),str(p)],input=request+'\n',text=True,stdout=subprocess.PIPE,check=True)
print(proc.stdout)
result=json.loads(proc.stdout.strip().splitlines()[-1])
if not result['success']:
    print(result['error'])
    sys.exit(1)
