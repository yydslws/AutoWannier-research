import json,sys,os,subprocess,time,concurrent.futures
from pathlib import Path
import os
D=Path(os.environ.get("AW_MULTISTART_WORKDIR","/home/public/dftcourse3/liwensheng/autowannier-data/multistart-omega-dev-20261120"));ROOT=D/'code';sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
import numpy as np
reg=json.loads((D/'registration.json').read_text())
def one(name,seed):
 job=reg['jobs'][name];m=job['material'];cfg=dict(job['config'],mlwf_initial_global_seed=seed);out=D/'runs'/name/str(seed);out.mkdir(parents=True,exist_ok=False);dump(out/'config.json',cfg);start=time.monotonic()
 with (out/'solve.log').open('w') as f:
  try:rc=subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),str(ROOT/'experiments/meta-agent-fair-20261120/timed-solve.jl'),'--config',str(out/'config.json'),'--deeph_dir',reg['materials'][m]['inputs'],'--scdm_dir',str(out)],stdout=f,stderr=subprocess.STDOUT,timeout=1800,env=dict(os.environ,AW_TIMING_FILE=str(out/'timing.json'))).returncode
  except subprocess.TimeoutExpired:rc=124
 r=dict(name=name,material=m,seed=seed,returncode=rc,failed=rc!=0,process_seconds=time.monotonic()-start,process_timeout=1800,construction_success=False)
 if rc==0:
  try:
   report=json.loads((out/'disentangle-report.json').read_text());r['construction_success']=True
   for k in ['orthonormality_error','final_frozen_projector_error','subspace_change_after_MLWF']:assert report[k]<1e-8
   q=np.array(json.loads((ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json').read_text()));o=cfg['common_target_offset'];n=cfg['common_target_count'];ao=AO(reg['materials'][m]['inputs']);pred=Model(out,mesh=job['mesh']).bands(q)[:,:n];r.update(metrics=metrics(ao.bands(q)[:,o:o+n],pred,ao.ef),converged=report['MLWF_converged'],gradient=report['MLWF_projected_gradient_inf'],MLWF_seconds=report['MLWF_seconds'],stop=report['MLWF_stop_reason'],Omega=report['Omega'],anchor=report['scdm']['anchor_point'],columns=report['scdm']['selected']['columns'])
  except Exception as e:r.update(failed=True,error=str(e))
 else:
  import re
  log=(out/'solve.log').read_text(errors='replace');match=re.search(r'ERROR: (?:LoadError: )?([^\n]+)',log);r['error']=match.group(1) if match else log[-1200:]
 dump(out/'receipt.json',r);print(json.dumps(r),flush=True)
if __name__=='__main__':
 name=sys.argv[1]
 with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:list(ex.map(lambda s:one(name,s),reg['seeds']))
