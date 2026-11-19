"""Development-only solver interface, common physical targets and immutable inputs."""
import hashlib,json,os,re,select,subprocess,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
BASE=Path(os.environ['AW_DATA'])/'meta-agent-fair-20261120'
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
SEARCH=[2026111901,2026111902,2026111903];INIT=[2026111911,2026111912,2026111913]
ARMS=['B','E']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def registration(m):
 r=json.loads((HERE/'configs'/f'{m}.json').read_text())
 for name,h in r['input_sha256'].items():
  if sha(Path(r['inputs'])/name)!=h:raise ValueError('Input checksum mismatch')
 return r
def target_bands(out,points,cfg):
 skip=cfg['common_target_offset']-cfg['scdm_exclude_bands']
 # All included lower bands are mandatory frozen; no energy alignment or matching.
 if skip<0 or cfg.get('scdm_frozen_prefix',0)!=skip:raise ValueError('Invalid common-target mapping')
 return Model(out).bands(points)[:,skip:skip+cfg['common_target_count']]
def evaluate(out,points,reference,cfg):
 return metrics(reference,target_bands(out,points,cfg),cfg['fermi_level'])
def endpoint(report):
 for k in ['Omega','orthonormality_error','final_frozen_projector_error','subspace_change_after_MLWF']:
  if not np.isfinite(report[k]):raise ValueError('Nonfinite endpoint')
 for k in ['orthonormality_error','final_frozen_projector_error','subspace_change_after_MLWF']:
  if report[k]<0 or report[k]>=1e-8:raise ValueError('Invalid endpoint '+k)
def development(m):
 r=registration(m);ao=AO(r['inputs']);q=np.array(json.loads((ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json').read_text()));c=r['config'];o=c['common_target_offset'];n=c['common_target_count']
 return r,q,ao.bands(q)[:,o:o+n]
class Server:
 def __init__(self,m,out):
  out.mkdir(parents=True,exist_ok=True);self.log=(out/'server.log').open('w')
  self.p=subprocess.Popen([os.environ['AW_JULIA'],'--project='+str(ROOT),str(HERE/'server.jl'),str(HERE/'configs'/f'{m}.json')],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
  self.ready=self.receive(600)
 def receive(self,timeout):
  if not select.select([self.p.stdout],[],[],max(.01,timeout))[0]:self.close();raise TimeoutError('Solver timeout')
  line=self.p.stdout.readline()
  if not line:raise RuntimeError('Solver exited '+str(self.p.poll()))
  return json.loads(line)
 def invoke(self,cfg,out,timeout=180):
  self.p.stdin.write(json.dumps(dict(config=cfg,out=str(out)))+'\n');self.p.stdin.flush();return self.receive(timeout)
 def close(self):
  if self.p.poll() is None:self.p.terminate()
  try:self.p.wait(timeout=3)
  except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
  self.log.close()
def short_config(c,steps=40,seconds=15):
 c=dict(c,use_MLWF=True,mlwf_iterations=steps,mlwf_seconds=float(seconds),mlwf_f_tol=0.,mlwf_g_tol=1e-6,mlwf_backend='native');c.pop('mlwf_initial_global_seed',None)
 c['scdm_frozen_prefix']=c['common_target_offset']-c['scdm_exclude_bands']
 return c
def long_run(m,cfg,out,seed):
 r=registration(m);out.mkdir(parents=True,exist_ok=False);cfg=dict(cfg,use_MLWF=True,mlwf_initial_global_seed=seed,mlwf_iterations=10000000,mlwf_seconds=600.)
 dump(out/'config.json',cfg);start=time.monotonic()
 with (out/'solve.log').open('w') as log:
  try:rc=subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),str(HERE/'timed-solve.jl'),'--config',str(out/'config.json'),'--deeph_dir',r['inputs'],'--scdm_dir',str(out)],stdout=log,stderr=subprocess.STDOUT,timeout=1800,env=dict(os.environ,AW_TIMING_FILE=str(out/'timing.json'))).returncode
  except subprocess.TimeoutExpired:rc=124
 process_seconds=time.monotonic()-start
 receipt=dict(seed=seed,failed=rc!=0,returncode=rc,seconds=process_seconds,process_seconds=process_seconds,output=str(out),process_timeout=1800)
 timing=out/'timing.json'
 receipt['timing']=json.loads(timing.read_text()) if timing.exists() else None
 if receipt['timing']:
  receipt['startup_and_uninstrumented_seconds']=max(0.,process_seconds-receipt['timing']['elapsed_seconds'])
  if receipt['timing']['status']=='running':
   receipt['incomplete_phase_wall_estimate_seconds']=max(0.,time.time()-receipt['timing']['snapshot_epoch_seconds'])
   receipt['startup_and_uninstrumented_seconds']=None
 if rc!=0:
  lines=(out/'solve.log').read_text(errors='replace')
  matches=re.findall(r'(?:ERROR: LoadError:|ValueError:) ([^\n]+)',lines)
  message='Outer process timeout after 1800 seconds' if rc==124 else (matches[0] if matches else 'Solver exited without structured error; see solver_excerpt')
  # No paths, credentials or unrelated task history enter model diagnostics.
  excerpt=lines[-1200:]
  for path,label in [(str(ROOT),'<CODE>'),(str(BASE),'<RUN>'),(r['inputs'],'<INPUT>')]:excerpt=excerpt.replace(path,label)
  receipt['failure']=dict(kind='process_timeout' if rc==124 else 'solver_error',returncode=rc,message=message,solver_excerpt=excerpt)
 if rc==0:
  try:
   report=json.loads((out/'disentangle-report.json').read_text());endpoint(report);_,q,ref=development(m)
   receipt.update(metrics=evaluate(out,q,ref,cfg),gradient=report['MLWF_projected_gradient_inf'],converged=report['MLWF_converged'])
  except Exception as e:receipt.update(failed=True,error=str(e),failure=dict(kind='endpoint_validation',message=str(e)))
 receipt['seconds']=time.monotonic()-start
 # Capacity budget counts the unchanged 600-second MLWF opportunity per valid slot; overhead is reported separately.
 receipt['charged_science_seconds']=600.
 dump(out/'receipt.json',receipt);return receipt
