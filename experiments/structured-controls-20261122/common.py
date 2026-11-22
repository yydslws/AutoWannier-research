"""Frozen inputs, persistent native log solver and development-only receipts."""
from pathlib import Path
import hashlib,json,os,re,select,subprocess,sys,time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
BASE=Path(os.environ['AW_DATA'])/'structured-controls-20261122'
MATERIALS=['hBN','HfS2','SnS2','GaS','WSe2']
SEARCH_SEED=2026111921
CONFIRM_SEEDS=[2026112211,2026112212,2026112213]
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics

def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def registration(m):return load(HERE/'registration.json')['materials'][m]
def verify_inputs(m):
 r=registration(m)
 for n,h in r['input_sha256'].items():assert sha(Path(r['inputs'])/n)==h
 return r
def loss(r):return None if r['failed'] else r['metrics']['all_target']['RMS_meV']
def proposal(cfg,r):
 pool=set(cfg['scdm_column_pool'])
 return dict(extra=cfg['num_wann']-r['config']['common_target_count'],removed_shells=[k for k,ids in r['shells'].items() if not set(ids)<=pool],mu=cfg['scdm_mu'],sigma=cfg['scdm_sigma'],frozen_bounds=cfg['scdm_frozen_bounds'])

class Server:
 def __init__(self,m,tag):
  self.material=m;self.process=None
  folder=BASE/'server-logs'/m;folder.mkdir(parents=True,exist_ok=True)
  self.log=(folder/(tag+'-'+str(time.time_ns())+'.log')).open('w')
  self.process=subprocess.Popen([os.environ['AW_JULIA'],'--project='+str(ROOT),str(HERE/'server.jl'),str(HERE/'registration.json'),m],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
  t=time.monotonic()
  try:self.ready=self.receive(1800)
  except Exception:self.close();raise
  self.preparation_seconds=time.monotonic()-t
 def receive(self,seconds):
  if not select.select([self.process.stdout],[],[],seconds)[0]:raise TimeoutError('Persistent solver outer timeout')
  line=self.process.stdout.readline()
  if not line:raise RuntimeError('Persistent solver exited: '+str(self.process.poll()))
  return json.loads(line)
 def invoke(self,cfg,out):
  self.process.stdin.write(json.dumps(dict(config=cfg,out=str(out)))+'\n');self.process.stdin.flush()
  return self.receive(1800)
 def close(self):
  if self.process and self.process.poll() is None:
   self.process.terminate()
   try:self.process.wait(timeout=5)
   except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
  self.log.close()

def run_evaluation(m,cfg,out,seed,server=None):
 out=Path(out);out.mkdir(parents=True,exist_ok=False)
 started=time.monotonic();r=registration(m);answer=None
 cfg=dict(cfg,mlwf_initial_global_seed=seed)
 dump(out/'config.json',cfg)
 receipt=dict(material=m,seed=seed,output=str(out),failed=True,converged=False,charged_science_seconds=600.,config=cfg)
 try:
  if server is None:raise RuntimeError('No prepared solver')
  answer=server.invoke(cfg,out/'model')
  if not answer['success']:raise ValueError(answer['error'])
  report=answer['report']
  for name in ['orthonormality_error','final_frozen_projector_error','subspace_change_after_MLWF']:
   if not np.isfinite(report[name]) or report[name]<0 or report[name]>=1e-8:raise ValueError('Endpoint constraint: '+name)
  assert report['spread_form']=='log'
  with np.load(BASE/'metadata'/m/'spectra.npz') as data:
   q,ref=data['development_k'],data['development_reference']
  pred=Model(out/'model',mesh=16).bands(q)[:,:cfg['common_target_count']]
  receipt.update(failed=False,metrics=metrics(ref,pred,cfg['fermi_level']),Omega_log=report['Omega'],gradient=report['MLWF_projected_gradient_inf'],converged=report['MLWF_converged'],mlwf_seconds=report['MLWF_seconds'],iterations=report['MLWF_iterations_actual'],stop=report['MLWF_stop_reason'],frozen_counts=[x['frozen_count'] for x in report['scdm']['frozen']],gauge_min=min((x['gauge_min_singular'] for x in report['scdm']['frozen']),default=None),report_sha256=sha(out/'model/disentangle-report.json'))
 except Exception as e:
  message=str(e)
  for p,label in [(str(ROOT),'<CODE>'),(str(BASE),'<RUN>'),(r['inputs'],'<INPUT>')]:message=message.replace(p,label)
  receipt['failure']=dict(kind='outer_timeout' if isinstance(e,TimeoutError) else 'solver_or_endpoint_error',message=message[:1600])
  if isinstance(e,(TimeoutError,RuntimeError)) and server is not None:server.close()
 receipt['seconds']=time.monotonic()-started
 if answer:receipt['solver_request_seconds']=answer.get('seconds')
 dump(out/'receipt.json',receipt)
 return receipt

def observation(receipt):
 allowed=['seed','failed','converged','metrics','Omega_log','gradient','mlwf_seconds','iterations','stop','frozen_counts','gauge_min','failure']
 return {k:receipt[k] for k in allowed if k in receipt}
