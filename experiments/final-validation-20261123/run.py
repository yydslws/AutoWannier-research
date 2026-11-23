from common import *
from concurrent.futures import ThreadPoolExecutor
import threading
LOCAL=threading.local();SERVERS=[];LOCK=threading.Lock()
class Server:
 def __init__(self,m,tag):
  folder=BASE/'solver-logs'/m;folder.mkdir(parents=True,exist_ok=True);self.log=(folder/(tag+'.log')).open('w')
  self.p=subprocess.Popen([os.environ['AW_JULIA'],'--project='+str(ROOT),str(HERE/'server.jl'),str(BASE/'registration.json'),m],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
  try:assert self.receive(1800)['ready']
  except Exception:self.close();raise
 def receive(self,timeout):
  if not select.select([self.p.stdout],[],[],timeout)[0]:raise TimeoutError('outer solver deadline')
  line=self.p.stdout.readline()
  if not line:raise RuntimeError('solver exited '+str(self.p.poll()))
  return json.loads(line)
 def invoke(self,cfg,out):
  self.p.stdin.write(json.dumps(dict(config=cfg,out=str(out)))+'\n');self.p.stdin.flush();return self.receive(cfg['mlwf_seconds']+1200)
 def close(self):
  if self.p.poll() is None:
   self.p.terminate()
   try:self.p.wait(timeout=10)
   except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
  self.log.close()
def server(m):
 s=getattr(LOCAL,'server',None)
 if s is None or s.p.poll() is not None:
  s=Server(m,str(time.time_ns()));LOCAL.server=s
  with LOCK:SERVERS.append(s)
 return s

def evaluate(m,cfg,out,seed,label):
 out=Path(out);out.mkdir(parents=True,exist_ok=False);cfg=dict(cfg,mlwf_initial_global_seed=seed);dump(out/'config.json',cfg)
 row=dict(material=m,label=label,seed=seed,failed=True,converged=False,output=str(out),config_sha256=object_sha(cfg));start=time.monotonic()
 try:
  answer=server(m).invoke(cfg,out/'model')
  if not answer['success']:raise RuntimeError(answer['error'])
  r=answer['report'];assert r['spread_form']==cfg['spread_form'] and r['mlwf_backend']=='native'
  names=['orthonormality_error','final_frozen_projector_error','subspace_change_after_MLWF'];assert all(np.isfinite(r[n]) and 0<=r[n]<1e-8 for n in names)
  assert np.isfinite(r['Omega']) and np.isfinite(r['MLWF_projected_gradient_inf'])
  with np.load(BASE/'development'/m/'spectra.npz') as d:q,ref=d['k'],d['reference']
  pred=Model(out/'model',mesh=16).bands(q)[:,:cfg['common_target_count']]
  row.update(failed=False,converged=r['MLWF_converged'],Omega=r['Omega'],spread_form=r['spread_form'],gradient=r['MLWF_projected_gradient_inf'],iterations=r['MLWF_iterations_actual'],stop=r['MLWF_stop_reason'],mlwf_seconds=r['MLWF_seconds'],development=metrics(ref,pred,cfg['fermi_level']),constraints={n:r[n] for n in names},alignment_completion_k_indices=[i+1 for i,a in enumerate(r['scdm'].get('frozen') or []) if a.get('alignment_unitary_completion_used',False)],endpoint_sha256={n:sha(out/'model'/n) for n in ['disentangle-report.json','H_k_wann.h5','U_optimized.h5','W_AO.h5']})
 except Exception as e:
  row['error']=str(e)
  if isinstance(e,TimeoutError):
   s=getattr(LOCAL,'server',None)
   if s:s.close()
 row['total_seconds']=time.monotonic()-start;dump(out/'receipt.json',row);print(m,label,seed,'failed' if row['failed'] else row['development']['all_target']['RMS_meV'],flush=True);return row

def screen(m,index,c):
 if c['error']:
  out=BASE/'search'/m/f'{index:02d}';out.mkdir(parents=True,exist_ok=False)
  r=dict(material=m,label=c['id'],seed=SEARCH_SEED,failed=True,converged=False,error=c['error'],structural=True,config_sha256=object_sha(dict(c['config'],mlwf_initial_global_seed=SEARCH_SEED)))
  dump(out/'receipt.json',r);return r
 return evaluate(m,c['config'],BASE/'search'/m/f'{index:02d}',SEARCH_SEED,c['id'])

def main(m):
 reg=load(BASE/'registration.json');r=reg['materials'][m]
 assert sha(HERE/'README.md')==reg['protocol_sha256']
 for n,h in load(BASE/'source.json')['solver_sha256'].items():assert sha(ROOT/n)==h
 if not r['eligible']:
  dump(BASE/'complete'/f'{m}.json',dict(material=m,eligible=False,failure=r['failure'],holdout_accessed=False));return
 for n,h in r['input_sha256'].items():assert sha(Path(r['inputs'])/n)==h
 assert sha(BASE/'development'/m/'spectra.npz')==r['development_sha256']
 try:
  with ThreadPoolExecutor(max_workers=8) as pool:
   rows=list(pool.map(lambda t:screen(m,*t),enumerate(r['candidates'])));assert len(rows)==14
   choices={metric:choose_error(rows,metric) for metric in ['all_target','Ef_pm2']}
   choice=dict(material=m,choices=choices,candidate_ids={k:None if i is None else r['candidates'][i]['id'] for k,i in choices.items()},search_receipt_sha256={str(i):sha(BASE/'search'/m/f'{i:02d}'/'receipt.json') for i in range(14)},registration_sha256=sha(BASE/'registration.json'))
   dump(BASE/'choices'/f'{m}.json',choice)
   unique=[];keys={}
   for i in choices.values():
    if i is not None:
     cfg=dict(r['candidates'][i]['config'],mlwf_seconds=3600.);k=object_sha(cfg);keys[i]=k
     if k not in [a[0] for a in unique]:unique.append((k,cfg))
   tasks=[('confirmation',k,c,s) for k,c in unique for s in SEEDS]+ [('control',a,c,s) for a,c in r['controls'].items() for s in SEEDS[:3]]
   def one(t):
    phase,key,cfg,s=t;out=BASE/phase/m/key/str(s);return phase,key,evaluate(m,cfg,out,s,key)
   endpoints=list(pool.map(one,tasks));confirm={k:[rr for phase,key,rr in endpoints if phase=='confirmation' and key==k] for k,c in unique};controls={a:[rr for phase,key,rr in endpoints if phase=='control' and key==a] for a in r['controls']}
   selected={}
   for metric,i in choices.items():
    if i is None:selected[metric]=dict(failed=True,reason='No valid candidate / no reference items');continue
    key=keys[i];rr=confirm[key];si=choose_omega(rr)
    selected[metric]=dict(candidate_index=i,candidate_id=r['candidates'][i]['id'],confirmation_key=key,seed_index=si,selected_seed=None if si is None else rr[si]['seed'],failed=si is None,receipt=None if si is None else rr[si])
   dump(BASE/'complete'/f'{m}.json',dict(material=m,eligible=True,choices=choice,search=rows,confirmations=confirm,controls=controls,selected=selected,holdout_accessed=False,choices_sha256=sha(BASE/'choices'/f'{m}.json')))
 finally:
  for s in SERVERS:
   if not s.log.closed:s.close()
if __name__=='__main__':main(sys.argv[1])
