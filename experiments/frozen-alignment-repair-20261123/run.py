from common import *
from concurrent.futures import ThreadPoolExecutor
import h5py
SWITCH='scdm_frozen_allow_rank_deficient_alignment'
class Server:
 def __init__(self,m,log):
  self.log=Path(log).open('w');self.p=subprocess.Popen([os.environ['AW_JULIA'],'--project='+str(ROOT),str(HERE/'server.jl'),str(HERE/'registration.json'),m],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1)
  try:assert self.receive(1200)['ready']
  except Exception:self.close();raise
 def receive(self,timeout):
  if not select.select([self.p.stdout],[],[],timeout)[0]:raise TimeoutError('solver timeout')
  line=self.p.stdout.readline()
  if not line:raise RuntimeError('solver exited '+str(self.p.poll()))
  return json.loads(line)
 def invoke(self,cfg,out,construction=False):
  self.p.stdin.write(json.dumps(dict(config=cfg,out=str(out),construction_audit=construction))+'\n');self.p.stdin.flush()
  return self.receive(max(1200,cfg.get('mlwf_seconds',600)+900))
 def close(self):
  if self.p.poll() is None:
   self.p.terminate()
   try:self.p.wait(timeout=10)
   except subprocess.TimeoutExpired:self.p.kill();self.p.wait()
  self.log.close()
def evaluate(m,cfg,out,server):
 out=Path(out);out.mkdir(parents=True,exist_ok=False);dump(out/'config.json',cfg);start=time.monotonic();row=dict(failed=True,config_sha256=config_sha(cfg),converged=False)
 try:
  answer=server.invoke(cfg,out/'model')
  if not answer['success']:raise RuntimeError(answer['error'])
  r=answer['report'];names=['orthonormality_error','final_frozen_projector_error','subspace_change_after_MLWF']
  assert all(np.isfinite(r[n]) and 0<=r[n]<1e-8 for n in names)
  with np.load(BASE/'development'/m/'spectra.npz') as d:q,ref=d['k'],d['reference']
  pred=Model(out/'model',mesh=16).bands(q)[:,:cfg['common_target_count']]
  row.update(failed=False,constructed=True,converged=r['MLWF_converged'],Omega_log=r['Omega'],gradient=r['MLWF_projected_gradient_inf'],iterations=r['MLWF_iterations_actual'],stop=r['MLWF_stop_reason'],mlwf_seconds=r['MLWF_seconds'],metrics=metrics(ref,pred,cfg['fermi_level']),constraints={n:r[n] for n in names},completion_k_indices=[i+1 for i,a in enumerate(r['scdm']['frozen']) if a.get('alignment_unitary_completion_used',False)],endpoint_sha256={n:sha(out/'model'/n) for n in ['disentangle-report.json','U_optimized.h5','H_k_wann.h5','W_AO.h5']})
 except Exception as e:row['error']=str(e)
 row['total_seconds']=time.monotonic()-start;dump(out/'receipt.json',row);return row

def pair(m,seed,variant=None):
 reg=load(HERE/'registration.json');r=reg['materials'][m];cfg=dict(r['config'],mlwf_initial_global_seed=seed)
 if variant:cfg=dict(reg['GaSe'][variant+'_config'],mlwf_initial_global_seed=seed)
 out=BASE/'runs'/m/(variant or 'paired')/str(seed);out.mkdir(parents=True,exist_ok=False);s=None;result=dict(material=m,seed=seed,variant=variant,failed=True)
 try:
  s=Server(m,out/'solver.log');construction=s.invoke(cfg,out/'unused',True);dump(out/'construction.json',construction);assert construction['success'],construction
  result['construction']=construction
  if m=='GaSe':
   assert not construction['off_constructed'] and 'alignment is rank deficient' in construction['off_error'];assert construction['completion_k_indices']
   on=evaluate(m,dict(cfg,**{SWITCH:True}),out/'on',s);result.update(failed=on['failed'],on=on)
  else:
   assert construction['off_constructed'] and construction['bitwise_equal'] and not construction['completion_k_indices']
   off=evaluate(m,dict(cfg,**{SWITCH:False}),out/'off',s);assert not off['failed'],off
   oncfg=dict(cfg,**{SWITCH:True},mlwf_iterations=off['iterations'],mlwf_seconds=1800.)
   on=evaluate(m,oncfg,out/'on',s);assert not on['failed'],on
   equality={}
   for name,key in [('U_optimized.h5','U_optimized'),('H_k_wann.h5','H_k_wann'),('W_AO.h5','W_AO')]:
    with h5py.File(out/'off/model'/name) as f,h5py.File(out/'on/model'/name) as g:
     a,b=f[key][()],g[key][()];equality[name]=dict(bitwise_equal=bool(np.array_equal(a,b)),max_abs_difference=float(np.max(np.abs(a-b))))
   scalar={k:off[k]==on[k] for k in ['Omega_log','gradient','iterations','converged','metrics','constraints']}
   identical=all(v['bitwise_equal'] for v in equality.values()) and all(scalar.values())
   result.update(failed=not identical,off=off,on=on,endpoint_comparison=equality,scalar_comparison=scalar,unchanged=identical)
 except Exception as e:result['error']=str(e)
 finally:
  if s:s.close()
 dump(out/'pair.json',result);print(m,variant,seed,'FAIL' if result['failed'] else 'OK',flush=True);return result

def main(m):
 reg=load(HERE/'registration.json');r=reg['materials'][m]
 for n,h in reg['solver_sha256'].items():assert sha(ROOT/n)==h
 for n,h in r['input_sha256'].items():assert sha(Path(r['inputs'])/n)==h
 assert sha(BASE/'development'/m/'spectra.npz')==r['development_sha256']
 jobs=[(s,v) for v in ['original','lower_changed'] for s in r['seeds']] if m=='GaSe' else [(s,None) for s in r['seeds']]
 with ThreadPoolExecutor(max_workers=3) as p:rows=list(p.map(lambda t:pair(m,*t),jobs))
 dump(BASE/'complete'/f'{m}.json',dict(material=m,rows=rows,holdout_accessed=False))
if __name__=='__main__':main(sys.argv[1])
