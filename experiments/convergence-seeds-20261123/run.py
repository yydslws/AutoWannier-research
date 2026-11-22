from common import *
from concurrent.futures import ThreadPoolExecutor

def one(m,arm,seed):
 reg=load(HERE/'registration.json');r=reg['materials'][m];cfg=dict(r['config'],mlwf_initial_global_seed=seed)
 cfg.update(mlwf_backend='wannierjl' if arm=='lbfgs600' else 'native',mlwf_seconds=3600. if arm=='native3600' else 600.)
 if arm=='lbfgs600':cfg.update(mlwf_wannier_seconds=600.,mlwf_wannier_iterations=10000000)
 out=BASE/'runs'/m/arm/str(seed);out.mkdir(parents=True,exist_ok=False);dump(out/'config.json',cfg)
 row=dict(material=m,arm=arm,seed=seed,config_sha256=config_sha(cfg),failed=True,converged=False)
 start=time.monotonic();proc=None
 try:
  with (out/'solver.log').open('w') as err:
   proc=subprocess.Popen([os.environ['AW_JULIA'],'--project='+str(ROOT),str(HERE/'server.jl'),str(HERE/'registration.json'),m],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1)
   def receive(timeout):
    if not select.select([proc.stdout],[],[],timeout)[0]:raise TimeoutError('solver response deadline')
    line=proc.stdout.readline()
    if not line:raise RuntimeError('solver exited '+str(proc.poll()))
    return json.loads(line)
   ready=receive(1200);assert ready['ready'];row['prepare_seconds']=time.monotonic()-start
   ts=time.monotonic();proc.stdin.write(json.dumps(dict(config=cfg,out=str(out/'model')))+'\n');proc.stdin.flush()
   answer=receive(cfg['mlwf_seconds']+1200);row['request_wall_seconds']=time.monotonic()-ts
   if not answer['success']:raise RuntimeError(answer['error'])
   report=answer['report']
   for name in ['orthonormality_error','final_frozen_projector_error','subspace_change_after_MLWF']:
    assert np.isfinite(report[name]) and 0<=report[name]<1e-8,(name,report[name])
   assert report['spread_form']=='log' and report['mlwf_backend']==cfg['mlwf_backend']
   with np.load(BASE/'development'/m/'spectra.npz') as d:q,ref=d['k'],d['reference']
   pred=Model(out/'model',mesh=16).bands(q)[:,:cfg['common_target_count']]
   row.update(failed=False,converged=report['MLWF_converged'],Omega_log=report['Omega'],gradient=report['MLWF_projected_gradient_inf'],mlwf_seconds=report['MLWF_seconds'],iterations=report['MLWF_iterations_actual'],stop=report['MLWF_stop_reason'],metrics=metrics(ref,pred,cfg['fermi_level']),backend_attempts=report['backend_attempts'],constraints={n:report[n] for n in ['orthonormality_error','final_frozen_projector_error','subspace_change_after_MLWF']},endpoint_sha256={n:sha(out/'model'/n) for n in ['disentangle-report.json','H_k_wann.h5','U_optimized.h5']})
 except Exception as e:row['error']=str(e)
 finally:
  if proc and proc.poll() is None:
   proc.terminate()
   try:proc.wait(timeout=10)
   except subprocess.TimeoutExpired:proc.kill();proc.wait()
 row['total_seconds']=time.monotonic()-start;dump(out/'receipt.json',row);print(m,arm,seed,'failed' if row['failed'] else row['metrics']['all_target']['RMS_meV'],flush=True)
 return row

def main(m):
 reg=load(HERE/'registration.json');r=reg['materials'][m]
 for p,h in r['input_sha256'].items():assert sha(Path(r['inputs'])/p)==h
 assert sha(BASE/'development'/m/'spectra.npz')==r['development_sha256']
 for p,h in reg['solver_sha256'].items():assert sha(ROOT/p)==h
 if m=='hBN':subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),str(HERE/'diagnose.jl'),str(HERE/'registration.json'),str(BASE/'GaSe-diagnosis.json')],check=True)
 jobs=[(a,s) for a in ['native3600','lbfgs600'] for s in SEEDS[:3]]+ [('native600',s) for s in SEEDS]
 with ThreadPoolExecutor(max_workers=6) as pool:rows=list(pool.map(lambda t:one(m,*t),jobs))
 dump(BASE/'complete'/f'{m}.json',dict(material=m,rows=rows,holdout_accessed=False))
if __name__=='__main__':main(sys.argv[1])
