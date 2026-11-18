"""Fresh end-to-end pairing certification; no archived eigenspaces are reused."""
from pathlib import Path
import json,os,sys,subprocess,shutil,hashlib,re
import h5py
ROOT=Path(__file__).resolve().parents[2]
index=int(sys.argv[1]);case=json.loads((ROOT/'experiments/fixed-baseline-certification/configs/plan.json').read_text())['cases'][index]
exact='--exact-iterations' in sys.argv
study='certification-exact' if exact else 'certification'
out=Path(os.environ['AW_RUNS'])/study/case['id'];out.mkdir(parents=True,exist_ok=True)
# No-MLWF cases already executed exactly zero optimization iterations in round one.
prior=Path(os.environ['AW_RUNS'])/'certification'/case['id']/'comparison.json'
if exact and not case['config']['use_MLWF'] and prior.exists():
 r=json.loads(prior.read_text());r.update(exact_iterations=True,iteration_target=0,source_study='certification')
 for layer in r['layers']:r['layers'][layer]['iterations']=0
 (out/'comparison.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));sys.exit(0)
pre=out/'preprocessed';pre.mkdir(exist_ok=True)
for p in (Path(os.environ['AW_DATA'])/case['pre']).iterdir():
 if p.is_file() and not (pre/p.name).exists():shutil.copy2(p,pre/p.name)
launch=out/'launch.jl';launch.write_text('using Random; Random.seed!('+str(case['seed'])+'); entry=popfirst!(ARGS); include(entry)\n')
def run(cmd,log,env):
 with log.open('w') as f:subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
for layer in ('fixed','fixed-eigpair'):
 model=out/layer;model.mkdir(exist_ok=True);source=Path(os.environ['AW_RUNS'])/study/'sources'/layer
 env=os.environ.copy();env.update(AW_ITERATIONS=str(case['iterations']),AW_SECONDS='Inf',AW_F_TOL='-Inf' if exact else str(case['f_tol']),AW_G_TOL='-Inf' if exact else '1e-5')
 for stage in ('diag_all_k','find_valid_anchors','anchor','mlwf'):
  cfg=dict(case['config'],calc_job=stage)
  if exact:cfg.update(mlwf_f_tol='-Inf',mlwf_g_tol='-Inf')
  path=model/(stage+'.json');path.write_text(json.dumps(cfg,indent=2)+'\n')
  run([env['AW_JULIA'],'--project='+str(ROOT),str(launch),str(source/'sparse_calc_scdm_frozen_band.jl'),'--config',str(path),'--deeph_dir',str(pre),'--scdm_dir',str(model)],model/(stage+'.log'),env)
 shutil.copyfile(model/'mlwf.json',model/'scdm_config.json')
 run([env['AW_JULIA'],'--project='+str(ROOT),str(ROOT/'experiments/fixed-baseline-certification/audit.jl'),str(source),str(pre),str(model),str(ROOT)],model/'audit.log',env)
 run([env['AW_PYTHON'],str(ROOT/'autowannier.py'),'evaluate','--deeph_dir',str(pre),'--scdm_dir',str(model),'--offset',str(case['offset']),'--occupied',str(case['occupied']),'--seed',str(case['seed'])],model/'evaluate.log',env)
r={'id':case['id'],'bitwise':{},'layers':{},'exact_iterations':exact,'iteration_target':case['iterations'] if case['config']['use_MLWF'] else 0}
for name in ('H_k_wann','S_k_wann','U_optimized'):
 arrays=[]
 for layer in ('fixed','fixed-eigpair'):
  with h5py.File(out/layer/(name+'.h5')) as f:arrays.append(f[name][()])
 a,b=arrays;r['bitwise'][name]=a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
for layer in ('fixed','fixed-eigpair'):
 model=out/layer
 actual=re.findall(r'Iterations:[^\d\n]*(\d+)',(model/'mlwf.log').read_text())
 actual=int(actual[-1]) if actual else 0
 if exact:assert actual==r['iteration_target'],f'{layer}: actual {actual} != target {r["iteration_target"]}'
 a=json.loads((model/'audit.json').read_text());e=json.loads((model/'evaluation.json').read_text())
 anchor_line=next(l for l in (model/'best_anchor.dat').read_text().splitlines() if l.strip() and not l.lstrip().startswith('#'))
 a.update(iterations=actual,Ef_pm2=e['Ef_pm2'],all_target=e['all_target'],recommended_anchor=[float(v) for v in anchor_line.split()[1:4]])
 r['layers'][layer]=a
r['columns_changed']=r['layers']['fixed']['columns']!=r['layers']['fixed-eigpair']['columns']
r['anchor_changed']=r['layers']['fixed']['anchor_point']!=r['layers']['fixed-eigpair']['anchor_point']
r['recommended_anchor_changed']=r['layers']['fixed']['recommended_anchor']!=r['layers']['fixed-eigpair']['recommended_anchor']
(out/'comparison.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
