"""End-to-end bitwise regression on original SOC14 config and actual outputs.
Requires completed SOC14 original/fixed 16x16 diagonalization/anchor groups, uses copies only.
"""
from pathlib import Path
import sys,json,subprocess,os,shutil,hashlib,time
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'baselines'))
from materialize import materialize
C=Path(sys.argv[1]);plan=json.loads((C/'plan.json').read_text());dest=C/'regression'/os.environ['SLURM_JOB_ID'];dest.mkdir(parents=True,exist_ok=False);ts=time.monotonic();results=[]
# Output directories of the 2026-11 SOC14 runs still use the old labels B0/B1.
OUTPUT_PREFIX={'original':'B0','fixed':'B1'}
julia=os.environ.get('AW_JULIA','julia')  # Julia executable; set AW_JULIA on the cluster
def arrays(path):
 r={}
 for name,key in [('H_k_wann.h5','H_k_wann'),('S_k_wann.h5','S_k_wann'),('U_optimized.h5','U_optimized')]:
  with h5py.File(path/name) as f:r[name]=f[key][:]
 return r
for layer in ['original','fixed']:
 raw=materialize(layer,dest/(layer+'-raw-source'));patched=materialize(layer,dest/(layer+'-harness-source'),True)
 run=OUTPUT_PREFIX[layer];production=next((C/'outputs'/f'{run}-16').glob('*'))/f'{run}-16-gamma-scdm'
 assert (production/'solve.json').exists(),f'prerequisite missing: {production}'
 # Original config from pinned main, unchanged, with production grid and use_MLWF=true.
 cfg=json.loads(subprocess.check_output(['git','-C',str(ROOT),'show','1278e092:tests/MoTe2_soc/scdm/scdm_config.json'],text=True));cfgpath=dest/(layer+'-original-config.json');cfgpath.write_text(json.dumps(cfg,indent=2)+'\n')
 variants=[('raw',raw),('harness',patched)]
 if layer=='fixed':variants.append(('structured-off',ROOT))
 outputs={}
 for variant,source in variants:
  out=dest/(layer+'-'+variant);out.mkdir()
  for name in ['all_k_egval_egvec.jld','chosen_orbitals.dat']:shutil.copy2(production/name,out/name)
  batch=next(b for b in plan['batches'] if b['id']==layer+'-16')
  launch=out/'launch.jl';launch.write_text('using Random; Random.seed!(20261111); include(ARGS[1])\n')
  # include path is removed from ARGS before the unchanged CLI parses it.
  launch.write_text('using Random; Random.seed!(20261111); entry=popfirst!(ARGS); include(entry)\n')
  cmd=[julia,'--project='+str(ROOT),str(launch),str(source/'sparse_calc_scdm_frozen_band.jl'),'--config',str(cfgpath),'--deeph_dir',batch['pre'],'--scdm_dir',str(out)]
  env=os.environ.copy()
  for key in ['AW_ITERATIONS','AW_SECONDS','AW_G_TOL','AW_F_TOL']:env.pop(key,None)
  with (out/'run.log').open('w') as f:r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,timeout=max(1,3250-(time.monotonic()-ts)))
  if r.returncode:raise RuntimeError(f'{layer}/{variant} exit={r.returncode}: {out}/run.log')
  outputs[variant]=arrays(out)
 baseline=outputs['raw']
 for variant in outputs:
  for name,value in baseline.items():
   other=outputs[variant][name];passed=value.shape==other.shape and value.dtype==other.dtype and value.tobytes()==other.tobytes()
   results.append(dict(layer=layer,variant=variant,file=name,passed=passed,array_sha256=hashlib.sha256(other.tobytes()).hexdigest(),reference_sha256=hashlib.sha256(value.tobytes()).hexdigest()))
 (dest/'results.json').write_text(json.dumps(dict(checks=results,all_passed=all(r['passed'] for r in results),elapsed_seconds=time.monotonic()-ts),indent=2)+'\n')
 assert all(r['passed'] for r in results)
print(json.dumps(dict(all_passed=True,checks=len(results),output=str(dest))))
