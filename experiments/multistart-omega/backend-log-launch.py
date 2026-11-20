from pathlib import Path
import json,hashlib,subprocess
D=Path(__file__).resolve().parent;S=D.parent/'multistart-omega-dev-20261120';N=D.parent/'scdm-near-gauge-dev-20261120'
for m in ['ZrS2','GaS']:
 r=json.loads((D/f'{m}-log-preflight.json').read_text());assert abs(r['objective_replacement_residual'])<1e-8;assert min(x['absolute_error'] for x in r['finite_differences'])<1e-7
files=[p for p in S.glob('runs/*/*/*') if p.name in ['U_optimized.h5','W_AO.h5','H_k_wann.h5','receipt.json','config.json','disentangle-report.json']]
files += [p for p in N.glob('runs/*/direct/*') if p.name in ['U_optimized.h5','report.json','config.json','initial-gauge.h5']]
files += [S/'code'/f for f in ['maximally_localized.jl','mlwf_backend.jl','spread_functional.jl','scdm_entanglement.jl','jobs/job_scdm_entanglement.jl']]
(D/'source-manifest.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
jobs={}
for arm in ['wannierjl','log']:
 for m in ['ZrS2','GaS']:
  commands=[]
  for mode,seed in [('direct',0)]+[('global',s) for s in range(2026112001,2026112007)]:
   name=f'{arm}-{m}-{mode}-{seed}';commands.append(f'timeout 2700 "$AW_JULIA" --project={S}/code {D}/solve.jl {m} {mode} {seed} {arm} > {D}/{name}.log 2>&1 &\npids+=("$!")')
  p=D/f'{arm}-{m}.pbs';p.write_text(f'''#!/bin/bash
#PBS -N bl-{arm}-{m}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=00:55:00
#PBS -j oe
#PBS -o {D}/{arm}-{m}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
pids=()
'''+ '\n'.join(commands)+'\nstatus=0\nfor pid in "${pids[@]}"; do wait "$pid" || status=1; done\nexit "$status"\n')
  jobs[f'{arm}-{m}']=subprocess.check_output(['qsub',str(p)],text=True).strip()
(D/'submission.json').write_text(json.dumps(jobs,indent=2)+'\n');print(jobs)
