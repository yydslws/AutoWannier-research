from pathlib import Path
import json,subprocess
D=Path(__file__).resolve().parent;reg=json.loads((D/'registration.json').read_text());groups={}
for key,j in reg['jobs'].items():groups.setdefault(j['group'],[]).append(key)
ids=json.loads((D/"submission.json").read_text()) if (D/"submission.json").exists() else {}
for i,(group,keys) in enumerate(sorted(groups.items(),key=lambda kv:(not kv[0].startswith('long'),kv[0]))):
 if group in ids:continue
 root=reg['original_solver'];budget=2700
 commands=[]
 for key in keys:
  log=key.replace('/','-');commands.append(f'timeout {budget} "$AW_JULIA" --project={root} {D}/solve.jl {key} > {D}/{log}.log 2>&1 &\npids+=("$!")')
 p=D/f'{group}.pbs';p.write_text(f'''#!/bin/bash
#PBS -N sf-{i}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime={'01:20:00' if group.startswith('long') else '00:50:00'}
#PBS -j oe
#PBS -o {D}/{group}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
pids=()
'''+ '\n'.join(commands)+'\nstatus=0\nfor pid in "${pids[@]}"; do wait "$pid" || status=1; done\nexit "$status"\n')
 ids[group]=subprocess.check_output(['qsub',str(p)],text=True).strip()
(D/'submission.json').write_text(json.dumps(ids,indent=2)+'\n');print(json.dumps(ids,indent=2))
