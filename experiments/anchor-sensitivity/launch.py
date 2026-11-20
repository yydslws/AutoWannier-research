import json,subprocess
from pathlib import Path
import os
D=Path(os.environ.get("AW_ANCHOR_WORKDIR","/home/public/dftcourse3/liwensheng/autowannier-data/anchor-sensitivity-dev-20261120"))
reg=json.loads((D/'registration.json').read_text());ranking=json.loads((D/'ranking.json').read_text())
assert len(ranking)==256
jobs={}
for rank in reg['ranking_selection']:
 r=ranking[rank-1];name=f'ZrS2-B16-rank{rank:03d}'
 cfg=dict(reg['materials']['ZrS2']['grids']['16']['B'],scdm_anchor_fixed_index=r['anchor_index'])
 jobs[name]=dict(material='ZrS2',mesh=16,config=cfg,rank=rank,criterion=r['min_eigenvalue'],anchor_index_1based=r['anchor_index'],actual_anchor_k=r['k'],expected_columns=r['columns'])
reg['jobs']=jobs
(D/'registration.json').write_text(json.dumps(reg,indent=2)+'\n')
ids={}
for i,name in enumerate(jobs):
 pbs=f'''#!/bin/bash
#PBS -N as-{i}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=00:40:00
#PBS -j oe
#PBS -o {D}/{name}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
"$AW_PYTHON" {D}/run.py {name} > {D}/{name}.log 2>&1
'''
 (D/f'{name}.pbs').write_text(pbs)
 ids[name]=subprocess.check_output(['qsub',str(D/f'{name}.pbs')],text=True).strip()
(D/'submission.json').write_text(json.dumps(ids,indent=2)+'\n')
print(json.dumps(ids,indent=2))
