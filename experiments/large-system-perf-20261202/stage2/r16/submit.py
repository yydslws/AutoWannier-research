from pathlib import Path
import subprocess,json,sys,os
r=Path(__file__).resolve().parent
p=r/'pbs'
p.mkdir(exist_ok=True)
base=r.parents[2]
jobs=[]
for cat,registry in [('bulk','bulk-literature-20261201/wannier-sample/registry.json'),('2D','l7-dual-36mat-20261201/materials.json')]:
    for m in json.loads((base/registry).read_text())['materials']:
        smoke=m in ('BP','W','MgCl2')
        if smoke!=(sys.argv[1]=='smoke'): continue
        name='bulk-PtS2' if cat=='bulk' and m=='PtS2' else m
        script=p/(name+'.pbs')
        script.write_text(f'''#!/bin/bash
#PBS -N r16{name}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=88gb
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -o {p}/{name}.log
set -e
source /home/dftcourse3/liwensheng/software/autowannier-research/env.sh
export PYTHONPATH={r}/code JULIA_NUM_THREADS=24 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 AW_BLAS_THREADS=1
export R11={r}/{name}
exec "$AW_PYTHON" {r}/launch.py {m} {cat}
''')
        receipt=p/(name+'.jobid')
        if receipt.exists(): jid=receipt.read_text().strip()
        else:
            dep=['-W','depend=afterany:'+jobs[-6]] if len(jobs)>=6 else []
            if not smoke and len(jobs) in (4,5):
                prior=(r/'fallback-test/jobid' if len(jobs)==4 else p/'W.jobid').read_text().strip()
                dep=['-W','depend=afterany:'+prior]
            if not dep and not smoke and os.environ.get('PBS_JOBID'):
                dep=['-W','depend=afterok:'+os.environ['PBS_JOBID']]
            jid=subprocess.check_output(['qsub',*dep,str(script)],universal_newlines=True).strip()
            receipt.write_text(jid+'\n')
        jobs.append(jid)
        print(name,jid,flush=True)
