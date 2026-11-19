"""Bounded PBS submissions using immutable committed source snapshots."""
from common import *
import subprocess
mode=sys.argv[1];m=sys.argv[2];assert mode in ['fixed','search','reference','score'];assert m in ['ZrS2','GaS','both']
assert not subprocess.check_output(['git','status','--porcelain'],text=True).strip(),'Commit source before submitting'
rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();code=BASE/'code'/rev
if not code.exists():
 code.mkdir(parents=True);p=subprocess.Popen(['git','archive',rev],stdout=subprocess.PIPE);subprocess.run(['tar','-x','-C',str(code)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
seed=sys.argv[3] if mode=='search' else '';name=f'{mode}-{m}'+('-'+seed if seed else '');path=BASE/(name+'.pbs');
if path.exists():
 assert not (BASE/(name+'.submission.json')).exists(), 'Already submitted'
 path.rename(BASE/(name+'.rejected-resource.pbs'))
script={'fixed':'fixed.py','search':'campaign.py','reference':'reference.py','score':'finalize.py'}[mode]
if mode=='search':
 reg=json.loads((HERE/'configs/registration.json').read_text());assert reg['summary_sha256']==sha(HERE/'SUMMARY.md')
 assert (BASE.parent/'fixed-recipe-20261119/summary.json').exists()
args=f'{m} {seed}' if mode!='score' else 'all'
wall='05:00:00' if mode=='search' else '00:40:00'
path.write_text(f'''#!/bin/bash
#PBS -N aw-long-{m}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime={wall}
#PBS -j oe
#PBS -o {BASE}/{name}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
cd {code}
exec > {BASE}/{name}.log 2>&1
trap 'rc=$?; echo "$rc" > {BASE}/{name}.exit; exit "$rc"' EXIT
"$AW_PYTHON" experiments/meta-agent-long/{script} {args}
''')
job=subprocess.check_output(['qsub',str(path)],text=True).strip();dump(BASE/(name+'.submission.json'),dict(job=job,code_commit=rev));print(job)
