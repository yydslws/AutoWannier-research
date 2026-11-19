from common import *
import subprocess
assert not subprocess.check_output(['git','status','--porcelain'],text=True).strip()
rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();code=BASE/'code'/rev
if not code.exists():
 code.mkdir(parents=True);p=subprocess.Popen(['git','archive',rev],stdout=subprocess.PIPE);subprocess.run(['tar','-x','-C',str(code)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
for m in ['ZrS2','GaS']:
 for seed in SEARCH:
  assert (BASE/'runs'/m/str(seed)/'E/resume-checkpoint.json').exists()
  name=f'resume-{m}-{seed}';path=BASE/(name+'.pbs');assert not path.exists()
  path.write_text(f'''#!/bin/bash
#PBS -N aw-resume-{m}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=02:00:00
#PBS -j oe
#PBS -o {BASE}/{name}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
cd {code}
exec > {BASE}/{name}.log 2>&1
trap 'rc=$?; echo "$rc" > {BASE}/{name}.exit; exit "$rc"' EXIT
"$AW_PYTHON" experiments/meta-agent-long/campaign.py {m} {seed} --resume
''')
  job=subprocess.check_output(['qsub',str(path)],text=True).strip();dump(BASE/(name+'.submission.json'),dict(job=job,code_commit=rev));print(name,job)
