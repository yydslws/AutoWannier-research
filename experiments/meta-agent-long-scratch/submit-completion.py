"""Queue one bounded verifier/scorer after all six searches and references succeed."""
from common import *
import subprocess
assert not subprocess.check_output(['git','status','--porcelain'],text=True).strip()
name='completion';receipt=BASE/(name+'.submission.json');assert not receipt.exists(),'Completion already queued'
jobs=[]
for m in ['ZrS2','GaS']:
 for mode,seed in [('reference',None),*[('search',s) for s in SEARCH]]:
  label=f'{mode}-{m}'+('' if seed is None else f'-{seed}');r=json.loads((BASE/(label+'.submission.json')).read_text());jobs.append(r['job'])
rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();code=BASE/'code'/rev
if not code.exists():
 code.mkdir(parents=True);p=subprocess.Popen(['git','archive',rev],stdout=subprocess.PIPE);subprocess.run(['tar','-x','-C',str(code)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
path=BASE/'completion.pbs';assert not path.exists()
path.write_text(f'''#!/bin/bash
#PBS -N aw-long-complete
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=00:40:00
#PBS -j oe
#PBS -o {BASE}/completion-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
cd {code}
exec > {BASE}/completion.log 2>&1
trap 'rc=$?; echo "$rc" > {BASE}/completion.exit; exit "$rc"' EXIT
"$AW_PYTHON" experiments/meta-agent-long-scratch/audit-requests.py
"$AW_PYTHON" experiments/meta-agent-long-scratch/finalize.py all
"$AW_PYTHON" experiments/meta-agent-long-scratch/report.py
cp experiments/meta-agent-long-scratch/RESULTS.md {BASE}/RESULTS.md
cp experiments/meta-agent-long-scratch/results-summary.json {BASE}/results-summary.json
"$AW_PYTHON" -c 'import json,pathlib; p=pathlib.Path("{BASE}/api-queue/shutdown.json"); p.write_text(json.dumps({{"reason":"All searches frozen and scored"}})+"\\n")'
''')
job=subprocess.check_output(['qsub','-W','depend=afterok:'+':'.join(jobs),str(path)],text=True).strip();dump(receipt,dict(job=job,dependencies=jobs,code_commit=rev));print(job)
