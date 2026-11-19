"""Submit the independent verifier/scorer after all six searches finish."""
from common import *
import subprocess
for m in ['ZrS2','GaS']:
 for seed in SEARCH:
  assert (BASE/f'{m}-{seed}.exit').read_text().strip()=='0'
  assert (BASE/'runs'/m/str(seed)/'complete.json').exists()
  for a in ARMS:
   r=json.loads((BASE/'runs'/m/str(seed)/a/'complete.json').read_text());assert not r['budget_exceeded'] and len(r['repeats'])==3
rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();code=BASE/'code'/rev;assert code.exists()
path=BASE/'score.pbs';assert not path.exists()
path.write_text(f'''#!/bin/bash
#PBS -N aw-llm-score
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=00:30:00
#PBS -j oe
#PBS -o {BASE}/score-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
cd {code}
exec > {BASE}/score.log 2>&1
trap 'rc=$?; echo "$rc" > {BASE}/score.exit; exit "$rc"' EXIT
"$AW_PYTHON" experiments/meta-agent-llm/finalize.py freeze
"$AW_PYTHON" experiments/meta-agent-llm/finalize.py evaluate
''')
job=subprocess.check_output(['qsub',str(path)],text=True).strip();dump(BASE/'score.submission.json',dict(job=job,code_commit=rev));print(job)
