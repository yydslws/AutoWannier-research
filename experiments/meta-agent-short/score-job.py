"""Submit final freeze/evaluation only after all six verified jobs completed."""
import json,os,subprocess
from pathlib import Path
B=Path(os.environ['AW_DATA'])/'meta-agent-short-20261119'
for m in ['ZrS2','GaS']:
 for seed in [2026111901,2026111902,2026111903]:
  assert (B/f'{m}-{seed}.exit').read_text().strip()=='0'
  for arm in ('A','A+','B','C','D'):
   r=json.loads((B/'runs'/m/str(seed)/arm/'complete.json').read_text());assert not r['budget_exceeded'];assert len(r['repeats'])==3
rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();code=B/'code'/rev
if not code.exists():
 code.mkdir(parents=True);p=subprocess.Popen(['git','archive',rev],stdout=subprocess.PIPE);subprocess.run(['tar','-x','-C',str(code)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
path=B/'score.pbs';assert not path.exists()
path.write_text(f'''#!/bin/bash
#PBS -N aw-meta-score
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=00:30:00
#PBS -j oe
#PBS -o {B}/score-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
cd {code}
exec > {B}/score.log 2>&1
trap 'rc=$?; echo "$rc" > {B}/score.exit; exit "$rc"' EXIT
"$AW_PYTHON" experiments/meta-agent-short/verify.py
"$AW_PYTHON" experiments/meta-agent-short/finalize.py freeze
"$AW_PYTHON" experiments/meta-agent-short/finalize.py evaluate
''')
job=subprocess.check_output(['qsub',str(path)],text=True).strip();(B/'score.submission.json').write_text(json.dumps(dict(job=job,code_commit=rev),indent=2)+'\n');print(job)
