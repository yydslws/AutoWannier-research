from common import *
import subprocess
rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();code=BASE/'code'/rev
assert code.exists()
path=BASE/'recovered-completion.pbs';assert not path.exists()
jobs=[json.loads((BASE/f'resume-{m}-{s}.submission.json').read_text())['job'] for m in ['ZrS2','GaS'] for s in SEARCH]
path.write_text(f'''#!/bin/bash
#PBS -N aw-recover-score
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=00:40:00
#PBS -j oe
#PBS -o {BASE}/recovered-completion-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
cd {code}
exec > {BASE}/recovered-completion.log 2>&1
trap 'rc=$?; echo "$rc" > {BASE}/recovered-completion.exit; exit "$rc"' EXIT
"$AW_PYTHON" - <<'CHECK'
from pathlib import Path
b=Path('{BASE}')
for m in ['ZrS2','GaS']:
 assert (b/f'reference-{{m}}.exit').read_text().strip()=='0'
 for s in [2026111901,2026111902,2026111903]:assert (b/f'resume-{{m}}-{{s}}.exit').read_text().strip()=='0'
CHECK
"$AW_PYTHON" experiments/meta-agent-long/finalize.py all
"$AW_PYTHON" experiments/meta-agent-long/report.py
cp experiments/meta-agent-long/RESULTS.md {BASE}/RESULTS.md
cp experiments/meta-agent-long/results-summary.json {BASE}/results-summary.json
"$AW_PYTHON" -c 'import pathlib;pathlib.Path("{BASE}/api-queue/shutdown.json").write_text("{{}}")'
''')
job=subprocess.check_output(['qsub','-W','depend=afterok:'+':'.join(jobs),str(path)],text=True).strip();dump(BASE/'recovered-completion.submission.json',dict(job=job,code_commit=rev,dependencies=jobs));print(job)
