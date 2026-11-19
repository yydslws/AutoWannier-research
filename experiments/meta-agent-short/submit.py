"""Submit finite paired searches from an immutable Git snapshot."""
import json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];B=Path(os.environ['AW_DATA'])/'meta-agent-short-20261119';B.mkdir(exist_ok=True)
rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();code=B/'code'/rev
if not code.exists():
 code.mkdir(parents=True);p=subprocess.Popen(['git','archive',rev],stdout=subprocess.PIPE);subprocess.run(['tar','-x','-C',str(code)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
m=sys.argv[1];seed=sys.argv[2];name=f'{m}-{seed}';path=B/(name+'.pbs')
if path.exists():raise ValueError('Refuse overwrite')
s=f'''#!/bin/bash
#PBS -N aw-meta-{m}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=02:00:00
#PBS -j oe
#PBS -o {B}/{name}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
cd {code}
exec > {B}/{name}.log 2>&1
trap 'rc=$?; echo "$rc" > {B}/{name}.exit; exit "$rc"' EXIT
"$AW_PYTHON" experiments/meta-agent-short/campaign.py {m} {seed}
'''
path.write_text(s);job=subprocess.check_output(['qsub',str(path)],text=True).strip();(B/(name+'.submission.json')).write_text(json.dumps(dict(job=job,code_commit=rev),indent=2)+'\n');print(job)
