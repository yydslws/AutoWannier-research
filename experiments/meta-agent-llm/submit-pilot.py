import os,subprocess,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=Path(os.environ['AW_DATA'])/'meta-agent-llm-20261119';BASE.mkdir(exist_ok=True)
rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();code=BASE/'code'/rev
if not code.exists():
 code.mkdir(parents=True);p=subprocess.Popen(['git','archive',rev],stdout=subprocess.PIPE);subprocess.run(['tar','-x','-C',str(code)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
m=sys.argv[1];extra=sys.argv[2:];name='pilot-'+m+('-'+extra[0] if extra else '')
path=BASE/(name+'.pbs')
if path.exists():
 original=name;i=1
 while path.exists():
  name=original+f'-retry{i}';path=BASE/(name+'.pbs');i+=1
path.write_text(f'''#!/bin/bash
#PBS -N aw-proxy-{m}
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
"$AW_PYTHON" experiments/meta-agent-llm/pilot.py {m} {' '.join(extra)}
''')
job=subprocess.check_output(['qsub',str(path)],text=True).strip();(BASE/(name+'.submission.json')).write_text(json.dumps(dict(job=job,code_commit=rev),indent=2)+'\n');print(job)
