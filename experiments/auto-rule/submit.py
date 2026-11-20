"""Run only the committed preregistration; no holdout or blind tools."""
from pathlib import Path
import subprocess,os,json
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).parent
BASE=Path(os.environ['AW_DATA'])/'auto-rule-dev-20261120'
assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()
rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();code=BASE/'code'/rev;code.mkdir(parents=True,exist_ok=False)
p=subprocess.Popen(['git','archive',rev],cwd=ROOT,stdout=subprocess.PIPE);subprocess.run(['tar','-x','-C',str(code)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
jobs=[]
for m in ['ZrS2','GaS','MoTe2','MoS2','SnSe2']:
 for mesh in [12,16]:
  name=f'{m}-{mesh}';path=BASE/(name+'.pbs')
  path.write_text(f'''#!/bin/bash
#PBS -N ar-{name}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=00:45:00
#PBS -j oe
#PBS -o {BASE}/{name}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
"$AW_PYTHON" {code}/experiments/auto-rule/run.py {m} {mesh} > {BASE}/{name}.log 2>&1
''')
  job=subprocess.check_output(['qsub',str(path)],text=True).strip();jobs.append(dict(material=m,mesh=mesh,job=job));print(name,job,flush=True)
(BASE/'submission.json').write_text(json.dumps(dict(code_commit=rev,code=str(code),jobs=jobs),indent=2)+'\n')
