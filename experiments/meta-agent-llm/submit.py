"""Submit one paired formal search from a committed immutable snapshot."""
from common import *
import subprocess
m=sys.argv[1];seed=int(sys.argv[2]);assert m in ['ZrS2','GaS'] and seed in SEARCH
protocol=json.loads((HERE/'configs/protocol.json').read_text())
for material in ['ZrS2','GaS']:
 report=json.loads((BASE/'pilot'/material/f"correlation-{protocol['short_steps']}.json").read_text());assert report['passed'] and len(report['rows'])==13
reg=json.loads((HERE/'configs/registration.json').read_text());assert reg['summary_sha256']==sha(HERE/'SUMMARY.md') and reg['prompt_sha256']==sha(HERE/'prompt.txt')
assert not subprocess.check_output(['git','status','--porcelain'],text=True).strip(),'Commit protocol/code first'
rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();code=BASE/'code'/rev
if not code.exists():
 code.mkdir(parents=True);p=subprocess.Popen(['git','archive',rev],stdout=subprocess.PIPE);subprocess.run(['tar','-x','-C',str(code)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
name=f'{m}-{seed}';path=BASE/(name+'.pbs');assert not path.exists()
# Compute jobs use the login-host broker; no credential config/key is copied.
path.write_text(f'''#!/bin/bash
#PBS -N aw-llm-{m}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=04:00:00
#PBS -j oe
#PBS -o {BASE}/{name}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
cd {code}
exec > {BASE}/{name}.log 2>&1
trap 'rc=$?; echo "$rc" > {BASE}/{name}.exit; exit "$rc"' EXIT
"$AW_PYTHON" experiments/meta-agent-llm/campaign.py {m} {seed}
''')
job=subprocess.check_output(['qsub',str(path)],text=True).strip();dump(BASE/(name+'.submission.json'),dict(job=job,code_commit=rev));print(job)
