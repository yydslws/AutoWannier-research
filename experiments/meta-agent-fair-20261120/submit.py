"""Immutable precommitted source, 12 searches on six nodes + two reference nodes."""
from common import *

assert not subprocess.check_output(['git','status','--porcelain'],text=True).strip()
reg=json.loads((HERE/'configs/registration.json').read_text())
assert reg['summary_sha256']==sha(HERE/'SUMMARY.md')
assert reg['prompt_sha256']==sha(HERE/'prompt.txt')
for name,h in reg['files'].items():assert sha(HERE/'configs'/name)==h
rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
code=BASE/'code'/rev
code.mkdir(parents=True,exist_ok=False)
p=subprocess.Popen(['git','archive',rev],stdout=subprocess.PIPE)
subprocess.run(['tar','-x','-C',str(code)],stdin=p.stdout,check=True)
p.stdout.close();assert p.wait()==0

def submit(name,body,wall,dependencies=None):
    path=BASE/(name+'.pbs');assert not path.exists()
    path.write_text(f'''#!/bin/bash
#PBS -N aw-fair-{name}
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
{body}
''')
    cmd=['qsub']
    if dependencies:cmd+=['-W','depend=afterany:'+':'.join(dependencies)]
    job=subprocess.check_output(cmd+[str(path)],text=True).strip()
    dump(BASE/(name+'.submission.json'),dict(job=job,dependencies=dependencies,code_commit=rev))
    print(name,job,flush=True);return job

python='"$AW_PYTHON" experiments/meta-agent-fair-20261120/'
prep=submit('prepare',python+'prepare.py','00:40:00')
jobs=[]
for m in ['ZrS2','GaS']:
    for seed in SEARCH:
        # Each arm owns a separate output directory. Both arms and their three
        # initializations run concurrently. No API or trajectory is shared.
        body=f'''{python}campaign.py {m} {seed} --only-B > {BASE}/{m}-{seed}-B.log 2>&1 &
b_pid=$!
{python}campaign.py {m} {seed} --only-E > {BASE}/{m}-{seed}-E.log 2>&1 &
e_pid=$!
rc=0
wait "$b_pid" || rc=1
wait "$e_pid" || rc=1
exit "$rc"'''
        jobs.append(submit(f'{m}-{seed}',body,'04:30:00',[prep]))
    jobs.append(submit('reference-'+m,python+'reference.py '+m,'00:40:00',[prep]))
completion=f'''{python}verify-complete.py
{python}audit-requests.py
{python}finalize.py all
{python}report.py
cp experiments/meta-agent-fair-20261120/RESULTS.md {BASE}/RESULTS.md
cp experiments/meta-agent-fair-20261120/results-summary.json {BASE}/results-summary.json
"$AW_PYTHON" -c 'import json,pathlib; pathlib.Path("{BASE}/api-queue/shutdown.json").write_text(json.dumps({{"reason":"All registered searches frozen and scored"}})+"\\n")' '''
submit('completion',completion,'00:40:00',jobs)
with (BASE/'api-queue-launch.log').open('ab') as log:
    p=subprocess.Popen([sys.executable,str(code/'experiments/meta-agent-fair-20261120/start-broker.py')],
        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    assert p.wait(timeout=30)==0
