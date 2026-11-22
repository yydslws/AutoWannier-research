"""Stage immutable committed code, then explicitly launch each scientific phase."""
from common import *

def stage():
 assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()
 reg=load(HERE/'registration.json')
 assert sha(HERE/'README.md')==reg['protocol_sha256'] and sha(HERE/'prompt.txt')==reg['prompt_sha256']
 for m in MATERIALS:verify_inputs(m)
 rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
 dest=BASE/'code'/rev;dest.mkdir(parents=True,exist_ok=False)
 p=subprocess.Popen(['git','archive',rev],cwd=ROOT,stdout=subprocess.PIPE)
 subprocess.run(['tar','-x','-C',str(dest)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
 dump(BASE/'source.json',dict(commit=rev,root=str(dest),registration_sha256=sha(HERE/'registration.json'),framework='meta-agent-fair-20261120'))

def queue(name,body,wall='08:00:00',dependencies=None):
 source=load(BASE/'source.json');code=source['root'];p=BASE/(name+'.pbs');assert not p.exists()
 text=f'''#!/bin/bash
#PBS -N five-{name}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime={wall}
#PBS -j oe
#PBS -o {BASE}/{name}-pbs.log
set -euo pipefail
source {BASE.parent.parent}/software/autowannier-research/env.sh
cd {code}
exec > {BASE}/{name}.log 2>&1
trap 'rc=$?; echo "$rc" > {BASE}/{name}.exit; exit "$rc"' EXIT
{body}
'''
 p.write_text(text);cmd=['qsub']
 if dependencies:cmd+=['-W','depend=afterany:'+':'.join(dependencies)]
 job=subprocess.check_output(cmd+[str(p)],text=True).strip()
 dump(BASE/(name+'.submission.json'),dict(job_id=job,source_commit=source['commit'],dependencies=dependencies))
 print(name,job,flush=True);return job

def baselines():
 stage()
 for m in MATERIALS:queue('baseline-'+m,f'"$AW_PYTHON" experiments/meta-agent-five-20261122/campaign.py baselines {m}','01:00:00')

def searches():
 for m in MATERIALS:assert (BASE/'baselines'/m/'complete.json').exists()
 assert not (BASE/'search-started.json').exists()
 broker=Path(load(BASE/'source.json')['root'])/'experiments/meta-agent-five-20261122/llm_broker.py'
 (BASE/'api-queue').mkdir(exist_ok=True)
 with (BASE/'api-queue/broker.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,str(broker)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 dump(BASE/'api-queue/launch.json',dict(pid=p.pid,start=time.time()))
 for _ in range(100):
  if (BASE/'api-queue/heartbeat.json').exists():break
  if p.poll() is not None:raise RuntimeError('Broker failed to start')
  time.sleep(.1)
 assert (BASE/'api-queue/heartbeat.json').exists()
 jobs=[]
 for m in MATERIALS:
  script='"$AW_PYTHON" experiments/meta-agent-five-20261122/campaign.py'
  body=f'''{script} search {m} E > {BASE}/{m}-E.log 2>&1 &
e_pid=$!
{script} search {m} R > {BASE}/{m}-R.log 2>&1 &
r_pid=$!
status=0
wait "$e_pid" || status=1
wait "$r_pid" || status=1
exit "$status"'''
  jobs.append(queue('search-'+m,body))
 dump(BASE/'search-started.json',dict(jobs=jobs,baselines_reported=True))

def confirmations():
 source=Path(load(BASE/'source.json')['root'])
 script=source/'experiments/meta-agent-five-20261122/campaign.py'
 subprocess.run([sys.executable,str(script),'freeze'],check=True)
 dump(BASE/'api-queue/shutdown.json',dict(reason='All search choices frozen; no more paid requests'))
 jobs=[]
 for m in MATERIALS:jobs.append(queue('confirm-'+m,f'"$AW_PYTHON" {script} confirm {m}','02:00:00'))
 final=source/'experiments/meta-agent-five-20261122/finalize.py'
 queue('final',f'"$AW_PYTHON" {final} all','01:00:00',jobs)

if __name__=='__main__':globals()[sys.argv[1]]()
