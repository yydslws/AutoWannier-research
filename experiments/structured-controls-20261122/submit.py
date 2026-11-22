"""Archive committed protocol and enqueue a five-node bounded DAG."""
from common import *
from prepare import SEVEN

def queue(name,command,dependencies=None,wall='05:00:00'):
 source=load(BASE/'source.json');p=BASE/(name+'.pbs');assert not p.exists()
 p.write_text(f'''#!/bin/bash
#PBS -N struct-{name}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime={wall}
#PBS -j oe
#PBS -o {BASE}/{name}-pbs.log
set -euo pipefail
source {BASE.parent.parent}/software/autowannier-research/env.sh
cd {source['root']}
exec > {BASE}/{name}.log 2>&1
trap 'rc=$?; echo "$rc" > {BASE}/{name}.exit; exit "$rc"' EXIT
{command}
''')
 cmd=['qsub']
 if dependencies:cmd+=['-W','depend=afterany:'+':'.join(dependencies)]
 job=subprocess.check_output(cmd+[str(p)],text=True).strip();print(name,job,flush=True)
 dump(BASE/(name+'.submission.json'),dict(job_id=job,dependencies=dependencies,source_commit=source['commit']));return job

def main():
 assert not (BASE/'source.json').exists()
 assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()
 reg=load(HERE/'registration.json');assert sha(HERE/'README.md')==reg['protocol_sha256']
 for n,h in reg['solver_file_sha256'].items():assert sha(ROOT/n)==h
 rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();dest=BASE/'code'/rev;dest.mkdir(parents=True)
 proc=subprocess.Popen(['git','archive',rev],cwd=ROOT,stdout=subprocess.PIPE)
 subprocess.run(['tar','-x','-C',str(dest)],stdin=proc.stdout,check=True);proc.stdout.close();assert proc.wait()==0
 dump(BASE/'source.json',dict(commit=rev,root=str(dest),registration_sha256=sha(HERE/'registration.json')))
 script='"$AW_PYTHON" experiments/structured-controls-20261122/run.py'
 controljobs=[queue('controls-'+m,f'{script} controls {m}') for m in MATERIALS]
 sevenjobs=[]
 for i,m in enumerate(SEVEN):
  dependency=controljobs[i] if i<5 else sevenjobs[i-5]
  sevenjobs.append(queue('window-'+m,f'{script} seven {m}',[dependency],wall='01:00:00'))
 final=queue('final','"$AW_PYTHON" experiments/structured-controls-20261122/finalize.py',controljobs+sevenjobs,wall='01:00:00')
 dump(BASE/'submission.json',dict(controls=controljobs,seven=sevenjobs,final=final))
 watcher=dest/'experiments/structured-controls-20261122/publish.py'
 with (BASE/'publication.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,str(watcher)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 dump(BASE/'publisher-launch.json',dict(pid=p.pid,script_sha256=sha(watcher),deadline_hours=12))
if __name__=='__main__':main()
