from common import *

def queue(name,command,deps=None,wall='02:15:00'):
 p=BASE/f'{name}.pbs';assert not p.exists();source=load(BASE/'source.json')
 p.write_text(f'''#!/bin/bash
#PBS -N polar-{name}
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
 if deps:cmd+=['-W','depend=afterok:'+':'.join(deps)]
 job=subprocess.check_output(cmd+[str(p)],text=True).strip();print(name,job,flush=True);return job

def main():
 assert not (BASE/'source.json').exists()
 assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()
 reg=load(HERE/'registration.json');assert sha(HERE/'README.md')==reg['protocol_sha256']
 rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();dest=BASE/'code'/rev;dest.mkdir(parents=True)
 p=subprocess.Popen(['git','archive',rev],cwd=ROOT,stdout=subprocess.PIPE);subprocess.run(['tar','-x','-C',str(dest)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
 dump(BASE/'source.json',dict(commit=rev,root=str(dest),registration_sha256=sha(HERE/'registration.json')))
 subdir='experiments/frozen-alignment-repair-20261123'
 validate=queue('validate',f'PYTHONPATH=. "$AW_PYTHON" -m unittest discover -s tests/structured -p test_scdm_entanglement.py > {BASE}/python-validation.log 2>&1\n"$AW_JULIA" --project=. {subdir}/validate.jl > {BASE}/validation.log 2>&1',wall='00:20:00')
 materials=list(reg['materials']);jobs=[]
 for i,m in enumerate(materials):
  dependency=validate if i<5 else jobs[i-5]
  jobs.append(queue(m,f'"$AW_PYTHON" {subdir}/run.py {m}',[dependency]))
 final=queue('final',f'"$AW_PYTHON" {subdir}/finalize.py',jobs,wall='00:15:00');dump(BASE/'submission.json',dict(validation=validate,materials=dict(zip(materials,jobs)),final=final))
 with (BASE/'publication.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,str(dest/subdir/'publish.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 dump(BASE/'publisher-launch.json',dict(pid=p.pid))
if __name__=='__main__':main()
