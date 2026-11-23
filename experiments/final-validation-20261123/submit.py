from common import *

def queue(name,command,deps=None,wall='06:00:00'):
 p=BASE/f'{name}.pbs';assert not p.exists();source=load(BASE/'source.json')
 p.write_text(f'''#!/bin/bash
#PBS -N final-{name}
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
 assert not (BASE/'source.json').exists();assert not subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()
 assert not (BASE/'sealed/new-holdout-kpoints.json').exists(),'Point generation belongs to the prepared archived campaign'
 rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();dest=BASE/'code'/rev;dest.mkdir(parents=True)
 p=subprocess.Popen(['git','archive',rev],cwd=ROOT,stdout=subprocess.PIPE);subprocess.run(['tar','-x','-C',str(dest)],stdin=p.stdout,check=True);p.stdout.close();assert p.wait()==0
 dump(BASE/'source.json',dict(commit=rev,root=str(dest),protocol_sha256=sha(HERE/'README.md'),solver_sha256={str(p.relative_to(ROOT)):sha(p) for p in list(ROOT.glob('*.jl'))+list((ROOT/'jobs').glob('*.jl'))},script_sha256={str(p.relative_to(ROOT)):sha(p) for p in HERE.glob('*') if p.suffix in ['.py','.jl','.md','.json']}))
 sub='experiments/final-validation-20261123'
 validate=queue('validate',f'PYTHONPATH=. "$AW_PYTHON" -m unittest discover -s tests/structured -p test_scdm_entanglement.py > {BASE}/python-validation.log 2>&1\n"$AW_PYTHON" {sub}/validate.py Protocol.test_selection_keeps_unconverged_and_exact_tie_order >> {BASE}/python-validation.log 2>&1\n"$AW_JULIA" --project=. {sub}/validate.jl > {BASE}/validation.log 2>&1',wall='00:20:00')
 dft={m:queue('dft-'+m,f'"$AW_PYTHON" {sub}/new_materials.py dft {m}',[validate],wall='02:20:00') for m in NEW}
 prepare=queue('prepare',f'"$AW_PYTHON" {sub}/prepare.py\n"$AW_PYTHON" {sub}/validate.py > {BASE}/protocol-validation.log 2>&1',list(dft.values()),wall='01:00:00')
 jobs=[]
 for i,m in enumerate(MATERIALS):jobs.append(queue(m,f'"$AW_PYTHON" {sub}/run.py {m}',[prepare if i<5 else jobs[i-5]]))
 freeze=queue('freeze',f'"$AW_PYTHON" {sub}/freeze.py',jobs,wall='00:30:00')
 score=queue('score',f'"$AW_PYTHON" {sub}/score.py',[freeze],wall='03:00:00')
 report=queue('report',f'"$AW_PYTHON" {sub}/report.py',[score],wall='00:30:00')
 dump(BASE/'submission.json',dict(validation=validate,dft=dft,prepare=prepare,materials=dict(zip(MATERIALS,jobs)),freeze=freeze,score=score,report=report))
 with (BASE/'publication.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,str(dest/sub/'publish.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 dump(BASE/'publisher-launch.json',dict(pid=p.pid,deadline_hours=64))
if __name__=='__main__':main()
