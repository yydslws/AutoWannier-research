from pathlib import Path
import subprocess
D=Path.cwd();r=D/'r3'; data=D.parent.parent;bench=data/'thread-bench-20261201'
def job(name,body):
 p=r/(name+'.pbs');p.write_text((D/'profile-r2.pbs').read_text().split('cd ')[0].replace('tbg-profile',name).replace(str(D/'profile-r2.log'),str(r/(name+'.log')))+f'cd {D}\nexport JULIA_NUM_THREADS=24 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 AW_BLAS_THREADS=1\n'+body);print(name,subprocess.check_output(['qsub',str(p)]).decode().strip(),flush=True)
job('s3-release','cd work\n"$AW_JULIA" --project=. tests/release/runtests.jl\n')
job('s3-start','cp same_start.jl r3/\n"$AW_JULIA" --project=r3/before r3/same_start.jl "$PWD/r3/before" save\n"$AW_JULIA" --project=work r3/same_start.jl "$PWD/work" compare\n')
for mat,pre,n in [('tbg',data/'tbg-13p17-20261201/preprocessed',10),('inpd',data/'bulk-literature-20261201/dft/InPd/preprocessed',50)]:
 for v,g in ([('before',0),('base',0),('work',0),('base',1),('work',1)] if mat=='tbg' else [('before',0),('work',0)]):
  name=f'{mat}-{v}-{g}';code=r/('probe-'+v);out=r/name;job(name,f'cd {code}\nexport PYTHONPATH="$PWD" AW_FORCE_GC={g}\n"$AW_PYTHON" {bench}/bench.py "$PWD" {pre} {bench}/{mat}-config.json {out} {n}\n"$AW_PYTHON" -c \'import json; assert json.load(open("{out}/bench.json"))["success"]\'\n')
