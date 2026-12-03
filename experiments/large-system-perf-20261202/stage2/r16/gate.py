import json,sys,subprocess
from pathlib import Path
r=Path(__file__).resolve().parent
for m in ['BP','MgCl2']:
    result=json.loads((r/m/'result.json').read_text())
    entry=result['selected']['all_target']
    assert not entry['failed'] and (r/m/'all_target').is_dir()
    if m=='BP': assert entry['rule']=='joint'
    if m=='MgCl2': assert entry['rule']=='mlwf_only'
subprocess.run([sys.executable,str(r/'submit.py'),'remaining'],check=True)
ids=[p.read_text().strip() for p in sorted((r/'pbs').glob('*.jobid'))]
assert len(ids)==42
subprocess.run(['qsub','-W','depend=afterany:'+':'.join(ids_ for ids_ in ids if ids_ not in [ (r/'pbs'/(m+'.jobid')).read_text().strip() for m in ('MgCl2','BP') ]),str(r/'report.pbs')],check=True)
