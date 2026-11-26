"""Audit frozen choices and once-only caches without any model evaluation."""
import argparse,csv,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump,valid,choose_error,choose_omega
from workflow.run import sha
from tools.report_final_hybrid import report

def audit(out):
 report(out);reg=load(out/'registration.json');fr=load(out/'freeze.json');rows=[];times=[]
 for m,v in reg['materials'].items():
  e=fr['materials'][m];pool=e['pool'];ok=[r for r in pool if valid(r)]
  assert e['selected']['development']==ok[choose_error(ok,'all_target')]
  assert e['selected']['omega']==ok[choose_omega(ok)]
  for r in pool:
   row=dict(material=m,output=r['output'],source='random' if r.get('seed') is not None else 'bootstrap',seed=r.get('seed'),failed=r['failed'],Omega=r.get('Omega'),converged=r.get('converged'),target_RMS_meV=None if r['failed'] else r['development']['all_target']['RMS_meV'],selected_by_development=r==e['selected']['development'],selected_by_Omega=r==e['selected']['omega']);rows.append(row)
  original=load(out.parent/'final24-rule-validation-20261125/runs'/m/'result.json')
  fine=load(out/'rerun'/m/'result.json') if v['rerun'] else v['fine'];attempts=original['screen']+v['baseline_seeds']+v['coarse']+([fine] if fine else [])
  unique={r.get('output',f'failed-screen-{i}'):r for i,r in enumerate(attempts)};assert abs(sum(r['total_seconds'] for r in unique.values())-e['new_total_seconds'])<1e-8
  previous=load(out.parent/'wannier-bootstrap-dev-20261126/materials'/m/'result.json')
  times.append(dict(material=m,total_seconds=e['new_total_seconds'],mlwf_seconds=e['new_mlwf_seconds'],attempt_count=e['attempt_count'],screen_seconds=sum(r['total_seconds'] for r in original['screen']),random24_seconds=sum(r['total_seconds'] for r in v['baseline_seeds']),coarse16_seconds=sum(r['total_seconds'] for r in v['coarse']),bootstrap24_seconds=None if fine is None else fine['total_seconds'],historical_full_final24_preparation_seconds=original['preparation_seconds'],historical_full_final24_wall_seconds=original['wall_seconds'],previous_bootstrap_pipeline_wall_seconds=previous['wall_seconds'],current_bootstrap_incremental_seconds=fine['total_seconds'] if v['rerun'] else 0,replaced_development_only_bootstrap_seconds=previous['fine']['total_seconds'] if v['rerun'] else 0,baseline_pipeline_wall_seconds=None))
 for name,records in [('development-candidates.csv',rows),('timing-breakdown.csv',times)]:
  with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 assert len(rows)==129
 for p,h in fr['files'].items():assert sha(p)==h
 dump(out/'final-audit.json',dict(materials=26,holdout_points=1000,candidate_count=len(rows),frozen_files=len(fr['files']),frozen_hashes_verified=True,cache_metrics_exact=True,development_and_omega_choices_verified=True,timing_sums_verified=True,once_only=load(out/'holdout/opened.json')['once_only'],freeze_sha256=sha(out/'freeze.json'),results_sha256=sha(out/'holdout/results.json')))
 print('PASS: 26 materials, 129 candidates, frozen choices, timing sums and cached scores.')
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);audit(p.parse_args().output)
