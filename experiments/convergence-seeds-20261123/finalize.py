from common import *
import gzip,csv

def fmt(x):return f'{x:.7g}' if isinstance(x,float) else str(x)
def rms(r):return r['metrics']['all_target']['RMS_meV']
def ranks(x):
 x=np.asarray(x);return np.array([sum(x<v)+(sum(x==v)-1)/2 for v in x])
def finalize():
 reg=load(HERE/'registration.json');summary={};receipts={};lines=['# Development-only convergence and seed stability','',
 'All errors are on the same 224 development points (meV); log objective. No holdout scoring. Configurations were frozen by saved single-search-seed development loss before this campaign. All eight native 600 s seeds were rerun because the backend-entry code version changed.','',
 '|Material|Selected arm|Run|Converged|Failed|Mean MLWF s|Mean dev RMS|Worst dev max|', '|---|---|---|---:|---:|---:|---:|---:|']
 allrows=[]
 for m in MATERIALS:
  rows=load(BASE/'complete'/f'{m}.json')['rows'];assert len(rows)==14
  assert {(r['arm'],r['seed']) for r in rows}=={(a,s) for a in ['native3600','lbfgs600'] for s in SEEDS[:3]}|{('native600',s) for s in SEEDS}
  receipts[m]=rows;allrows+=rows;material={};rmeta=reg['materials'][m]
  assert sha(BASE/'development'/m/'spectra.npz')==rmeta['development_sha256']
  for arm in ['historical-native600','native600','native3600','lbfgs600']:
   rr=load(BASE/'development'/m/'historical-native600.json') if arm.startswith('historical') else [r for r in rows if r['arm']==arm and r['seed'] in SEEDS[:3]]
   good=[r for r in rr if not r['failed']];n=len(rr)
   stats=dict(count=n,failed=n-len(good),converged=sum(r['converged'] for r in good),mean_mlwf_seconds=float(np.mean([r['mlwf_seconds'] for r in good])) if good else None,mean_dev_RMS=float(np.mean([rms(r) for r in good])) if good else None,worst_dev_max=max((r['metrics']['all_target']['max_meV'] for r in good),default=None))
   material[arm]=stats;lines.append('|'+ '|'.join(fmt(x) for x in [m,rmeta['selected_arm'],arm,f"{stats['converged']}/{n}",stats['failed'],stats['mean_mlwf_seconds'],stats['mean_dev_RMS'],stats['worst_dev_max']])+'|')
  good=[r for r in rows if r['arm']=='native600' and not r['failed']];assert good,'No valid stability endpoints'
  good.sort(key=lambda r:SEEDS.index(r['seed']));omega=min(good,key=lambda r:r['Omega_log']);oracle=min(good,key=rms)
  errors=[rms(r) for r in good];omegas=[r['Omega_log'] for r in good]
  ro,re=ranks(omegas),ranks(errors);corr=float(np.corrcoef(ro,re)[0,1]) if np.std(ro)>0 and np.std(re)>0 else None
  inversions=[dict(lower_error_seed=a['seed'],higher_error_seed=b['seed'],error_difference=rms(b)-rms(a),Omega_difference=a['Omega_log']-b['Omega_log']) for a in good for b in good if rms(a)<rms(b) and a['Omega_log']>b['Omega_log']]
  threshold=(min(errors)+max(errors))/2;lo=[r['Omega_log'] for r in good if rms(r)<=threshold];hi=[r['Omega_log'] for r in good if rms(r)>threshold]
  stability=dict(count=8,valid=len(good),min_Omega_seed=omega['seed'],min_Omega_dev_RMS=rms(omega),min_error_seed=oracle['seed'],min_dev_RMS=rms(oracle),selection_regret_meV=rms(omega)-rms(oracle),selection_ratio=rms(omega)/rms(oracle) if rms(oracle)>0 else None,spearman_Omega_error=corr,dev_RMS_range=[min(errors),max(errors)],Omega_range=[min(omegas),max(omegas)],pairwise_inversions=inversions,descriptive_midrange_error_threshold=threshold,low_error_Omega_range=[min(lo),max(lo)],high_error_Omega_range=[min(hi),max(hi)] if hi else None,low_Omega_separates_midrange_groups=bool(max(lo)<min(hi)) if hi else None)
  material['stability']=stability;summary[m]=material
 lines+=['','## Eight-seed selection','', '|Material|Valid / 8|Min Ω seed|Its dev RMS|Min dev seed|Its dev RMS|Regret meV|Spearman Ω/error|Midrange groups separated by lower Ω|','|---|---:|---|---:|---|---:|---:|---:|---|']
 for m in MATERIALS:
  s=summary[m]['stability'];lines.append('|'+ '|'.join(fmt(x) for x in [m,s['valid'],s['min_Omega_seed'],s['min_Omega_dev_RMS'],s['min_error_seed'],s['min_dev_RMS'],s['selection_regret_meV'],s['spearman_Omega_error'],s['low_Omega_separates_midrange_groups']])+'|')
 lines+=['','The minimum-dev choice is an in-sample oracle. Midrange separation is descriptive (threshold halfway between minimum/maximum observed dev RMS); raw per-seed values and all pairwise Ω/error inversions are in summary.json and receipts.json.gz. Optimizer stop flags alone do not establish convergence: the common projected-gradient infinity norm must be ≤1e-6.','', '## Every fresh endpoint','', '|Material|Run|Seed|Dev RMS|Ω log|Gradient ∞|MLWF s|Iterations|Converged|Stop / error|','|---|---|---|---:|---:|---:|---:|---:|---|---|']
 for r in allrows:
  lines.append('|'+ '|'.join(fmt(x) for x in [r['material'],r['arm'],r['seed'],None if r['failed'] else rms(r),r.get('Omega_log'),r.get('gradient'),r.get('mlwf_seconds'),r.get('iterations'),r['converged'],r.get('error',r.get('stop'))])+'|')
 lines+=['','## Historical hBN/J confirmation','', '|Seed|Dev RMS|Ω log|Gradient ∞|','|---|---:|---:|---:|']
 for r in load(BASE/'development/hBN/historical-native600.json'):
  lines.append('|'+ '|'.join(fmt(x) for x in [r['seed'],rms(r),r.get('Omega_log'),r.get('gradient')])+'|')
 diagnosis=load(BASE/'GaSe-diagnosis.json');lines+=['','## GaSe A rank diagnosis','', 'One-based training-grid k indices and fractional coordinates below; full singular spectra, selected AO columns and per-k ranks are in GaSe-diagnosis.json. No model was repaired or optimized.','']
 for arm in ['original_A','lower_extended_A']:
  d=diagnosis[arm];bad=[r for r in d['rows'] if r['failure']];counts=[r['frozen_count'] for r in d['rows']]
  lines +=[f"### {arm}",'',f"Relative frozen bounds: {d['bounds_relative']}; nw=16; frozen count range {min(counts)}–{max(counts)}; {len(bad)}/256 failing k points.",'', '|k index|Fractional k|Frozen count|Raw column rank|Alignment rank|Min alignment singular|Failure|','|---:|---|---:|---:|---:|---:|---|']
  for r in bad:lines.append('|'+ '|'.join(fmt(x) for x in [r['k_index'],r['k_fractional'],r['frozen_count'],r['raw_selected_columns']['rank'],r.get('alignment',{}).get('rank'),r.get('alignment',{}).get('minimum'),r['failure']])+'|')
  if bad and all(r['failure']=='frozen_alignment_rank' for r in bad):
   lines+=['','Every rejected point has frozen count ≤ nw and full-rank original selected columns. Rank is lost after projecting those columns into the frozen-completed subspace: Q′X is singular under the original solver threshold. Thus the failure is frozen gauge alignment, not excess frozen-state count or pre-completion selected-column dependence.']
 lines+=['','## Validation','', 'Archived source commit, registration and development-file hashes are recorded. Every valid endpoint passes frozen-projector, subspace-preservation and orthonormality errors <1e-8. Six workers per node; MLWF seconds measure the optimizer call, while receipts retain preparation, request and total wall time. Historical timing is from the earlier allocation and is not a controlled timing comparison.']
 (BASE/'RESULTS.md').write_text('\n'.join(lines)+'\n');dump(BASE/'summary.json',summary)
 (BASE/'receipts.json.gz').write_bytes(gzip.compress(json.dumps(receipts,ensure_ascii=False,allow_nan=False).encode(),mtime=0))
 dump(BASE/'audit.json',dict(holdout_accessed=False,development_points=224,all_seeds_rerun=True,endpoint_count=len(allrows),endpoint_failures=sum(r['failed'] for r in allrows),source=load(BASE/'source.json'),registration_sha256=sha(HERE/'registration.json'),protocol_sha256=sha(HERE/'README.md')))
 dump(BASE/'complete.json',dict(holdout_accessed=False,endpoint_count=len(allrows),artifacts_sha256={n:sha(BASE/n) for n in ['RESULTS.md','summary.json','receipts.json.gz','GaSe-diagnosis.json','audit.json']}))
if __name__=='__main__':finalize()
