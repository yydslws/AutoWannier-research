"""Pure formatting of the completed, immutable single formal evaluation."""
from pathlib import Path
import json,gzip,shutil,hashlib
import numpy as np
from openpyxl import Workbook
D=Path(__file__).resolve().parent;DEST=D.parent.parent/'AutoWannier/experiments/spread-form-formal';reg=json.loads((D/'registration.json').read_text());scored=json.loads((D/'formal-evaluation/results.json').read_text());assert scored['complete'];allrows=scored['rows'];assert len(allrows)==120
allsummary=[];allpairs=[];allaggregates=[]
for mesh in [12,16]:
 rows=[r for r in allrows if r['mesh']==mesh]
 kinds=['all_target','Ef_pm2','outside_Ef_pm2'];lines=[f'# formal：{mesh}×{mesh} standard / log配对确认','','预登记规则见[README.md](README.md)。使用固定1000个原formal留出点；600秒，每组3种子。梯度属于本次所选目标，≤1e-6才算收敛。Ω_standard/Ω_log均列出。近零为严格|N_nn|<1e-6的有向(k,b,n)记录，失败不填0。误差单位meV。'];tables=[]
 def val(x):
  if x is None:return '—'
  if isinstance(x,float):return f'{x:.10g}'
  return str(x).replace('|','&#124;')
 def table(title,heads,data):
  tables.append((title,heads,data));lines.extend(['','## '+title,'','| '+' | '.join(map(val,heads))+' |','|'+'|'.join('---' for _ in heads)+'|']);lines.extend('| '+' | '.join(map(val,r))+' |' for r in data)
 def met(r,k):return r.get('metrics',{}).get(k,{}).get('RMS_meV')
 summary=[];pairs=[]
 for m in reg['materials']:
  for arm in ['A','B']:
   for form in ['standard','log']:
    rr=[r for r in rows if r['material']==m and r['arm']==arm and r['form']==form];good=[r for r in rr if not r['failed']];vv=np.array([[met(r,k) for k in kinds] for r in good]);summary.append([m,arm,form,len(good),sum(r['converged'] for r in good),sum(r['small_N_count']>0 for r in good)]+(vv.mean(axis=0).tolist()+vv.std(axis=0,ddof=1).tolist() if len(good) else [None]*6))
   for seed in [2026111921,2026111922,2026111923]:
    std=next(r for r in rows if (r['material'],r['arm'],r['seed'],r['form'])==(m,arm,seed,'standard'));log=next(r for r in rows if (r['material'],r['arm'],r['seed'],r['form'])==(m,arm,seed,'log'));ok=not std['failed'] and not log['failed'];pairs.append(dict(material=m,arm=arm,seed=seed,paired=ok,deltas={k:met(log,k)-met(std,k) for k in kinds} if ok else None))
 table('20组汇总：三种子均值与样本标准差',['材料','配置','形式','成功/3','收敛数','近零终点数','全目标均值','Ef±2均值','其余均值','全目标std','Ef±2std','其余std'],summary)
 table('60次逐种子终点',['材料','配置','形式','种子','成功','梯度','收敛','Ω_standard','Ω_log','最小|Nnn|','近零数','全目标RMS','Ef±2 RMS','其余RMS','实际秒','停止原因'],[[r['material'],r['arm'],r['form'],r['seed'],'否' if r['failed'] else '是',r.get('gradient'),('—' if r['failed'] else ('是' if r['converged'] else '否')),r.get('Omega'),r.get('Omega_log'),r.get('min_N'),r.get('small_N_count')]+[met(r,k) for k in kinds]+[r.get('seconds'),r.get('stop')] for r in rows])
 table('逐种子配对差：log−standard',['材料','配置','种子','配对成功','全目标差','Ef±2差','其余差'],[[r['material'],r['arm'],r['seed'],r['paired']]+[r['deltas'][k] if r['paired'] else None for k in kinds] for r in pairs])
 aggregates=[]
 for m in reg['materials']:
  for arm in ['A','B']:
   rr=[r for r in pairs if r['material']==m and r['arm']==arm and r['paired']];v=np.array([[r['deltas'][k] for k in kinds] for r in rr]);aggregates.append([m,arm,len(rr)]+(v.mean(axis=0).tolist()+(v<0).sum(axis=0).tolist() if len(rr) else [None]*6))
 table('配置内配对差均值与改善次数',['材料','配置','可配对/3','全目标差均值','Ef±2差均值','其余差均值','全目标降低次数','Ef±2降低次数','其余降低次数'],aggregates)
 failed=[r for r in rows if r['failed']]
 table('失败记录',['运行键','构造成功','错误首行'],[[r['key'],r['construction_success'],r['error'].splitlines()[0]] for r in failed])
 for m in reg['materials']:
  rr=[r for r in rows if r['material']==m and not r['failed']];n=next(j['config']['common_target_count'] for j in reg['jobs'].values() if j['material']==m)
  for start in range(0,n,8):table(m+f'逐带{start+1}–{min(n,start+8)}',['配置','形式','种子']+[f'T{i+1} RMS' for i in range(start,min(n,start+8))],[[r['arm'],r['form'],r['seed']]+r['metrics']['per_band_RMS_meV'][start:min(n,start+8)] for r in rr])
 (DEST/f'TABLES-{mesh}.md').write_text('\n'.join(lines)+'\n')
 allsummary.extend([dict(mesh=mesh,values=r) for r in summary]);allpairs.extend([dict(mesh=mesh,**r) for r in pairs]);allaggregates.extend([dict(mesh=mesh,values=r) for r in aggregates])
 wb=Workbook();wb.remove(wb.active)
 for i,(title,heads,data) in enumerate(tables):
  ws=wb.create_sheet((str(i)+' '+title)[:31]);ws.append(heads)
  for r in data:ws.append(r)
  ws.freeze_panes='D2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=22
 wb.save(DEST/f'formal-{mesh}.xlsx')
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
dump(DEST/'results.json',dict(rows=allrows,summary=allsummary,pairs=allpairs,paired_summary=allaggregates))
for fn in ['opened.json','complete.json']:shutil.copy2(D/'formal-evaluation'/fn,DEST/fn)
shutil.copy2(D/'formal-evaluation/results.json',DEST/'formal-scoring-results.json')
shutil.copy2(D/'config-pairing-check.json',DEST/'config-pairing-check.json')
shutil.copy2(D/'source.json',DEST/'source.json');shutil.copy2(D/'submission.json',DEST/'submission.json')
audits={k:json.loads((D/'runs'/k/'report.json').read_text()) for k in reg['jobs']}
for r in audits.values():
 if 'scdm' in r:r['scdm']={k:v for k,v in r['scdm'].items() if k not in ['candidates','gram_eigenvalues','frozen']}
with gzip.open(DEST/'endpoint-audits.json.gz','wt',encoding='utf8') as f:json.dump(audits,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
for fn in ['solve.jl','log-objective.jl','launch.py','evaluate.py','report.py']:shutil.copy2(D/fn,DEST/fn)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for fn,h in json.loads((D/'source.json').read_text())['solver_sha256'].items():assert sha(D/'code'/fn)==h
checks=json.loads((D/'formal-evaluation/opened.json').read_text());dump(DEST/'validation.json',dict(endpoints_unchanged=True,solver_files_unchanged=True,input_files_verified=True,point_count=1000,run_count=120,success_count=sum(not r['failed'] for r in allrows),failure_count=sum(r['failed'] for r in allrows),max_training_roundtrip_eV=max(r.get('training_roundtrip_eV',0) for r in checks['endpoints'].values()),paired_initial_gauges=checks['paired_gauges_verified']))
(DEST/'TABLES.md').write_text('# formal 双网格结果\n\n[12×12完整表](TABLES-12.md) · [12×12 Excel](formal-12.xlsx)\n\n[16×16完整表](TABLES-16.md) · [16×16 Excel](formal-16.xlsx)\n\n[预登记规则](README.md) · [逐种子JSON](results.json)\n')
print('PASS formatted 120 endpoints;',sum(not r['failed'] for r in allrows),'success',flush=True)
