from pathlib import Path
import json,sys,hashlib,shutil,gzip
import numpy as np
from scipy.stats import pearsonr,spearmanr
D=Path(__file__).resolve().parent;REPO=D.parent.parent/'AutoWannier';DEST=REPO/'experiments/multistart-omega';reg=json.loads((D/'registration.json').read_text());manifest=json.loads((D/'source-manifest.json').read_text())
for p,h in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
from evaluate import evaluate
rows=[evaluate(k) for k in reg['jobs']];assert len(rows)==90
lines=['# 对数形式扩大验证','','仅使用开发集，目标/预算/失败口径见 [LOG-EXPANDED-SUMMARY.md](LOG-EXPANDED-SUMMARY.md)。对数目标梯度≤1e-6才记作本次收敛；同时报告原Ω梯度。新优化全部只使用对数目标，不追加原Ω。近零记录指有向(k,b,n)中严格|N_nn|<1e-6。失败没有终点Ω/误差，不用0填充。']
tables={}
def fmt(x):
 if x is None:return '—'
 if isinstance(x,float):return f'{x:.10g}'
 return str(x).replace('|','&#124;')
def table(title,heads,rr):
 tables[title]=(heads,rr);lines.extend(['','## '+title,'','| '+' | '.join(map(fmt,heads))+' |','|'+'|'.join(['---']*len(heads))+'|']);lines.extend('| '+' | '.join(map(fmt,row))+' |' for row in rr)
def met(r,k):return r.get('metrics',{}).get(k,{}).get('RMS_meV')
kinds=['all_target','Ef_pm2','outside_Ef_pm2'];long=[r for r in rows if r['cohort']=='long'];auto=[r for r in rows if r['cohort']=='auto'];anchor=[r for r in rows if r['cohort']=='anchor']
table('1800秒长时限收敛检查',['材料','种子(0=直接SCDM)','对数梯度','≤1e-6','原Ω梯度','原Ω','对数Ω','最小|Nnn|','近零数','实际秒','停止原因','全目标RMS','Ef±2 RMS','其余RMS','600秒对数梯度','600秒全目标RMS'],[[r['material'],r['seed'],r.get('log_gradient'),('—' if r['failed'] else ('是' if r.get('log_converged') else '否')),r.get('gradient'),r.get('Omega'),r.get('Omega_log'),r.get('min_N'),r.get('small_N_count'),r.get('seconds'),r.get('stop')]+[met(r,k) for k in kinds]+[r['baseline'].get('log_gradient'),met(r['baseline'],'all_target')] for r in long])
autosummary=[]
for m in reg['materials']:
 for mesh in [12,16]:
  for arm in ['A','B']:
   rr=[r for r in auto if r['material']==m and r['mesh']==mesh and reg['jobs'][r['key']]['arm']==arm];good=[r for r in rr if not r['failed']];old=[r['baseline'] for r in rr if not r['baseline']['failed']]
   mean=lambda rs,k:float(np.mean([x[k] for x in rs])) if rs else None
   mm=lambda rs,k:float(np.mean([met(x,k) for x in rs])) if rs else None
   autosummary.append([m,mesh,arm,len(good),len(old),sum(r.get('log_converged',False) for r in good),sum(r.get('small_N_count',0)>0 for r in good),sum(r.get('small_N_count',0)>0 for r in old),mean(good,'Omega'),mean(old,'Omega')]+[mm(good,k) for k in kinds]+[mm(old,k) for k in kinds])
table('auto-rule 20配置三种子汇总',['材料','网格','组','新成功/3','旧成功/3','新对数收敛数','新近零终点数','旧近零终点数','新原Ω均值','旧原Ω均值','新全目标RMS','新Ef±2 RMS','新其余RMS','旧全目标RMS','旧Ef±2 RMS','旧其余RMS'],autosummary)
for cohort,rr in [('auto-rule',auto),('anchor-sensitivity',anchor)]:
 table(cohort+'逐种子完整指标',['运行键','成功','对数梯度','对数收敛','原Ω梯度','新原Ω','新对数Ω','新最小|Nnn|','新近零数','实际秒','停止原因','新全目标RMS','新Ef±2 RMS','新其余RMS','旧原Ω','旧最小|Nnn|','旧近零数','旧全目标RMS','旧Ef±2 RMS','旧其余RMS'],[[r['key'],'否' if r['failed'] else '是',r.get('log_gradient'),('—' if r['failed'] else ('是' if r.get('log_converged') else '否')),r.get('gradient'),r.get('Omega'),r.get('Omega_log'),r.get('min_N'),r.get('small_N_count'),r.get('seconds'),r.get('stop')]+[met(r,k) for k in kinds]+[r['baseline'].get('Omega'),r['baseline'].get('min_N'),r['baseline'].get('small_N_count')]+[met(r['baseline'],k) for k in kinds] for r in rr])
anc_reg=json.loads((REPO/'experiments/anchor-sensitivity/registration.json').read_text());arows=[];ancsummary=[]
for rank in [1,2,3,4,5,128,129,240]:
 rr=[r for r in anchor if reg['jobs'][r['key']]['rank']==rank];good=[r for r in rr if not r['failed']];job=next(j for j in anc_reg['jobs'].values() if j['rank']==rank)
 vals=np.array([[met(r,k) for k in kinds] for r in good]);oldvals=np.array([[met(r['baseline'],k) for k in kinds] for r in rr]);newmean=vals.mean(axis=0).tolist() if len(vals) else [None]*3;sd=vals.std(axis=0,ddof=1).tolist() if len(vals)>1 else [None]*3
 ancsummary.append(dict(rank=rank,criterion=job['criterion'],n=len(good),means=newmean,std=sd,oldmeans=oldvals.mean(axis=0).tolist(),columns=job['expected_columns']))
 arows.append([rank,job['criterion'],str(job['actual_anchor_k']),len(good),sum(r.get('log_converged',False) for r in rr)]+newmean+sd+oldvals.mean(axis=0).tolist()+[float(np.mean([r['Omega'] for r in good])) if good else None,sum(r.get('small_N_count',0)>0 for r in good)])
table('八锚点对比：新旧三种子均值及新样本标准差',['排名','最小Gram判据','k','成功数','对数收敛数','新全目标均值','新Ef±2均值','新其余均值','新全目标std','新Ef±2std','新其余std','旧全目标均值','旧Ef±2均值','旧其余均值','新原Ω均值','新近零终点数'],arows)
correlations=[]
if all(r['n']==3 for r in ancsummary):
 x=np.array([r['criterion'] for r in ancsummary])
 for i,k in enumerate(kinds):
  y=np.array([r['means'][i] for r in ancsummary]);oldy=np.array([r['oldmeans'][i] for r in ancsummary]);correlations.append(dict(metric=k,pearson=float(pearsonr(x,y).statistic),pearson_log10=float(pearsonr(np.log10(x),y).statistic),spearman=float(spearmanr(x,y).statistic),old_spearman=float(spearmanr(x,oldy).statistic),anchor_mean_min=float(y.min()),anchor_mean_max=float(y.max())))
table('锚点判据与三种子均值误差关系',['误差','新Pearson','新log10 Pearson','新Spearman','旧Spearman','锚点均值最小','锚点均值最大'],[[r[k] for k in ['metric','pearson','pearson_log10','spearman','old_spearman','anchor_mean_min','anchor_mean_max']] for r in correlations])
if all(r['n']==3 for r in ancsummary):
 sensitivity=[]
 for i,k in enumerate(kinds):
  means=np.array([r['means'][i] for r in ancsummary]);within=float(np.mean([r['std'][i]**2 for r in ancsummary]));between=float(np.var(means,ddof=1));sensitivity.append([k,float(np.ptp(means)),within**.5,between**.5,(between/within if within>0 else None)])
 table('锚点间差异与种子波动',['误差','八锚点均值极差meV','种子合并std meV','八锚点均值std meV','均值方差/种子方差'],sensitivity)

lines.extend(['','锚点相关以8个锚点三种子均值为单位，保留重复列；原8点仅5种有序列序列、4种列集合，非独立随机锚点。比较均值跨锚点范围与各锚点种子标准差，不能仅凭相关系数判断完全不依赖锚点。'])

# Explicit paired aggregate comparisons over successful auto-rule pairs.
paired=[r for r in auto if not r['failed'] and not r['baseline']['failed']]
paired_stats=[]
for m in reg['materials']:
 rr=[r for r in paired if r['material']==m]
 if not rr:continue
 paired_stats.append([m,len(rr),sum(met(r,'all_target')<met(r['baseline'],'all_target') for r in rr),sum(r['Omega']<r['baseline']['Omega'] for r in rr),sum(r['baseline']['small_N_count']>0 for r in rr),sum(r['small_N_count']>0 for r in rr)]+[float(np.mean([met(r,k)-met(r['baseline'],k) for r in rr])) for k in kinds])
table('auto-rule按材料配对差值',['材料','可配对数','全目标RMS降低数','原Ω降低数','旧近零终点数','新近零终点数','全目标RMS差均值','Ef±2 RMS差均值','其余RMS差均值'],paired_stats)

failures=[r for r in rows if r['failed']]
if failures:table('失败记录',['运行键','构造成功','错误首行','旧是否失败'],[[r['key'],r['construction_success'],r['error'].splitlines()[0],r['baseline']['failed']] for r in failures])
# Split per-band tables by group, max 8 bands per block.
for group in dict.fromkeys(reg['jobs'][r['key']]['group'] for r in rows):
 rr=[r for r in rows if reg['jobs'][r['key']]['group']==group and not r['failed']]
 if not rr:continue
 cfg=reg['jobs'][rr[0]['key']]['config'];n=cfg['common_target_count'];o=cfg['common_target_offset']
 for start in range(0,n,8):
  bandrows=[]
  for r in rr:
   nv=r['metrics']['per_band_RMS_meV'][start:min(n,start+8)];ov=r['baseline'].get('metrics',{}).get('per_band_RMS_meV',[])[start:min(n,start+8)]
   bandrows.append([r['key'],'新']+nv)
   if ov:
    bandrows.append([r['key'],'旧']+ov);bandrows.append([r['key'],'新−旧']+[a-b for a,b in zip(nv,ov)])
  table(group+f'逐带{start+1}–{min(n,start+8)}',['运行键','终点']+[f'T{i+1}/AO{o+i+1} RMS meV' for i in range(start,min(n,start+8))],bandrows)
lines.extend(['','![锚点判据与误差](log-expanded-anchor.png)',''])
(DEST/'LOG-EXPANDED-RESULTS.md').write_text('\n'.join(lines)+'\n')
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
dump(DEST/'log-expanded-results.json',dict(rows=rows,auto_summary=autosummary,anchor_summary=ancsummary,anchor_correlations=correlations,failure_count=len(failures)))
dump(DEST/'log-expanded-registration.json',reg)
newhash={}
for key in reg['jobs']:
 for fn in ['config.json','report.json','H_k_wann.h5','U_optimized.h5','W_AO.h5','initial-gauge.h5']:
  p=D/'runs'/key/fn
  if p.exists():newhash[str(p.relative_to(D))]=hashlib.sha256(p.read_bytes()).hexdigest()
dump(DEST/'log-expanded-validation.json',dict(original_source_sha256=manifest,new_source_sha256=newhash,run_count=90,successful_count=sum(not r['failed'] for r in rows),failure_count=len(failures),paired_initial_gauge_checks=json.loads((D/'paired-gauge-check.json').read_text()),original_files_unchanged=True,original_inputs_verified=True,solver_files_unchanged=True,training_roundtrip_max_eV=max(r.get('training_roundtrip_eV',0) for r in rows),development_points=224))
with gzip.open(DEST/'log-expanded-endpoint-audits.json.gz','wt',encoding='utf-8') as f:
 audits={k:json.loads((D/'runs'/k/'report.json').read_text()) for k in reg['jobs']}
 for a in audits.values():
  if 'scdm' in a:
   a['scdm']={k:v for k,v in a['scdm'].items() if k not in ['candidates','gram_eigenvalues','frozen']}
 json.dump(audits,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
from openpyxl import Workbook
wb=Workbook();wb.remove(wb.active)
for i,(title,(heads,rr)) in enumerate(tables.items()):
 ws=wb.create_sheet((str(i)+' '+title)[:31]);ws.append(heads)
 for row in rr:ws.append(row)
 ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
wb.save(DEST/'log-expanded.xlsx')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
for i,ax in enumerate(axes):
 for r in ancsummary:
  if r['n']:
   ax.errorbar(r['criterion'],r['means'][i],yerr=r['std'][i],fmt='o',capsize=3,color='tab:blue')
   if r['rank']<=5:
    ax.annotate(str(r['rank']),(r['criterion'],r['means'][i]),xytext=(-22-14*(r['rank']-1),16+12*(r['rank']-1)),textcoords='offset points',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.5,color='gray'))
   else:ax.annotate(str(r['rank']),(r['criterion'],r['means'][i]),xytext=(4,6 if r['rank']!=128 else -16),textcoords='offset points',fontsize=8)
 ax.set_xscale('log');ax.set_xlabel('Minimum Gram eigenvalue');ax.set_ylabel('Development RMS (meV)');ax.set_title(['All targets','Ef +/- 2 eV','Other targets'][i]);ax.grid(alpha=.2)
fig.suptitle('Log objective: anchor means and seed sample SD; labels are anchor ranks');fig.savefig(DEST/'log-expanded-anchor.png',dpi=180);fig.savefig(DEST/'log-expanded-anchor.pdf');plt.close(fig)
for fn in ['solve.jl','log-objective.jl','launch.py','evaluate.py','report.py','check-paired-gauges.jl']:shutil.copy2(D/fn,DEST/('log-expanded-'+fn))
for p,h in manifest.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
print('PASS 90 runs;',len(failures),'failures; long converged',sum(r.get('log_converged',False) for r in long),'/6',flush=True)
print('auto summary',json.dumps(autosummary),flush=True);print('anchor summary',json.dumps(ancsummary),flush=True);print('correlations',json.dumps(correlations),flush=True)
