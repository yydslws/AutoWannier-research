import os,json,hashlib,shutil,itertools
from pathlib import Path
import numpy as np
D=Path(os.environ.get('AW_MULTISTART_WORKDIR','/home/public/dftcourse3/liwensheng/autowannier-data/multistart-omega-dev-20261120'))
REPO=D.parent.parent/'AutoWannier';DEST=Path(os.environ.get('AW_MULTISTART_REPORT_DIR',str(REPO/'experiments/multistart-omega')))
reg=json.loads((D/'registration.json').read_text());old=json.loads((D/'existing-endpoints.json').read_text())
for p,h in old['source_sha256'].items():assert hashlib.sha256((REPO/p).read_bytes()).hexdigest()==h
import sys
sys.path.insert(0,str(D/'code/tools'))
from evaluation import AO,Model,read_complex
sys.path.insert(0,str(D/'code/experiments/frozen-scdm'))
from run import metrics
import h5py
lines=['# 多初始化与最小总展宽选择','','仅使用开发集。规则与统计口径见 [SUMMARY.md](SUMMARY.md)。已有终点相关在提交新计算前完成，未重新优化任何已有结果。']
tables={}
def f(x):
 if x is None:return '—'
 if isinstance(x,float):return f'{x:.9g}'
 return str(x).replace('|','/')
def table(title,headers,rows):
 tables[title]=(headers,rows);lines.extend(['','## '+title,'','| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|'])
 lines.extend('| '+' | '.join(map(f,row))+' |' for row in rows)
table('已有终点按材料统计',['材料','可用终点数','收敛数','Ω与全目标RMS的Spearman','Ω最小Å²','Ω最大Å²','误差最小meV','误差最大meV'],[[m,s['n'],s['converged'],s['spearman'],s['Omega_min'],s['Omega_max'],s['RMS_min'],s['RMS_max']] for m,s in old['by_material'].items()])
lines.extend(['',f"原记录共{len(old['rows'])+len(old['excluded'])}次，{len(old['rows'])}个可用终点、{len(old['excluded'])}次失败。ZrS2含anchor-sensitivity全部24终点及固定锚点诊断3终点，其余来自原auto-rule。未重复计入A-metrics等派生表。按材料混合配置的相关不能替代固定配置内的检验。"])
receipts={};summaries={};runrows=[];bands=[];selection=[];distribution=[];checks={};hashes={}
qfile=D/'code/experiments/scdm-entanglement/configs/development-kpoints.json';q=np.array(json.loads(qfile.read_text()));assert len(q)==224
kinds=['all_target','Ef_pm2','outside_Ef_pm2'];labels=['全目标','Ef±2','其余']
for name,j in reg['jobs'].items():
 m=j['material'];meta=reg['materials'][m];base=meta['grids']['16']['B'];assert j['config']==base
 for fn,h in meta['input_sha256'].items():assert hashlib.sha256((Path(meta['inputs'])/fn).read_bytes()).hexdigest()==h
 rr=[];ao=AO(meta['inputs']);o=base['common_target_offset'];n=base['common_target_count'];ref=ao.bands(q)[:,o:o+n]
 for seed in reg['seeds']:
  out=D/'runs'/name/str(seed);r=json.loads((out/'receipt.json').read_text());receipts[f'{name}/{seed}']=r;rr.append(r)
  for fn in ['receipt.json','config.json','H_k_wann.h5','disentangle-report.json']:
   p=out/fn
   if p.exists():hashes[str(p.relative_to(D))]=hashlib.sha256(p.read_bytes()).hexdigest()
  assert json.loads((out/'config.json').read_text())==dict(base,mlwf_initial_global_seed=seed)
  if r['failed']:
   runrows.append([m,seed,None,None,None,None,'失败',None,None,r.get('error')]);continue
  assert np.allclose(r['anchor'],j['expected_anchor']) and r['columns']==j['expected_columns']
  model=Model(out,mesh=16);calc=metrics(ref,model.bands(q)[:,:n],ao.ef)
  assert np.allclose(calc['per_band_RMS_meV'],r['metrics']['per_band_RMS_meV'],atol=1e-8)
  for k in kinds:assert np.isclose(calc[k]['RMS_meV'],r['metrics'][k]['RMS_meV'],atol=1e-8)
  ks=np.array(list(itertools.product(np.arange(16)/16,np.arange(16)/16,[0.])))
  with h5py.File(out/'H_k_wann.h5') as hf:h=read_complex(hf['H_k_wann']).transpose(0,2,1)
  delta=float(np.max(abs(model.bands(ks)-np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2))))
  assert delta<1e-9;checks[f'{name}/{seed}']=delta
  runrows.append([m,seed,r['Omega']]+[r['metrics'][k]['RMS_meV'] for k in kinds]+['是' if r['converged'] else '否',r['gradient'],r['MLWF_seconds'],r['stop']])
  bands.append([m,seed]+r['metrics']['per_band_RMS_meV'])
 # Selection is solely final Omega and seed, without error/convergence filtering.
 good=[r for r in rr if not r['failed']]
 picked=min(good,key=lambda r:(r['Omega'],r['seed'])) if good else None
 summary=dict(selected_seed=picked['seed'] if picked else None,successful_count=len(good),expected_single_defined=len(good)==6,distributions={})
 if picked:
  selection.append([m,picked['seed'],picked['Omega']]+[picked['metrics'][k]['RMS_meV'] for k in kinds]+['是' if picked['converged'] else '否'])
 if len(good)==6:
  for k,label in zip(kinds,labels):
   vals=np.array([r['metrics'][k]['RMS_meV'] for r in rr]);chosen=picked['metrics'][k]['RMS_meV'];mean=float(vals.mean());stats=dict(values=vals.tolist(),mean=mean,median=float(np.median(vals)),minimum=float(vals.min()),maximum=float(vals.max()),sample_std=float(vals.std(ddof=1)),selected=chosen,selected_minus_single_mean=chosen-mean,relative_reduction_percent=100*(mean-chosen)/mean)
   summary['distributions'][k]=stats;distribution.append([m,label,mean,stats['sample_std'],stats['median'],stats['minimum'],stats['maximum'],chosen,chosen-mean,stats['relative_reduction_percent']])
 summaries[m]=summary
table('自动选出的B16锚点与列',['材料','锚点k','所选列'],[[j['material'],str(j['expected_anchor']),','.join(map(str,j['expected_columns']))] for j in reg['jobs'].values()])
table('六初始化逐次终点',['材料','种子','Ω Å²','全目标RMS meV','Ef±2 RMS meV','其余RMS meV','梯度收敛','梯度∞范数','MLWF秒','停止原因'],runrows)
table('仅按最小Ω选中的结果',['材料','选中种子','Ω Å²','全目标RMS meV','Ef±2 RMS meV','其余RMS meV','梯度收敛'],selection)
table('误差分布及单次初始化期望对照',['材料','误差分区','单次期望=六次均值meV','样本标准差meV','中位数meV','最小meV','最大meV','最小Ω选中误差meV','选中−期望meV','相对降低%'],distribution)
lines.extend(['','单次期望为本批六个种子等概率取一次的经验均值。最小/最大误差仅描述分布，不参与选择。相对降低为(单次期望−选中误差)/单次期望，负值表示选中结果更差。每材料仅一批，不报告跨独立批次的统计收益。'])
for m in summaries:
 n=reg['materials'][m]['grids']['16']['B']['common_target_count'];o=reg['materials'][m]['grids']['16']['B']['common_target_offset']
 for start in range(0,n,8):table(f'{m}逐带误差{start+1}–{min(n,start+8)}',['材料','种子']+[f'T{i+1}/AO{o+i+1} RMS meV' for i in range(start,min(n,start+8))],[r[:2]+r[2+start:2+min(n,start+8)] for r in bands if r[0]==m])
table('已有终点按固定配置分层',['配置','终点数','收敛数','Spearman'],[[name,s['n'],s['converged'],s['spearman']] for name,s in old['by_config'].items()])
lines.extend(['','![已有终点](existing-omega-vs-error.png)','','![六初始化分布](multistart-distribution.png)'])
lines.append('\n本批全目标误差对照：ZrS2由六次均值14.4844 meV降至最小Ω选中者1.82236 meV；GaS由均值8.61826 meV升至11.6266 meV，最小Ω恰好选中本批全目标误差最大的终点。12次均构造成功、均未达到梯度阈值，这些是固定600秒预算后的终点比较。\n')
(DEST/'TABLES.md').write_text('\n'.join(lines)+'\n')
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
dump(DEST/'results.json',dict(receipts=receipts,summary=summaries,selection_rule=reg['selection'],single_expectation=reg['single_initialization_expectation']))
dump(DEST/'validation.json',dict(run_count=len(receipts),validated_endpoints=len(checks),training_roundtrip_max_abs_eV=checks,source_endpoint_sha256=hashes,existing_source_sha256=old['source_sha256'],original_input_hashes_verified=True,config_and_automatic_anchor_columns_verified=True,development_kpoints_sha256=hashlib.sha256(qfile.read_bytes()).hexdigest(),development_metric_recomputed=True))
from openpyxl import Workbook
w=Workbook();w.remove(w.active)
for i,(title,(heads,rows)) in enumerate(tables.items()):
 ws=w.create_sheet((str(i)+' '+title)[:31]);ws.append(heads)
 for row in rows:ws.append(row)
 ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
ws=w.create_sheet('已有75终点');ws.append(['来源','运行键','材料','网格','配置','种子','Ω','全目标RMS meV','收敛'])
for r in old['rows']:ws.append([r[k] for k in ['source','key','material','mesh','config','seed','Omega','RMS_meV','converged']])
w.save(DEST/'multistart-omega.xlsx')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,5,figsize=(17,3.8),constrained_layout=True)
for ax,(m,s) in zip(axes,old['by_material'].items()):
 rows=[r for r in old['rows'] if r['material']==m]
 for mesh,marker in [(12,'o'),(16,'^')]:
  a=[r for r in rows if r['mesh']==mesh];ax.scatter([r['Omega'] for r in a],[r['RMS_meV'] for r in a],s=22,marker=marker,label=f'{mesh}x{mesh}')
 ax.set_title(f"{m}: n={s['n']}, rho={s['spearman']:.3f}");ax.set_xlabel('Total spread (Angstrom squared)');ax.set_ylabel('All-target RMS (meV)');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.savefig(DEST/'existing-omega-vs-error.png',dpi=170);fig.savefig(DEST/'existing-omega-vs-error.pdf');plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
for row,(m,summary) in enumerate(summaries.items()):
 for col,(k,label) in enumerate(zip(kinds,['All target','Reference Ef +/- 2 eV','Other target'])):
  ax=axes[row,col];rr=[receipts[f'{m}-B16/{seed}'] for seed in reg['seeds']];vals=[r['metrics'][k]['RMS_meV'] for r in rr if not r['failed']];goodseeds=[i+1 for i,r in enumerate(rr) if not r['failed']]
  ax.scatter(goodseeds,vals,color='tab:blue',label='Initialization')
  if summary['selected_seed'] is not None:
   i=reg['seeds'].index(summary['selected_seed']);r=rr[i];ax.scatter([i+1],[r['metrics'][k]['RMS_meV']],marker='*',s=200,color='tab:red',label='Minimum Omega',zorder=3)
  if len(vals)==6:ax.axhline(np.mean(vals),color='gray',linestyle='--',label='Single-init empirical mean')
  ax.set_title(f'{m}: {label}');ax.set_xlabel('Seed index (01-06)');ax.set_ylabel('RMS error (meV)');ax.set_xticks(range(1,7));ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.savefig(DEST/'multistart-distribution.png',dpi=170);fig.savefig(DEST/'multistart-distribution.pdf');plt.close(fig)
for name in ['existing.py','run.py','report.py']:shutil.copy2(D/name,DEST/name)
assert len(receipts)==12
print('PASS',len(receipts),'receipts',len(checks),'validated endpoints',flush=True)
print(json.dumps(summaries,indent=2),flush=True)
