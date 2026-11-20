import json,sys,shutil,hashlib,itertools
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr,spearmanr
import os
D=Path(os.environ.get("AW_ANCHOR_WORKDIR","/home/public/dftcourse3/liwensheng/autowannier-data/anchor-sensitivity-dev-20261120"))
DEST=Path(os.environ.get('AW_ANCHOR_REPORT_DIR',str(D.parent.parent/'AutoWannier/experiments/anchor-sensitivity')));DEST.mkdir(exist_ok=True)
reg=json.loads((D/'registration.json').read_text());ranking=json.loads((D/'ranking.json').read_text())
assert len(ranking)==256 and len({r['anchor_index'] for r in ranking})==256
assert ranking==sorted(ranking,key=lambda r:(-r['min_eigenvalue'],r['anchor_index']))
base=reg['materials']['ZrS2']['grids']['16']['B']
meta=reg['materials']['ZrS2']
for fn,h in meta['input_sha256'].items():
 assert hashlib.sha256((Path(meta['inputs'])/fn).read_bytes()).hexdigest()==h
devfile=D/'code/experiments/scdm-entanglement/configs/development-kpoints.json'
assert len(json.loads(devfile.read_text()))==224
for job in reg['jobs'].values():
 assert [k for k in set(base)|set(job['config']) if base.get(k)!=job['config'].get(k)]==['scdm_anchor_fixed_index']
sys.path.insert(0,str(D/'code/tools'))
from evaluation import Model,read_complex
import h5py
kinds=['all_target','Ef_pm2','outside_Ef_pm2']
names=['全目标RMS meV','Ef±2 RMS meV','其余RMS meV']
lines=['# ZrS2 B16 锚点敏感性结果','','仅使用训练网格和固定224个开发点。8个锚点×3初始化，600秒MLWF，1800秒外层。排名选择、判据与误差定义见 [SUMMARY.md](SUMMARY.md)。列号与锚点索引均为1起始，k为分数倒格坐标。']
tables={}
def fmt(x):
 if x is None:return '—'
 if isinstance(x,float):return f'{x:.9g}'
 return str(x).replace('|','/')
def tab(title,headers,rows):
 tables[title]=(headers,rows)
 lines.extend(['','## '+title,'','| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|'])
 lines.extend('| '+' | '.join(map(fmt,row))+' |' for row in rows)
allreceipts={};anchorrows=[];runrows=[];bandrows=[];aggregates=[];validation={};unique={};columnsets={}
for name,j in reg['jobs'].items():
 cols=tuple(j['expected_columns']);group=unique.setdefault(cols,len(unique)+1);setgroup=columnsets.setdefault(tuple(sorted(cols)),len(columnsets)+1)
 anchorrows.append([j['rank'],j['anchor_index_1based'],str(j['actual_anchor_k']),j['criterion'],','.join(map(str,cols)),group,setgroup])
 errors=[]
 for seed in reg['seeds']:
  out=D/'runs'/name/str(seed);r=json.loads((out/'receipt.json').read_text());allreceipts[f'{name}/{seed}']=r
  cfg=json.loads((out/'config.json').read_text())
  assert cfg==dict(j['config'],mlwf_initial_global_seed=seed)
  if r['failed']:
   runrows.append([j['rank'],seed]+[None]*3+['构造/运行失败',None,None,None,r.get('error','')]);continue
  assert r['columns']==list(cols) and np.allclose(r['anchor'],j['actual_anchor_k'])
  err=[r['metrics'][k]['RMS_meV'] for k in kinds];errors.append(err)
  runrows.append([j['rank'],seed]+err+['是' if r['converged'] else '否',r['gradient'],r['MLWF_seconds'],r['Omega'],r['stop']])
  bandrows.append([j['rank'],seed]+r['metrics']['per_band_RMS_meV'])
  ks=np.array(list(itertools.product(np.arange(16)/16,np.arange(16)/16,[0.])))
  with h5py.File(out/'H_k_wann.h5') as f:h=read_complex(f['H_k_wann']).transpose(0,2,1)
  delta=float(np.max(abs(Model(out,mesh=16).bands(ks)-np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2))))
  assert delta<1e-9
  validation[f'{name}/{seed}']=delta
 if len(errors)==3:
  e=np.array(errors);aggregates.append(dict(rank=j['rank'],criterion=j['criterion'],mean=e.mean(axis=0).tolist(),std=e.std(axis=0,ddof=1).tolist(),column_group=group))
tab('所选锚点判据和列',['排名','网格索引','锚点k','最小Gram本征值','所选AO列','同列序列组','同列集合组'],anchorrows)
tab('三初始化逐次结果',['排名','种子']+names+['梯度收敛','梯度∞范数','MLWF秒','总展宽Å²','停止原因'],runrows)
tab('三个初始化均值与样本标准差',['排名','判据值']+[n+' 均值' for n in names]+[n+' 标准差' for n in names],[[a['rank'],a['criterion']]+a['mean']+a['std'] for a in aggregates])
for start in [0,7]:
 tab(f'逐带误差T{start+1}–T{start+7}',['排名','种子']+[f'T{i+1}/AO{i+5} RMS meV' for i in range(start,start+7)],[r[:2]+r[2+start:2+start+7] for r in bandrows])
correlations=[]
if len(aggregates)==8:
 x=np.array([a['criterion'] for a in aggregates])
 for k,n in enumerate(names):
  y=np.array([a['mean'][k] for a in aggregates])
  correlations.append(dict(metric=kinds[k],pearson=float(pearsonr(x,y).statistic),pearson_log10=float(pearsonr(np.log10(x),y).statistic),spearman=float(spearmanr(x,y).statistic)))
tab('判据与三种子平均误差的描述相关',['误差','Pearson(判据)','Pearson(log10判据)','Spearman'],[[names[i],c['pearson'],c['pearson_log10'],c['spearman']] for i,c in enumerate(correlations)])
lines.extend(['','![判据与开发误差](criterion-vs-error.png)','',f'8个锚点包含{len(unique)}个不同的有序选列序列、{len(columnsets)}个不同的列集合。相关系数以锚点为统计单位，样本是按排名挑选的8点；同分及重复列保留。负相关表示较大判据值对应较小误差。此处相关不代表全部256点的误差关系，也不能据此作因果判断。'])
lines.append('\n本次8点样本未呈现判据越大、误差越小的单调关系：全目标RMS的Spearman为0.1091；排名128/129的三种子均值约1.74 meV，排名1约39.42 meV，排名240约83.26 meV。24次均构造成功、均未达到梯度阈值，且若干锚点初始化波动较大，因此这里描述的是固定600秒预算后的终点误差。\n')
(DEST/'TABLES.md').write_text('\n'.join(lines)+'\n')
def dump(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
dump(DEST/'ranking.json',ranking);dump(DEST/'registration.json',reg)
dump(DEST/'results.json',dict(receipts=allreceipts,aggregates=aggregates,correlations=correlations,ordered_column_groups=len(unique),unordered_column_groups=len(columnsets)))
source_hashes={str(p.relative_to(D)):hashlib.sha256(p.read_bytes()).hexdigest() for p in D.glob('runs/*/*/*') if p.name in ['config.json','receipt.json','H_k_wann.h5','disentangle-report.json']}
dump(DEST/'validation.json',dict(full_256_ranking_verified=True,only_fixed_anchor_changed=True,original_input_hashes_verified=True,development_kpoints_sha256=hashlib.sha256(devfile.read_bytes()).hexdigest(),source_endpoint_sha256=source_hashes,run_count=len(allreceipts),success_count=len(validation),development_points=224,training_roundtrip_max_abs_eV=validation))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
for i,ax in enumerate(axes):
 for a in aggregates:
  ax.errorbar(a['criterion'],a['mean'][i],yerr=a['std'][i],fmt='o',capsize=3,color='tab:blue')
  ax.annotate(str(a['rank']),(a['criterion'],a['mean'][i]),xytext=(4,5 if a['rank']%2 else -12),textcoords='offset points',fontsize=8)
 ax.set_xscale('log');ax.set_xlabel('Minimum Gram eigenvalue')
 ax.set_ylabel('Development RMS error (meV)')
 ax.set_title(['All target states','Reference Ef ± 2 eV','Other target states'][i])
 ax.grid(alpha=.25)
fig.suptitle('ZrS2 B16: mean ± sample SD over three initializations; labels are anchor ranks')
fig.savefig(DEST/'criterion-vs-error.png',dpi=180)
fig.savefig(DEST/'criterion-vs-error.pdf')
plt.close(fig)

from openpyxl import Workbook
wb=Workbook();wb.remove(wb.active)
for i,(title,(heads,rows)) in enumerate(tables.items()):
 ws=wb.create_sheet((str(i)+' '+title)[:31]);ws.append(heads)
 for row in rows:ws.append(row)
 ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
 for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=24
ws=wb.create_sheet('全部256锚点排序');ws.append(['排名','网格索引','k','判据值','选列'])
for r in ranking:ws.append([r['rank'],r['anchor_index'],str(r['k']),r['min_eigenvalue'],str(r['columns'])])
wb.save(DEST/'anchor-sensitivity.xlsx')
for f in ['rank.jl','run.py','launch.py','report.py']:shutil.copy2(D/f,DEST/f)
shutil.copy2(D.parent/'auto-rule-diagnostics-dev-20261120/code/scdm_entanglement.jl',DEST/'fixed-anchor-scdm_entanglement.jl')
assert len(allreceipts)==24
print('PASS',len(allreceipts),'receipts',len(validation),'successful endpoints',len(unique),'column groups')
