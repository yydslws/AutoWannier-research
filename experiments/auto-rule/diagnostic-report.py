import sys,json,shutil,hashlib,subprocess
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;REPO=D.parent.parent/'AutoWannier';DEST=REPO/'experiments/auto-rule';reg=json.loads((D/'registration.json').read_text());rank=json.loads((D/'rank-diagnosis.json').read_text());A=json.loads((D/'A-metrics.json').read_text())
lines=['# Auto-rule 锚点、冻结对齐秩与现有A指标','','只使用训练网格和224个开发点，未访问盲测。现有A终点与原ZrS2锚点只读；MoS2/MoTe2原B的秩诊断只重建矩阵、不优化。新增9配置各3初始化，共27次，600秒MLWF、1800秒外层、g≤1e-6。Mo修正覆盖12×12与16×16；每项只改指定参数，不将两种修正叠加。', '', 'ZrS2固定锚点保留B16其余参数，仅限制QR候选锚点索引；该只用于诊断的适配在独立求解器副本，补丁入库，不改变公共求解器。最近点按周期倒空间Cartesian欧氏距离选择，同距取最小网格索引。', '', '秩诊断重建原冻结补足：Q=[F,自由补足]，A=X[:,所选列]，T=Q†A；阈值tol=1e-12 max(1,smax(T))与原代码相同。SVD左零奇异向量给出Q基中的缺失方向，映射回原始能带；冻结态参与度=Σ_null |u_left(frozen_state,null)|²。它说明冻结态在不可对齐线性组合中的贡献，不意味着每个有非零参与度的态单独不可表示；简并能带与零空间基可旋转。JSON保存全部坏k点、全部冻结态、缺失方向与轨道成分，主表列每网格三个最小奇异值点及其显著参与态。轨道成分均为Löwdin AO壳层权重。', '', 'A指标：每材料每网格一行；收敛按三个种子顺序21/22/23，误差比例=最高3条固定目标带的Σ|ΔE|²/全部目标Σ|ΔE|²；给逐种子百分比和均值。极化/附加径向占比来自参考AO最高3条目标态在同一224开发点的Löwdin权重，按k和三带等权平均，不是模型额外带占比。该参考量对训练网格/初始化相同。数值基函数分类明确列出，非仅由“径向序号”赋原子主量子数：r>1视为附加径向，但Zr/Mo s-r2为物理5s、排除；S/Se第一d为极化；Ga/Sn/Te第一d为半芯、排除。完整壳层清单见A-metrics.json。']
tables={}
def fmt(x):
 if x is None:return '—'
 if isinstance(x,float):return f'{x:.8e}' if 0<abs(x)<.001 else f'{x:.8f}'
 return str(x).replace('|','/')
def table(title,headers,rows):
 tables[title]=(headers,rows);lines.extend(['',title,'','| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|',*['| '+' | '.join(fmt(x) for x in r)+' |' for r in rows]])
table('ZrS2原锚点和所选AO列',['组','网格','锚点k','锚点1起始索引','选列(1起始)','最小Gram本征值'],[[r['arm'],r['mesh'],str(r['k']),r['anchor_index'],','.join(map(str,r['columns'])),r['min_eigenvalue']] for r in reg['anchors']])
j=reg['jobs']['ZrS2-B16-anchor12'];table('ZrS2固定锚点映射',['请求k','实际k','实际索引','距离Å^-1'],[[str(j['requested_anchor_k']),str(j['actual_anchor_k']),j['anchor_index_1based'],j['periodic_cartesian_distance_inverse_A']]])
lines.extend(['','原B矩阵诊断：冻结态在选列矩阵中的行块本身满秩；坏点的对齐零方向几乎完全位于自由补足部分，不能点名某条冻结态是缺失态。表中列出的冻结态只是各代表点中参与度最大的三条，绝对参与度仍很小；同时保存其Löwdin轨道成分。补足Q的非正交误差另列，说明不只是删除壳层导致单条冻结态消失。'])
summary=[];states=[];directions=[]
def comps(weights,n=5):return '；'.join(f'{k}:{100*v:.4f}%' for k,v in sorted(weights.items(),key=lambda x:-x[1])[:n])
for key,r in rank.items():
 m,mesh=key.split('/');summary.append([m,int(mesh),r['bad_k_count'],r['max_rank_deficiency'],r['min_alignment_singular'],min(x['frozen_selected_block_min_singular'] for x in r['bad_points']),max(x['Q_orthogonality_error'] for x in r['bad_points']),max(v['frozen_fraction'] for x in r['bad_points'] for v in x['null_directions']),str(r['anchor_k']),','.join(map(str,r['columns']))])
 for bad in sorted(r['bad_points'],key=lambda b:b['min_singular'])[:3]:
  for st in sorted(bad['frozen_states'],key=lambda x:-x['null_participation']):
   if st not in sorted(bad['frozen_states'],key=lambda x:-x['null_participation'])[:3]:continue
   states.append([m,int(mesh),bad['k_index_1based'],str(bad['k']),st['raw_AO_band_1based'],st['energy_relative_eV'],st['null_participation'],st['physical_null_participation'],st['selected_row_norm'],st['retained_pool_weight'],comps(st['shell_weights'])])
  for i,v in enumerate(bad['null_directions'],1):directions.append([m,int(mesh),bad['k_index_1based'],str(bad['k']),i,v['singular_value'],v['frozen_fraction'],v['residual_norm'],comps(v['shell_weights'])])
table('原B对齐秩诊断汇总',['材料','网格','坏k点数','最大缺失维数','最小对齐奇异值','冻结选列块最小奇异值','补足Q最大正交误差','缺失方向最大物理冻结权重','锚点','选列'],summary)
table('代表坏点的冻结态参与度',['材料','网格','k序号','k','原AO带号','E-Ef eV','Q坐标零空间参与度','物理冻结态参与度','选列行范数','保留池权重','主要壳层成分'],states)
table('代表坏点的缺失方向',['材料','网格','k序号','k','缺失方向','奇异值','冻结态权重','残差范数','主要壳层成分'],directions)
receipts={};construction=[];errors=[];bands=[];convergence=[]
for name,job in reg['jobs'].items():
 for seed in reg['seeds']:
  out=D/'runs'/name/str(seed);r=json.loads((out/'receipt.json').read_text());receipts[f'{name}/{seed}']=r;cfg=json.loads((out/'config.json').read_text());assert cfg==dict(job['config'],mlwf_initial_global_seed=seed)
  construction.append([name,seed,'是' if r['construction_success'] else '否','失败' if r['failed'] else '完成',r.get('error',''),r['process_seconds']])
  if r['failed']:errors.append([name,seed,None,None,None]);bands.append([name,seed]+[None]*cfg['common_target_count']);convergence.append([name,seed,'失败',None,None,None,None]);continue
  if name=='ZrS2-B16-anchor12':assert np.allclose(r['anchor'],job['actual_anchor_k'])
  errors.append([name,seed]+[r['metrics'][k]['RMS_meV'] for k in ['all_target','Ef_pm2','outside_Ef_pm2']]);bands.append([name,seed]+r['metrics']['per_band_RMS_meV']);convergence.append([name,seed,'是' if r['converged'] else '否',r['gradient'],r['MLWF_seconds'],r['stop'],r['Omega']])
table('修正对照构造结果',['配置','种子','构造成功','终点状态','错误','进程秒数'],construction)
table('新增对照三项误差',['配置','种子','全目标RMS meV','Ef±2 RMS meV','其余RMS meV'],errors)
table('新增对照收敛',['配置','种子','梯度收敛','梯度∞范数','MLWF秒数','停止原因','总展宽Å²'],convergence)
for name,job in reg['jobs'].items():
 n=job['config']['common_target_count'];o=job['config']['common_target_offset']
 for start in range(0,n,8):table(name+f'逐带{start+1}-{min(n,start+8)}',['配置','种子']+[f'T{b+1}/AO{o+b+1} RMS meV' for b in range(start,min(n,start+8))],[r[:2]+r[2+start:2+min(n,start+8)] for r in bands if r[0]==name])
rows=[]
for m in reg['materials']:
 for mesh in [12,16]:
  r=[x for x in A['rows'] if x['material']==m and x['mesh']==mesh];assert len(r)==3;ratio=[100*x['top3_SSE_fraction'] for x in r];rows.append([m,mesh,'/'.join('是' if x['converged'] else '否' for x in r),sum(x['converged'] for x in r),*ratio,float(np.mean(ratio)),100*r[0]['top3_reference_polarization_added_fraction'],','.join(map(str,A['projection'][m]['top3_reference_raw_bands']))])
table('五材料现有A的三个指标',['材料','网格','收敛21/22/23','收敛数','最高3带SSE占比21 %','占比22 %','占比23 %','占比均值 %','最高3带极化附加投影 %','最高3带原AO序号'],rows)
table('极化附加径向分类清单',['材料','纳入的AO壳层'],[[m,','.join(v['classified_shells'])] for m,v in A['projection'].items()])
(DEST/'DIAGNOSTICS-ANCHOR-RANK-A.md').write_text('\n'.join(lines)+'\n')
result=dict(registration=reg,receipts=receipts,construction=construction,errors=errors,per_band=bands,convergence=convergence,A_summary=rows)
(DEST/'diagnostics-results.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
for f in ['rank-diagnosis.json','A-metrics.json']:shutil.copy2(D/f,DEST/f)
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill
from openpyxl.utils import get_column_letter
wb=Workbook();wb.remove(wb.active)
for i,(title,(headers,rr)) in enumerate(tables.items()):
 ws=wb.create_sheet((str(i)+' '+title)[:31]);ws.append(headers)
 for row in rr:ws.append(row)
 ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
 for c in ws[1]:c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='245B78')
 for j in range(1,len(headers)+1):ws.column_dimensions[get_column_letter(j)].width=23
 for row in ws.iter_rows(min_row=2):
  for c in row:
   if isinstance(c.value,float):c.number_format='0.000000E+00' if 0<abs(c.value)<.001 else '0.000000'
wb.save(DEST/'锚点与秩诊断.xlsx')
# Include the exact isolated fixed-anchor change and diagnostic scripts for reproducibility.
patch=subprocess.run(['diff','-u',str(D.parent/'auto-rule-dev-20261120/code/0ecc0209033421fff40d188615eea9c7d26b3fea/scdm_entanglement.jl'),str(D/'code/scdm_entanglement.jl')],capture_output=True,text=True).stdout
(DEST/'diagnostic-fixed-anchor.patch').write_text(patch)
for f in ['rank.jl','Ametrics.py','run.py','report.py']:shutil.copy2(D/f,DEST/('diagnostic-'+f))
base=subprocess.check_output(['git','show','c40276fa72276c202792f20e9640fd477d231eb5:experiments/auto-rule/TABLES.md'],cwd=REPO,text=True)
(DEST/'TABLES.md').write_text(base+'\n\n## 锚点、冻结对齐秩与现有A三个指标\n\n完整表见 [DIAGNOSTICS-ANCHOR-RANK-A.md](DIAGNOSTICS-ANCHOR-RANK-A.md)，[Excel](锚点与秩诊断.xlsx)。\n')
for path,h in A['source_endpoint_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
assert len(receipts)==27
print('PASS:',len(receipts),'receipts; immutable 30 existing A endpoints;',len(rows),'A indicator rows')
