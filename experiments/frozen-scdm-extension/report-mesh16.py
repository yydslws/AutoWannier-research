"""Report all fixed GaS grid seeds with the same already-opened evaluation points."""
import json,os,re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
B=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119';N=B/'GaS-mesh16'
new=json.loads((N/'results.json').read_text());old=json.loads((B/'holdout-results.json').read_text())['GaS']
supp=json.loads((B/'exact-mlwf/supplemental-results.json').read_text())
rows=[]
for grid in [12,16]:
 for arm in ['direct','frozen']+[f'mlwf-{seed}' for seed in range(2026111941,2026111944)]:
  if grid==16:
   row=next(x for x in new if x['arm']==arm);metrics=row['metrics'];d=row['diagnostics'];out=N/arm
  elif arm in ('direct','frozen'):
   row=next(x for x in old if x['arm']==arm);metrics=row['metrics'];out=B/'runs/GaS'/arm;d=json.loads((out/'disentangle-report.json').read_text())
  else:
   seed=int(arm[5:]);row=next(x for x in supp if x['material']=='GaS' and x['mode']=='midpoint' and x['seed']==seed);metrics=row['metrics'];d=row['diagnostics'];out=Path(row['output'])
  entry=dict(grid=grid,arm=arm,metrics={k:metrics[k] for k in ['all_target','Ef_pm2','outside_Ef_pm2']},
   gradient=d.get('MLWF_projected_gradient_inf'),converged=d.get('MLWF_converged'),seconds=d.get('MLWF_seconds'),
   orthogonality=d['orthonormality_error'],frozen_error=d['final_frozen_projector_error'],subspace_change=d['subspace_change_after_MLWF'])
  if arm.startswith('mlwf'):
   logfile=N/(arm+'.log') if grid==16 else (out/'solve.log' if (out/'solve.log').exists() else B/(out.name+'.log'))
   matches=re.findall(r'Iterations:.*?([0-9]+)',logfile.read_text())
   entry['iterations']=int(matches[-1]) if matches else None
  rows.append(entry)
audits={}
for grid,p in [(12,B/'exact-mlwf/GaS-midpoint-endpoints'),(16,N/'endpoint-audit')]:
 audits[str(grid)]=dict(diagonals=json.loads((p/'endpoint-diagonals.json').read_text()),scan=json.loads((p/'overlap-scan.json').read_text()))
summary=dict(rows=rows,audits=audits)
(N/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
text=['# GaS 12×12 → 16×16 固定参数加密诊断\n',
'复用已打开的200留出点；没有新选参。midpoint重叠，μ/σ、nw16、offset12、Ef±2冻结补足、legacy规范、native优化器、600秒软限及三个种子均不变。最优锚点/公共列按原规则在新训练网格重算。\n',
'| 网格 | 方法/种子尾号 | 全部目标带 | Ef±2 | 远离Ef | 投影梯度∞ | 收敛 |\n|---|---|---:|---:|---:|---:|---|']
for row in rows:
 arm={'direct':'直接SCDM','frozen':'冻结补足'}.get(row['arm'],'MLWF '+row['arm'][-2:]);m=row['metrics'];g=row['gradient']
 text.append(f"| {row['grid']}×{row['grid']} | {arm} | {m['all_target']['RMS_meV']:.3f} | {m['Ef_pm2']['RMS_meV']:.3f} | {m['outside_Ef_pm2']['RMS_meV']:.3f} | {g:.3g} | {'是' if row['converged'] else '否'} |" if g is not None else f"| {row['grid']}×{row['grid']} | {arm} | {m['all_target']['RMS_meV']:.3f} | {m['Ef_pm2']['RMS_meV']:.3f} | {m['outside_Ef_pm2']['RMS_meV']:.3f} | — | — |")
text+=['\n误差单位meV RMS；所有种子均报告，不挑最佳。\n','| 网格 | 种子尾号 | 最小绝对对角元 | 小于1e-6个数 | 优化秒数 | 迭代数 |\n|---|---:|---:|---:|---:|---:|']
for grid in [12,16]:
 for row,diag in zip([r for r in rows if r['grid']==grid and r['arm'].startswith('mlwf')],audits[str(grid)]['diagonals']):
  text.append(f"| {grid}×{grid} | {row['arm'][-2:]} | {diag['min_abs_diagonal']:.3g} | {diag['count_abs_diagonal_below_1e_minus6']} | {row['seconds']:.1f} | {row['iterations']} |")
text+=['\n| 网格 | 全AO空间最大奇异值 | 冻结子空间最大奇异值 |\n|---|---:|---:|']
for grid in [12,16]:
 a=audits[str(grid)]['scan'];text.append(f"| {grid}×{grid} | {a['full_AO']['max_singular']:.9f} | {a['frozen_subspace']['max_singular']:.9f} |")
text+=['\n600秒为优化器软时限、900秒外层硬限；网格加密使每步更昂贵，迭代数不同。这里只检验相同时间预算，没有自动延时。所有最终正交/冻结/固定子空间误差均应<1e-8，原数值见AW_DATA/GaS-mesh16/comparison.json。',
'\n输出、输入收据、不可变代码快照、模型与运行日志保留在`$AW_DATA/frozen-scdm-extension-20261119/GaS-mesh16`。']
(ROOT/'experiments/frozen-scdm-extension/GaS-MESH16.md').write_text('\n'.join(text)+'\n')
# Compact conclusions only, no model arrays or full scans in Git.
(ROOT/'experiments/frozen-scdm-extension/GaS-mesh16-summary.json').write_text(json.dumps(rows,indent=2)+'\n')
print('\n'.join(text))
