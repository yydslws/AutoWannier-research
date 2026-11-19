"""Summarize predeclared nearzero-link versus frozen-count diagnostics."""
import json,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];B=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119'
text=['# 近零对角元与冻结带数边界：便宜诊断\n',
'只读取既有模型，未做优化。阈值固定为|N_nn|<1e-6；下表每行是一个无向邻居对，两个反向链接去重。k为分数坐标；全部输出在AW_DATA的boundary-*目录。\n',
'| 材料/网格 | 种子尾号 | k_i → k_j | 冻结数 | 冻结带集合变化 | 最小绝对对角元 |\n|---|---|---|---|---|---:|']
aggregates=[]
for label,name in [('ZrS2/12','boundary-ZrS2'),('GaS/12','boundary-GaS12'),('GaS/16','boundary-GaS16')]:
 rows=json.loads((B/name/'freeze-boundaries.json').read_text())
 for r in rows:
  seed=Path(r['output']).name[-2:] if Path(r['output']).name!='frozen' else 'initial'
  for link in r['nearzero_undirected_links']:
   fmt=lambda k:'('+','.join(f'{x:.4f}' for x in k[:2])+')'
   text.append(f"| {label} | {seed} | {fmt(link['k_i'])} → {fmt(link['k_j'])} | {link['count_i']}↔{link['count_j']} | {'是' if link['set_changes'] else '否'} | {link['min_abs_diagonal']:.3g} |")
  rr=dict(label=label,seed=seed,total=r['total_directed_links'],boundary=r['count_boundary_directed_links'],nearzero=r['nearzero_directed_links'],nearzero_on_boundary=r['nearzero_on_count_boundary'])
  for group in ['all','boundary','nonboundary','nearzero']:
   links=[x for x in r['links'] if group=='all' or (group=='boundary' and x['count_changes']) or (group=='nonboundary' and not x['count_changes']) or (group=='nearzero' and x['nearzero_columns'])]
   v=[x['projector_distance'] for x in links]
   rr[group+'_projector_distance_median']=float(np.median(v)) if v else None
  aggregates.append(rr)
text+=['\n冻结数发生变化的有向链接基率：ZrS2/12为312/864=36.1%，GaS/12为300/864=34.7%，GaS/16为324/1536=21.1%。ZrS2近零独立链接2/2跨边界；GaS/12为0/3，GaS/16为1/3。每个失败终点只有一个无向近零链接，不能把反向对计作额外独立样本。',
'\n各初始冻结补足模型均没有低于1e-6的对角元；近零在这些MLWF终点才出现。子空间内MLWF保持投影不变，因此不能从终点对角元接近零直接推出冻结补足子空间不连续；跨k规范、Wannier列混合也会影响单个对角元。',
'\n结论：ZrS2的两个事件都位于冻结带数变化处，值得作为局部假设保留；样本只有两个，不能认定因果。GaS多数事件的冻结数及冻结带集合均不变化，冻结数变化不是它失败的必要条件；近零对角元与MLWF不收敛暂记为已知局限。本轮不修改冻结补足或优化器。',
'\n辅助的正交AO跨k投影距离（不依赖子空间内规范）已保存，链接上距离非零只是有限步长差异，不构成不连续的证明。']
(ROOT/'experiments/frozen-scdm-extension/FREEZE-BOUNDARIES.md').write_text('\n'.join(text)+'\n')
(ROOT/'experiments/frozen-scdm-extension/boundary-summary.json').write_text(json.dumps(aggregates,indent=2)+'\n')
print('\n'.join(text))
