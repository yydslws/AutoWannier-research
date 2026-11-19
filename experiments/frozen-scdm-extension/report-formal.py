import json,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];B=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119/final-holdout'
r=json.loads((B/'results.json').read_text())
s=['# 正式结果：全新1000点留出\n',
'点集seed2026111961；统一12×12 midpoint、原参数与legacy冻结规范，模型及全部种子哈希在评估前登记提交7665169。新点排除仓库旧点及12/16训练点，不做参数/网格/种子重选。此表取代之前200点评估作为正式数值。',
'\n单位meV RMS。MLWF为所有固定种子的RMS算术均值，括号为最小–最大；未挑最好种子。Ef分类由AO参考能量决定，远Ef为固定目标带中Ef±2之外。\n',
'| 材料 | 方法 | 全部目标带 | Ef±2 | 远离Ef | MLWF收敛 |\n|---|---|---:|---:|---:|---|']
for m,rows in r.items():
 for arm in ['direct','frozen','MLWF']:
  a=[x for x in rows if x['arm']==arm];v=[]
  for k in ['all_target','Ef_pm2','outside_Ef_pm2']:
   z=[x['metrics'][k]['RMS_meV'] for x in a];v.append(f'{np.mean(z):.3f}'+(f' ({min(z):.3f}–{max(z):.3f})' if arm=='MLWF' else ''))
  label={'direct':'直接SCDM','frozen':'冻结补足','MLWF':'冻结补足+MLWF'}[arm]
  conv=f"{sum(bool(x['converged']) for x in a)}/{len(a)}" if arm=='MLWF' else '—'
  s.append('| '+m+' | '+label+' | '+' | '.join(v)+' | '+conv+' |')
s+=['\n## 全部种子与最大误差\n','| 材料 | 方法/种子 | 全目标最大误差 | 近Ef最大误差 | 远Ef最大误差 | 梯度∞ |\n|---|---|---:|---:|---:|---:|']
for m,rows in r.items():
 for x in rows:
  v=[x['metrics'][k]['max_meV'] for k in ['all_target','Ef_pm2','outside_Ef_pm2']]
  label=x['arm']+(f"-{x['seed']}" if x['seed'] else '')
  s.append(f"| {m} | {label} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} | "+(f"{x['gradient']:.3g}" if x['gradient'] is not None else '—')+' |')
s+=['\n正式结果：冻结补足+MLWF在五材料远Ef误差均低于直接SCDM；MoTe2/MoS2/SnSe2均3/3收敛，ZrS2为0/2、GaS为0/3，因此后两者只代表固定预算终点改善。冻结补足单独对GaS的全目标/远Ef误差在新点上反而升高，不能声称冻结补足单独普适改善；完整的固定种子结果和逐带误差保留。',
'\n本轮没有新优化；新留出只用于重新评估先前固定的24个模型。ZrS2第三种子原因异常停止未运行，GaS已按用户要求补足三次；未把16网格或精确PAO诊断混入正式表。输入/模型SHA核验与约束检查通过，评估完成返回0。',
'\n近零定位的材料差异见[FREEZE-BOUNDARIES.md](FREEZE-BOUNDARIES.md)：ZrS2两个链接均跨冻结数边界，GaS12三个均不跨边界，因此不支持统一的冻结数跳变解释；先记局限，不修改方法。',
'\n完整每种子RMS、最大误差、逐带误差与开启回执在`$AW_DATA/frozen-scdm-extension-20261119/final-holdout`，冻结模型清单在configs/formal-models.json。']
(ROOT/'experiments/frozen-scdm-extension/FORMAL-RESULTS.md').write_text('\n'.join(s)+'\n')
(ROOT/'experiments/frozen-scdm-extension/formal-summary.json').write_text(json.dumps(r,indent=2)+'\n')
print('\n'.join(s[:20]))
