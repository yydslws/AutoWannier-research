"""Render the fixed paired comparison without selecting or changing any model."""
import json,os
from pathlib import Path
import numpy as np
b=Path(os.environ['AW_DATA'])/'scdm-smv-20261119-r2'
s=json.loads((b/'results.json').read_text())
lines=['# SCDM初猜 → 带冻结窗SMV：结果（2026-11-19）','',
'规则先提交4844ff7；运行快照d8b2898。相同开发224点、留出200点、固定模型和窗口，',
'24次运行全部成功导出，原部分工程失败保留在无-r2目录，没有评价或混入统计。',
'留出点此前已在v2打开，本轮仅为探索性复用；没有新增搜索或按本轮误差选窗。','',
'每次四组统一600秒外层上限，A/D内部SMV40秒；均无MLWF。B/C直接构造，',
'D复用历史C种子输出，其历史构造与选参成本另属v2；这里是固定初猜/窗口的条件比较，',
'并非等预算端到端超参数优化比较。种子1901..03代表三个历史窗口；B/C三次为确定性重复。','']
for m,rows in s.items():
 lines+=['## '+m,'','三个窗口中位数（meV）：','',
 '|方法|开发全目标|开发近Ef|留出全目标|留出近Ef|留出远Ef|实际秒/次中位数|',
 '|---|---:|---:|---:|---:|---:|---:|']
 for arm in ('A-smv','B-pao','C-lowdin','D-seeded'):
  rs=[r for r in rows if r['arm']==arm]
  values=[np.median([r['metrics'][split][key]['RMS_meV'] for r in rs]) for split,key in [('development','all_target'),('development','Ef_pm2'),('holdout','all_target'),('holdout','Ef_pm2'),('holdout','outside_Ef_pm2')]]
  values.append(np.median([r['seconds'] for r in rs]));lines+=['|'+arm+'|'+'|'.join(f'{v:.4f}' for v in values)+'|']
 lines+=['','留出配对A/D全部窗口（全目标/近Ef/远Ef RMS，meV）：','',
 '|窗口|A|D|D残差|D严格收敛|','|---|---|---|---:|---|']
 for case in ('2026111901','2026111902','2026111903'):
  a=next(r for r in rows if r['case']==case and r['arm']=='A-smv');d=next(r for r in rows if r['case']==case and r['arm']=='D-seeded')
  fmt=lambda r:'/'.join(f"{r['metrics']['holdout'][k]['RMS_meV']:.4f}" for k in ('all_target','Ef_pm2','outside_Ef_pm2'))
  diag=d['diagnostics']['disentangle'];lines+=[f"|{case}|{fmt(a)}|{fmt(d)}|{diag['projector_residual']:.3g}|{diag['converged']}|"]
lines+=['','## 结论与约束诊断','',
'没有实现同时保留C的远费米精度与A的近费米精度。ZrS2组合D的全目标及远Ef误差',
'回到普通SMV水平，三个窗口的全目标/远Ef误差都略高于A；中位近Ef改善来自不同窗口的',
'误差权衡，逐窗口仅1903近Ef改善，1901/1902反而更差。不能把不同窗口的优点拼成兼得。',
'与C比较，D近Ef改善但远Ef从91.00升至260.36meV。MoTe2 D相对A全目标/近Ef略差，',
'远Ef仅约0.2%差异，不作科学改善结论；也未满足D全目标不高于C且近Ef不高于A的兼得描述。','',
'A/D全部配对活动窗与冻结窗SHA256一致；AO种子映射误差ZrS2 4.44e-10、MoTe2 6.32e-10，',
'S度量正交误差均<1.4e-10。施加冻结约束改变初始子空间的最大投影距离约ZrS2 0.389、',
'MoTe2 0.0518。冻结投影误差均<1e-8。具体每次约束距离见phase-timings.json。','',
'ZrS2 A严格收敛2/3、D2/3，D1902残差2.27e-7（10倍阈值内）；MoTe2 A/D均3/3。',
'未收敛保留，不补跑。冻结态保留不等于所有近Ef目标态都冻结：ZrS2 1901 A/D最小',
'近Ef训练投影覆盖约0.99043/0.99048，其余两个窗口接近1；MoTe2 A/D接近1。',
'直接C相应最小覆盖ZrS2 0.98474、MoTe2 0.99955。无冻结SCDM的局限没有消失，',
'组合新增冻结约束确实保留了指定态，但无法保证SMV优化同时维持C的远Ef子空间。','',
'本轮只检验固定三个窗口和一个C开发赢家，不排除以后联合窗口/初猜策略有用；',
'当前结果不支持直接叠加即可兼得，也不据已复用留出集继续调参。','',
'产物：$AW_DATA/scdm-smv-20261119-r2/results.json（全部训练/开发/留出、每带与max）；',
'model-freeze.json（输出SHA256）；projection-diagnostics.json（近Ef覆盖）；runs/（全部模型与日志）。',
'新增映射/冻结约束回归8项、SCDM Python开关3项及现有Julia单元通过；完整仓库structured23项通过。',
'旧首次快照测试无法导出历史基线而失败，随后仅在快照跑不依赖Git历史的测试；数值实现不变。',
'工程重启修正Dict审计类型，原作业2006720/2006721中止，r2四组全重跑；',
'r2作业2006726/2006727、统一评分2006728退出0。']
Path(__file__).with_name('RESULTS.md').write_text('\n'.join(lines)+'\n')
