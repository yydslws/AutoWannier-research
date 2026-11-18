"""Collect the 13 fresh end-to-end cases into reviewable certification evidence."""
from pathlib import Path
import json,os
ROOT=Path(__file__).resolve().parents[2];runs=Path(os.environ['AW_RUNS'])/'certification-exact'
plan=json.loads((Path(__file__).parent/'configs/plan.json').read_text());rows=[json.loads((runs/c['id']/'comparison.json').read_text()) for c in plan['cases']]
assert all(r['exact_iterations'] and all(a['iterations']==r['iteration_target'] for a in r['layers'].values()) for r in rows)
def num(x):return '空窗' if x is None else f'{x:.8g}'
def pair(r,key):return ' → '.join(num(r['layers'][l][key]) for l in ('fixed','fixed-eigpair'))
def metric(r,key):return ' → '.join(num(r['layers'][l][key]['RMS_meV']) for l in ('fixed','fixed-eigpair'))
lines=['认证结果待用户决定。2026-11-18，严格固定实际迭代数、单线程、相同种子，13 组均从 AO 输入重新对角化和生成锚点/列；不复用旧 E/V。两层均由 materialize 导出，仅在各自导出副本加相同预算 harness。4 个不运行 MLWF 的 SCDM 案例复用首轮已完成的零步结果。fixed 分支与 pinned SHA 未改。','',
'“best”指旧计划固定下来的锚点；本轮配置锚点保持不变，另行比较重新搜索的推荐锚点。迭代数取旧 13 组计划的 iterations：SOC14 MLWF 各 500 步，消融各 190/1155/269/358/338 步；SCDM 为 0 步。禁用 x/f/g 提前停止（负无穷阈值防止浮点值恰相等也触发停止），时间预算为 Inf（Slurm 每作业硬限 1 小时），不会因机器速度截断优化。每层每个阶段都重置相同随机种子。逐位比较是数据集 dtype、shape 和原始字节比较，未使用容差。','',
'| 组 | 实际步数（两层相同） | H/S/U 逐位相同 | Ω fixed → 候选 | 梯度 fixed → 候选 | Ef ± 2 RMS meV fixed → 候选 | 全目标 RMS meV fixed → 候选 | 列变 / 推荐锚点变 |','|---|---:|---|---:|---:|---:|---:|---|']
for r in rows:
 bits='/'.join('是' if r['bitwise'][k] else '否' for k in ('H_k_wann','S_k_wann','U_optimized'))
 change='/'.join('是' if r[k] else '否' for k in ('columns_changed','recommended_anchor_changed'))
 lines.append(f"| {r['id']} | {r['iteration_target']} | {bits} | {pair(r,'Omega')} | {pair(r,'gradient_inf')} | {metric(r,'Ef_pm2')} | {metric(r,'all_target')} | {change} |")
lines+=['','锚点及列审计（列为 1-based，保留顺序）：','']
for r in rows:
 a,b=(r['layers'][l] for l in ('fixed','fixed-eigpair'))
 lines.append(f"- `{r['id']}`：配置锚点 `{a['anchor_point']}`；推荐 `{a['recommended_anchor']}` → `{b['recommended_anchor']}`；列 `{a['columns']}` → `{b['columns']}`。")
lines+=['','未将候选并入 fixed。逐位不同必须结合能带误差和收敛指标评估；U 本身还依赖本征基和规范，不能仅凭 U 不同判断物理改善。完整输入配置、运行器和独立梯度审计在本目录；原始日志及逐数据集比较保存在 `$AW_RUNS/certification-exact/<组>/`（SCDM 首轮原始文件在 `$AW_RUNS/certification/<组>/`）。','']
(runs/'summary.json').write_text(json.dumps(rows,indent=2)+'\n');(runs/'table.md').write_text('\n'.join(lines))
p=Path(__file__).parent/'README.md';s=p.read_text();marker='<!-- end-to-end certification results -->'
assert marker not in s
at=s.index('\n## 重跑');s=s[:at]+'\n'+marker+'\n\n'+'\n'.join(lines)+s[at:]
s=s.replace('状态：配置待补（`configs/`）。13 组回归', '状态：已认证试跑（2026-11-18，结果待用户决定）。`configs/plan.json` 冻结相对输入路径和预算；`run.sh INDEX`、`run-case.py INDEX --exact-iterations`、`audit.jl`、`report.py` 为配对运行和汇总脚本，需设置 `$AW_DATA`、`$AW_RUNS`、`$AW_JULIA`、`$AW_PYTHON`，先运行 `prepare-sources.py` 导出带同一等步数外壳的两层至 `$AW_RUNS/certification-exact/sources/{fixed,fixed-eigpair}`，或用 run.sh 自动准备。13 组回归')
p.write_text(s)
print('written',runs/'table.md')
