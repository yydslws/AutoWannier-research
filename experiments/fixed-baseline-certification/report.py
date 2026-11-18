"""Collect the 13 fresh end-to-end cases into reviewable certification evidence."""
from pathlib import Path
import json,os
ROOT=Path(__file__).resolve().parents[2];runs=Path(os.environ['AW_RUNS'])/'certification-exact'
plan=json.loads((Path(__file__).parent/'configs/plan.json').read_text());rows=[json.loads((runs/c['id']/'comparison.json').read_text()) for c in plan['cases']]
assert all(r['exact_iterations'] and all(a['iterations']==r['iteration_target'] for a in r['layers'].values()) for r in rows)
def num(x):return '空窗' if x is None else f'{x:.8g}'
def pair(r,key):return ' → '.join(num(r['layers'][l][key]) for l in ('fixed','fixed-eigpair'))
def metric(r,key):return ' → '.join(num(r['layers'][l][key]['RMS_meV']) for l in ('fixed','fixed-eigpair'))
lines=['用户已决定并入 fixed。以下保留并入前的配对认证：2026-11-18，严格固定实际迭代数、单线程、相同种子，13 组均从 AO 输入重新对角化和生成锚点/列；不复用旧 E/V。两层均由 materialize 导出，仅在各自导出副本加相同预算 harness。4 个不运行 MLWF 的 SCDM 案例复用首轮已完成的零步结果。认证运行当时 fixed 分支与 pinned SHA 未改；随后按用户决定以新提交并入。','',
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
lines+=['','在固定 500 步下，SOC 的 Γ 组及 16×16 历史最佳锚点组均未梯度收敛；候选在 16×16 最佳锚点上降低 Ω，却使 Ef ± 2 RMS 从 8.8223 升至 10.4133 meV。没有一致的精度收益；原建议保持旧 fixed，用户随后明确决定并入。','','候选已按用户决定并入 fixed。逐位不同必须结合能带误差和收敛指标评估；U 本身还依赖本征基和规范，不能仅凭 U 不同判断物理改善。完整输入配置、运行器和独立梯度审计在本目录；原始日志及逐数据集比较保存在 `$AW_RUNS/certification-exact/<组>/`（SCDM 首轮原始文件在 `$AW_RUNS/certification/<组>/`）。','']
(runs/'summary.json').write_text(json.dumps(rows,indent=2)+'\n');(runs/'table.md').write_text('\n'.join(lines))
p=Path(__file__).parent/'README.md';s=p.read_text();marker='<!-- end-to-end certification results -->'
start=s.index(marker)+len(marker)
end=s.index('\n## 重跑',start)
s=s[:start]+'\n\n'+'\n'.join(lines)+s[end:]
p.write_text(s)
print('written',runs/'table.md')
