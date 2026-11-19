"""Scientific report with all arms, repeats, budgets and preregistered outcomes."""
import json,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];BASE=Path(os.environ['AW_DATA'])/'meta-agent-short-20261119';HERE=Path(__file__).parent
rows=json.loads((BASE/'blind-results.json').read_text());summary=json.loads((BASE/'summary.json').read_text())
text=['# SCDM meta-agent：ZrS2 / GaS A/A+/B/C/D 正式结果\n',
'协议见SUMMARY.md：固定共同目标全带误差为主指标，盲测1000点seed2026111972，全部30组优胜配置与90初始化结果/失败回执先冻结再开盲。统一12×12 midpoint、SCDM正交AO最优锚点、冻结补足、子空间MLWF。未使用SMV。',
'\n主统计：每搜索种子的三初始化全目标RMS中位数，再取三个搜索种子的中位数。失败记无限损失，表中“失败”不等于梯度未收敛。近Ef及远Ef也用同样两层中位数；最大误差取全部可用初始化最大值。单位meV。\n',
'| 材料 | 臂 | 全目标RMS | Ef±2 RMS | 远Ef RMS | 最大误差 | 初始化失败 | 梯度收敛 |\n|---|---|---:|---:|---:|---:|---:|---:|']
for m in ['ZrS2','GaS']:
 for arm in ('A','A+','B','C','D'):
  rr=[r for r in rows if r['material']==m and r['arm']==arm];v=[]
  for key in ['all_target','Ef_pm2','outside_Ef_pm2']:
   values=[np.median([float('inf') if r['failed'] else r['metrics'][key]['RMS_meV'] for r in rr if r['search_seed']==seed]) for seed in [2026111901,2026111902,2026111903]];x=np.median(values);v.append('失败' if not np.isfinite(x) else f'{x:.3f}')
  available=[r for r in rr if not r['failed']];maximum=max((r['metrics']['all_target']['max_meV'] for r in available),default=float('inf'))
  text.append(f"| {m} | {arm} | "+' | '.join(v)+f" | {maximum:.3f} | {sum(r['failed'] for r in rr)}/9 | {sum(r['converged'] for r in rr)}/9 |")
text+=['\n## 本轮结论\n',
'ZrS2：D全目标中位数比A/A+降低89.3%，比C降低82.4%；但三个搜索代表值为3.373、3.401、31.854 meV，只有两次有实质改善，第三次退回基线。严格浮点比较记3/3改善，其中一次仅约1e-13 meV，不能算科学收益。D候选失败10/72，而A为0/3，所以预登记总体判据未通过。最大误差仍受退回基线的搜索种子支配，不能只报最好的3.4 meV。',
'GaS：D为17.445 meV，较A/A+的17.190 meV差1.5%，与C的17.445 meV差异仅数值噪声；B为16.137 meV。D三个搜索代表值17.445、9.388、27.277 meV，波动明显，近Ef保护和候选失败率保护均未通过。两材料均不能宣称满足预登记成功条件，也不能宣称规则agent有普遍独立收益。',
'A+在固定mu/sigma下的扩维候选均失败（每材料6/9候选失败），最终都退回原维数，因此A+与A相同。该对照只表明固定连续参数的简单扩维在这里不可行，不能排除重新调mu/sigma后的容量收益；D的优势仍混有连续参数、容量与轨道池变化。',
'短MLWF成功候选ZrS2为208个、GaS为202个，全部跑满40步并因步数上限停止。最终90次复算均无程序/约束失败，梯度收敛仅ZrS2 C为1/9、D为5/9，其余0/9。短代理仍不等于最终随机初始化MLWF目标：例如GaS D/1903开发RMS由短程19.917变为最终中位31.103 meV，不能据短程排序保证最终最优。']
text+=['\n## 容量对照与短MLWF代理\n',
'| 材料 | A→A+相对改善 | A+→D相对改善 | C→D相对改善 |\n|---|---:|---:|---:|']
for m in ['ZrS2','GaS']:
 def gain(a,b):
  x=summary[m][a]['median_RMS_meV'];y=summary[m][b]['median_RMS_meV']
  return '不可用' if x is None or y is None or x==0 else f'{100*(1-y/x):.1f}%'
 text.append(f"| {m} | {gain('A','A+')} | {gain('A+','D')} | {gain('C','D')} |")
text+=['\n正值表示误差下降；A+仅枚举容量，D同时改变连续参数、容量和轨道池。D胜A+需结合D/C和预登记总体判据解释。',
'\n| 材料 | 搜索种子 | 臂 | 选中短MLWF开发RMS | 最终三初始化开发RMS中位数 | 短MLWF步数 | 短MLWF停止原因 |\n|---|---|---|---:|---:|---:|---|']
for m in ['ZrS2','GaS']:
 for seed in [2026111901,2026111902,2026111903]:
  for arm in ('A','A+','B','C','D'):
   r=json.loads((BASE/'runs'/m/str(seed)/arm/'complete.json').read_text());w=r['winner']
   if w is None:continue
   final=np.median([float('inf') if x['failed'] else x['metrics']['all_target']['RMS_meV'] for x in r['repeats']]);short=w['short_MLWF']
   text.append(f"| {m} | {seed} | {arm} | {w['metrics']['all_target']['RMS_meV']:.3f} | {final:.3f} | {short['MLWF_iterations_actual']} | {short['MLWF_stop_reason']} |")
text+=['\n短MLWF从确定性冻结规范出发，最终MLWF重新构造并加三个固定随机酉初始化。因此该表描述代理与最终终点差距，不作重新选参依据。']
text+=['\n## 预登记判据\n']
for m in ['ZrS2','GaS']:
 s=summary[m]['success'];text.append(f"{m}：通过={s['passed']}；D/A相对降低={s['relative_reduction']}；配对改善={s['paired_improved']}/3；盲测近Ef保护={s['near_guard_satisfied']}；候选失败率保护={s['candidate_failure_rate_guard']}；最终模型失败率保护={s['finalist_failure_rate_guard']}；D优于C={s['diagnostic_agent_beats_C']}；D优于A+={s['D_beats_Aplus']}。")
text+=['\nD/A需全目标降低≥30%、至少2/3配对改善、近Ef保护及失败率不高于A同时满足；D不胜C不声称agent独立贡献。未收敛终点的精度仍单独呈现，不能说成MLWF最优精度。',
'\n## 选中配置、预算及候选失败\n','| 材料 | 搜索种子 | 臂 | 动作 | nw | 连续参数mu/sigma/f_lo/f_hi | 候选数 | 候选失败 | 保护拒绝 | 计费秒/3600 |\n|---|---|---|---|---:|---|---:|---:|---:|---:|']
ledgers=[]
for m in ['ZrS2','GaS']:
 for seed in [2026111901,2026111902,2026111903]:
  for arm in ('A','A+','B','C','D'):
   r=json.loads((BASE/'runs'/m/str(seed)/arm/'complete.json').read_text());w=r['winner'];ledgers.append({k:r[k] for k in ['material','arm','search_seed','search_seconds','attempts','failures','guard_rejections','charged_seconds','budget_exceeded']})
   text.append(f"| {m} | {seed} | {arm} | {w['action_id'] if w else '无赢家'} | {w['config']['num_wann'] if w else '—'} | {','.join(f'{x:.4g}' for x in w['theta']) if w else '—'} | {r['attempts']} | {r['failures']} | {r['guard_rejections']} | {r['charged_seconds']:.1f} |")
text+=['\nA是固定规则，只评估一次且不填充预算；A+三个容量候选，B/C/D最多24候选。所有臂同一3600单核秒上限，最终三次MLWF预算相同；实际耗时不同，不宣称完全等时。共享AO/投影/首次编译成本另列；science进程单线程，最终初始化并发但总账按耗时之和记。所有搜索未读盲测点。',
'\n## 全部初始化与容量分层\n',
'| 材料 | 搜索种子 | 臂 | 初始化 | nw | 全目标 | Ef±2 | 远Ef | 最大误差 | 梯度 |\n|---|---|---|---|---:|---:|---:|---:|---:|']
for r in rows:
 if r['failed']:vals=['失败']*5
 else:vals=[f"{r['metrics'][k]['RMS_meV']:.4f}" for k in ['all_target','Ef_pm2','outside_Ef_pm2']]+[f"{r['metrics']['all_target']['max_meV']:.4f}",f"{r['gradient']:.3g}"]
 text.append(f"| {r['material']} | {r['search_seed']} | {r['arm']} | {r['init_seed']} | {r['num_wann']} | "+' | '.join(vals)+' |')
text+=['\n同维数与扩维分开看（描述性分组，不能选择性删去失败或当作预登记总体成功）：\n']
for m,n0 in [('ZrS2',14),('GaS',16)]:
 for arm in 'CD':
  for kind,predicate in [('baseline维数',lambda n:n==n0),('扩维',lambda n:n is not None and n>n0)]:
   rr=[r for r in rows if r['material']==m and r['arm']==arm and predicate(r['num_wann'])];vv=[r['metrics']['all_target']['RMS_meV'] for r in rr if not r['failed']]
   text.append(f"{m}/{arm}/{kind}：初始化数{len(rr)}，可用数{len(vv)}，全目标RMS中位数{np.median(vv) if vv else '不可用'}。")
text+=['\n## 候选短MLWF与容量可行性\n', '| 材料 | 臂 | 成功候选 | 短MLWF收敛 | 实际步数范围 | 停止原因 |\n|---|---|---:|---:|---|---|']
for m in ['ZrS2','GaS']:
 for arm in ('A','A+','B','C','D'):
  events=[]
  for seed in [2026111901,2026111902,2026111903]:events+=json.loads((BASE/'runs'/m/str(seed)/arm/'search-progress.json').read_text())['events']
  ss=[e['short_MLWF'] for e in events if e['success']];steps=[r['MLWF_iterations_actual'] for r in ss];stops={}
  for r in ss:stops[r['MLWF_stop_reason']]=stops.get(r['MLWF_stop_reason'],0)+1
  text.append(f"| {m} | {arm} | {len(ss)} | {sum(r['MLWF_converged'] for r in ss)} | {min(steps) if steps else '—'}–{max(steps) if steps else '—'} | {stops} |")
text+=['\nA+全部容量候选的开发误差/保护/失败原因：\n','| 材料 | 搜索种子 | nw | 全目标 | Ef±2 | 可选 | 失败原因 |\n|---|---|---:|---:|---:|---|---|']
for m in ['ZrS2','GaS']:
 for seed in [2026111901,2026111902,2026111903]:
  for e in json.loads((BASE/'runs'/m/str(seed)/'A+'/'search-progress.json').read_text())['events']:
   met=e['metrics'];a='失败' if met is None else f"{met['all_target']['RMS_meV']:.3f}";n='失败' if met is None else f"{met['Ef_pm2']['RMS_meV']:.3f}"
   text.append(f"| {m} | {seed} | {e['config']['num_wann']} | {a} | {n} | {e['qualified']} | {e['error'] or '—'} |")
text+=['\n离散规则只有误差加权投影/容量排序，不是大模型推理；全AO池/去完整壳层改变真实QR选列资格。额外维数的模型仍按固定band offset取前n0带，不做逐k最优匹配，额外带不混主指标。',
'\n输出、候选轨迹/失败/动作理由/预算/输入与模型指纹：`$AW_DATA/meta-agent-short-20261119`。未按最终MLWF/盲测重新选窗、轨道或种子。已知midpoint收缩性、近零对角元、冻结数边界问题原样保留。']
(HERE/'RESULTS.md').write_text('\n'.join(text)+'\n');(HERE/'results-summary.json').write_text(json.dumps(dict(summary=summary,rows=rows,ledgers=ledgers),indent=2)+'\n')
print('\n'.join(text[:13]))
