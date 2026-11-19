"""Report all registered outcomes, costs, failures and attribution limitations."""
from common import *
rows=json.loads((BASE/'blind-results.json').read_text());summary=json.loads((BASE/'summary.json').read_text());ledger=json.loads((BASE.parent/'meta-agent-llm-20261119/api/ledger.json').read_text())
def med(v):
 x=float(np.median(v));return None if not np.isfinite(x) else x
def show(x):return '失败/不可用' if x is None else f'{x:.4f}'
text=['# Six-candidate full-long E versus random B','', '每候选三个完整长MLWF（600秒软限/770秒进程硬限），开发RMS中位数选优；没有短程代理，没有赢家二次优化。新1000盲点seed2026111975，12选择与36选中初始化+6固定参考终点先冻结再开盲。数值均为meV。','', '| 材料 | 组 | 全目标RMS | Ef±2 RMS | 远Ef RMS | 最大误差 | 失败初始化 | 收敛 |','|---|---|---:|---:|---:|---:|---:|---:|']
for m in ['ZrS2','GaS']:
 if m=='GaS':text += ['| 材料 | 组 | 全目标RMS | Ef±2 RMS | 远Ef RMS | 最大误差 | 失败初始化 | 收敛 |','|---|---|---:|---:|---:|---:|---:|---:|']
 for arm in ['B','E','fixed_transfer']:
  rr=[r for r in rows if r['material']==m and r['arm']==arm];seeds=SEARCH if arm in ARMS else [None];values=[]
  for key in ['all_target','Ef_pm2','outside_Ef_pm2']:
   values.append(med([float('inf') if (x:=med([float('inf') if r['failed'] else r['metrics'][key]['RMS_meV'] for r in rr if r['search_seed']==s])) is None else x for s in seeds]))
  maximum=max([r['metrics']['all_target']['max_meV'] for r in rr if not r['failed']],default=None)
  text.append(f"| {m} | {arm} | "+' | '.join(show(x) for x in values)+f" | {show(maximum)} | {sum(r['failed'] for r in rr)}/{len(rr)} | {sum(r['converged'] for r in rr)}/{len(rr)} |")
 text+=['',f"{m}：E/B相对降低={summary[m]['relative_reduction']}；实质配对改善={summary[m]['paired_improved']}/3；近Ef保护={summary[m]['near_guard']}；失败率保护={summary[m]['failure_guard']}；预登记通过={summary[m]['passed']}。",'']
text += ['', '两材料均通过预登记判据：'+str(all(summary[m]['passed'] for m in ['ZrS2','GaS'])),'']
text+=['ZrS2 在本轮有限预算随机对照中通过（RMS 降低 86.77%）；GaS 仅降低 1.49%，未达 30% 门槛，两材料整体判据未通过。请求隔离审计通过，30 次实际请求未提供已知配方或既往结果。所有 B/E 选中终点均未达到梯度收敛标准（各材料各组 0/9），因此结果只比较预算内终点，不能称为收敛最优解。固定参考 ZrS2 有 2/3 进程超时，无法作稳健强参考比较；GaS 固定参考 RMS 11.3418 meV，仍优于 E。','',
 '后续执行审计发现：声明允许的 mixture 权重被底层配置入口拒绝，B 有 6 条、E 有 2 条候选受影响；失败日志也未完整反馈给 E。因此上面的数值通过仅是实际执行流程的机械判据结果，存在程序接口造成的对照偏差，不能作为大模型贡献的干净证据。原始成绩和失败名额全部保留，没有补候选或重开盲。逐步理由及缺陷见 [E-PROPOSAL-AUDIT.md](E-PROPOSAL-AUDIT.md)；固定配方超时诊断见 [REFERENCE-TIMEOUT-AUDIT.md](REFERENCE-TIMEOUT-AUDIT.md)。','',
 '## 三个搜索代表值及基线','', '| 材料 | 组 | seed1901 | seed1902 | seed1903 | 基线三代表值 | 候选失败 | 总计费秒 |','|---|---|---:|---:|---:|---|---:|---:|']
for m in ['ZrS2','GaS']:
 for arm in ARMS:
  a=summary[m]['arms'][arm];text.append(f"| {m} | {arm} | "+' | '.join(show(x) for x in a['values'])+f" | {a['baseline']} | {a['candidate_failures']}/{a['candidate_attempts']} | {a['charged_seconds']:.1f} |")
text+=['','## 所有候选与选择','', '| 材料 | 搜索种子 | 组 | 候选 | nw | exclude | mu/sigma | 冻结窗 | 三次开发RMS | 可选 | 失败原因 |','|---|---|---|---:|---:|---:|---|---|---|---|---|']
ledgers=[]
for m in ['ZrS2','GaS']:
 for seed in SEARCH:
  for arm in ARMS:
   r=json.loads((BASE/'runs'/m/str(seed)/arm/'complete.json').read_text());ledgers.append(r)
   for e in r['events']:
    c=e['config'];vals=[None if x['failed'] else x['metrics']['all_target']['RMS_meV'] for x in e['receipts']];selected=r['winner'] and r['winner']['index']==e['index'];tag=str(e['index'])+('*' if selected else '')
    text.append(f"| {m} | {seed} | {arm} | {tag} | {c['num_wann'] if c else '—'} | {c['scdm_exclude_bands'] if c else '—'} | {str([c['scdm_mu'],c['scdm_sigma']]) if c else '—'} | {str(c['scdm_frozen_bounds']) if c else '—'} | {vals} | {e['qualified']} | {e['error'] or ('solver failure' if e['invalid'] else '—')} |")
text+=['','星号为开发集选中；失败/保护拒绝仍计六次名额。详细轨道池、理由、所有终点和收敛在results-summary.json及AW_DATA轨迹中。','', '## 全部选中初始化','', '| 材料 | 搜索种子 | 组 | 初始化 | nw | 全目标 | Ef±2 | 远Ef | 最大误差 | 梯度 |','|---|---|---|---|---:|---:|---:|---:|---:|---:|']
for r in rows:
 v=['失败']*5 if r['failed'] else [show(r['metrics'][k]['RMS_meV']) for k in ['all_target','Ef_pm2','outside_Ef_pm2']]+[show(r['metrics']['all_target']['max_meV']),f"{r['gradient']:.3g}"]
 text.append(f"| {r['material']} | {r['search_seed']} | {r['arm']} | {r['init_seed']} | {r['config']['num_wann'] if r['config'] else '—'} | "+' | '.join(v)+' |')
usage=dict(input_tokens=0,output_tokens=0,cached_tokens=0,reasoning_tokens=0)
for call in ledger['calls']:
 u=call.get('usage') or {};usage['input_tokens']+=u.get('input_tokens',0);usage['output_tokens']+=u.get('output_tokens',0);usage['cached_tokens']+=u.get('input_tokens_details',{}).get('cached_tokens',0);usage['reasoning_tokens']+=u.get('output_tokens_details',{}).get('reasoning_tokens',0)
text+=['','## 成本、复现与解释限制','',f"共享API账本共{len(ledger['calls'])}次调用（含历史连通性），保守USD{ledger['charged_upper_usd']:.6f}，tokens={usage}。reasoning是output子集，不重复收费；实扣匹配与未知usage均保留在账本，不以0代替未知。API等待另列。",'','本轮 E 请求只含当前搜索的共同基线和自身诊断，无已知配方、既往结果、其他搜索历史；与 B 使用相同空间和基线。模型仍可能有通用预训练知识，不声称对材料的先验知识为空。B随机在宽混合空间不作可行性修复；若B多数非法，胜出只说明这个有限预算对照，不证明胜过更强的可行性采样/优化器。固定迁移是描述性强参考；E即使胜B但未胜该参考，也不能称超过已知配方。三个搜索种子仅为初步证据。','', '共同目标Zr原始5–18带、Ga13–28带；恢复半芯时固定强制前缀并按数量跳过，无逐k匹配/删带/平移。额外维数不计入目标。梯度未收敛与模型失败分开；midpoint收缩性/近零规范已知局限未修复。全部科学产物在$AW_DATA/meta-agent-long-scratch-20261119，仓库只有配置、代码和结论。']
audit=json.loads((BASE/'request-audit.json').read_text())
indices={int(Path(p).parent.name) for p in audit['request_hashes']}
round_calls=[c for c in ledger['calls'] if c['index'] in indices]
round_usage=dict(input_tokens=0,output_tokens=0,cached_tokens=0,reasoning_tokens=0)
for c in round_calls:
 u=c.get('usage') or {}
 round_usage['input_tokens']+=u.get('input_tokens',0)
 round_usage['output_tokens']+=u.get('output_tokens',0)
 round_usage['cached_tokens']+=u.get('input_tokens_details',{}).get('cached_tokens',0)
 round_usage['reasoning_tokens']+=u.get('output_tokens_details',{}).get('reasoning_tokens',0)
round_api=dict(calls=len(round_calls),billed_matches=sum('billed_usd' in c for c in round_calls),billed_usd=sum(c.get('billed_usd',0) for c in round_calls),upper_usd=sum(c['charged_upper_usd'] for c in round_calls),usage=round_usage)
text+=['',f"本公平轮单独成本：{round_api}。全文请求、回复及计费匹配保存在共享 API 目录；共享上限仍为 USD50，未重置。",'', '评分调度说明：固定参考进程超时导致 afterok 依赖挂起；确认所有搜索与失败回执齐全后，解除依赖重新提交同一评分流程，成功退出（0）。超时按失败保留，没有重跑搜索或更换盲点。']
convergence_note=(HERE.parent/'meta-agent-long/FIXED_RESULTS.md').read_text()
heading='## 配置变化与 MLWF 收敛：单独观察'
if heading in convergence_note:
 historical=convergence_note.split(heading,1)[1].replace('本次固定\n赢家三个新初始化均梯度收敛','历史固定配方复跑的\n三个初始化均梯度收敛')
 text += ['', heading+'（历史批次）', '以下计数来自上一轮，不是本公平轮的收敛结果。'+historical]

(HERE/'RESULTS.md').write_text('\n'.join(text)+'\n');dump(HERE/'results-summary.json',dict(summary=summary,rows=rows,ledgers=ledgers,API=dict(calls=len(ledger['calls']),upper_usd=ledger['charged_upper_usd'],usage=usage),round_API=round_api,request_audit_passed=audit['passed']))
print(round_api)
