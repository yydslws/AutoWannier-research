"""Report every seed/repeat, proxy validation, calibration failures and API costs."""
from common import *
def fmt(v):return '失败/不可用' if v is None else f'{v:.4f}'
def build():
 p=json.loads((HERE/'configs/protocol.json').read_text());s=json.loads((BASE/'summary.json').read_text());rows=json.loads((BASE/'blind-results.json').read_text());api=json.loads((BASE/'api/ledger.json').read_text())
 text=['# 大模型 Wannier agent：ZrS2 / GaS','',f"协议见 SUMMARY.md；短 MLWF 为 {p['short_steps']} 步 / {p['short_seconds']} 秒，按先到者停止。三个搜索种子，每个赢家三个长 MLWF 初始化。全部 30 个选择和 90 个结果/失败回执冻结后，一次性打开新 1000 点盲测。",'', '| 材料 | 臂 | 全目标 RMS meV | 三个搜索代表值 | 初始化失败/9 | 收敛/9 | 候选失败率 | 计算秒 |','|---|---|---:|---|---:|---:|---:|---:|']
 for m in ['ZrS2','GaS']:
  for a in ARMS:
   r=s[m]['arms'][a];text.append(f"| {m} | {a} | {fmt(r['median'])} | {', '.join(fmt(v) for v in r['values'].values())} | {r['final_failures']} | {r['converged']} | {r['candidate_failure_rate']:.3f} | {r['charged_seconds']:.1f} |")
 text+=['','每个搜索代表值是三个长程初始化的误差中位数，再取三个搜索种子的中位数；失败保留为无限损失，JSON 用 null 表示。收敛与模型失败分开统计。','', '| 材料 | E 对照 | 相对降低 | 配对改善/3 | 近 Ef 保护 | 失败率保护 | 预登记通过 |','|---|---|---:|---:|---|---|---|']
 for m in ['ZrS2','GaS']:
  for a,r in s[m]['comparisons'].items():text.append(f"| {m} | {a} | {fmt(None if r['relative_reduction'] is None else 100*r['relative_reduction'])}% | {r['paired_improved']} | {r['near_guard']} | {r['failure_guard']} | {r['passed']} |")
 text+=['',f"两材料预登记判据均通过：{all(s[m]['passed'] for m in s)}。E 胜 A+ 和 D 是本轮归因的必要门槛；E 相对 D 同时扩大了可选空间，不能仅凭胜负认定全部收益来自判断。结合共享空间的 B 和维数/半芯/权重分层解释。三个搜索种子只构成初步证据。",'', '## 代理验证','', '| 材料 | 短程步数 | 有效配对 | Spearman | Kendall | 前三重合 | 通过 |','|---|---:|---:|---:|---:|---:|---|']
 pilot={}
 for m in ['ZrS2','GaS']:
  pilot[m]=[]
  for f in sorted((BASE/'pilot'/m).glob('correlation-*.json'),key=lambda p:int(p.stem.split('-')[-1])):
   r=json.loads(f.read_text());pilot[m].append(r);text.append(f"| {m} | {r['steps']} | {r['paired_valid']} | {fmt(r['spearman'])} | {fmt(r['kendall'])} | {r['top3_overlap']} | {r['passed']} |")
 text+=['','## 全部盲测初始化','', '| 材料 | 搜索种子 | 臂 | 初始化 | nw | 排除半芯带数 | 全目标 RMS | Ef±2 RMS | 远 Ef RMS | 最大误差 | 梯度 | 收敛 |','|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
 for r in rows:
  c=r['config'];met=r['metrics'];text.append(f"| {r['material']} | {r['search_seed']} | {r['arm']} | {r['init_seed']} | {None if c is None else c['num_wann']} | {None if c is None else c['scdm_exclude_bands']} | "+' | '.join(fmt(None if met is None else met[k]['RMS_meV']) for k in ['all_target','Ef_pm2','outside_Ef_pm2'])+f" | {fmt(None if met is None else met['all_target']['max_meV'])} | {fmt(r['gradient'])} | {r['converged']} |")
 text+=['','## 配置与代理到终点的差距','', '| 材料 | 搜索种子 | 臂 | nw | 半芯排除数 | 权重 | μ / σ | 冻结窗 | 短程开发 RMS | 长程开发 RMS 中位 |','|---|---|---|---:|---:|---|---|---|---:|---:|']
 selections=[]
 for m in ['ZrS2','GaS']:
  for seed in SEARCH:
   for a in ARMS:
    r=json.loads((BASE/'runs'/m/str(seed)/a/'complete.json').read_text());w=r['winner'];selections.append(r)
    if not w:continue
    c=w['config'];final=float(np.median([float('inf') if x['failed'] else x['metrics']['all_target']['RMS_meV'] for x in r['repeats']]))
    text.append(f"| {m} | {seed} | {a} | {c['num_wann']} | {c['scdm_exclude_bands']} | {c['scdm_entanglement']} | {c['scdm_mu']:.4f}/{c['scdm_sigma']:.4f} | {c['scdm_frozen_bounds']} | {w['metrics']['all_target']['RMS_meV']:.4f} | {fmt(final if np.isfinite(final) else None)} |")
 text+=['','## 搜索空间归因与分层','', '| 材料 | 搜索种子 | E 在 D 原空间内候选数 | 其中可选数 | E 赢家属于 D 原空间 |','|---|---|---:|---:|---|']
 for m in ['ZrS2','GaS']:
  for seed in SEARCH:
   d=BASE/'runs'/m/str(seed)/'E';events=json.loads((d/'search-progress.json').read_text())['events'];w=json.loads((d/'winner-selection.json').read_text())['winner'];rr=[e for e in events if e.get('within_legacy_D_space')]
   text.append(f"| {m} | {seed} | {len(rr)} | {sum(e['qualified'] for e in rr)} | {False if w is None else w.get('within_legacy_D_space',False)} |")
 text+=['','以下是赢家初始化的描述性分层，未控制其余变量，不用于替代预登记主判据。', '', '| 材料 | 臂 | 配置组 | 初始化数 | 失败数 | 可用 RMS 中位数 |','|---|---|---|---:|---:|---:|']
 for m in ['ZrS2','GaS']:
  n0=14 if m=='ZrS2' else 16
  for a in ARMS:
   groups={}
   for r in rows:
    if r['material']!=m or r['arm']!=a:continue
    c=r['config'];key='无赢家' if c is None else f"nw={c['num_wann']},prefix={c.get('scdm_frozen_prefix',0)},kernel={c['scdm_entanglement']}"
    groups.setdefault(key,[]).append(r)
   for k,rr in groups.items():
    vv=[r['metrics']['all_target']['RMS_meV'] for r in rr if not r['failed']];text.append(f"| {m} | {a} | {k} | {len(rr)} | {sum(r['failed'] for r in rr)} | {fmt(float(np.median(vv)) if vv else None)} |")
 text+=['','若 E 赢家不属于 D 原空间，不能把其最终收益认定为同空间判断能力的因果证据。','','## API 与计算成本','']
 usage={k:sum((x.get('usage') or {}).get(k,0) for x in api['calls']) for k in ['input_tokens','output_tokens','total_tokens']};usage['reasoning_tokens']=sum((x.get('usage') or {}).get('output_tokens_details',{}).get('reasoning_tokens',0) for x in api['calls']);usage['cached_tokens']=sum((x.get('usage') or {}).get('input_tokens_details',{}).get('cached_tokens',0) for x in api['calls'])
 cost=dict(calls=len(api['calls']),billed_matched_usd=sum(x.get('billed_usd',0) for x in api['calls']),billing_unmatched_calls=sum('billed_usd' not in x for x in api['calls']),usage=usage,missing_usage=sum(x.get('usage') is None for x in api['calls']),charged_upper_usd=api['charged_upper_usd'],stop_usd=45.,cap_usd=50.,api_seconds=sum(x.get('seconds',0) for x in api['calls']),pricing='Live gateway model/completion/group ratios; conservative max group ratio, no cache discount. Unknown usage retains worst-case reservation. This is an upper estimate, not a claimed invoice.')
 text.append(f"总调用 {cost['calls']} 次（含连通性、失败与修正）；input={usage['input_tokens']}、cached={usage['cached_tokens']}、output={usage['output_tokens']}、reasoning={usage['reasoning_tokens']} token。推理 token 已包含在 output 中，不重复相加。缺失 usage={cost['missing_usage']} 次。保守费用上界估算 ${cost['charged_upper_usd']:.6f}，不是伪称的账单实扣。")
 text.append(f"网关消费记录已匹配部分的实扣合计 ${cost['billed_matched_usd']:.6f}；尚未匹配 {cost['billing_unmatched_calls']} 次，保留费用上界估算。匹配依据逐次记录，不能当作全部账单实扣。")
 text+=['','共享预处理、代理检验成本、API 延迟单列，不混入各臂 3600 单核秒上限。固定 A/A+ 不填充预算；B/D/E 最多 24 候选，非法/失败均计数。原始诊断、完整请求体、全部可返回响应及理由位于数据目录，认证信息不存档。','',f'数据目录：{BASE}。']
 dump(HERE/'cost-summary.json',cost);dump(HERE/'results-summary.json',dict(summary=s,rows=rows,pilot=pilot,cost=cost));(HERE/'RESULTS.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':build()
