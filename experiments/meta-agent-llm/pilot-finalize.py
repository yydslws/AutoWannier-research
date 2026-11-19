"""Conclude the preregistered calibration gate; never launch on failed proxy."""
from common import *
from scipy.stats import spearmanr
from pilot import SCHEDULES
results={};costs={};variability={}
for m in ['ZrS2','GaS']:
 results[m]=[]
 for steps,seconds in SCHEDULES:
  path=BASE/'pilot'/m/f'correlation-{steps}.json';r=json.loads(path.read_text());assert len(r['rows'])==13;results[m].append({k:r[k] for k in ['steps','paired_valid','spearman','kendall','top3_overlap','passed']})
 rr=[];short_seconds=0.
 for p in (BASE/'pilot'/m).glob('*/long-*/receipt.json'):rr.append(json.loads(p.read_text()))
 for p in (BASE/'pilot'/m).glob('*/short-*.json'):
  r=json.loads(p.read_text());short_seconds+=(r.get('report') or {}).get('MLWF_seconds',0.)
 costs[m]=dict(long_receipts=len(rr),long_process_seconds=sum(r['seconds'] for r in rr),long_failures=sum(r['failed'] for r in rr),long_converged=sum(r.get('converged',False) for r in rr),short_optimizer_seconds=short_seconds)
 rows=json.loads((BASE/'pilot'/m/'correlation-40.json').read_text())['rows'];valid=[r for r in rows if all(v is not None for v in r['long_repeats'])]
 variability[m]=[dict(seed_pair=[INIT[i],INIT[j]],spearman=float(spearmanr([r['long_repeats'][i] for r in valid],[r['long_repeats'][j] for r in valid]).statistic)) for i,j in [(0,1),(0,2),(1,2)]]
passed=any(all(next(r for r in results[m] if r['steps']==steps)['passed'] for m in results) for steps,_ in SCHEDULES)
assert not passed,'Passing pilot requires formal protocol freeze instead of failure conclusion'
api=json.loads((BASE/'api/ledger.json').read_text());usage={k:sum((r.get('usage') or {}).get(k,0) for r in api['calls']) for k in ['input_tokens','output_tokens','total_tokens']};cost=dict(api_calls=len(api['calls']),usage=usage,billed_matched_usd=sum(r.get('billed_usd',0.) for r in api['calls']),conservative_upper_usd=api['charged_upper_usd'],pilot=costs)
summary=dict(status='proxy_validation_failed_formal_campaign_not_started',proxy_results=results,long_initialization_rank_correlations=variability,cost=cost)
dump(HERE/'pilot-summary.json',summary);dump(HERE/'cost-summary.json',cost);dump(BASE/'PILOT-STOP.json',dict(reason='No preregistered proxy schedule passed both materials',formal_started=False,blind_generated=False,api_calls=len(api['calls'])))
text=['# 大模型 agent 实现与代理检验结果','', '**本轮未启动正式 A/A+/B/D/E 搜索。** 40、120、240、480 步均未同时通过两材料的预登记代理门槛。没有生成或打开新盲测，也没有证据声称 E 胜过 A+ 或 D。','', '| 材料 | 步数 | 有效配对 | Spearman | Kendall | 前三重合 | 通过 |','|---|---:|---:|---:|---:|---:|---|']
for m,rr in results.items():
 for r in rr:text.append(f"| {m} | {r['steps']} | {r['paired_valid']} | {r['spearman']:.4f} | {r['kendall']:.4f} | {r['top3_overlap']} | {r['passed']} |")
text+=['','每材料最初固定 10 候选，其中原扩维/Gaussian 候选在 MLWF 前秩亏或正交性失败；在查看长程排名前登记 3 个宽权重补充候选，全部 13 个尝试保留。ZrS2 有效配对 10 个、GaS 9 个。每候选长程做三个固定独立初始化，各 600 秒上限；每一级短程均从原确定性 SCDM 规范开始，不串联启动。全候选排名、三次误差、失败与步数见 PROXY_VALIDATION.md。','','门槛预登记为至少 8 对、Spearman≥0.7、Kendall≥0.5、前三名重合≥2；不因接近阈值而修改。ZrS2 最佳长程扩维候选在 40 步短程排名第 9，却在长程排名第 1，说明不能把未验证的短代理交给搜索当最终质量的可靠排序。','','不同长程初始化之间的排名也有波动：']
for m,rr in variability.items():text.append(m+'：'+', '.join(f"{r['seed_pair']}: rho={r['spearman']:.4f}" for r in rr)+'。')
text+=['','这一结果否定的是本轮确定性短程代理的可靠性，不是“大模型 agent 一定无效”。E 的 API 适配、完整配置提案、实际半芯纳入、权重混合、非法反馈、五臂执行和全局费用上限均已实现；正式科学贡献尚未评测。后续宜先验证与最终随机初始化一致的短程重复代理，再讨论预算；本轮没有临时换方法继续正式搜索。','','## 成本','',f"API 共 {cost['api_calls']} 次连通性调用，input={usage['input_tokens']}、output={usage['output_tokens']}、total={usage['total_tokens']} token；匹配网关实扣 ${cost['billed_matched_usd']:.6f}，保守上界估算 ${cost['conservative_upper_usd']:.7f}。没有科学决策调用，未接近 $50 上限。",'', '| 材料 | 长程进程秒合计 | 长程失败/39 | 长程收敛/39 | 各级短程优化器秒合计 |','|---|---:|---:|---:|---:|']
for m,r in costs.items():text.append(f"| {m} | {r['long_process_seconds']:.1f} | {r['long_failures']} | {r['long_converged']} | {r['short_optimizer_seconds']:.1f} |")
text+=['','长程失败包含前置物理/数值合法性失败，和梯度未收敛分开。短程成本为优化器计时，不含 SCDM/预处理；完整作业日志/回执保留在数据目录。代理检验是独立校准成本，未占用尚未开始的正式五臂预算。','','验证：56 项 Julia 相关检查、9 项 Python 协议/API/五臂模拟端到端测试通过。API 请求和可返回回复全文保存在数据目录，认证信息未存档。', '',f'全部科学输出：{BASE}。']
(HERE/'RESULTS.md').write_text('\n'.join(text)+'\n')
p=HERE/'SUMMARY.md';s=p.read_text();marker='\n## 校准最终状态';s=s.split(marker)[0];s+=marker+'\n\n代理校准未通过，正式实验没有启动；本文件保留为正式协议草案，不冻结一个未通过的\n代理作为正式目标。完整结果见 RESULTS.md / PROXY_VALIDATION.md / pilot-summary.json。\n重新设计代理需单独预登记，不能据本次长程排名静默更换参数后声称正式成功。\n';p.write_text(s)
print(json.dumps(summary,indent=2))
