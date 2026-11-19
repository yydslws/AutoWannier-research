"""Report preregistered outcomes, explanations, failures, timing and shared costs."""
from common import *

summary=json.loads((BASE/'summary.json').read_text())
rows=json.loads((BASE/'blind-results.json').read_text())
audit=json.loads((BASE/'request-audit.json').read_text());assert audit['passed']
ledger=json.loads((BASE.parent/'meta-agent-llm-20261119/api/ledger.json').read_text())
calls=[c for c in ledger['calls'] if c['tag'].startswith('fair20261120/')]
assert len(calls)==30
usage=dict(input_tokens=0,output_tokens=0,cached_tokens=0,reasoning_tokens=0)
for c in calls:
    u=c.get('usage') or {}
    usage['input_tokens']+=u.get('input_tokens',0);usage['output_tokens']+=u.get('output_tokens',0)
    usage['cached_tokens']+=u.get('input_tokens_details',{}).get('cached_tokens',0)
    usage['reasoning_tokens']+=u.get('output_tokens_details',{}).get('reasoning_tokens',0)
api=dict(calls=len(calls),billed_matches=sum('billed_usd' in c for c in calls),
    billed_usd=sum(c.get('billed_usd',0) for c in calls),
    upper_usd=sum(c['charged_upper_usd'] for c in calls),usage=usage,
    shared_upper_usd=ledger['charged_upper_usd'],shared_calls=len(ledger['calls']))
text=['# 修复执行接口后的公平 E / 随机 B 对比','',
    '新盲点 seed2026112075；每材料三个配对搜索种子，6 配置×3 完整初始化。E 无已知配方或既往结果。三个修复：具体失败反馈、实际支持 mixture、1800 秒外层余量与分项计时。数值为 meV。', '',
    '| 材料 | B RMS中位 | E RMS中位 | 降低 | 配对改善 | 近Ef保护 | 失败保护 | 材料通过 |',
    '|---|---:|---:|---:|---:|---|---|---|']
show=lambda x:'失败' if x is None else f'{x:.4f}'
for m in ['ZrS2','GaS']:
    s=summary[m];reduction=s['relative_reduction']
    reduction_text='不可用' if reduction is None else f'{100*reduction:.2f}%'
    text.append(f'| {m} | {show(s["arms"]["B"]["median"])} | {show(s["arms"]["E"]["median"])} | {reduction_text} | {s["paired_improved"]}/3 | {s["near_guard"]} | {s["failure_guard"]} | {s["passed"]} |')
text+=['',f'两材料整体通过：{all(s["passed"] for s in summary.values())}。机械判据通过不等于一般推理贡献证明；宽空间随机对照、共同基线、三个搜索种子均构成解释限制。所有未收敛终点须与失败分开，不能称收敛最优解。','',
    '## 配对代表值与失败、收敛','',
    '| 材料 | 组 | 三搜索RMS代表值 | 候选失败 | 选中初始化失败 | 选中收敛 | 实际进程秒合计 |',
    '|---|---|---|---:|---:|---:|---:|']
runs=[];timings=[]
for m in ['ZrS2','GaS']:
    for arm in ARMS:
        rr=[json.loads((BASE/'runs'/m/str(seed)/arm/'complete.json').read_text()) for seed in SEARCH]
        runs+=rr;s=summary[m]['arms'][arm]
        text.append(f'| {m} | {arm} | {s["values"]} | {s["candidate_failures"]}/18 | {s["final_failures"]}/9 | {s["converged"]}/9 | {sum(r["process_seconds"] for r in rr):.1f} |')
        for r in rr:
            for e in r['events']:
                for receipt in e['receipts']:
                    timings.append(dict(material=m,arm=arm,search_seed=r['search_seed'],candidate=e['index'],receipt=receipt))
text+=['','## 全部候选及 E 显式解释','']
for r in runs:
    text += [f'### {r["material"]} / {r["search_seed"]} / {r["arm"]}','']
    for e in r['events']:
        c=e['config'];text += [f'候选 {e["index"]}：配置 {json.dumps(e["proposal"] or c,ensure_ascii=False)}',
            f'开发统计 {e["aggregate"]}；合格 {e["qualified"]}；验证错误 {e["error"]}。']
        for field in ['diagnosis','hypothesis','reason']:
            if e.get(field):text.append(field+': '+e[field])
        for receipt in e['receipts']:
            if receipt['failed']:text.append(f'初始化 {receipt["seed"]} 失败：{receipt.get("failure")}')
        text.append('')
text+=['## 独立固定参考（从未提供给 E）','']
for m in ['ZrS2','GaS']:
    rr=[r for r in rows if r['material']==m and r['arm']=='fixed_transfer']
    text.append(m+': '+json.dumps(rr,ensure_ascii=False))
text+=['','## 分项计时','',
    '全部初始化的 timing.json 和 receipt.json 均保留；results-summary.json 的 timings 给出每个槽位。阶段墙钟互不重叠：module_loading、input_io_and_assembly、preparation、scdm_construction、mlwf_setup、mlwf、postprocessing、output_io、endpoint_diagnostics、output_report_io。编译/recompile 是阶段墙钟内的嵌套计数，不与墙钟相加；文件 I/O 阶段含解析/序列化，非纯磁盘阻塞时间。Python 进程墙钟与 Julia 内部计时差额含解释器启动与写出等开销。失败时保留最近阶段快照。','',
    '## API 与信息隔离','',json.dumps(api,ensure_ascii=False),
    'reasoning tokens 属于 output，不重复计费。全部请求、回复、usage 和计费匹配保存在共享 API 目录，累计上限 USD50 不重置；45 美元保守停止线。审计确认 30 个请求只含当前搜索观测，失败摘要与日志片段不含旧路径或历史信息。','',
    '## 历史观察（不进入任何提示词）','',
    '此前固定配方对照 ZrS2 收敛 0/2→3/3、GaS 0/3→2/3，提示维数/深能级 s 等配置可能影响收敛，不能据此排除实现问题。上一公平轮 Zr 固定参考的两个进程超时，在同配置同种子独立诊断复跑中均于 600 秒内收敛；这不替代本轮新数据。', '',
    '所有选中终点的盲测逐带/近远 Ef/最大误差、梯度与失败见 results-summary.json；无重选、补候选或盲点重抽。']
(HERE/'RESULTS.md').write_text('\n'.join(text)+'\n')
dump(HERE/'results-summary.json',dict(summary=summary,rows=rows,runs=runs,timings=timings,API=api,request_audit=audit))
print('\n'.join(text[:10]))
