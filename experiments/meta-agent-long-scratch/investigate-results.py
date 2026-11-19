"""Read-only post-blind audit of fixed-reference failures and E's stated reasons."""
from common import *
import collections, re

# Human-coded summaries of explicit returned explanations, not inferred reasoning.
# Labels are nonexclusive; counts describe explanations, not causal effects.
NOTES = {
 ('ZrS2', 1901): [
  ('CWFOP', '最高目标带误差和混合轨道成分、极弱 gauge 条件：14→22，扩大冻结窗并加宽 erfc；删除半芯主导的 Zr s-r1/p-r1。'),
  ('WF', '首次误差降至 5.18，残余集中于低两带；保留 22 维，扩大上冻结界并加宽 sigma。'),
  ('C', '22 维仍有低带和最高带残差，单独试 22→26，检验剩余容量不足。'),
  ('W', '26 维误差反增且梯度更小：退回最佳 22 维，试更宽 sigma，区分定位与插值。'),
  ('W', '26 维和更宽 sigma 均不利：围绕最佳配置单独试 erfc/Gaussian 混合。'),
 ],
 ('ZrS2', 1902): [
  ('CWFP', '最高目标带误差、S d/Zr p/次径向成分及弱 gauge：14→26，宽 erfc 和冻结窗，保留全轨道池。'),
  ('SC', '26 维改善最高带却恶化低带：加回完整四带半芯，26→30，检验合并流形可定位性。'),
  ('W', '半芯纳入后误差降至 9.67、种子差异变小：单独加宽 sigma，测试高能互补方向。'),
  ('W', '加宽反而恶化误差和 gauge：对最佳配置反向收窄 sigma 至 2。'),
  ('F', '收窄后三次失败但无具体原因：恢复最佳权重，只把冻结上界 8→12。'),
 ],
 ('ZrS2', 1903): [
  ('CWFP', '最高带 89.27、第二带 27.85 meV，S d 和次径向成分：14→26，宽 erfc 和冻结窗，保留全池。'),
  ('SC', '最高带改善但低带变差且种子敏感：加回四带半芯，26→30，检验 Zr 中心互补态。'),
  ('C', '半芯试验无具体失败诊断；26 维低带误差大：退回排半芯并试中间维数 22，减小定位歧义。'),
  ('F', '22 维降至 3.20：只扩大冻结上界，尝试降低最高带残差。'),
  ('W', '扩大冻结窗几乎无效：恢复最佳窗口，单独试 sigma 4→6，测试互补子空间平滑性。'),
 ],
 ('GaS', 1901): [
  ('CWFP', '高目标带误差和 d/次径向成分、弱 gauge：16→28，宽 erfc 和冻结窗，保留全池。'),
  ('W', '扩维三次失败且无具体原因：怀疑有效秩不足，大幅加宽 sigma 并恢复基线冻结窗。'),
  ('CW', '两次扩维均失败：退回 16 维与基线窗口，单独测试较宽 sigma。'),
  ('W', '加宽令误差升至 210.64 且 gauge 更差：反向试 sigma 0.5。'),
  ('F', '两方向改权重均不利：恢复基线权重，只提高冻结上界至 4。'),
 ],
 ('GaS', 1902): [
  ('CWFP', '高目标带误差、S d/Ga r2 d,p 成分及弱 gauge：16→28，宽 erfc 并向下扩大冻结窗。'),
  ('W', '扩维失败无具体原因：假设有效秩不足，抬高 mu、加宽 sigma，保持容量和窗口。'),
  ('CWF', '两次扩维失败：退回 16 维和基线窗口，单独试较宽 sigma。'),
  ('W', '加宽使误差升至 89.64 且违反近 Ef 保护：反向收窄至 0.45。'),
  ('W', '0.45 也失败且无诊断：最终只做基线附近的温和收窄至 0.8。'),
 ],
 ('GaS', 1903): [
  ('CWFP', '高目标带 S d/次径向成分及弱 gauge：16→28，加宽权重及冻结窗，保留全池。'),
  ('CO', '28 维近 Ef 恶化且 gauge 更弱：退回 16，删除半芯主导的 Ga d-r1，保留目标相关 d 壳层。'),
  ('WFO', '删除 Ga d-r1 未改善高带：恢复全池，试偏高目标流形的 Gaussian，同时降低冻结上界。'),
  ('F', 'Gaussian 三次失败但无原因：保持该权重，缩回基线冻结窗以测试冻结负担。'),
  ('W', 'Gaussian 仍失败：回到 erfc 主导的混合权重，在已可用的容量和窄窗上细调。'),
 ],
}

def trace(directory):
    log = (directory / 'solve.log').read_text()
    rows = re.findall(r'(\d+)\s+([\d.e+\-]+)\s+([\d.e+\-]+)\s*\n \* time: ([\d.]+)', log)
    return None if not rows else dict(iteration=int(rows[-1][0]),
        objective=float(rows[-1][1]), trace_gradient=float(rows[-1][2]),
        optimizer_trace_seconds=float(rows[-1][3]))

def failure_message(receipt):
    if not receipt['failed']:
        return None
    if 'output' not in receipt:
        return receipt.get('reason')
    if receipt.get('returncode') == 124:
        return 'Outer process timeout (770 seconds)'
    s = (Path(receipt['output']) / 'solve.log').read_text()
    matches = re.findall(r'(?:ERROR: LoadError:|ValueError:) ([^\n]+)', s)
    return matches[0] if matches else 'See solve.log'

def main():
    records=[]; counts=collections.Counter(); failure_counts={}
    ledger=json.loads((BASE.parent/'meta-agent-llm-20261119/api/ledger.json').read_text())
    for arm in ARMS:
        for m in ['ZrS2', 'GaS']:
            errors=collections.Counter()
            for seed in SEARCH:
                run=json.loads((BASE/'runs'/m/str(seed)/arm/'complete.json').read_text())
                for e in run['events'][1:]:
                    if e['invalid']:
                        errors[e['error'] or failure_message(e['receipts'][0])]+=1
                    if arm != 'E':
                        continue
                    labels,note=NOTES[(m,seed%10000)][e['index']-1]
                    counts.update(set(labels))
                    tag=f'scratch/{m}/{seed}/E/{e["index"]}'
                    calls=[c['index'] for c in ledger['calls'] if c['tag']==tag]
                    records.append(dict(material=m,seed=seed,index=e['index'],
                        api_indices=calls,labels=list(labels),summary_zh=note,
                        diagnosis=e['diagnosis'],hypothesis=e['hypothesis'],reason=e['reason'],
                        proposal=e['proposal'],aggregate=e['aggregate'],qualified=e['qualified'],
                        actual_failure_messages=[failure_message(r) for r in e['receipts']]))
            failure_counts[f'{m}/{arm}']=dict(errors)
    dump(HERE/'E-PROPOSAL-AUDIT.json',dict(records=records,reason_label_counts=dict(counts),
        label_method='Manual nonexclusive coding of explicit returned explanations; not a causal attribution',
        candidate_failure_counts=failure_counts))
    text=['# E 每步提议的显式理由审计','',
        '审计范围：公平轮 2 材料 × 3 搜索种子 × 5 条模型提议，共 30 条；共同基线不是模型提议。以下是模型返回的 diagnosis/hypothesis/reason 的整理，不把事后解释当作模型当时已知的信息。逐字原文、配置和结果在 E-PROPOSAL-AUDIT.json。未新增模型调用。','',
        '## ZrS2 第一步依据','',
        '三个搜索收到的共同基线诊断数值相同到数值误差，故三个相似的第一步不是三份独立物理证据。目标内编号 1–14 对应原始带 5–18；模型说的 band 14 是原始第 18 带，band 2 是原始第 6 带。','',
        '- 基线 num_wann=14，开发全目标 RMS 三初始化中位数 26.3167 meV；逐带误差中位数第 14 带 89.2676、第 2 带 27.8479 meV。',
        '- 提供的 shell_projection 中第 14 带约 39.64% S d、14.86% Zr p-r2、14.04% S s-r2、5.47% Zr s-r3；第 2 带约 60.33% S s-r1。这是正交 AO 坐标的投影分量，非唯一的化学轨道分解。',
        '- gauge 最小奇异值 7.8896e-11；三个终点梯度约 2.03e3、2.71e4、7.35e3，均 time_limit；近 Ef 训练投影约 1，冻结态数为每个训练 k 点 1–5。',
        '- 模型据此提出的假说：误差集中于最高目标带且有混合/次径向成分，14 维可能缺少互补空间；很小的 gauge 奇异值和未收敛提示条件不佳。加维数、平滑能量筛选、扩大冻结窗被作为联合试验，不是诊断唯一推导出的配方。',
        '- seed1901 提议 nw22、mu3、sigma3、冻结[-12,6]，删除 Zr s-r1/p-r1；seed1902 提议 nw26、mu4、sigma4、冻结[-12,8]、保留全池；seed1903 提议 nw26、mu3、sigma4、冻结[-12,8]、保留全池。mu/sigma 为绝对 eV，窗口相对 Ef。三者均继续排除四带半芯，使用 erfc。',
        '- 三个第一步开发 RMS 分别为 5.1780、33.5396、37.3935 meV；后两条虽然改善最高目标带，却恶化低带。因此第一步并非普遍成功，模型随后有依据新观测回退。',
        '- 扩维的方向与高带误差及投影相符；冻结到 -12 或 +8 等具体端点并无单一诊断可以决定。多个参数同时改变，不能把改善归因于某一个动作，也不能从显式解释证明内部决策的因果来源。','',
        '## 理由主题计数','',
        '人工按显式解释多标签标注，每条可计入多个主题；是对“它写了什么”的统计，不是效果归因。','',
        '| 主题 | 提议数/30 |','|---|---:|']
    names=dict(C='容量/互补空间',W='能量权重/筛选',F='冻结窗保护或负担',O='轨道池增删',S='纳入完整半芯块',P='第一步明确引用逐带误差及轨道投影')
    for label,name in names.items():
        text.append(f'| {name} | {counts[label]} |')
    text+=['','6/6 个搜索第一步均提出扩维、加宽权重和扩大冻结窗。后续既有局部单参数试验，也有多个参数一起回退；表中的主题计数不等于相对上一候选的实际参数差分。','',
        '## 全部 30 步','',
        '| 材料/种子尾号 | 步 | API记录 | 提议的理由与动作 | 开发RMS/近Ef (meV) | 保护合格 |','|---|---:|---|---|---|---|']
    for r in records:
        a=r['aggregate'];all_rms=a['all_target_RMS_meV'];near=a['near_RMS_meV']
        values='失败' if all_rms is None else f'{all_rms:.4f}/{near:.4f}'
        text.append(f'| {r["material"]}/{r["seed"]%10000} | {r["index"]} | {r["api_indices"]} | {r["summary_zh"]} | {values} | {r["qualified"]} |')
    text+=['','## 实际执行与模型能看到的信息存在缺口','',
        '11/30 条 E 提议三初始化均失败；对应历史反馈仅有 failed_slots=3、空 initializations，error 字段为 null。receipt 没有传给模型具体日志错误，下一步只能猜测或明确承认原因未知。原始日志现可分出：ZrS2 数值列秩不足 1 条、冻结约束/正交性失败 1 条；GaS 冻结 gauge 对齐秩不足 7 条；另有 mixture 接口拒绝 2 条。每条各三个初始化。','',
        '提示词、space.py 和 Julia weights 均允许 mixture，但 methods/switches.py 的 normalize 只接受 isolated/erfc/gaussian。故 ZrS2 seed1901 第5步、GaS seed1903 第5步是程序入口不一致，不能算作混合权重的物理失败。B 也受影响：ZrS2 2/15、GaS 4/15 条随机提议被同一入口拒绝，E 分别 1/15、1/15。该缺陷对 B 的损害更多，进一步限制“ZrS2 胜出”的解释；不能保持原判据通过就忽略这个问题。正式分数保留为实际执行结果，未补名额、未重选、未重新开盲。','',
        'GaS seed1903 第3步把主因表述为 frozen-state overconstraint，但之前多个因素同时变化，证据不足以作这种确定归因。ZrS2 后续有几步把低且一致的误差/梯度解释为子空间主导，这也只是可检验假说。逐步解释看起来有针对性，并不等同于已经证明因果机制。','',
        '后续修复应统一声明的合法空间与真实入口，并把结构化失败原因反馈给模型；在修复后另行预登记，不能回填这轮结果。']
    (HERE/'E-PROPOSAL-AUDIT.md').write_text('\n'.join(text)+'\n')

    old=BASE.parent/'fixed-recipe-20261119/ZrS2';new=BASE/'reference/ZrS2'
    fixed=[]
    for label,root in [('historical',old),('fair_reference',new),('post_blind_diagnostic',BASE/'timeout-investigation')]:
        for p in sorted(root.glob('*/receipt.json')):
            receipt=json.loads(p.read_text());report=p.parent/'disentangle-report.json'
            fixed.append(dict(batch=label,receipt=receipt,last_trace=trace(p.parent),
                report=None if not report.exists() else json.loads(report.read_text())))
    a=json.loads((old/'2026111921/config.json').read_text());b=json.loads((new/'init-2026111911/config.json').read_text())
    diff={k:[a.get(k),b.get(k)] for k in a.keys()|b.keys() if a.get(k)!=b.get(k)}
    dump(HERE/'REFERENCE-TIMEOUT-AUDIT.json',dict(config_difference=diff,runs=fixed))
    text=['# ZrS2 固定配方的超时与初始化审计','',
        '结论：公平轮的两个失败是外层进程计时器杀进程，并非已经记录的 MLWF 数值异常。不能将“2/3 进程失败”改写为“2/3 已经用满 600 秒而不收敛”。不同初始化确实影响迭代轨迹；是否在完整 600 秒内达到梯度阈值，需看同种子诊断复跑。','',
        '## 配置、输入与实现对照','',
        '- 历史固定配方种子 2026111921/22/23；公平轮固定参考种子 2026111911/12/13。原始 config.json 和标准化 structured-config.json 的字段差异都只有 mlwf_initial_global_seed。物理配置、容量、轨道池、mu/sigma、冻结窗及 MLWF 参数相同。',
        '- 两轮输入目录相同，八项注册输入文件的 SHA256 相同。底层求解器、SCDM 和 MLWF 源文件在历史提交 65b2d5f 与公平轮参考提交 5b6b5cf 之间没有修改（差异仅在 experiments 内）。',
        '- 全进程硬限 770 秒包含启动、加载/编译、预处理、MLWF、写出；MLWF 的 600 秒是另一个内层计时器。两者不能直接互换。历史三次总耗时减去报告的 MLWF 时间均约 36–37 秒；公平轮成功的一次为 741.545−396.141=345.405 秒。该残差还包括写出等开销，未分项计时，不能断言全部由 JIT、I/O 或节点负载中的某一项造成。',
        '- 两个被杀进程最后完整 trace 分别为 MLWF 422.300 秒/4520 步、422.621 秒/4440 步，trace 梯度约 3.91e-6 和 1.41e-5，目标值均约 49.09032。日志没有约束失败、NaN 或异常栈，过程尚在正常迭代。trace 梯度与终点投影梯度应区分，且被杀时没有保存终点报告。',
        '- 因此已确认实验驱动的时间余量不足，叠加初始化相关的收敛时长，使合法计算在 MLWF 600 秒之前被截断。尚不能仅凭日志宣布配置不稳，也不能保证每个种子都在 600 秒内收敛。','',
        '## 历史、正式与诊断数据','',
        '| 批次 | 初始化尾号 | 总进程秒 | MLWF秒或最后trace秒 | 末次迭代 | 最终投影梯度 | 收敛 | 状态 |',
        '|---|---:|---:|---:|---:|---:|---|---|']
    for r in fixed:
        rec=r['receipt'];rep=r['report'];last=r['last_trace']
        sec=rep['MLWF_seconds'] if rep else (last['optimizer_trace_seconds'] if last else None)
        it=rep['MLWF_iterations_actual'] if rep else (last['iteration'] if last else None)
        grad=rec.get('gradient');grad_text='未保存' if grad is None else f'{grad:.3g}'
        text.append(f'| {r["batch"]} | {rec["seed"]%10000} | {rec["seconds"]:.3f} | {sec:.3f} | {it} | {grad_text} | {rec.get("converged", "未知")} | returncode={rec["returncode"]} |')
    diagnostic=[r for r in fixed if r['batch']=='post_blind_diagnostic']
    text+=['','## 诊断复跑的边界','',
        'PBS 2007961.w003：只复跑原先失败的 1911、1913 两个种子。逐字复制原 config.json 并校验 SHA256；使用正式参考的 5b6b5cf 归档求解器和同一输入，仍为单线程、MLWF 600 秒、相同迭代及梯度阈值；仅外层硬限 770→1200 秒。输出在独立 timeout-investigation 目录。只算开发误差，不访问盲点，不覆盖原回执、失败计数或正式成绩。零新增 API 费用。']
    if len(diagnostic)==2:
        text+=['',f'两次诊断均已返回：正常退出 {sum(not r["receipt"]["failed"] for r in diagnostic)}/2，梯度收敛 {sum(r["receipt"].get("converged",False) for r in diagnostic)}/2。诊断回答的是外层计时与初始化敏感性，不构成新盲测或重新认证。']
        if all(r['receipt'].get('converged',False) for r in diagnostic):
            text+=['','同种子同配置复跑分别在 MLWF 424.462、507.338 秒收敛，均未增加 600 秒科学预算；开发 RMS 分别为 '+', '.join(f'{r["receipt"]["metrics"]["all_target"]["RMS_meV"]:.6f}' for r in diagnostic)+' meV。结合公平轮原已成功的 1912，三个种子均已有达到阈值的终点。该证据将此次 2/3 失败定位到外层计时/运行开销，而不支持“配方在这两个初始化下数值失稳”。初始化仍影响收敛时长，且有限样本不能保证任意初始化稳定。', '',
                '复跑总进程减 MLWF 的残差约 75–76 秒，明显小于正式参考的约 345 秒。未对开销分项插桩，不能继续把变化确定归因于节点、缓存、JIT 或 I/O 中的某一个；相同随机种子也不保证浮点优化轨迹逐步完全一致。']
    else:
        text+=['','诊断复跑尚未全部结束；以上确定结论来自原始回执和日志，复跑结论待补。']
    text+=['','正式结果仍保留 ZrS2 固定参考 2/3 失败；解释应注明为外层超时截断。下一轮应将启动/预处理单独计时或预热后再开始科学计时，并保留足够的写出余量；不得利用这次诊断修改当前轮名额或盲测判据。']
    (HERE/'REFERENCE-TIMEOUT-AUDIT.md').write_text('\n'.join(text)+'\n')

if __name__ == '__main__':
    main()
