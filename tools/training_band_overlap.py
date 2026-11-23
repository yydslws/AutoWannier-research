"""Audit upper target-boundary separation from cached 16x16 training spectra only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import erfc


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def endpoint(values, k, mode):
    i = int(np.argmin(values) if mode == 'min' else np.argmax(values))
    return dict(energy_eV=float(values[i]), k_index_1based=i+1, k=k[i].tolist())


def analyze(material, meta, base):
    path = base/'development'/material/'spectra.npz'
    with np.load(path) as cache:
        e, k = cache['training_full'], cache['training_k']
    expected = np.array([[i/16,j/16,0.] for i in range(16) for j in range(16)])
    assert e.shape[0] == 256 and k.shape == (256,3)
    assert np.array_equal(k, expected) and np.isfinite(e).all()
    assert np.min(np.diff(e, axis=1)) >= -1e-10
    o, n = meta['target_offset'], meta['target_count']
    boundary = o+n
    assert 0 <= o < boundary < e.shape[1]
    target = e[:,o:boundary]; upper = e[:,boundary:]
    lo, hi = float(target.min()), float(target.max())
    mins, maxs = upper.min(axis=0), upper.max(axis=0)
    gap = float(mins[0]-hi)
    band_rows = []
    ef = meta['fermi_level']
    for j in range(upper.shape[1]):
        band_rows.append(dict(band_1based=boundary+j+1,
            min_eV=float(mins[j]), max_eV=float(maxs[j]),
            min_minus_target_max_eV=float(mins[j]-hi),
            k_count_at_or_below_target_max=int((upper[:,j]<=hi).sum()),
            **{f'overlap_margin_{d:g}eV':bool(mins[j]<=hi+d and maxs[j]>=lo-d) for d in [0.,.5,1.]}))
    counts = {str(d):sum(row[f'overlap_margin_{d:g}eV'] for row in band_rows) for d in [0.,.5,1.]}
    choice_path = base/'choices'/f'{material}.json'
    choices = json.loads(choice_path.read_text())
    validation = {}
    for metric, index in choices['choices'].items():
        if index is None:
            validation[metric] = None
            continue
        c = meta['candidates'][index]; cfg = c['config']
        validation[metric] = dict(candidate=c['id'],extra=cfg['num_wann']-n,
            num_wann=cfg['num_wann'], mu_eV=cfg['scdm_mu'], sigma_eV=cfg['scdm_sigma'],
            frozen_relative_Ef_eV=cfg['scdm_frozen_bounds'])
    out = dict(material=material,target_offset=o,target_count=n,
        target_bands_1based=[o+1,boundary],first_upper_band_1based=boundary+1,
        target_min_eV=lo,target_max_eV=hi,fermi_eV=ef,
        global_upper_gap_eV=gap,has_positive_gap=bool(gap>0),
        target_top_max=endpoint(target[:,-1],k,'max'),
        first_upper_min=endpoint(upper[:,0],k,'min'),
        min_direct_upper_gap=endpoint(upper[:,0]-target[:,-1],k,'min'),
        overlap_counts=counts,upper_bands=band_rows,validation=validation,
        provenance=dict(spectra_sha256=sha(path),choices_sha256=sha(choice_path)),
        lower_semicore_gap_eV=None if o==0 else float(target[:,0].min()-e[:,o-1].max()))
    if material == 'PtSe2':
        cfg = validation['all_target']; mu,sigma=cfg['mu_eV'],cfg['sigma_eV']
        out['highest_target_relative_Ef_range_eV'] = [float(target[:,-1].min()-ef),float(target[:,-1].max()-ef)]
        out['near_Ef_target_bands_1based'] = (np.flatnonzero((abs(target-ef)<=2).any(axis=0))+o+1).tolist()
        out['selected_weight_audit'] = []
        for b in range(boundary-1,min(boundary+9,e.shape[1])):
            f=.5*erfc((e[:,b]-mu)/sigma)
            out['selected_weight_audit'].append(dict(band_1based=b+1,
                mean_f=float(f.mean()),min_f=float(f.min()),max_f=float(f.max())))
        lower,upper_bound = np.array(cfg['frozen_relative_Ef_eV'])+ef
        frozen=((e[:,o:]>=lower)&(e[:,o:]<=upper_bound)).sum(axis=1)
        out['selected_frozen_audit']=dict(absolute_bounds_eV=[float(lower),float(upper_bound)],
            min_count=int(frozen.min()),max_count=int(frozen.max()),
            target_state_fraction_above_upper=float(np.mean(target>upper_bound)))
    return out


def write_report(results, output):
    rows=[]
    for r in results:
        v=r['validation']
        rows.append(dict(material=r['material'],target_bands='–'.join(map(str,r['target_bands_1based'])),
            target_top_max_eV=r['target_max_eV'],first_upper_min_eV=r['first_upper_min']['energy_eV'],
            gap_eV=r['global_upper_gap_eV'],positive_gap=r['has_positive_gap'],
            min_direct_gap_eV=r['min_direct_upper_gap']['energy_eV'],
            **{f'overlap_{d}eV':r['overlap_counts'][str(d)] for d in [0.,.5,1.]},
            **{f'validation_{metric}_extra':None if v[metric] is None else v[metric]['extra']
               for metric in ['all_target','Ef_pm2']}))
    with (output/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# 训练谱目标带与上方非目标带重叠','',
        '仅读取 final-validation 已有 16×16×1（256 点）训练谱及冻结登记/选择，未运行 DFT、SCDM、解纠缠或 MLWF，未读取开发/留出点的能量或误差。目标带索引沿用历史登记。','',
        '定义：目标范围 [L,U] 是全部目标带在 256 点的最小/最大值。全局上边界能隙 Δ = min_k E_(o+N+1)(k) − max_k E_(o+N)(k)。Δ>0 为有隙；Δ<0 为全局能量范围重叠，不代表同一 k 存在精确简并。',
        '重叠数：只数目标之上的非目标带；逐带范围 [min_k E_b,max_k E_b] 与 [L−δ,U+δ] 有交集即计入，δ=0、0.5、1 eV，闭区间计数。此处所有上方带的最大值均高于 L，因此也等价于逐带 min≤U+δ。下方半芯不计入 extra；其边界另存 JSON。','',
        '所有结论限于现有离散训练网格，尤其 MoTe2 的极小正隙不能据此认定连续 BZ 也有隙。','',
        '|材料|目标带（1起始）|目标顶带 max / 上方首带 min（eV）|Δ（eV）|同k最小间距（eV）|重叠数 0/0.5/1 eV|验证extra 全目标/Ef±2|',
        '|---|---|---:|---:|---:|---:|---:|']
    def val(v,metric):return 'NA' if v[metric] is None else str(v[metric]['extra'])
    for r in results:
        c=r['overlap_counts'];v=r['validation']
        lines.append(f"|{r['material']}|{r['target_bands_1based'][0]}–{r['target_bands_1based'][1]}|{r['target_max_eV']:.8f} / {r['first_upper_min']['energy_eV']:.8f}|{r['global_upper_gap_eV']:+.8f}|{r['min_direct_upper_gap']['energy_eV']:.8f}|{c['0.0']}/{c['0.5']}/{c['1.0']}|{val(v,'all_target')}/{val(v,'Ef_pm2')}|")
    lines+=['','## 比较的含义','',
        '只有 MoS2、MoTe2 在训练网格有正全局能隙。14 个全局重叠材料中，SnSe2、SnS2、WSe2 的全目标验证选择仍是 extra=0。额外 Wannier 维数不能直接由能量范围重叠的带数决定。重叠数只看能量包络，不测波函数连续性、投影条件或插值误差。表中 extra 是已冻结的验证集选择，并未用本诊断重新选择。','',
        '## PtSe2','']
    pt=next(r for r in results if r['material']=='PtSe2');ef=pt['fermi_eV'];v=pt['validation']['all_target']
    lines+=[f"- 目标为第 4–17 带；第 18 带是唯一在三种余量下都计入的非目标带。Δ={pt['global_upper_gap_eV']:.8f} eV。",
        f"- 第17带最高点 k={pt['target_top_max']['k']}，E={pt['target_max_eV']:.8f} eV；第18带最低点 k={pt['first_upper_min']['k']}，E={pt['first_upper_min']['energy_eV']:.8f} eV。",
        f"- 同一 k 的第17/18带最小间距为 {1000*pt['min_direct_upper_gap']['energy_eV']:.6f} meV，位于 k={pt['min_direct_upper_gap']['k']}。因此观察到的是间接能量范围重叠；256点上没有第17/18带精确接触。",
        f"- 第18带仅在 {pt['upper_bands'][0]['k_count_at_or_below_target_max']}/256 个 k 点低于全局目标上界。第19带最低能量比目标上界高 {pt['upper_bands'][1]['min_minus_target_max_eV']:.8f} eV，故 +1 eV 仍只计1条。",
        f"- 全目标选择 {v['candidate']}：nw={v['num_wann']}，extra={v['extra']}；Ef±2 选择 new-A，extra=0。这两种指标选择不同容量。",
        f"- 全目标所选 erfc 权重 f(E)=0.5 erfc((E−μ)/σ)，μ={v['mu_eV']:.8f} eV，σ={v['sigma_eV']:.8f} eV；它没有在 U 或 U+1 eV 截断，故不重叠的高能带仍参与构造。下表列出训练谱上的权重 f（不是 f²，也不是最终 Wannier 轨道成分）。",'',
        '|原始带|Emin−U（eV）|范围相对Ef（eV）|平均 f|','|---|---:|---|---:|']
    for b in pt['upper_bands'][:6]:
        w=next(w for w in pt['selected_weight_audit'] if w['band_1based']==b['band_1based'])
        lines.append(f"|{b['band_1based']}|{b['min_minus_target_max_eV']:.6f}|{b['min_eV']-ef:.6f}–{b['max_eV']-ef:.6f}|{w['mean_f']:.6f}|")
    top_lo,top_hi=pt['highest_target_relative_Ef_range_eV']
    lines+=['',f"第17带的完整范围为 Ef+{top_lo:.6f} 至 Ef+{top_hi:.6f} eV，全部在 Ef±2 指标之外；第18带更高。Ef±2 在训练网格仅涉及目标第 {pt['near_Ef_target_bands_1based']} 带。因此这一边界的纠缠发生在较高导带，不能据它要求近费米指标也选额外容量。"]
    frozen=pt['selected_frozen_audit']
    lines+=['',f"所选冻结窗是 Ef−14.733807 至 Ef+3.6 eV，即绝对能量 {frozen['absolute_bounds_eV']} eV；每个 k 实际冻结 {frozen['min_count']}–{frozen['max_count']} 态（排除登记半芯后）。目标最高能量为 Ef+{pt['target_max_eV']-ef:.6f} eV，高于冻结上界；目标第4–16带全程冻结，第17带全程在窗外。nw=20在13个冻结态之外留7维，nw=14则留1维；增加容量可能为高导带表示提供自由度，但谱本身不验证这一效果。",
        '', '据此能排除“PtSe2 因为有6条非目标带在目标能区重叠，所以需要extra6”的解释。extra6是已有验证选择；模型的额外维数也不等于原始第18–23带逐条进入。宽能量权重和冻结窗外目标态说明能量重叠计数并未描述完整构造问题，但仅凭训练谱不能证明最优容量必须为6，也不能确定这6维的实际成分或因果作用。','',
        '## 文件和复现','',
        f'完整逐带范围、极值 k 坐标、输入哈希：`{output.resolve()}/results.json`；CSV：同目录 `summary.csv`。',
        '脚本校验网格、谱有限性和逐k排序，仅用缓存；所有材料的全部上方非目标带均存表，不只保留重叠者。','',
        '```bash','source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh',
        '"$AW_PYTHON" /home/public/dftcourse3/liwensheng/AutoWannier/tools/training_band_overlap.py \\',
        '  --final-dir "$AW_DATA/final-validation-20261123" \\',
        '  --output "$AW_DATA/training-band-overlap-replay"','```']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    regpath=args.final_dir/'registration.json';reg=json.loads(regpath.read_text())
    results=[analyze(m,x,args.final_dir) for m,x in reg['materials'].items()]
    (args.output/'results.json').write_text(json.dumps(dict(registration_sha256=sha(regpath),materials=results),indent=2,allow_nan=False)+'\n')
    write_report(results,args.output)
    print((args.output/'REPORT.md').resolve())

if __name__=='__main__':main()
