"""Compare development receipts only; no holdout score paths."""
import argparse,csv,sys
from collections import Counter
import numpy as np
from scipy.special import erfc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump

def report(base,out):
    registration=load(base/'registration.json');rows=[];lines=['# Projectability erfc：开发集比较','','κ=3 主组；κ=2、4 为预先固定敏感度组。每组四种子按最小 Ω 选端点，不按开发误差选种子或 κ。目标保持 final-validation 原登记范围。单位 meV。','','|材料|nw / 目标带数|扫描全目标最优 RMS / Ef±2|κ=3 RMS / Ef±2|κ=2 RMS / Ef±2|κ=4 RMS / Ef±2|','|---|---|---:|---:|---:|---:|']
    def pair(v):return ' / '.join('NA' if v is None or v.get(k) is None else f"{v[k]['RMS_meV']:.6f}" for k in ['all_target','Ef_pm2'])
    for mat,meta in registration['materials'].items():
        old=load(base/'complete'/f'{mat}.json')['selected'];oldmain=old['all_target']['receipt']
        p=out/mat;fit=load(p/'fit.json') if (p/'fit.json').exists() else None
        result=load(p/'result.json') if (p/'result.json').exists() else None
        vals=[]
        kernel_diagnostics={}
        if fit is not None:
            e=np.load(p/'projectability.npz')['energies_eV']
            target=e[:,meta['target_offset']:meta['target_offset']+meta['target_count']]
            for k in [3,2,4]:
                mu=fit['mu_fit_eV']-k*fit['sigma_fit_eV'];w=.5*erfc((target-mu)/fit['sigma_fit_eV'])
                kernel_diagnostics[str(k)]=dict(scdm_mu=mu,scdm_sigma=fit['sigma_fit_eV'],target_kernel_min=float(w.min()),target_kernel_max=float(w.max()),target_kernel_median=float(np.median(w)),target_fraction_below_1e_minus12=float(np.mean(w<1e-12)))
        for k in [3,2,4]:
            s=result['selected'][str(k)] if result else None;r=s['receipt'] if s else None
            vals.append('待完成' if s is None else '失败' if r is None else pair(r['development']))
            rows.append(dict(material=mat,kappa=k,num_wann=None if fit is None else fit['minimal_AOs'],target_count=meta['target_count'],
                old_all_target=oldmain['development'],old_near_selected=None if old['Ef_pm2']['failed'] else old['Ef_pm2']['receipt']['development'],
                fit=fit,kernel_diagnostics=kernel_diagnostics.get(str(k)),selected=s,failures=None if result is None else dict(Counter(r.get('error','unknown') for r in result['rows'] if r['kappa']==k and r['failed']))))
        lines.append(f"|{mat}|{'待完成' if fit is None else fit['minimal_AOs']} / {meta['target_count']}|{pair(oldmain['development'])}|"+'|'.join(vals)+'|')
    lines+=['','最小价基：主族 ns+np；过渡金属 ns+(n−1)d。Zr/Mo/Hf 的价 s 为径向2，W/Pt 为径向1。投影度使用非正交所选 AO 子空间的正交投影范数。训练网格 16×16×1，排除原登记半芯带，在全部保留态上等权、非分箱拟合 ½erfc((ε−μ)/σ)。μ=μ_fit−κσ_fit，σ=σ_fit；能量为绝对 eV。完整 AO 输入、原 expanded 列池、最优锚点算法、冻结容量规则、log MLWF 保持不变。','', '表内扫描基准是按全目标 RMS 选出的 final-validation 模型在开发集上的误差；comparison.json 另含按 Ef±2 选择的原模型，便于双口径对照。']
    lines += ['', '## 有效材料数与成功子集宏平均', '', '下列均值只覆盖该 κ 有效材料，同时列出同一子集的扫描基准；失败材料不按零误差计入。', '', '|κ|有效材料/16|目标RMS宏平均|同子集扫描基准|Ef±2宏平均|同子集扫描基准|', '|---:|---:|---:|---:|---:|---:|']
    for k in [3,2,4]:
        good=[r for r in rows if r['kappa']==k and r['selected'] is not None and not r['selected']['failed']]
        near=[r for r in good if r['selected']['receipt']['development']['Ef_pm2'] is not None]
        def mean(values):return 'NA' if not values else f'{np.mean(values):.6f}'
        lines.append(f'|{k}|{len(good)}/16|'+mean([r['selected']['receipt']['development']['all_target']['RMS_meV'] for r in good])+'|'+mean([r['old_all_target']['all_target']['RMS_meV'] for r in good])+'|'+mean([r['selected']['receipt']['development']['Ef_pm2']['RMS_meV'] for r in near])+'|'+mean([r['old_all_target']['Ef_pm2']['RMS_meV'] for r in near])+'|')
    lines += ['', '## 失败与端点状态', '', '失败发生在原约束/秩检查时，不报告无效 RMS。未改变冻结窗口规则、正交容差或秩阈值来补救。', '', '|材料|κ|有效种子/4|失败原因|', '|---|---:|---:|---|']
    for r in rows:
        if r['failures'] is None:continue
        nf=sum(r['failures'].values())
        lines.append(f"|{r['material']}|{r['kappa']}|{4-nf}/4|"+('; '.join(f'{key} ({value})' for key,value in r['failures'].items()) or '无')+'|')
    dump(out/'comparison.json',rows);(out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    flat=[]
    for r in rows:
        s=r['selected'];ep=None if s is None else s['receipt'];v={} if ep is None else ep['development']
        flat.append(dict(material=r['material'],kappa=r['kappa'],num_wann=r['num_wann'],target_count=r['target_count'],
            RMS_meV=None if v.get('all_target') is None else v['all_target']['RMS_meV'],Ef_pm2_RMS_meV=None if v.get('Ef_pm2') is None else v['Ef_pm2']['RMS_meV'],
            baseline_RMS_meV=r['old_all_target']['all_target']['RMS_meV'],baseline_Ef_pm2_RMS_meV=None if r['old_all_target']['Ef_pm2'] is None else r['old_all_target']['Ef_pm2']['RMS_meV'],converged=None if ep is None else ep['converged'],failure_reasons=None if r['failures'] is None else '; '.join(f'{key} ({value})' for key,value in r['failures'].items())))
    with (out/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    print('\n'.join(lines))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();report(a.base,a.output)
