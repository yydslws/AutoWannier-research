"""Summarize development receipts only; never open final held-out scores."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load, dump


def rms(row, metric):
    if row is None or row.get('failed',True): return None
    value=row['development'][metric]
    return None if value is None else value['RMS_meV']


def mean(values):
    values=[v for v in values if v is not None]
    return None if not values else float(np.mean(values))


def fmt(value):
    return 'NA' if value is None else f'{value:.6f}'


def acceptable(value, baseline):
    return value is not None and value<=baseline+max(.01,.01*baseline)


def report(base, output, partial=False):
    materials=list(load(base/'registration.json')['materials'])
    ready={m:load(output/m/'result.json') for m in materials if (output/m/'result.json').exists()}
    if not partial and len(ready)!=len(materials):
        raise ValueError(f'Only {len(ready)}/{len(materials)} materials complete')
    rows=[];pairs={};historical={};historical_cost={}
    for m,result in ready.items():
        pairs[m]={r['label']:r for r in result['paired']}
        old=load(base/'complete'/f'{m}.json')
        if old['holdout_accessed']:raise ValueError('Expected development-only historical completion')
        historical[m]=old['selected']['all_target']['receipt']
        key=old['selected']['all_target']['confirmation_key']
        historical_cost[m]=sum(r['total_seconds'] for r in old['confirmations'][key])
        for row in [*result['paired'],*result['fixed']['rows'],*result['adaptive']['rows'],*result.get('MoSe2_11',{}).get('rows',[])]:
            rows.append(dict(material=m,label=row['label'],extra=row.get('extra'),failed=row['failed'],
                  all_target_RMS_meV=rms(row,'all_target'),Ef_pm2_RMS_meV=rms(row,'Ef_pm2'),
                  total_seconds=row['total_seconds'],mlwf_seconds=row.get('mlwf_seconds'),
                  converged=row.get('converged'),Omega=row.get('Omega'),error=row.get('error'),reused_from=row.get('reused_from')))
    if rows:
        with (output/'development-results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    conclusions=[];aggregates={}
    baseline={metric:mean([rms(p['baseline'],metric) for p in pairs.values()]) for metric in ('all_target','Ef_pm2')}
    lines=['# 开发集单因素实验结果','',f'完成 {len(ready)}/16；仅训练输入及开发点，未读取留出评分。','',
           '单种子 2026112211、3600 s 上限；RMS 单位 meV，时间单位秒；宏平均按材料等权，Ef±2 排除空掩码。','',
           '|方案|有效材料|全目标宏平均|Ef±2宏平均|累计独立求解时间|',
           '|---|---:|---:|---:|---:|']
    for label in ('baseline','gap-0.1','gap-0.3','mu-target-top','template'):
        rr=[p[label] for p in pairs.values()]
        aggregate=dict(valid=sum(not r['failed'] for r in rr),
            all_target=mean([rms(r,'all_target') for r in rr]),Ef_pm2=mean([rms(r,'Ef_pm2') for r in rr]),
            total_seconds=sum(r['total_seconds'] for r in rr),unconverged=sum(not r['failed'] and not r['converged'] for r in rr))
        aggregates[label]=aggregate
        lines.append(f"|{label}|{aggregate['valid']}/{len(ready)}|{fmt(aggregate['all_target'])}|{fmt(aggregate['Ef_pm2'])}|{aggregate['total_seconds']:.1f}|")
    finished=len(ready)==16
    complete=finished and aggregates['baseline']['valid']==16
    for label in ('gap-0.1','gap-0.3','mu-target-top','template'):
        a=aggregates[label]
        good=complete and a['valid']==16 and acceptable(a['Ef_pm2'],baseline['Ef_pm2'])
        good=good and (a['all_target']<baseline['all_target'] if label.startswith('gap') else acceptable(a['all_target'],baseline['all_target']))
        if label=='template':
            h_all=mean([rms(r,'all_target') for r in historical.values()]);h_near=mean([rms(r,'Ef_pm2') for r in historical.values()])
            good=good and acceptable(a['all_target'],h_all) and acceptable(a['Ef_pm2'],h_near)
            aggregates['historical_four_seed']=dict(all_target=h_all,Ef_pm2=h_near,total_seconds=sum(historical_cost.values()))
            good=good and a['total_seconds']<sum(historical_cost.values())
        conclusions.append(dict(item=label,decision=('保留' if good else '放弃') if finished else '待齐全',
            reason=f"全目标 {fmt(a['all_target'])}（基准 {fmt(baseline['all_target'])}），Ef±2 {fmt(a['Ef_pm2'])}（基准 {fmt(baseline['Ef_pm2'])}），有效 {a['valid']}/16。"))
    lines+=['','逐材料配对（每格为全目标 RMS / Ef±2 RMS / 总秒数）：','',
            '|材料|baseline|δ=0.1|δ=0.3|μ=目标顶|模板|','|---|---:|---:|---:|---:|---:|']
    for m,p in pairs.items():
        def cell(r):
            return 'FAIL' if r['failed'] else f"{fmt(rms(r,'all_target'))} / {fmt(rms(r,'Ef_pm2'))} / {r['total_seconds']:.1f}"
        lines.append('|'+m+'|'+'|'.join(cell(p[k]) for k in ('baseline','gap-0.1','gap-0.3','mu-target-top','template'))+'|')
    lines+=['','额外个数：累计时间按各算法实际访问的配置回执求和（共享回执计入各自工作量）；不是缓存复用后的墙钟。','',
            '|材料|六值选中extra|逐个选中extra|六值RMS|逐个RMS|六值Ef±2|逐个Ef±2|六值总秒|逐个总秒|停止|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    fixed=[];adaptive=[]
    for m,r in ready.items():
        f,a=r['fixed'],r['adaptive'];fr,ar=f['selected'],a['selected'];fixed.append(fr);adaptive.append(ar)
        lines.append('|'+m+'|'+ '|'.join([str(None if fr is None else fr['extra']),str(None if ar is None else ar['extra']),
          fmt(rms(fr,'all_target')),fmt(rms(ar,'all_target')),fmt(rms(fr,'Ef_pm2')),fmt(rms(ar,'Ef_pm2')),
          f"{f['total_seconds']:.1f}",f"{a['total_seconds']:.1f}",a['stop']])+'|')
    fa,aa=mean([rms(r,'all_target') for r in fixed]),mean([rms(r,'all_target') for r in adaptive])
    fn,an=mean([rms(r,'Ef_pm2') for r in fixed]),mean([rms(r,'Ef_pm2') for r in adaptive])
    ft=sum(r['fixed']['total_seconds'] for r in ready.values());at=sum(r['adaptive']['total_seconds'] for r in ready.values())
    good=complete and all(r is not None for r in [*fixed,*adaptive]) and acceptable(aa,fa) and acceptable(an,fn) and at<ft
    conclusions.append(dict(item='adaptive-extra',decision=('保留' if good else '放弃') if finished else '待齐全',
        reason=f'全目标 {fmt(aa)} 对 {fmt(fa)}，Ef±2 {fmt(an)} 对 {fmt(fn)}，累计 {at:.1f} 对 {ft:.1f} 秒。'))
    if 'MoSe2' in ready:
        r=ready['MoSe2'];new=r['MoSe2_11']['selected'];old=r.get('MoSe2_baseline_on_11')
        good=new is not None and old is not None and rms(new,'all_target')<old['all_target']['RMS_meV'] and acceptable(rms(new,'Ef_pm2'),old['Ef_pm2']['RMS_meV'])
        conclusions.append(dict(item='MoSe2-11',decision='保留' if good else '放弃',
            reason=f"共同11带目标的全目标 RMS {fmt(rms(new,'all_target'))} 对 {fmt(None if old is None else old['all_target']['RMS_meV'])}。"))
        lines+=['',f"MoSe2 11 带选择：{None if new is None else new['label']}；14 候选累计 {r['MoSe2_11']['total_seconds']:.1f} 秒。"]
        old_run=pairs['MoSe2']['baseline']
        lines+=['','MoSe2 共同 11 带区间（offset=6）：','','|模型|nw|全目标 RMS|Ef±2 RMS|所选单次总秒|14候选累计秒|','|---|---:|---:|---:|---:|---:|',
                f"|原14带目标模型截取11带|{14+old_run['extra']}|{fmt(None if old is None else old['all_target']['RMS_meV'])}|{fmt(None if old is None or old['Ef_pm2'] is None else old['Ef_pm2']['RMS_meV'])}|{old_run['total_seconds']:.1f}|NA|",
                f"|11带目标重选|{None if new is None else 11+new['extra']}|{fmt(rms(new,'all_target'))}|{fmt(rms(new,'Ef_pm2'))}|{fmt(None if new is None else new['total_seconds'])}|{r['MoSe2_11']['total_seconds']:.1f}|"]

    if 'historical_four_seed' in aggregates:
        h=aggregates['historical_four_seed'];lines+=['',f"历史四种子最小 Ω 端点的开发宏平均：全目标 {fmt(h['all_target'])}，Ef±2 {fmt(h['Ef_pm2'])}，四起点累计 {h['total_seconds']:.1f} 秒（历史实际耗时，硬件和并行度可能不同）；模板简化须同时满足这组误差容差。单种子不证明跨种子稳定。"]
    lines+=['','模板与历史四种子逐材料比较：','','|材料|历史四种子选中全目标|历史Ef±2|历史四起点总秒|模板总秒|','|---|---:|---:|---:|---:|']
    for m,old in historical.items():
        lines.append(f"|{m}|{fmt(rms(old,'all_target'))}|{fmt(rms(old,'Ef_pm2'))}|{historical_cost[m]:.1f}|{pairs[m]['template']['total_seconds']:.1f}|")
    lines+=['','每项结论：','']+[f"- {c['item']}：{c['decision']}。{c['reason']}" for c in conclusions]
    dump(output/'development-summary.json',dict(completed=len(ready),aggregates=aggregates,conclusions=conclusions,development_only=True))
    (output/'DEVELOPMENT-RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:12]));print(conclusions)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--partial',action='store_true');a=p.parse_args();report(a.base,a.output,a.partial)
