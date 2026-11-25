"""Read saved development/once-only holdout results; never evaluate models."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump
from workflow.run import sha


def csvwrite(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def val(m,k):
    s=m.get(k)
    return None if s is None else s['RMS_meV']


def plot(out,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rr=[r for r in rows if r['selection_metric']=='all_target'];x=np.arange(len(rr))
    fig,axes=plt.subplots(3,1,figsize=(15,12),sharex=True,layout='constrained')
    for ax,key,title in zip(axes[:2],['target','Ef_pm2'],['Target RMS on common bands','Ef +/- 2 eV RMS on common bands']):
        for offset,method,color,label in [(-.18,'baseline','tab:blue','Frozen scan, 16 x 16'),(.18,'new','tab:orange','Final rule, 24 x 24')]:
            ax.bar(x+offset,[np.nan if r[f'{method}_common_{key}_RMS'] is None else r[f'{method}_common_{key}_RMS'] for r in rr],width=.36,color=color,label=label)
        ax.set_yscale('log');ax.set_ylabel('RMS (meV)');ax.set_title(title);ax.legend()
    for offset,method,color,label in [(-.18,'baseline','tab:blue','16 x 16'),(.18,'new','tab:orange','24 x 24')]:
        axes[2].bar(x+offset,[r[f'{method}_total_attempt_seconds']/3600 for r in rr],width=.36,color=color,label=label)
    axes[2].set_ylabel('Cumulative training hours');axes[2].legend()
    axes[2].set_xticks(x,[r['material'] for r in rr],rotation=90)
    fig.savefig(out/'holdout-comparison.png',dpi=170);fig.savefig(out/'holdout-comparison.pdf');plt.close(fig)


def report(out):
    reg=load(out/'registration.json');fmt=lambda v:'NA' if v is None else f'{v:.6g}'
    predictions=[];dev=[];attempts=[]
    for m in reg['materials']:
        folder=out/'runs'/m
        if (folder/'prediction.json').exists():
            p=load(folder/'prediction.json');predictions.append(dict(material=m,projection=p['highest_target_band_mean'],scan=p['scan']))
        if not (folder/'result.json').exists():continue
        r=load(folder/'result.json');rr=r['screen']+[t for rows in r['confirmations'].values() for t in rows]
        attempts.extend(dict(material=m,**t) for t in rr)
        for metric,s in r['selected'].items():
            t=s.get('receipt');c=None if t is None else load(Path(t['output'])/'config.json')
            dev.append(dict(material=m,metric=metric,scan=r['scan'],failed=s['failed'],nw=None if c is None else c['num_wann'],
                target_RMS=None if t is None else val(t['development'],'all_target'),Ef_pm2_RMS=None if t is None else val(t['development'],'Ef_pm2'),
                seed=None if t is None else t['seed'],converged=None if t is None else t['converged'],
                total_attempt_seconds=r['total_attempt_seconds'],wall_seconds=r['wall_seconds']))
    csvwrite(out/'development.csv',dev);csvwrite(out/'predictions.csv',predictions)
    dump(out/'development-progress.json',dict(predictions=predictions,completed=dev,
        complete_materials=len({r['material'] for r in dev}),holdout_generated=(out/'holdout').exists()))
    lines=['# 26材料最终24×24规则：开发进度','',
        f'训练预测 {len(predictions)}/26；开发完整材料 {len({r["material"] for r in dev})}/26。',
        '仅开发数据，留出结果在全部冻结后独立生成。','',
        '|材料|24×24最高目标带投影度|扫描|状态|','|---|---:|---|---|']
    for p in predictions:
        folder=out/'runs'/p['material'];sc=len(list((folder/'screen').glob('*/receipt.json')));cc=len(list((folder/'confirmation').glob('*/*/receipt.json')))
        lines.append(f"|{p['material']}|{fmt(p['projection'])}|{p['scan']}|{'完成' if (folder/'result.json').exists() else f'筛选{sc}，确认{cc}'}|")
    (out/'DEVELOPMENT.md').write_text('\n'.join(lines)+'\n')
    if not (out/'holdout/results.json').exists():
        print(f'predictions={len(predictions)}/26 complete={len({r["material"] for r in dev})}/26 holdout generated={(out/"holdout").exists()}',flush=True);return
    scored=load(out/'holdout/results.json');frozen=load(out/'freeze.json');comparison=[]
    for m,r in scored['materials'].items():
        for metric in ['all_target','Ef_pm2']:
            a,b=r['new'][metric],r['baseline'][metric];common=r['common'][metric]
            row=dict(material=m,selection_metric=metric,new_failed=a['failed'],baseline_failed=b['failed'],
                new_nw=a.get('nw'),baseline_nw=b.get('nw'),new_seed=a.get('seed'),baseline_seed=b.get('seed'),
                new_converged=a.get('converged'),baseline_converged=b.get('converged'),
                new_target_offset=a.get('offset'),new_target_count=a.get('count'),baseline_target_offset=b.get('offset'),baseline_target_count=b.get('count'),
                new_full_target_RMS=None if a['failed'] else val(a['metrics'],'all_target'),baseline_full_target_RMS=None if b['failed'] else val(b['metrics'],'all_target'),
                new_full_Ef_pm2_RMS=None if a['failed'] else val(a['metrics'],'Ef_pm2'),baseline_full_Ef_pm2_RMS=None if b['failed'] else val(b['metrics'],'Ef_pm2'),
                common_offset=common.get('offset'),common_count=common.get('count'),
                new_common_target_RMS=None if common['failed'] else val(common['new'],'all_target'),baseline_common_target_RMS=None if common['failed'] else val(common['baseline'],'all_target'),
                new_common_Ef_pm2_RMS=None if common['failed'] else val(common['new'],'Ef_pm2'),baseline_common_Ef_pm2_RMS=None if common['failed'] else val(common['baseline'],'Ef_pm2'),
                new_total_attempt_seconds=r['new_total_attempt_seconds'],baseline_total_attempt_seconds=r['baseline_total_attempt_seconds'],
                training_time_ratio=r['new_total_attempt_seconds']/r['baseline_total_attempt_seconds'],new_wall_seconds=r['new_wall_seconds'],scoring_seconds=r['scoring_seconds'])
            for key in ['target','Ef_pm2']:
                av,bv=row[f'new_common_{key}_RMS'],row[f'baseline_common_{key}_RMS']
                row[f'common_{key}_delta_new_minus_old']=None if av is None or bv is None else av-bv
            row['new_attempt_plus_preparation_seconds']=r['new_total_attempt_seconds']+frozen['materials'][m]['new']['preparation_seconds']
            comparison.append(row)
    csvwrite(out/'comparison.csv',comparison)
    plot(out,comparison)
    lines=['# 最终24×24规则：26材料一次新留出检验','',
        '训练协议在本轮训练前写入README并提交。24×24训练谱确定U/W及最高目标带投影度；<0.25扫描extra=0/1/2/4/6，其他nw=N。扫描单种子600秒开发筛选，各所选配置四种子各3600秒，取最小有限Ω。未收敛有限端点保留，失败不替换。全部选择及历史16×16基线冻结后才生成新的共享1000点，一次评分；评分后不调方法。',
        f'训练前协议提交 {reg["source_commit"]}。冻结时间 {frozen["frozen_utc"]}；一次评分完成时间 {scored["finished_utc"]}。留出点SHA256 `{scored["points_sha256"]}`。',
        '原16材料基线为final-validation-20261123，新增10材料基线为各自prospective扫描臂。两指标开发选择可能对应不同模型，分表报告。目标定义不同时以共同带区间作配对比较，完整目标另表列出，禁止直接比较不同区间的RMS。单位meV。',
        f'投影度扫描材料 {sum(p["scan"] for p in predictions)}/26：'+', '.join(p['material'] for p in predictions if p['scan'])+'。',
        f'新方法尝试 {len(attempts)}，失败 {sum(r["failed"] for r in attempts)}；有限未收敛 {sum(not r["failed"] and not r["converged"] for r in attempts)}。']
    summary=[]
    for metric,title in [('all_target','按开发目标RMS选择的模型'),('Ef_pm2','按开发Ef±2 RMS选择的模型')]:
        rr=[r for r in comparison if r['selection_metric']==metric]
        lines += ['',f'## {title}','','|材料|nw 新/旧|共同目标带（1起）|目标RMS 新/旧|Ef±2 RMS 新/旧|新/旧收敛|','|---|---|---|---|---|---|']
        for r in rr:
            interval='NA' if r['common_offset'] is None else f"{r['common_offset']+1}–{r['common_offset']+r['common_count']}"
            lines.append(f"|{r['material']}|{r['new_nw']}/{r['baseline_nw']}|{interval}|{fmt(r['new_common_target_RMS'])}/{fmt(r['baseline_common_target_RMS'])}|{fmt(r['new_common_Ef_pm2_RMS'])}/{fmt(r['baseline_common_Ef_pm2_RMS'])}|{r['new_converged']}/{r['baseline_converged']}|")
        lines += ['','材料等权的共同目标比较：','', '|指标|可比数|改善/持平/变差|旧均值|新均值|旧中位数|新中位数|','|---|---:|---|---:|---:|---:|---:|']
        for key in ['target','Ef_pm2']:
            good=[r for r in rr if r[f'new_common_{key}_RMS'] is not None and r[f'baseline_common_{key}_RMS'] is not None]
            a=np.array([r[f'new_common_{key}_RMS'] for r in good]);b=np.array([r[f'baseline_common_{key}_RMS'] for r in good]);improved=int((a<b).sum());tied=int((a==b).sum())
            stats=dict(selection=metric,metric=key,count=len(good),improved=improved,tied=tied,worse=len(good)-improved-tied,new_mean=float(a.mean()),baseline_mean=float(b.mean()),new_median=float(np.median(a)),baseline_median=float(np.median(b)))
            summary.append(stats);lines.append(f"|{key}|{len(good)}|{improved}/{tied}/{len(good)-improved-tied}|{fmt(b.mean())}|{fmt(a.mean())}|{fmt(np.median(b))}|{fmt(np.median(a))}|")
    lines+=['','## 新方法完整目标（开发目标RMS端点）','','|材料|新目标带（1起）|目标RMS|Ef±2 RMS|','|---|---|---:|---:|']
    for r in comparison:
        if r['selection_metric']!='all_target':continue
        interval='NA' if r['new_target_offset'] is None else f"{r['new_target_offset']+1}–{r['new_target_offset']+r['new_target_count']}"
        lines.append(f"|{r['material']}|{interval}|{fmt(r['new_full_target_RMS'])}|{fmt(r['new_full_Ef_pm2_RMS'])}|")
    lines+=['','## 用时','','累计训练时间=全部筛选＋独立四种子确认尝试的total_seconds之和；共享尝试按输出路径去重，含失败，不含无关控制臂和旧预测规则研究成本。两开发指标共用全流程总成本，不应把两表加总。历史准备/墙钟时间未记录，记NA。新方法另列训练前元数据/开发参考准备、实际材料墙钟和留出评分时间；并行和节点负载影响墙钟，累计秒数不是调度耗时。',
        '','|材料|新累计训练 s|旧累计训练 s|新/旧|新材料墙钟 s|新准备 s|新累计MLWF s|旧累计MLWF s|新点评分 s|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,r in scored['materials'].items():
        nf=frozen['materials'][m]['new'];bf=frozen['materials'][m]
        lines.append(f"|{m}|{fmt(r['new_total_attempt_seconds'])}|{fmt(r['baseline_total_attempt_seconds'])}|{fmt(r['new_total_attempt_seconds']/r['baseline_total_attempt_seconds'])}|{fmt(r['new_wall_seconds'])}|{fmt(nf['preparation_seconds'])}|{fmt(nf['total_mlwf_seconds'])}|{fmt(bf['baseline_total_mlwf_seconds'])}|{fmt(r['scoring_seconds'])}|")
    total_new=sum(r['new_total_attempt_seconds'] for r in scored['materials'].values());total_old=sum(r['baseline_total_attempt_seconds'] for r in scored['materials'].values())
    lines += ['',f'26材料累计训练总计：新 {total_new:.3f} s，旧 {total_old:.3f} s，新/旧={total_new/total_old:.6g}。',
        '', '这是已存在开发历史上的最终流程评估，模型误差受网格、目标带、容量和局部端点共同影响；不能用一次对比拆分因果收益。规则判定与所有选择均在新留出打开前固定。新目标与旧目标不同的材料必须使用共同目标表解释方法差异。']
    dump(out/'summary.json',dict(summary=summary,new_total_attempt_seconds=total_new,baseline_total_attempt_seconds=total_old,new_time_ratio=total_new/total_old,scanned=[p['material'] for p in predictions if p['scan']],comparison=comparison))
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    dump(out/'report-provenance.json',dict(report_sha256=sha(Path(__file__)),holdout_results_sha256=sha(out/'holdout/results.json'),comparison_sha256=sha(out/'comparison.csv')))
    print('Read-only report complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);report(p.parse_args().output)
