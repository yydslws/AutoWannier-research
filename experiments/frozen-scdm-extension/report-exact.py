"""Append-only supplemental evaluation on the already opened held-out set."""
import argparse,hashlib,itertools,json,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,dump
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics
B=Path(os.environ['AW_DATA'])/'frozen-scdm-extension-20261119'
P=B/'exact-mlwf';targets={'ZrS2':(4,14),'GaS':(12,16)}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
q=np.array(json.loads((ROOT/'experiments/frozen-scdm-extension/configs/holdout-kpoints.json').read_text()))
if not (B/'holdout-opened.json').exists():raise ValueError('Expected already opened original held-out set')
rows=[]
for m,(offset,nw) in targets.items():
    request=json.loads((P/f'{m}-request.json').read_text());ao=AO(request['pre']);reference=ao.bands(q)[:,offset:offset+nw]
    for mode in ('midpoint','exact'):
        for seed in range(2026111941,2026111944):
            d=P/f'{m}-{mode}-{str(seed)[-2:]}'
            # Previously completed midpoint runs are paired controls, not re-runs.
            if mode=='midpoint' and (m=='ZrS2' or seed==2026111941):d=B/'mlwf'/m/str(seed)
            if not (d/'disentangle-report.json').exists():
                rows.append(dict(material=m,mode=mode,seed=seed,status='not-run-or-incomplete',output=str(d)));continue
            r=json.loads((d/'disentangle-report.json').read_text())
            if r['orthonormality_error']>1e-8 or r['final_frozen_projector_error']>1e-8:raise ValueError('Constraint failed')
            row=dict(material=m,mode=mode,seed=seed,status='complete',output=str(d),diagnostics=r,
                metrics=metrics(reference,Model(d).bands(q),ao.ef),
                sha256={name:sha(d/name) for name in ['config.json','disentangle-report.json','H_k_wann.h5','U_optimized.h5']})
            if (d/'overlap-scan.json').exists():row['overlap_scan']=json.loads((d/'overlap-scan.json').read_text())
            rows.append(row)
dump(P/'supplemental-results.json',rows)
for r in rows:
    if r['status']=='complete':print(r['material'],r['mode'],r['seed'],r['diagnostics']['MLWF_projected_gradient_inf'],[r['metrics'][k]['RMS_meV'] for k in ['all_target','Ef_pm2','outside_Ef_pm2']])
    else:print(r['material'],r['mode'],r['seed'],r['status'])
# Table includes original held-out metrics for direct/frozen and all MLWF repeats.
original=json.loads((B/'holdout-results.json').read_text());table=[]
for m,rr in original.items():
    for arm in ('direct','frozen','MLWF'):
        if arm!='MLWF':values=[next(r for r in rr if r['arm']==arm)['metrics']]
        elif m in targets:values=[r['metrics'] for r in rows if r['material']==m and r['mode']=='midpoint' and r['status']=='complete']
        else:values=[r['metrics'] for r in rr if r['arm'].startswith('frozen-MLWF')]
        stat={}
        for k in ['all_target','Ef_pm2','outside_Ef_pm2']:
            v=[x[k]['RMS_meV'] for x in values]
            stat[k]=dict(mean=float(np.mean(v)),min=min(v),max=max(v),repeats=len(v))
        table.append(dict(material=m,method=arm,statistics=stat))
dump(P/'three-errors-table.json',table)
text=['# 五材料：固定留出集三项误差\n',
'单位meV RMS；远离Ef指同一固定目标带中参考能量在Ef±2eV之外。MLWF列先报告每个种子的RMS，再取算术均值，括号为种子最小–最大；不是挑最优，也不是合并平方后的RMS。ZrS2为两次，GaS补足三次；异常终点仍包含在内。\n',
'| 材料 | 方法 | 全部目标带 | Ef±2eV | 远离Ef |\n|---|---|---:|---:|---:|']
for row in table:
    ss=[]
    for k in ['all_target','Ef_pm2','outside_Ef_pm2']:
        v=row['statistics'][k];ss.append(f"{v['mean']:.3f}"+(f" ({v['min']:.3f}–{v['max']:.3f})" if row['method']=='MLWF' else ''))
    text.append('| '+row['material']+' | '+{'direct':'直接SCDM','frozen':'冻结补足','MLWF':f"冻结补足+MLWF (n={row['statistics']['all_target']['repeats']})"}[row['method']]+' | '+' | '.join(ss)+' |')
text+=['\nZrS2为0/2、GaS为0/3达到梯度收敛阈值，其余三材料均3/3；未收敛终点的误差改善不能代替收敛证据。', '\n本表MLWF均为原midpoint重叠，精确PAO诊断单独报告；本轮追加复用了已打开留出集，未做任何选参。']
(ROOT/'experiments/frozen-scdm-extension/THREE-ERRORS.md').write_text('\n'.join(text)+'\n')
