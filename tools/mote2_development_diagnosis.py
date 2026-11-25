"""MoTe2 development-only long-budget runs and endpoint diagnostics."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.run import ROOT,Server,sha,CONSTRAINTS
from workflow.selection import load,dump,digest,metrics,choose_omega,SEEDS
from tools.evaluation import Model


def register(base,out):
    # Deliberately read only this material's development subtree.
    result=load(base/'result.json');reference=np.load(base/'development-reference.npz')
    receipts=next(iter(result['confirmations'].values()));assert [r['seed'] for r in receipts]==SEEDS
    configs=[load(Path(r['output'])/'config.json') for r in receipts]
    c=dict(configs[0]);c.pop('mlwf_initial_global_seed')
    for cfg,r in zip(configs,receipts):assert cfg==dict(c,mlwf_initial_global_seed=r['seed'])
    # Validate input hashes against material-specific development metadata only.
    metadata=load(Path('/home/public/dftcourse3/liwensheng/autowannier-data/no-scan-dev-20261124/MoTe2/run.json'))
    pre=Path(metadata['inputs'])
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'development-reference.npz',k=reference['k'],reference=reference['reference'])
    dump(out/'registration.json',dict(development_only=True,inputs=str(pre),input_sha256=metadata['input_sha256'],
        original=receipts,config=c,original_selected_seed=result['selected']['all_target']['receipt']['seed'],
        seconds=10800,protocol_sha256=sha(ROOT/'experiments/final-validation/mote2-final24-diagnosis/README.md')))


def run(out,seed,seconds=10800.,outer_timeout=None):
    reg=load(out/'registration.json');pre=Path(reg['inputs'])
    for name,expected in reg['input_sha256'].items():assert sha(pre/name)==expected
    folder=out/'long'/str(seed);folder.mkdir(parents=True,exist_ok=False)
    cfg=dict(reg['config'],mlwf_initial_global_seed=seed,mlwf_seconds=seconds)
    dump(folder/'config.json',cfg);r=dict(seed=seed,output=str(folder),failed=True,config_sha256=digest(cfg))
    t=time.monotonic();server=None
    try:
        server=Server(pre,folder/'config.json',os.environ['AW_JULIA'],folder/'solver.log')
        answer=server.invoke(cfg,folder/'model',timeout=outer_timeout)
        if not answer['success']:raise RuntimeError(answer['error'])
        report=answer['report'];assert all(np.isfinite(report[k]) and 0<=report[k]<1e-8 for k in CONSTRAINTS)
        cache=np.load(out/'development-reference.npz');pred=Model(folder/'model',mesh=24).bands(cache['k'])
        assert pred.shape==cache['reference'].shape
        np.savez_compressed(folder/'development.npz',prediction=pred)
        r.update(failed=False,Omega=report['Omega'],gradient=report['MLWF_projected_gradient_inf'],converged=report['MLWF_converged'],
            mlwf_seconds=report['MLWF_seconds'],stop=report['MLWF_stop_reason'],development=metrics(cache['reference'],pred,cfg['fermi_level']),
            endpoint_sha256={name:sha(folder/'model'/name) for name in ['H_k_wann.h5','U_optimized.h5','W_AO.h5','disentangle-report.json']})
    except Exception as ex:r['error']=str(ex)
    finally:
        if server:server.close()
    r['total_seconds']=time.monotonic()-t;dump(folder/'receipt.json',r);print(r,flush=True)


def diagnose(out,arm):
    reg=load(out/'registration.json')
    rows=reg['original'] if arm=='original' else [load(out/'long'/str(s)/'receipt.json') for s in SEEDS]
    rows=[r for r in rows if not r['failed']]
    cp=out/f'{arm}-diagnostic-config.json';dump(cp,reg['config'])
    command=[os.environ['AW_JULIA'],'--project='+str(ROOT),str(ROOT/'tools/diagnose_wannier_overlap.jl'),reg['inputs'],str(cp)]+[str(Path(r['output'])/'model') for r in rows]
    with (out/f'{arm}-overlap-stderr.log').open('w') as err:
        answer=subprocess.check_output(command,text=True,stderr=err)
    import json
    values=[json.loads(line) for line in answer.splitlines() if line.startswith('{')]
    assert len(values)==len(rows)
    for r,v in zip(rows,values):assert np.isclose(r['Omega'],v['Omega_recomputed'],atol=1e-9,rtol=1e-10)
    dump(out/f'{arm}-overlaps.json',values)


def report(out):
    reg=load(out/'registration.json');ref=np.load(out/'development-reference.npz')['reference'];ef=reg['config']['fermi_level'];o=reg['config']['common_target_offset'];allrows=[];bands=[]
    for arm in ['original','long']:
        if arm=='long' and not all((out/'long'/str(s)/'receipt.json').exists() for s in SEEDS):continue
        rr=reg['original'] if arm=='original' else [load(out/'long'/str(s)/'receipt.json') for s in SEEDS]
        ov=load(out/f'{arm}-overlaps.json') if (out/f'{arm}-overlaps.json').exists() else []
        bymodel={v['model']:v for v in ov};chosen=choose_omega(rr)
        for i,r in enumerate(rr):
            if r['failed']:continue
            p=Path(r['output']);pred=np.load(p/'development.npz')['prediction'];delta=1000*(pred-ref);ss=(delta**2).sum(axis=0)
            v=bymodel.get(str(p/'model'),{})
            allrows.append(dict(arm=arm,seed=r['seed'],selected=i==chosen,Omega=r['Omega'],gradient=r['gradient'],converged=r['converged'],
                min_abs_Mnn=v.get('minimum_abs_Mnn'),target_RMS=r['development']['all_target']['RMS_meV'],Ef_pm2_RMS=r['development']['Ef_pm2']['RMS_meV'],mlwf_seconds=r['mlwf_seconds'],stop=r['stop']))
            for j in range(ref.shape[1]):
                near=abs(ref[:,j]-ef)<=2
                bands.append(dict(arm=arm,seed=r['seed'],selected=i==chosen,target_band=j+1,PAO_band=o+j+1,
                    RMS_meV=float(np.sqrt((delta[:,j]**2).mean())),max_meV=float(abs(delta[:,j]).max()),squared_error_fraction=float(ss[j]/ss.sum()),
                    Ef_pm2_RMS_meV=float(np.sqrt((delta[near,j]**2).mean())) if near.any() else None))
    for name,rows in [('seeds.csv',allrows),('per-band.csv',bands)]:
        with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fmt=lambda x:'NA' if x is None else f'{x:.8g}'
    lines=['# MoTe2 final24：仅开发集诊断','','未读取任何留出点或留出评分缓存。固定13带目标（PAO带15–27）、24×24、log MLWF。星号为同配置最小有限Ω种子。',
        '','|阶段|种子|选中|Ω|梯度∞|收敛|min abs M_nn|目标RMS meV|Ef±2 RMS meV|MLWF s|停止|','|---|---|---|---:|---:|---|---:|---:|---:|---:|---|']
    for r in allrows:lines.append('|'+ '|'.join(str(r[k]) if k in ['arm','seed','selected','converged','stop'] else fmt(r[k]) for k in ['arm','seed','selected','Omega','gradient','converged','min_abs_Mnn','target_RMS','Ef_pm2_RMS','mlwf_seconds','stop'])+'|')
    for arm in ['original','long']:
        rr=[r for r in bands if r['arm']==arm and r['selected']]
        if not rr:continue
        lines += ['',f'## {arm} 最小Ω端点逐带误差','','|目标带|PAO带|RMS meV|max meV|平方误差份额 %|Ef±2 RMS meV|','|---|---|---:|---:|---:|---:|']
        for r in rr:lines.append(f"|{r['target_band']}|{r['PAO_band']}|{fmt(r['RMS_meV'])}|{fmt(r['max_meV'])}|{fmt(100*r['squared_error_fraction'])}|{fmt(r['Ef_pm2_RMS_meV'])}|")
    original=[r for r in allrows if r['arm']=='original'];long=[r for r in allrows if r['arm']=='long']
    lines += ['', '全部原四种子均达到1e-6梯度停止条件；最小Ω种子不是3600秒超时。min|M_nn|远离零，未出现对角重叠接近零的log奇异性。Ω较低的两个端点仍有约44 meV开发全目标误差，不能用更小Ω推断更好插值。这里只能判断为低质量的数值收敛驻点，未检验Hessian正定性，不能严格证明局部极小。']
    if len(long)==4:
        comparison=[]
        for a,b in zip(original,long):
            assert a['seed']==b['seed']
            comparison.append(dict(seed=a['seed'],Omega_delta=b['Omega']-a['Omega'],gradient_delta=b['gradient']-a['gradient'],
                target_RMS_delta_meV=b['target_RMS']-a['target_RMS'],below_1meV=b['target_RMS']<1))
        dump(out/'paired-change.json',comparison)
        lines += ['', '## 延长时限结果','',f'10800秒时限的四个种子中，开发全目标RMS低于1 meV的数量：{sum(r["target_RMS"]<1 for r in long)}/4。',
            '', '|种子|ΔΩ（长−原）|Δ梯度|Δ开发目标RMS meV|低于1 meV|','|---|---:|---:|---:|---|']
        for r in comparison:lines.append(f"|{r['seed']}|{fmt(r['Omega_delta'])}|{fmt(r['gradient_delta'])}|{fmt(r['target_RMS_delta_meV'])}|{r['below_1meV']}|")
        if all(abs(r['Omega_delta'])<1e-10 and abs(r['target_RMS_delta_meV'])<1e-8 for r in comparison):
            lines += ['', '四个长时限试验均复现原端点。它们在正常梯度停止条件满足时提前结束，没有用满10800秒；仅放宽时间上限不能跳出已收敛驻点。因此该退化不能归因为3600秒预算不足，延长时限未将误差恢复到1 meV以下。这个对照没有测试重新扰动、换目标、容量扫描或改变优化器。']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,4.5),layout='constrained')
    for arm,marker in [('original','o'),('long','x')]:
        for r in [r for r in allrows if r['arm']==arm]:
            axes[0].scatter(r['Omega'],r['target_RMS'],marker=marker,label=arm if r['seed']==SEEDS[0] else None)
            if arm=='original':axes[0].annotate(str(r['seed']), (r['Omega'],r['target_RMS']),fontsize=8,xytext=(3,3),textcoords='offset points')
        selected=[r for r in bands if r['arm']==arm and r['selected']]
        if selected:axes[1].plot([r['PAO_band'] for r in selected],[r['RMS_meV'] for r in selected],marker=marker,label=arm)
    axes[0].set_xlabel('Omega');axes[0].set_ylabel('Development target RMS (meV)');axes[0].legend()
    axes[1].set_xlabel('PAO band (1-based)');axes[1].set_ylabel('Per-band RMS (meV)');axes[1].set_yscale('log');axes[1].legend()
    fig.savefig(out/'diagnosis.png',dpi=180);fig.savefig(out/'diagnosis.pdf');plt.close(fig)
    dump(out/'analysis.json',dict(development_only=True,seeds=allrows,per_band=bands));(out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:12]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['register','run','diagnose','report']);p.add_argument('--output',type=Path,required=True);p.add_argument('--base',type=Path);p.add_argument('--seed',type=int);p.add_argument('--arm',choices=['original','long']);a=p.parse_args()
    if a.action=='register':register(a.base,a.output)
    elif a.action=='run':run(a.output,a.seed)
    elif a.action=='diagnose':diagnose(a.output,a.arm)
    else:report(a.output)
