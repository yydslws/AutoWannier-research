"""Development-only AO-Wannier warm-start comparison and provenance audit."""
import argparse,csv,sys
from pathlib import Path
import numpy as np
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump,metrics
from workflow.run import sha
from tools.audit_ao_seed_subspace import audit as audit_seed
from tools.evaluation import Model
from tools.ao_bloch_seed import grid,bloch

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main(out,verify=False):
    reg=load(out/'registration.json');fmt=lambda v:'NA' if v is None else f'{v:.8g}'
    lines=['# AO Wannier 布洛赫求和初猜：仅开发集','',
      '先测MoTe₂，再按门槛推广。所有目标配置保持final24按开发全目标误差选中的配置；Ef±2作为同模型附报，不改用另一Ef±2已选配置。全程只用原开发点，不访问留出坐标、参考谱或评分。',
      '', 'AO系数约定为 W(k)=Σ_R exp(+2πik·R) W(R)。从16×16端点的W_AO(k)反变换得到实空间Wannier系数，对偶数网格Nyquist边界作对称分配，再在新网格做布洛赫求和。用新网格的AO重叠矩阵S(k)及已选SCDM子空间投影：A=U_SCDM† C† S W_seed，取其极分解酉因子T，以U_SCDM T作为初始规范；保持已选子空间、冻结条件及优化参数，禁止随机旋转。',
      '', '## MoTe₂先验试验','', '|目标网格|Ω初始|Ω最终|收敛|梯度∞|开发全目标RMS meV|Ef±2 RMS meV|MLWF秒|本次总秒|', '|---|---:|---:|---|---:|---:|---:|---:|---:|']
    pilot=[]
    for n in [20,22,24]:
        p=out/'pilot'/str(n)/'receipt.json'
        if not p.exists():continue
        r=load(p);d=r.get('development',{});row=dict(mesh=n,failed=r['failed'],Omega_initial=r.get('Omega_initial'),Omega=r.get('Omega'),converged=r.get('converged'),gradient=r.get('gradient'),target_RMS_meV=d.get('all_target',{}).get('RMS_meV'),Ef_pm2_RMS_meV=(d.get('Ef_pm2') or {}).get('RMS_meV'),mlwf_seconds=r.get('mlwf_seconds'),total_seconds=r['total_seconds']);pilot.append(row)
        if r['failed']:lines.append(f'|{n}|失败：{r.get("error")}|')
        else:lines.append('|'+ '|'.join(str(row[k]) if k in ['mesh','converged'] else fmt(row[k]) for k in ['mesh','Omega_initial','Omega','converged','gradient','target_RMS_meV','Ef_pm2_RMS_meV','mlwf_seconds','total_seconds'])+'|')
    write_csv(out/'pilot.csv',pilot)
    if (out/'gate.json').exists():lines+=['',f'推广门槛：三次均收敛、|Ω−6|<0.5、开发全目标RMS<1 meV。通过={load(out/"gate.json")["passed"]}。门槛先于26材料运行固定。']
    rr=load(out/'expansion-registration.json')['materials'] if (out/'expansion-registration.json').exists() else {};rows=[];seeds=[];audits=[];done=0
    for m,v in sorted(rr.items()):
        p=out/'materials'/m/'result.json'
        if not p.exists():continue
        done+=1;r=load(p)
        baseline=v['baseline'];fine=r.get('fine',{});source=r.get('coarse_selected',{});d=fine.get('development',{});bd=baseline['development']
        row=dict(material=m,failed=r['failed'],coarse_seed=source.get('seed'),coarse_Omega=source.get('Omega'),baseline_Omega=baseline['Omega'],baseline_converged=baseline['converged'],new_Omega=fine.get('Omega'),converged=fine.get('converged'),
          baseline_RMS_meV=bd['all_target']['RMS_meV'],new_RMS_meV=d.get('all_target',{}).get('RMS_meV'),baseline_Ef_pm2_RMS_meV=(bd.get('Ef_pm2') or {}).get('RMS_meV'),new_Ef_pm2_RMS_meV=(d.get('Ef_pm2') or {}).get('RMS_meV'),
          baseline_fixed4_total_seconds=v['baseline_fixed_config_attempt_seconds'],new_coarse4_plus_fine1_total_seconds=r['total_attempt_seconds'],
          baseline_fixed4_parallel_wall_estimate=v['baseline_fixed_config_parallel_wall_estimate'],new_wall_seconds=r['wall_seconds'],
          baseline_full_pipeline_total_seconds=v['baseline_full_pipeline_attempt_seconds'],baseline_full_pipeline_wall_seconds=v['baseline_full_pipeline_wall_seconds'],
          new_coarse4_total_seconds=sum(x['total_seconds'] for x in r['coarse']),new_fine1_seconds=fine.get('total_seconds'),new_total_mlwf_seconds=r.get('total_mlwf_seconds'),error=r.get('error',fine.get('error')))
        row['delta_RMS_meV']=None if row['new_RMS_meV'] is None else row['new_RMS_meV']-row['baseline_RMS_meV'];row['total_time_ratio']=row['new_coarse4_plus_fine1_total_seconds']/row['baseline_fixed4_total_seconds'];rows.append(row)
        for c in r['coarse']:
            seeds.append(dict(material=m,seed=c.get('seed'),failed=c['failed'],converged=c.get('converged'),Omega=c.get('Omega'),selected=c.get('output')==source.get('output'),mlwf_seconds=c.get('mlwf_seconds'),total_seconds=c['total_seconds'],error=c.get('error')))
        if verify and fine and not fine['failed']:
            ref=np.load(out/'materials'/m/'development-reference.npz');dest=Path(fine['output']);cfg=load(dest/'config.json');expected=dict(v['config']);expected.pop('mlwf_initial_global_seed',None)
            path=cfg.pop('mlwf_initial_ao_file');assert cfg==expected and 'mlwf_initial_global_seed' not in cfg
            assert sha(path)==load(dest/'seed-provenance.json')['seed_sha256']
            for f,h in fine['endpoint_sha256'].items():assert sha(dest/'model'/f)==h
            for name,h in v['input_sha256'].items():assert sha(Path(v['inputs'])/name)==h
            pred=Model(dest/'model',mesh=24).bands(ref['k'])[:,:ref['reference'].shape[1]];assert metrics(ref['reference'],pred,cfg['fermi_level'])==fine['development']
            assert source['converged'] and not source['failed']
            cc=load(Path(source['output'])/'config.json');cc.pop('mlwf_initial_global_seed',None);assert cc==dict(expected,kmesh=[16,16,1])
            for f,h in source['endpoint_sha256'].items():assert sha(Path(source['output'])/'model'/f)==h
            rep=load(dest/'model/disentangle-report.json');assert rep['subspace_change_after_MLWF']<1e-8
            audits.append(dict(material=m,config_unchanged_except_initialization=True,source_converged=True,development_rescored_exactly=True,endpoint_hashes_verified=True,input_hashes_verified=True,AO_seed=load(dest/'seed-provenance.json'),projection_audit=audit_seed(v['inputs'],dest)))
    write_csv(out/'comparison.csv',rows);write_csv(out/'coarse-seeds.csv',seeds)
    if verify:dump(out/'endpoint-audit.json',audits)
    dump(out/'progress.json',dict(completed=done,total=len(rr),complete=done==26,rows=rows))
    lines+=['','## 全部26材料：同已选配置比较','',f'已完成 {done}/26；16阶段四种子选最小已收敛Ω，24阶段一次、无随机旋转。MoTe₂复用同参数的已完成16四种子与本轮24先验试验；用时按两阶段计入，未把此前20/22机制试验混入每材料训练成本。',
      '', '|材料|随机24 Ω|16→24 Ω|随机24目标RMS meV|16→24目标RMS meV|新端点收敛|随机24四种子总秒|16四种子+24一次总秒|用时比|',
      '|---|---:|---:|---:|---:|---|---:|---:|---:|']
    for r in rows:
        lines.append('|'+ '|'.join(str(r[k]) if k in ['material','converged'] else fmt(r[k]) for k in ['material','baseline_Omega','new_Omega','baseline_RMS_meV','new_RMS_meV','converged','baseline_fixed4_total_seconds','new_coarse4_plus_fine1_total_seconds','total_time_ratio'])+'|')
        if r['failed']:lines+=['',f'失败：{r["material"]}：{r["error"]}','']
    valid=[r for r in rows if not r['failed']]
    if valid:
        better=sum(r['new_RMS_meV']<r['baseline_RMS_meV']-1e-6 for r in valid);worse=sum(r['new_RMS_meV']>r['baseline_RMS_meV']+1e-6 for r in valid)
        before=sum(r['baseline_RMS_meV']<1 for r in valid);after=sum(r['new_RMS_meV']<1 for r in valid)
        totals=dict(materials=done,valid=len(valid),failed=done-len(valid),improved=better,worse=worse,unchanged=len(valid)-better-worse,baseline_below_1meV=before,new_below_1meV=after,
          baseline_fixed4_total_seconds=sum(r['baseline_fixed4_total_seconds'] for r in rows),new_total_seconds=sum(r['new_coarse4_plus_fine1_total_seconds'] for r in rows),new_converged=sum(bool(r['converged']) for r in valid))
        totals['total_time_ratio']=totals['new_total_seconds']/totals['baseline_fixed4_total_seconds'];totals['valid_pairs_baseline_seconds']=sum(r['baseline_fixed4_total_seconds'] for r in valid);totals['valid_pairs_new_seconds']=sum(r['new_coarse4_plus_fine1_total_seconds'] for r in valid);totals['valid_pairs_time_ratio']=totals['valid_pairs_new_seconds']/totals['valid_pairs_baseline_seconds'];dump(out/'summary.json',totals)
        lines+=['','## 汇总','',f'有效端点{len(valid)}/{done}；误差改善{better}、变差{worse}、在1e−6 meV容差内相同{len(valid)-better-worse}。全目标RMS<1 meV：随机24为{before}/{len(valid)}，16→24为{after}/{len(valid)}。新端点收敛{totals["new_converged"]}/{len(valid)}。',
          '',f'同已选配置的四随机24尝试总时长={fmt(totals["baseline_fixed4_total_seconds"])}秒；新方案16四种子+24一次总时长={fmt(totals["new_total_seconds"])}秒，用时比={fmt(totals["total_time_ratio"])}。各材料Ef±2误差、分阶段时间、实测墙钟及历史完整流程成本见comparison.csv。', '',f'仅对两方案都有有效端点的{len(valid)}个材料，原四随机24总秒={fmt(totals["valid_pairs_baseline_seconds"])}，新方案总秒={fmt(totals["valid_pairs_new_seconds"])}，用时比={fmt(totals["valid_pairs_time_ratio"])}。失败材料的短时退出不算成功加速。']
    if rows:
        lines+=['','## 同一模型的 Ef±2 开发误差与墙钟','','|材料|随机24 Ef±2 RMS meV|16→24 Ef±2 RMS meV|原四随机并发墙钟估计 秒|新两阶段墙钟 秒|','|---|---:|---:|---:|---:|']
        for r in rows:lines.append('|'+ '|'.join(str(r[k]) if k=='material' else fmt(r[k]) for k in ['material','baseline_Ef_pm2_RMS_meV','new_Ef_pm2_RMS_meV','baseline_fixed4_parallel_wall_estimate','new_wall_seconds'])+'|')
    if (out/'BP-diagnostic-note.json').exists():
        lines+=['','BP的四次已注册16阶段尝试均在MLWF前被冻结约束/正交性检查拒绝。事后独立单进程重建没有复现错误，提示数值敏感性仍需单独调查，不能断定配置本身不可行；诊断结果未替换已注册比较记录。']
    lines+=['', '用时口径：上表为各尝试的elapsed秒之和，包含求解器准备、优化、输出和开发评估；不是CPU秒。新方案包含16阶段四次尝试的全部成本。随机24列是原final24已选配置四次确认的总时长，早先候选筛选及共享准备另列baseline_full_pipeline字段。原final24确认的并发墙钟仅以四次时长最大值估计；新方案为实测材料级墙钟（MoTe₂为历史两阶段估计）。历史与本轮计算节点/负载不同，不能将时间比解释为严格同机加速比。若重做配置选择，两方案共享的选择成本需另计。',
      '', '![Comparison](comparison.png)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    if rows:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,1,figsize=(14,8),layout='constrained');names=[r['material'] for r in rows];x=np.arange(len(rows));idx=np.array([r['new_RMS_meV'] is not None for r in rows])
        axes[0].scatter(x,[r['baseline_RMS_meV'] for r in rows],label='final24 random (min Omega / 4)',marker='o')
        axes[0].scatter(x[idx],[r['new_RMS_meV'] for r in rows if r['new_RMS_meV'] is not None],label='16 WFs -> 24 (one deterministic)',marker='x');axes[0].set_yscale('log');axes[0].axhline(1,color='grey',ls='--');axes[0].set_ylabel('Development target RMS (meV)');axes[0].legend()
        axes[1].bar(x,[np.nan if r['failed'] else r['total_time_ratio'] for r in rows]);
        for j,r in enumerate(rows):
            if r['failed']:axes[1].text(j,.05,'Failed',rotation=90,ha='center',color='tab:red')
        axes[1].axhline(1,color='grey',ls='--');axes[1].set_ylabel('Total elapsed sum ratio\n(coarse4 + fine1) / random4')
        for ax in axes:ax.set_xticks(x,names,rotation=55,ha='right');ax.grid(axis='y',alpha=.2)
        fig.savefig(out/'comparison.png',dpi=180);fig.savefig(out/'comparison.pdf');plt.close(fig)
    print(f'Completed {done}/26',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--verify',action='store_true');a=p.parse_args();main(a.output,a.verify)
