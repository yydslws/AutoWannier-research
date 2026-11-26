"""Compare existing final24 random and AO-bootstrap endpoints; no new solving/scoring."""
import argparse,csv,math,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from workflow.selection import load,dump,valid,choose_omega
from workflow.run import sha

def csv_write(path,rows):
    with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main(base,out):
    out.mkdir(parents=True,exist_ok=False);reg=load(base/'expansion-registration.json');rows=[];raw=[];provenance={}
    for m,v in sorted(reg['materials'].items()):
        result_path=base/'materials'/m/'result.json';result=load(result_path);provenance[str(result_path)]=sha(result_path)
        candidates=[]
        for rec in v['baseline_seeds']:
            if valid(rec):candidates.append(dict(source='random',seed=rec['seed'],receipt=rec))
        random=candidates[choose_omega([c['receipt'] for c in candidates])]
        assert random['receipt']['output']==v['baseline']['output']
        fine=result.get('fine');bootstrap=None
        if fine and valid(fine):
            bootstrap=dict(source='bootstrap',seed=None,receipt=fine);candidates.append(bootstrap)
        # Stable ties prefer original random sequence; no convergence filtering.
        selected=candidates[choose_omega([c['receipt'] for c in candidates])]
        expected=v['config'];expected={k:x for k,x in expected.items() if k not in ['mlwf_initial_global_seed','mlwf_initial_ao_file']}
        for c in candidates:
            r=c['receipt'];cfgpath=Path(r['output'])/'config.json';cfg=load(cfgpath);cfg={k:x for k,x in cfg.items() if k not in ['mlwf_initial_global_seed','mlwf_initial_ao_file']};assert cfg==expected and cfg['kmesh']==[24,24,1]
            provenance[str(cfgpath)]=sha(cfgpath)
        def rms(c,metric='all_target'):
            return None if c is None else (c['receipt']['development'].get(metric) or {}).get('RMS_meV')
        best=min(candidates,key=lambda c:rms(c));err=rms(selected);minimum=rms(best);gap=err-minimum
        rank=1+sum(rms(c)<err-1e-9 for c in candidates)
        near=(gap<=.1 or err<=minimum*1.1)
        row=dict(material=m,candidate_count=len(candidates),selected_source=selected['source'],selected_seed=selected['seed'],selected_Omega=selected['receipt']['Omega'],selected_converged=selected['receipt']['converged'],
           merged_RMS_meV=err,random_selected_RMS_meV=rms(random),bootstrap_RMS_meV=rms(bootstrap),delta_vs_random_meV=err-rms(random),delta_vs_bootstrap_meV=None if bootstrap is None else err-rms(bootstrap),
           merged_Ef_pm2_RMS_meV=rms(selected,'Ef_pm2'),random_Ef_pm2_RMS_meV=rms(random,'Ef_pm2'),bootstrap_Ef_pm2_RMS_meV=rms(bootstrap,'Ef_pm2'),
           error_min_RMS_meV=minimum,error_min_source=best['source'],error_min_seed=best['seed'],error_min_Omega=best['receipt']['Omega'],error_min_converged=best['receipt']['converged'],
           selected_error_rank=rank,excess_RMS_meV=gap,excess_percent=None if minimum==0 else 100*gap/minimum,
           exact_min=gap<=1e-9,within_0p01_meV=gap<=.01,within_0p1_meV=gap<=.1,within_1_meV=gap<=1,within_10percent=err<=minimum*1.1,
           near_min_0p1meV_or_10percent=near,bootstrap_failure=None if bootstrap else result.get('error',fine.get('error') if fine else 'no fine endpoint'))
        rows.append(row)
        for c in candidates:
            r=c['receipt'];raw.append(dict(material=m,source=c['source'],seed=c['seed'],output=r['output'],Omega=r['Omega'],converged=r['converged'],gradient=r['gradient'],stop=r['stop'],RMS_meV=rms(c),Ef_pm2_RMS_meV=rms(c,'Ef_pm2'),selected_by_Omega=c is selected,selected_by_error=c is best))
    csv_write(out/'comparison.csv',rows);csv_write(out/'candidates.csv',raw)
    paired=[r for r in rows if r['bootstrap_RMS_meV'] is not None]
    def changes(field,rr):
        return dict(improved=sum(r[field]<-1e-6 for r in rr),worse=sum(r[field]>1e-6 for r in rr),same=sum(abs(r[field])<=1e-6 for r in rr))
    summary=dict(materials=len(rows),candidates=len(raw),bootstrap_selected=sum(r['selected_source']=='bootstrap' for r in rows),random_selected=sum(r['selected_source']=='random' for r in rows),
      merged_below_1meV=sum(r['merged_RMS_meV']<1 for r in rows),random_below_1meV=sum(r['random_selected_RMS_meV']<1 for r in rows),bootstrap_below_1meV=sum(r['bootstrap_RMS_meV']<1 for r in paired),bootstrap_available=len(paired),
      selected_converged=sum(r['selected_converged'] for r in rows),versus_random=changes('delta_vs_random_meV',rows),versus_bootstrap=changes('delta_vs_bootstrap_meV',paired),
      omega_selected_exact_error_min=sum(r['exact_min'] for r in rows),within_0p01meV=sum(r['within_0p01_meV'] for r in rows),within_0p1meV=sum(r['within_0p1_meV'] for r in rows),within_1meV=sum(r['within_1_meV'] for r in rows),within_10percent=sum(r['within_10percent'] for r in rows),near_min_0p1meV_or_10percent=sum(r['near_min_0p1meV_or_10percent'] for r in rows),
      largest_error_gap=sorted(rows,key=lambda r:-r['excess_RMS_meV'])[:5])
    dump(out/'summary.json',summary);dump(out/'provenance.json',dict(development_only=True,no_new_training=True,no_new_spectral_evaluation=True,registration=str(base/'expansion-registration.json'),registration_sha256=sha(base/'expansion-registration.json'),inputs_sha256=provenance,
       selection='minimum finite Omega, include unconverged finite endpoints; ties random seed order then bootstrap',error_check='all_target RMS; error-min candidate is retrospective diagnostic only',near_definition='absolute excess <=0.1 meV OR relative excess <=10%; report raw gaps and additional thresholds',rows=rows))
    fmt=lambda v:'—' if v is None else f'{v:.7g}'
    lines=['# 现有24×24端点合并：仅开发集','', '只读取现有运行记录、配置及已保存开发评分；未训练新模型、未重新计算任何能谱或开发分数，未访问留出。每材料固定原final24全目标已选配置：原四随机种子加一个逐级初始化端点。BP没有逐级端点，仅四随机种子。有效有限未收敛端点参与Ω选择，沿用原协议；精确Ω并列时按原随机种子顺序，再逐级端点。',
      '', '以下误差均为开发全目标RMS（meV）。误差最低端点只作事后诊断，不参与合并方案选择。Ef±2结果另存comparison.csv。',
      '', '|材料|合并选择|Ω|收敛|随机四种子方案误差|逐级方案误差|合并方案误差|候选最低误差|合并误差排名|超出最低误差|', '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        who='逐级' if r['selected_source']=='bootstrap' else f'随机 {r["selected_seed"]}'
        lines.append(f'|{r["material"]}|{who}|{fmt(r["selected_Omega"])}|{r["selected_converged"]}|{fmt(r["random_selected_RMS_meV"])}|{fmt(r["bootstrap_RMS_meV"])}|{fmt(r["merged_RMS_meV"])}|{fmt(r["error_min_RMS_meV"])}|{r["selected_error_rank"]}/{r["candidate_count"]}|{fmt(r["excess_RMS_meV"])}|')
    lines+=['','## 汇总','',f'合并选逐级端点{summary["bootstrap_selected"]}/26，随机端点{summary["random_selected"]}/26；已选端点收敛{summary["selected_converged"]}/26。低于1 meV：随机方案{summary["random_below_1meV"]}/26、逐级方案{summary["bootstrap_below_1meV"]}/25（BP失败）、合并方案{summary["merged_below_1meV"]}/26。',
      '',f'相对随机方案：{summary["versus_random"]}；相对25个有效逐级端点：{summary["versus_bootstrap"]}。改善/变差的数值容差为1e−6 meV。',
      '', '## 最小Ω是否对应最低或接近最低开发误差','',f'严格最低（差≤1e−9 meV）：{summary["omega_selected_exact_error_min"]}/26；绝对差≤0.01/0.1/1 meV：{summary["within_0p01meV"]}/{summary["within_0p1meV"]}/{summary["within_1meV"]}（分母均26）；相对差≤10%：{summary["within_10percent"]}/26。',
      '',f'“接近”采用绝对差≤0.1 meV或相对差≤10%的描述性门槛，共{summary["near_min_0p1meV_or_10percent"]}/26。该门槛为本轮报告定义，另提供所有原始绝对/相对差，不作先验统计检验。',
      '', '|不满足接近门槛的材料|最小Ω端点误差|最低误差|差值 meV|相对超额 %|最低误差来源|最低误差端点Ω|最低误差端点收敛|', '|---|---:|---:|---:|---:|---|---:|---|']
    for r in rows:
        if r['near_min_0p1meV_or_10percent']:continue
        lines.append(f'|{r["material"]}|{fmt(r["merged_RMS_meV"])}|{fmt(r["error_min_RMS_meV"])}|{fmt(r["excess_RMS_meV"])}|{fmt(r["excess_percent"])}|{r["error_min_source"]} {r["error_min_seed"]}|{fmt(r["error_min_Omega"])}|{r["error_min_converged"]}|')
    lines+=['', '结论：在同配置候选之间，更低Ω不保证更低或接近最低的开发误差。该比较只适用于本轮已保存的4/5个候选，不能推断所有可能规范的最低误差。全部候选Ω、收敛状态与开发误差见candidates.csv。']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n');print(summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.base,a.output)
