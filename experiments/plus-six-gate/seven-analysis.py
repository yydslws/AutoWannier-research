"""Freeze label-free choices, then open the registered holdout exactly once."""
from pathlib import Path
import hashlib
import gzip
import itertools
import json
import os
import sys
import numpy as np
import h5py

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=Path(os.environ['AW_DATA'])/'plus-six-gate-seven-20261122'
sys.path.insert(0,str(ROOT/'tools'))
from evaluation import AO,Model,read_complex
sys.path.insert(0,str(ROOT/'experiments/frozen-scdm'))
from run import metrics


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def load(p):return json.loads(Path(p).read_text())


def freeze():
    reg=load(BASE/'registration.json');assert not (BASE/'selection-before-scoring.json').exists()
    source=load(BASE/'source.json')
    for f,h in source['solver_wrapper_sha256'].items():assert sha(BASE/f)==h
    for f,h in source['file_sha256'].items():assert sha(f)==h
    files={};choices={};q=np.array(list(itertools.product(np.arange(16)/16,np.arange(16)/16,[0.])))
    for m,meta in reg['materials'].items():
        if not meta['eligible']:
            choices[m]=dict(selected=None,status=meta['failure']);continue
        pre=Path(meta['inputs'])
        for f,h in meta['input_sha256'].items():assert sha(pre/f)==h
        assert sha(pre/'sparse_matrix.jld')==meta['cache_sha256']
        arms={'A':[],'B':[]};constructions={}
        for key,j in reg['jobs'].items():
            if j['material']!=m:continue
            p=BASE/'runs'/key;r=load(p/'report.json')
            assert load(p/'config.json')==j['config']
            assert r['material']==m and r['seed']==j['seed'] and r['form']=='log'
            names=['report.json','config.json']
            if not r['failed']:
                assert r['subspace_change']<1e-8 and r['frozen_projector_error']<1e-8
                assert r['final']['orthonormality_error']<1e-8
                assert np.isfinite(r['final']['Omega_log']) and np.isfinite(r['final']['log_gradient'])
                con=(r['scdm']['anchor_point'],r['scdm']['selected']['columns'])
                if j['arm'] in constructions:assert con==constructions[j['arm']]
                else:constructions[j['arm']]=con
                names+=['initial-gauge.h5','U_optimized.h5','H_k_wann.h5','W_AO.h5']
                model=Model(p,mesh=16)
                with h5py.File(p/'H_k_wann.h5') as f:h=read_complex(f['H_k_wann']).transpose(0,2,1)
                diff=float(np.max(abs(model.bands(q)-np.linalg.eigvalsh((h+h.conj().transpose(0,2,1))/2))))
                assert diff<1e-9
            else:diff=None
            files[key]=dict(files={f:sha(p/f) for f in names},training_roundtrip_eV=diff)
            arms[j['arm']].append(dict(seed=j['seed'],success=not r['failed'],
                Omega_log=r.get('final',{}).get('Omega_log') if not r['failed'] else None))
        assert all(len(v)==3 for v in arms.values())
        Aok=all(x['success'] for x in arms['A']);Bok=all(x['success'] for x in arms['B'])
        row=dict(A=arms['A'],B=arms['B'],A_valid=Aok,B_valid=Bok,
                 selected=None,status='A incomplete: gate unavailable',r=None)
        if Aok:
            oa=float(np.mean([x['Omega_log'] for x in arms['A']]))
            a=oa/meta['configs']['A']['num_wann'];row.update(Omega_A=oa,a=a)
            if Bok and a>0:
                ob=float(np.mean([x['Omega_log'] for x in arms['B']]))
                d=(ob-oa)/6;ratio=d/a
                row.update(Omega_B=ob,d=d,r=ratio,threshold_3a=3*a,
                    selected='B' if d<=3*a else 'A',status='comparable')
            else:row.update(selected='A',status='B unavailable: availability fallback'
                            if not Bok else 'Nonpositive Omega_A: gate fallback')
        row['per_seed']=[]
        for seed in reg['seeds']:
            aa=next(x for x in arms['A'] if x['seed']==seed)
            bb=next(x for x in arms['B'] if x['seed']==seed)
            v=dict(seed=seed,selected=None,r=None,status='A unavailable')
            if aa['success']:
                a=aa['Omega_log']/meta['configs']['A']['num_wann']
                if bb['success'] and a>0:
                    d=(bb['Omega_log']-aa['Omega_log'])/6
                    v.update(selected='B' if d<=3*a else 'A',r=d/a,status='comparable')
                else:v.update(selected='A',status='availability fallback')
            row['per_seed'].append(v)
        choices[m]=row
    assert sha(reg['point_file'])==reg['point_sha256']
    dump(BASE/'selection-before-scoring.json',dict(choices=choices,endpoints=files,
         registration_sha256=sha(BASE/'registration.json'),point_sha256=reg['point_sha256'],
         holdout_reference_read=False))
    print(json.dumps(choices,indent=2))


def score():
    reg=load(BASE/'registration.json');frozen=load(BASE/'selection-before-scoring.json')
    out=BASE/'holdout-evaluation';assert not out.exists(), 'Refuse reopening holdout'
    assert sha(BASE/'registration.json')==frozen['registration_sha256']
    for key,row in frozen['endpoints'].items():
        for fn,h in row['files'].items():assert sha(BASE/'runs'/key/fn)==h
    assert sha(reg['point_file'])==reg['point_sha256']
    out.mkdir();dump(out/'opened.json',dict(selection_sha256=sha(BASE/'selection-before-scoring.json'),
        point_sha256=reg['point_sha256'],endpoint_preflight_passed=True))
    q=np.array(load(reg['point_file']));assert q.shape==(1000,3)
    rows=[]
    for m,meta in reg['materials'].items():
        if not meta['eligible']:continue
        ao=AO(meta['inputs']);o=meta['excluded_bands'];n=meta['target_bands'];ref=ao.bands(q)[:,o:o+n]
        for key,j in reg['jobs'].items():
            if j['material']!=m:continue
            p=BASE/'runs'/key;r=load(p/'report.json')
            row=dict(key=key,material=m,arm=j['arm'],seed=j['seed'],failed=r['failed'],
                     construction_success=r['construction_success'],error=r.get('error'))
            if not r['failed']:
                f=r['final'];row.update(metrics=metrics(ref,Model(p,mesh=16).bands(q)[:,:n],ao.ef),
                    Omega_log=f['Omega_log'],Omega_standard=f['Omega'],gradient_log=f['log_gradient'],
                    gradient_standard=f['full_gradient'],min_abs_Nnn=f['global_min_abs_Nnn'],
                    near_zero_count=f['total_count_below_1e_minus6'],converged=r['converged'],
                    seconds=r['seconds'],iterations=r['iterations'],stop=r['stop'],
                    anchor=r['scdm']['anchor_point'],columns=r['scdm']['selected']['columns'])
            rows.append(row)
        print('scored',m,flush=True)
        dump(out/'results.json',dict(rows=rows,complete=False))
    summaries={};hits=0;denom=0
    for m,choice in frozen['choices'].items():
        s=dict(choice);means={}
        for arm in ['A','B']:
            rr=[r for r in rows if r['material']==m and r['arm']==arm and not r['failed']]
            if len(rr)==3:means[arm]=float(np.mean([r['metrics']['all_target']['RMS_meV'] for r in rr]))
        s['mean_all_target_RMS_meV']=means
        for v in s.get('per_seed',[]):
            rr={r['arm']:r for r in rows if r['material']==m and r['seed']==v['seed'] and not r['failed']}
            if len(rr)==2 and v['selected'] is not None:
                errors={a:r['metrics']['all_target']['RMS_meV'] for a,r in rr.items()}
                v.update(all_target_RMS_meV=errors,lower_error_arm=min(errors,key=errors.get)
                         if errors['A']!=errors['B'] else 'tie',
                         regret_meV=errors[v['selected']]-min(errors.values()))
        if choice['status']=='comparable' and len(means)==2:
            selected=choice['selected'];other='A' if selected=='B' else 'B'
            s.update(selected_minus_other_meV=means[selected]-means[other],
                regret_meV=means[selected]-min(means.values()),
                lower_error_arm=min(means,key=means.get) if means['A']!=means['B'] else 'tie',
                hit=means[selected]<means[other],tie=means[selected]==means[other])
            if not s['tie']:denom+=1;hits+=int(s['hit'])
        summaries[m]=s
    for key,row in frozen['endpoints'].items():
        for fn,h in row['files'].items():assert sha(BASE/'runs'/key/fn)==h
    result=dict(rows=rows,summaries=summaries,hits=hits,comparable_non_ties=denom,
                fixed_material_count=7,run_count=len(reg['jobs']),complete=True)
    dump(out/'results.json',result);dump(out/'complete.json',dict(results_sha256=sha(out/'results.json'),
         selection_sha256=sha(BASE/'selection-before-scoring.json'),endpoint_files_unchanged=True))


def report():
    result=load(BASE/'holdout-evaluation/results.json');assert result['complete']
    reg=load(BASE/'registration.json');dft=load(BASE/'dft-registration.json')
    # Display a valid arm's mean Omega even when the other arm makes the gate unavailable.
    for s in result['summaries'].values():
        for arm in ['A','B']:
            rr=s.get(arm,[])
            if len(rr)==3 and all(r['success'] for r in rr):
                s.setdefault('Omega_'+arm,float(np.mean([r['Omega_log'] for r in rr])))
    def fmt(v):return '—' if v is None else (f'{v:.6g}' if isinstance(v,float) else str(v))
    lines=['# 固定七材料：VPS最小价基 + plus-six gate', '',
        'log，16×16×1，配对种子2026111921/22/23，各600秒；1000点留出集只在全部终点及Ω判据选择冻结后开启一次。', '',
        '## 输入与半芯间隙检查', '',
        '|材料|排除/N|SCF步数|末次NormRD|全局半芯间隙 eV|最小S本征值|状态|',
        '|---|---|---:|---:|---:|---:|---|']
    for m,meta in reg['materials'].items():
        d=meta['dft'];g=meta.get('semicore_boundary',{});v=meta.get('input_validation',{})
        lines.append('|'+ '|'.join(map(fmt,[m,f"{meta['excluded_bands']}/{meta['target_bands']}",
            d.get('scf_iterations'),d.get('scf_last_normRD'),g.get('global_gap_eV'),v.get('S_min_eigenvalue'),
            '通过（无排芯边界）' if meta['eligible'] and not meta['excluded_bands'] else
            '通过' if meta['eligible'] else meta.get('failure',d.get('error'))]))+'|')
    lines+=['','## Gate与材料级平均全目标误差','','Ω均为三种子log目标算术均值；误差为三种子RMS算术均值（meV）。', '',
        '|材料|nw_A|Ω_A|Ω_B|r|选择|A误差|B误差|所选−另一组|遗憾|状态|',
        '|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|']
    for m,s in result['summaries'].items():
        meta=reg['materials'][m];means=s['mean_all_target_RMS_meV']
        lines.append('|'+ '|'.join(map(fmt,[m,meta['target_bands'],s.get('Omega_A'),s.get('Omega_B'),s.get('r'),
            s['selected'],means.get('A'),means.get('B'),s.get('selected_minus_other_meV'),s.get('regret_meV'),s['status']]))+'|')
    lines+=['',f"可比较且非平局材料：命中 {result['hits']}/{result['comparable_non_ties']}；构造失败回退不计误差命中。",'',
        '## 逐种子判据（辅助，不改变材料主判据）','',
        '|材料|种子|r|选择|误差更小方|遗憾 meV|状态|',
        '|---|---:|---:|---|---|---:|---|']
    for m,s in result['summaries'].items():
        for v in s.get('per_seed',[]):
            lines.append('|'+ '|'.join(map(fmt,[m,v['seed'],v['r'],v['selected'],v.get('lower_error_arm'),
                                               v.get('regret_meV'),v['status']]))+'|')
    lines+=['',
        '## 配置与冻结上限','','|材料|B删除壳层（Z/l/径向序号）|B池大小|最终冻结上限 Ef+eV|B冻结态数 min/max|',
        '|---|---|---:|---:|---|']
    for m,meta in reg['materials'].items():
        if not meta['eligible']:continue
        cnt=meta['B_frozen_counts_each_k']
        lines.append('|'+ '|'.join(map(fmt,[m,', '.join(meta['removed_shells']) or '无',
            len(meta['configs']['B']['scdm_column_pool']),meta['final_upper_relative_eV'],f'{min(cnt)}/{max(cnt)}']))+'|')
    lines+=['','## 逐终点结果','','误差列分别为全目标、参考Ef±2 eV、其余（meV）；近零项口径为有向(k,b,WF)中 |N_nn|<1e-6 的个数。','',
        r'|材料|组|种子|全目标|Ef±2|其余|Ω_log|Ω_standard|log梯度|最小\|N\||近零项|收敛|秒|停止/失败|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|']
    for r in result['rows']:
        me=r.get('metrics',{});vals=[r['material'],r['arm'],r['seed']]
        vals += [(me.get(k) or {}).get('RMS_meV') for k in ['all_target','Ef_pm2','outside_Ef_pm2']]
        vals += [r.get(k) for k in ['Omega_log','Omega_standard','gradient_log','min_abs_Nnn','near_zero_count']]
        vals += ['是' if r.get('converged') else '否' if not r['failed'] else '—',r.get('seconds'),
                 r.get('stop') if not r['failed'] else (r.get('error') or '失败').split('\n')[0]]
        lines.append('|'+ '|'.join(map(fmt,vals))+'|')
    lines+=['','## 逐带RMS（meV）','']
    for m,meta in reg['materials'].items():
        lines += [f'### {m}', '', '|组|种子|'+'|'.join(f'T{i}' for i in range(1,meta['target_bands']+1))+'|',
                  '|---|---:|'+'---:|'*meta['target_bands']]
        for r in result['rows']:
            if r['material']!=m:continue
            vals=r.get('metrics',{}).get('per_band_RMS_meV',[None]*meta['target_bands'])
            lines.append('|'+ '|'.join(map(fmt,[r['arm'],r['seed']]+vals))+'|')
        if not meta['eligible']:lines += ['',meta['failure']]
        lines.append('')
    (HERE/'TABLES-SEVEN.md').write_text('\n'.join(lines)+'\n')
    dump(HERE/'seven-results.json',result)
    audits={key:dict(report_sha256=frozen['files']['report.json'],
                    initial=load(BASE/'runs'/key/'report.json').get('initial'),
                    final=load(BASE/'runs'/key/'report.json').get('final'))
            for key,frozen in load(BASE/'selection-before-scoring.json')['endpoints'].items()}
    (HERE/'seven-endpoint-audits.json.gz').write_bytes(gzip.compress(
        json.dumps(audits,ensure_ascii=False,allow_nan=False).encode(),mtime=0))
    from openpyxl import Workbook
    from openpyxl.styles import Font,PatternFill
    wb=Workbook();wb.remove(wb.active)
    def sheet(name,header,rows):
        ws=wb.create_sheet(name);ws.append(header)
        for row in rows:ws.append(row)
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
        for cell in ws[1]:
            cell.font=Font(color='FFFFFF',bold=True);cell.fill=PatternFill('solid',fgColor='305080')
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value,float):cell.number_format='0.000000'
        for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=22
    gate=[]
    for m,s in result['summaries'].items():
        a=s['mean_all_target_RMS_meV'];gate.append([m,s.get('Omega_A'),s.get('Omega_B'),s.get('r'),
            s['selected'],a.get('A'),a.get('B'),s.get('selected_minus_other_meV'),s.get('regret_meV'),s['status']])
    sheet('gate',['material','Omega_A_log','Omega_B_log','ratio','selected','A_RMS_meV','B_RMS_meV',
                  'selected_minus_other_meV','regret_meV','status'],gate)
    rows=[];bands=[]
    for r in result['rows']:
        me=r.get('metrics',{});rows.append([r['material'],r['arm'],r['seed'],r['failed']]+
            [(me.get(k) or {}).get('RMS_meV') for k in ['all_target','Ef_pm2','outside_Ef_pm2']]+
            [r.get(k) for k in ['Omega_log','Omega_standard','gradient_log','min_abs_Nnn','near_zero_count',
                               'converged','seconds','stop','error']])
        bands.extend([r['material'],r['arm'],r['seed'],i,v] for i,v in enumerate(me.get('per_band_RMS_meV',[]),1))
    sheet('endpoints',['material','arm','seed','failed','all_RMS_meV','Ef_pm2_RMS_meV','outside_RMS_meV',
        'Omega_log','Omega_standard','gradient_log','min_abs_Nnn','near_zero_count','converged','seconds','stop','error'],rows)
    sheet('bands',['material','arm','seed','target_band_1based','RMS_meV'],bands)
    sheet('DFT',['material','C2DB_ID','excluded','N','SCF_steps','SCF_normRD','semicore_global_gap_eV','S_min_eigenvalue'],
        [[m,dft['materials'][m]['chosen']['id'],x['excluded_bands'],x['target_bands'],x['dft'].get('scf_iterations'),
          x['dft'].get('scf_last_normRD'),x.get('semicore_boundary',{}).get('global_gap_eV'),
          x.get('input_validation',{}).get('S_min_eigenvalue')] for m,x in reg['materials'].items()])
    wb.save(HERE/'seven-results.xlsx')
    for src,dest in [('registration.json','seven-model-registration.json'),
         ('selection-before-scoring.json','seven-selection-before-scoring.json'),
         ('dft-submission.json','seven-dft-submission.json'),('submission.json','seven-submission.json')]:
        dump(HERE/dest,load(BASE/src))


if __name__=='__main__':{'freeze':freeze,'score':score,'report':report}[sys.argv[1]]()
