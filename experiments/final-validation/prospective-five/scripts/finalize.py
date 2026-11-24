"""Freeze prospective arms before generating and once-scoring new holdout points."""
import csv,json,sys,datetime
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'source'))
from workflow.selection import load,dump,choose_omega,digest,SEEDS
from workflow.run import sha
from tools.evaluation import AO,Model
from workflow.selection import metrics
MATERIALS=['BP','AlN','InTe','TiS2']

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def freeze(validate_only=False):
    assert not (BASE/'freeze.json').exists()
    assert not (BASE/'structure-decision-pending.json').exists(), 'SiC structure source pending; holdout remains closed'
    if not validate_only and (BASE/'NbSe2-decision-pending.json').exists():
        raise RuntimeError('NbSe2 retry decision pending; do not open holdout')
    files={};entries=[]
    def record(path):
        files[str(path)]=sha(path)
        return load(path)
    for p in [BASE/'finalize.py',BASE/'source/tools/evaluation.py',BASE/'source/workflow/selection.py']:
        files[str(p)]=sha(p)
    amendment=record(BASE/'SiC-removal.json')
    assert amendment['active_materials']==MATERIALS and not amendment['holdout_generated_at_amendment']
    pointreg=record(BASE/'point-registration.json')
    dev=record(BASE/'points/development224.json')
    assert np.asarray(dev).shape==(224,3)
    dftreg=record(BASE/'dft-registration.json');record(BASE/'prediction-registration.json')
    record(BASE/'prediction-commit.json')
    if (BASE/'NbSe2-prediction-supplement.json').exists():
        record(BASE/'NbSe2-prediction-supplement.json')
    overrides=record(BASE/'dft-result-overrides.json') if (BASE/'dft-result-overrides.json').exists() else {}
    if overrides:
        record(BASE/'NbSe2-SCF-amendment.json')
    for material in MATERIALS:
        original=record(BASE/'dft'/material/'result.json')
        if dftreg['materials'][material].get('failed'):
            entries.append(dict(material=material,eligible=False,failure=dftreg['materials'][material]['reason'],dft=original));continue
        rawinput=Path(dftreg['materials'][material]['raw_input'])
        expected=dftreg['materials'][material]['raw_input_sha256']
        assert sha(rawinput)==expected;files[str(rawinput)]=expected
        dft=record(Path(overrides[material])) if material in overrides else original
        if dft['failed']:
            entries.append(dict(material=material,eligible=False,failure=dft.get('error'),dft=dft));continue
        if validate_only and not (BASE/'runs'/material/'complete.json').exists():
            entries.append(dict(material=material,eligible=True,incomplete=True));continue
        raw=Path(dft['inputs']).parent/'raw'
        for name,expected in dft['raw_output_sha256'].items():
            p=raw/name;assert sha(p)==expected;files[str(p)]=expected
        if material in overrides:
            retryreg=record(BASE/'retries/NbSe2-criterion-1e10/dft-registration.json')
            p=Path(retryreg['materials'][material]['raw_input'])
            expected=retryreg['materials'][material]['raw_input_sha256']
            assert sha(p)==expected;files[str(p)]=expected
            a=rawinput.read_text();b=p.read_text()
            assert b==a.replace('scf.criterion 1.0e-8','scf.criterion 1.0e-10')
        complete=record(BASE/'runs'/material/'complete.json')
        prediction=record(BASE/'predictions'/f'{material}.json')
        config=BASE/'configs'/f'{material}.json'
        assert sha(config)==prediction['config_sha256'];files[str(config)]=prediction['config_sha256']
        assert prediction['input_sha256']==dft['input_sha256']
        assert complete['prediction']==prediction['capacity_rule']['predicted_policy']
        arms={}
        for arm in ['none','scan']:
            result_path=BASE/'runs'/material/arm/'result.json'
            result=record(result_path)
            assert sha(result_path)==complete[f'{arm}_result_sha256']
            run=record(BASE/'runs'/material/arm/'run.json')
            assert run['input_sha256']==dft['input_sha256']
            for name,expected in dft['input_sha256'].items():
                path=Path(dft['inputs'])/name;assert sha(path)==expected;files[str(path)]=expected
            if arm=='scan':
                cs=record(BASE/'runs'/material/arm/'candidates.json')
                choices=record(BASE/'runs'/material/arm/'choices.json')
                assert len(cs)==6 and [c['id'] for c in cs]==[f'grid-extra{x}-mu0' for x in [0,1,2,4,6,9]]
                for metric,index in choices['indices'].items():
                    from workflow.selection import choose_error
                    assert index==choose_error(result['screen'],metric)
            for key,receipts in result['confirmations'].items():
                assert [r['seed'] for r in receipts]==SEEDS
                for receipt in receipts:
                    path=Path(receipt['output'])/'config.json';c=record(path)
                    assert c['mlwf_initial_global_seed']==receipt['seed']
                    assert digest(c)==receipt['config_sha256']
                    if receipt['failed']:continue
                    assert c['spread_form']=='log' and c['scdm_frozen']
                    assert np.isclose(c['scdm_mu'],prediction['U']-.1*(prediction['U']-prediction['L']),atol=1e-12,rtol=0)
                    assert np.isclose(c['scdm_sigma'],.2*(prediction['U']-prediction['L']),atol=1e-12,rtol=0)
                    assert c['num_wann']-prediction['target_count'] in ([0] if arm=='none' else [0,1,2,4,6,9])
                    optional=Path(receipt['output'])/'model/S_k_wann.h5'
                    if optional.exists():files[str(optional)]=sha(optional)
                    for name,expected in receipt['endpoint_sha256'].items():
                        p=Path(receipt['output'])/'model'/name;assert sha(p)==expected;files[str(p)]=expected
            for metric,s in result['selected'].items():
                if s['failed']:continue
                matched=[rr for rr in result['confirmations'].values() if any(r['output']==s['receipt']['output'] for r in rr)]
                assert len(matched)==1
                index=choose_omega(matched[0]);assert matched[0][index]==s['receipt']
            arms[arm]=result
        en=complete['development_no_scan_RMS_meV'];es=complete['development_scan_RMS_meV']
        for arm,expected in [('none',en),('scan',es)]:
            selected=arms[arm]['selected']['all_target']
            actual=None if selected['failed'] else selected['receipt']['development']['all_target']['RMS_meV']
            assert actual==expected
        predicted=complete['prediction']
        correct=None if en is None or es is None else (en>1.5*es if predicted=='scan' else en<=1.5*es or en-es<.5)
        assert correct==complete['rule_correct']
        entries.append(dict(material=material,eligible=True,dft=dft,prediction=prediction,complete=complete,arms=arms))
    if validate_only:
        dump(BASE/'pre-freeze-audit.json',dict(checked_utc=now(),verified_files=len(files),
            eligible=[r['material'] for r in entries if r['eligible']],
            audited_complete=[r['material'] for r in entries if r['eligible'] and not r.get('incomplete')],
            incomplete=[r['material'] for r in entries if r.get('incomplete')],
            failures=[r['material'] for r in entries if not r['eligible']],
            pending_NbSe2_decision=(BASE/'NbSe2-decision-pending.json').exists(),
            holdout_generated=False))
        print('Read-only pre-freeze checks passed; no freeze or holdout generated')
        return
    dump(BASE/'freeze.json',dict(frozen_utc=now(),files=files,materials=entries,points=pointreg,
         holdout_generated=False,holdout_read=False,all_development_verdicts_frozen=True))
    print('Frozen all four material statuses and all selected endpoints')

def score():
    frozen=load(BASE/'freeze.json')
    for p,expected in frozen['files'].items():assert sha(p)==expected
    folder=BASE/'holdout';folder.mkdir(exist_ok=False)
    # Exclusive folder/open marker prevents rerunning adaptive holdout evaluation.
    dump(folder/'opened.json',dict(started_utc=now(),freeze_sha256=sha(BASE/'freeze.json'),
         generation_after_freeze=True,uses_historical_holdout=False))
    rng=np.random.default_rng(frozen['points']['holdout_seed'])
    q=np.c_[rng.random((1000,2)),np.zeros(1000)]
    qpath=folder/'points.json';dump(qpath,q.tolist())
    assert not np.any(np.all(np.isclose(q[:,:2]*16,np.round(q[:,:2]*16),atol=1e-10,rtol=0),axis=1))
    development=np.asarray(load(BASE/'points/development224.json'))
    assert not np.any(np.all(np.isclose(q[:,None,:2],development[None,:,:2],atol=1e-10,rtol=0),axis=2))
    rows=[]
    for entry in frozen['materials']:
        material=entry['material']
        if not entry['eligible']:
            rows.append(dict(material=material,eligible=False,failure=entry['failure']));continue
        prediction=entry['prediction'];ao=AO(entry['dft']['inputs'])
        o,n=prediction['target_offset'],prediction['target_count']
        ref=ao.bands(q)[:,o:o+n];row=dict(material=material,eligible=True,prediction=prediction['capacity_rule']['predicted_policy'],
             highest_band_mean=prediction['capacity_rule']['highest_target_band_mean'],development_verdict=entry['complete'],arms={})
        cache={}
        for arm,result in entry['arms'].items():
            scores={}
            for metric,selected in result['selected'].items():
                if selected['failed']:
                    scores[metric]=dict(failed=True,reason=selected.get('reason','No valid confirmation'));continue
                receipt=selected['receipt'];out=Path(receipt['output'])
                if str(out) not in cache:
                    pred=Model(out/'model',mesh=16).bands(q)[:,:n]
                    cache[str(out)]=metrics(ref,pred,ao.ef)
                c=load(out/'config.json')
                scores[metric]=dict(failed=False,num_wann=c['num_wann'],candidate=selected['candidate_id'],
                     seed=receipt['seed'],converged=receipt['converged'],Omega=receipt['Omega'],
                     test=cache[str(out)],development=receipt['development'],output=str(out))
            row['arms'][arm]=scores
        rows.append(row);dump(folder/'materials'/f'{material}.json',row)
        print(material,'holdout scored',flush=True)
    for p,expected in frozen['files'].items():assert sha(p)==expected
    dump(folder/'results.json',dict(materials=rows,points_sha256=sha(qpath),freeze_sha256=sha(BASE/'freeze.json'),
        once_scoring=True,no_model_selection_after_holdout=True,finished_utc=now()))
    print('New holdout scored after freeze')

def report():
    results=load(BASE/'holdout/results.json');rows=[];lines=['# 四材料投影度规则：前瞻结果','',
      '训练预测先提交；开发集判定与所有端点冻结后生成1000个新留出点，一次性评分。单位meV。规则成败只按预登记开发集目标RMS判断，留出不重新判定或调参。','',
      '|材料|最高带平均投影度|预测|开发不扫RMS|开发扫描RMS|规则判定|留出不扫 目标/Ef±2|留出扫描 目标/Ef±2|',
      '|---|---:|---|---:|---:|---|---|---|']
    def f(x):return 'NA' if x is None else f'{x:.6f}'
    def mv(m,key):return None if m[key] is None else m[key]['RMS_meV']
    def mainmetrics(row,arm):
        s=row['arms'][arm]['all_target']
        return (None,None) if s['failed'] else (mv(s['test'],'all_target'),mv(s['test'],'Ef_pm2'))
    for row in results['materials']:
        m=row['material']
        if not row['eligible']:
            lines.append(f"|{m}|NA|无法预测|NA|NA|无法判定|{row['failure']}|NA|");continue
        c=row['development_verdict'];nt,nn=mainmetrics(row,'none');st,sn=mainmetrics(row,'scan')
        r=dict(material=m,highest_band_mean=row['highest_band_mean'],prediction=row['prediction'],
           development_no_scan_RMS=c['development_no_scan_RMS_meV'],development_scan_RMS=c['development_scan_RMS_meV'],
           rule_correct=c['rule_correct'],holdout_no_scan_target_RMS=nt,holdout_no_scan_near_RMS=nn,
           holdout_scan_target_RMS=st,holdout_scan_near_RMS=sn)
        rows.append(r)
        lines.append(f"|{m}|{f(r['highest_band_mean'])}|{r['prediction']}|{f(r['development_no_scan_RMS'])}|{f(r['development_scan_RMS'])}|{r['rule_correct']}|{f(nt)} / {f(nn)}|{f(st)} / {f(sn)}|")
    lines+=['','上表每臂两项留出误差均来自目标RMS所选配置的同一最小Ω端点。下表另列扫描臂按Ef±2开发误差选配置的第二路径。','',
          '|材料|扫描近费米路径nw|开发Ef±2 RMS|留出目标RMS|留出Ef±2 RMS|',
          '|---|---:|---:|---:|---:|']
    for row in results['materials']:
        if not row['eligible']:continue
        s=row['arms']['scan']['Ef_pm2']
        if s['failed']:lines.append(f"|{row['material']}|NA|NA|NA|NA|");continue
        lines.append(f"|{row['material']}|{s['num_wann']}|{f(mv(s['development'],'Ef_pm2'))}|{f(mv(s['test'],'all_target'))}|{f(mv(s['test'],'Ef_pm2'))}|")
    with (BASE/'holdout-comparison.csv').open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (BASE/'RESULTS.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))

if __name__=='__main__':{'freeze':freeze,'audit':lambda:freeze(True),'score':score,'report':report}[sys.argv[1]]()
