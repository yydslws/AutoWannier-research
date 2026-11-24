"""Paired prospective arms, gated by committed training predictions."""
import json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'source'))
from workflow.selection import load,dump,digest,choose_omega,SEEDS
from workflow.prepare import prepare
from workflow.run import run,sha

def main(material):
    registered=load(BASE/'prediction-commit.json')
    assert registered['commit'] and material in registered['available']
    prediction=load(BASE/'predictions'/f'{material}.json')
    config=BASE/'configs'/f'{material}.json'
    assert sha(config)==prediction['config_sha256']
    overrides=load(BASE/'dft-result-overrides.json') if (BASE/'dft-result-overrides.json').exists() else {}
    dft=load(Path(overrides.get(material,BASE/'dft'/material/'result.json')));assert not dft['failed']
    assert dft['input_sha256']==prediction['input_sha256']
    pre=Path(dft['inputs'])
    out=BASE/'runs'/material;out.mkdir(parents=True,exist_ok=False)
    args=dict(config=str(config),deeph_dir=str(pre),development_kpoints=str(BASE/'points/development224.json'),julia=None,workers=8)
    # Gate with training metadata before any optimizer executes.
    cs,q,ref,info=prepare(load(config),pre,load(args['development_kpoints']),'scan')
    assert info['target_count']==prediction['target_count'] and info['target_offset']==prediction['target_offset']
    assert info['capacity_rule']['highest_target_band_mean']==prediction['capacity_rule']['highest_target_band_mean']
    dump(out/'pre-optimization.json',dict(prediction_commit=registered['commit'],prediction_sha256=sha(BASE/'predictions'/f'{material}.json'),
         config_sha256=sha(config),highest_band_mean=info['capacity_rule']['highest_target_band_mean'],
         requested_arms=['scan','none'],development_sha256=digest(q.tolist())))
    rc=run(SimpleNamespace(**args,scdm_dir=str(out/'scan'),capacity_policy='scan'))
    scan=load(out/'scan/result.json')
    fixed=dict(cs[0]['config'],mlwf_seconds=3600.)
    key=digest(fixed)
    if key in scan['confirmations']:
        # Config-identical four-start confirmation is explicitly shareable.
        rr=scan['confirmations'][key]
        assert [r['seed'] for r in rr]==SEEDS
        for r in rr:
            assert load(Path(r['output'])/'config.json')==dict(fixed,mlwf_initial_global_seed=r['seed'])
        si=choose_omega(rr);receipt=None if si is None else rr[si]
        near=bool(np.any(abs(ref-info['fermi_level'])<=2))
        selected={}
        for metric in ['all_target','Ef_pm2']:
            if metric=='Ef_pm2' and not near:
                selected[metric]=dict(failed=True,reason='No near-Fermi reference states')
            else:
                selected[metric]=dict(candidate_index=0,candidate_id=cs[0]['id'],failed=si is None,receipt=receipt)
        dump(out/'none/result.json',dict(screen=[],confirmations={key:rr},selected=selected,
             capacity_policy='none',screen_performed=False,development_only=True,shared_confirmation_from='scan',
             fixed_config_sha256=key))
        fixed_info=dict(info,capacity_rule=dict(info['capacity_rule'],requested_policy='none',effective_policy='none'))
        dump(out/'none/capacity-decision.json',fixed_info['capacity_rule'])
        dump(out/'none/run.json',dict(**fixed_info,config_sha256=sha(config),input_sha256=dft['input_sha256'],
             development_sha256=digest(q.tolist()),shared_confirmation_from='scan',fixed_config=fixed))
    else:
        run(SimpleNamespace(**args,scdm_dir=str(out/'none'),capacity_policy='none'))
    fixedresult=load(out/'none/result.json')
    def error(result):
        s=result['selected']['all_target']
        return None if s['failed'] else s['receipt']['development']['all_target']['RMS_meV']
    en,es=error(fixedresult),error(scan)
    predicted=prediction['capacity_rule']['predicted_policy']
    correct=None if en is None or es is None else (en>1.5*es if predicted=='scan' else en<=1.5*es or en-es<.5)
    verdicts={name: None if en is None or es is None else (en>1.5*es if rule['predicted_policy']=='scan' else en<=1.5*es or en-es<.5) for name,rule in prediction['rules'].items()}
    dump(out/'complete.json',dict(material=material,prediction=predicted,highest_band_mean=prediction['capacity_rule']['highest_target_band_mean'],
         highest_band_min=prediction['highest_target_band_min'],rules=prediction['rules'],rule_verdicts=verdicts,
         development_no_scan_RMS_meV=en,development_scan_RMS_meV=es,rule_correct=correct,
         scan_result_sha256=sha(out/'scan/result.json'),none_result_sha256=sha(out/'none/result.json'),
         prediction_commit=registered['commit'],holdout_read=False))
    print(material,en,es,correct,flush=True)

if __name__=='__main__':main(sys.argv[1])
