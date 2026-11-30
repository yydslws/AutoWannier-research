"""Run frozen L6 and L7-Full production pipelines per material, gated by training predictions."""
import json, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'source'))
from workflow.selection import load, dump, digest
from workflow.prepare import prepare
from workflow.run import run, sha


def summarize_arm(result):
    s = result['selected']['all_target']
    m = result['selected'].get('min_omega', {})
    if s['failed']:
        return dict(failed=True, reason=s.get('reason'))
    r = s['receipt']
    return dict(
        failed=False,
        candidate_id=s.get('candidate_id'),
        num_wann=load(Path(r['output']) / 'config.json')['num_wann'],
        source=r.get('source'),
        seed=r.get('seed'),
        converged=bool(r.get('converged', False)),
        convergence_quality=r.get('convergence_quality'),
        subspace_opt_performed=bool(r.get('subspace_opt_performed', False)),
        subspace_opt_skipped=bool(r.get('subspace_opt_skipped', False)),
        subspace_opt_converged=r.get('subspace_opt_converged'),
        subspace_opt_grad=r.get('subspace_opt_projected_gradient_inf'),
        post_mlwf_converged=r.get('post_mlwf_converged'),
        post_mlwf_grad=r.get('post_mlwf_projected_gradient_inf'),
        dev_all_target_RMS_meV=r['development']['all_target']['RMS_meV'],
        dev_Ef_pm2_RMS_meV=None if r['development']['Ef_pm2'] is None else r['development']['Ef_pm2']['RMS_meV'],
        min_omega_dev_RMS_meV=None if m.get('failed') else m['receipt']['development']['all_target']['RMS_meV'],
        screen_performed=bool(result.get('screen_performed', False)),
    )


def main(material):
    reg = load(BASE / 'prediction-registration.json')
    assert material in reg['available'], f'{material} not in prediction-registration.json'
    prediction = load(BASE / 'predictions' / f'{material}.json')
    c6 = BASE / 'configs' / 'l6' / f'{material}.json'
    c7 = BASE / 'configs' / 'l7' / f'{material}.json'
    assert sha(c6) == prediction['l6_config_sha256']
    assert sha(c7) == prediction['l7_config_sha256']
    dft = load(BASE / 'dft' / material / 'result.json')
    assert not dft['failed'] and dft['input_sha256'] == prediction['input_sha256']
    pre = Path(dft['inputs'])
    out = BASE / 'runs' / material
    out.mkdir(parents=True, exist_ok=False)
    dev_path = str(BASE / 'points/development224.json')
    # Verify training metadata consistency before any optimizer starts.
    _, q, _, info = prepare(load(c6), pre, load(dev_path), 'final')
    assert info['target_count'] == prediction['target_count'] and info['target_offset'] == prediction['target_offset']
    assert info['capacity_rule']['highest_target_band_mean'] == prediction['capacity_rule']['highest_target_band_mean']
    dump(out / 'pre-optimization.json', dict(
        prediction_sha256=sha(BASE / 'predictions' / f'{material}.json'),
        l6_config_sha256=sha(c6), l7_config_sha256=sha(c7),
        highest_band_mean=info['capacity_rule']['highest_target_band_mean'],
        predicted_policy=info['capacity_rule']['predicted_policy'],
        requested_arms=['l6', 'l7'], development_sha256=digest(q.tolist()),
    ))
    seconds = {}; summaries = {}; hashes = {}
    for arm, cfg_path in [('l6', c6), ('l7', c7)]:
        t = time.monotonic()
        run(SimpleNamespace(
            config=str(cfg_path), deeph_dir=str(pre), scdm_dir=str(out / arm),
            development_kpoints=dev_path, julia=None, workers=8,
            capacity_policy='final', mesh_policy=None,
            mlwf_seconds=None, mlwf_iterations=None,
            screen_seconds=None, screen_iterations=None,
        ))
        seconds[arm] = time.monotonic() - t
        rp = out / arm / 'result.json'
        hashes[arm] = sha(rp)
        summaries[arm] = summarize_arm(load(rp))
    dump(out / 'complete.json', dict(
        material=material,
        auto_target_orbitals=prediction['auto_target_orbitals'],
        target_offset=prediction['target_offset'], target_count=prediction['target_count'],
        highest_band_mean=prediction['capacity_rule']['highest_target_band_mean'],
        highest_band_min=prediction['highest_target_band_min'],
        predicted_policy=prediction['capacity_rule']['predicted_policy'],
        arm_seconds=seconds, arms=summaries, result_sha256=hashes, holdout_read=False,
    ))
    print(material, json.dumps(summaries), flush=True)


def submit():
    reg = load(BASE / 'prediction-registration.json')
    assert not (BASE / 'model-submission.json').exists()
    ids = {}
    for i, m in enumerate(reg['available']):
        p = BASE / f'model-{m}.pbs'
        p.write_text(f'''#!/bin/bash
#PBS -N gen-arms-{i}
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=64gb
#PBS -l walltime=12:00:00
#PBS -j oe
#PBS -o {BASE}/model-{m}-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
cd {BASE}/source
exec > {BASE}/model-{m}.log 2>&1
trap 'rc=$?; echo "$rc" > {BASE}/model-{m}.exit; exit "$rc"' EXIT
"$AW_PYTHON" {BASE}/run_material.py '{m}'
''')
        ids[m] = subprocess.check_output(['qsub', str(p)], text=True).strip()
    dump(BASE / 'model-submission.json', ids)
    dep = ':'.join(ids.values())
    fin = BASE / 'finalize.pbs'
    fin.write_text(f'''#!/bin/bash
#PBS -N gen-finalize
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=01:30:00
#PBS -W depend=afterany:{dep}
#PBS -j oe
#PBS -o {BASE}/finalize-pbs.log
set -euo pipefail
source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh
"$AW_PYTHON" {BASE}/finalize.py audit
"$AW_PYTHON" {BASE}/finalize.py freeze
"$AW_PYTHON" {BASE}/finalize.py score
"$AW_PYTHON" {BASE}/finalize.py report
''')
    fin_id = subprocess.check_output(['qsub', str(fin)], text=True).strip()
    dump(BASE / 'finalize-submission.json', {'job_id': fin_id, 'afterany': ids})
    print(json.dumps({'models': ids, 'finalize': fin_id}, indent=2))


if __name__ == '__main__':
    submit() if sys.argv[1] == 'submit' else main(sys.argv[1])
