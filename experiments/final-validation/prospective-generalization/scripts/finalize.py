"""Freeze all L6 and L7-Full endpoints before generating and once-scoring 1000 holdout points."""
import csv, datetime, json, sys
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'source'))
from workflow.selection import load, dump, digest, metrics
from workflow.run import sha
from tools.evaluation import AO, Model

REG = load(BASE / 'dft-registration.json')
MATERIALS = REG['fixed_materials']
ARMS = ['l6', 'l7']


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def all_receipts(result):
    rows = [r for rr in result.get('confirmations', {}).values() for r in rr]
    rows += [r for rr in result.get('coarse', {}).values() for r in rr]
    if result.get('bootstrap'):
        rows.append(result['bootstrap'])
    return rows


def freeze(validate_only=False):
    assert not (BASE / 'freeze.json').exists(), 'Refuse overwriting freeze.json'
    files = {}; entries = []
    def record(path):
        files[str(path)] = sha(path)
        return load(path)
    for p in ['new_materials.py', 'predict_training.py', 'run_material.py', 'finalize.py',
              'source-commit.json', 'source/tools/evaluation.py', 'source/workflow/selection.py',
              'source/workflow/run.py', 'source/workflow/prepare.py', 'source/workflow/targets.py']:
        files[str(BASE / p)] = sha(BASE / p)
    pointreg = record(BASE / 'point-registration.json')
    dev = record(BASE / 'points/development224.json')
    assert np.asarray(dev).shape == (224, 3)
    record(BASE / 'dft-registration.json')
    record(BASE / 'preregistration-commit.json')
    record(BASE / 'config-registration.json')
    record(BASE / 'prediction-registration.json')
    for m in MATERIALS:
        reg = REG['materials'][m]
        if reg.get('failed'):
            entries.append(dict(material=m, formula=reg['formula'], chemical_family=reg['chemical_family'],
                                expected_difficulty=reg['expected_difficulty'],
                                eligible=False, stage='structure', failure=reg['reason']))
            continue
        dft_path = BASE / 'dft' / m / 'result.json'
        if not dft_path.exists():
            entries.append(dict(material=m, formula=reg['formula'], chemical_family=reg['chemical_family'],
                                expected_difficulty=reg['expected_difficulty'],
                                eligible=False, stage='dft', failure='DFT result.json missing'))
            continue
        dft = record(dft_path)
        assert sha(reg['raw_input']) == reg['raw_input_sha256']
        files[reg['raw_input']] = reg['raw_input_sha256']
        if dft.get('failed'):
            entries.append(dict(material=m, formula=reg['formula'], chemical_family=reg['chemical_family'],
                                expected_difficulty=reg['expected_difficulty'],
                                eligible=False, stage='dft', failure=dft.get('error'), dft=dft))
            continue
        raw = Path(dft['inputs']).parent / 'raw'
        for name, expected in dft['raw_output_sha256'].items():
            assert sha(raw / name) == expected; files[str(raw / name)] = expected
        for name, expected in dft['input_sha256'].items():
            p = Path(dft['inputs']) / name; assert sha(p) == expected; files[str(p)] = expected
        pred_path = BASE / 'predictions' / f'{m}.json'
        if not pred_path.exists():
            entries.append(dict(material=m, formula=reg['formula'], chemical_family=reg['chemical_family'],
                                expected_difficulty=reg['expected_difficulty'],
                                eligible=False, stage='predict', failure='training prediction missing', dft=dft))
            continue
        prediction = record(pred_path)
        for arm in ARMS:
            cfg = BASE / 'configs' / arm / f'{m}.json'
            assert sha(cfg) == prediction[f'{arm}_config_sha256']
            files[str(cfg)] = prediction[f'{arm}_config_sha256']
        assert prediction['input_sha256'] == dft['input_sha256']
        npz_path = BASE / 'predictions' / f'{m}-training.npz'
        files[str(npz_path)] = sha(npz_path)
        comp_path = BASE / 'runs' / m / 'complete.json'
        if not comp_path.exists():
            if validate_only:
                entries.append(dict(material=m, eligible=True, incomplete=True)); continue
            entries.append(dict(material=m, formula=reg['formula'], chemical_family=reg['chemical_family'],
                                expected_difficulty=reg['expected_difficulty'],
                                eligible=False, stage='pipeline', failure='L6/L7 job did not finish',
                                dft=dft, prediction=prediction))
            continue
        complete = record(comp_path)
        arms = {}
        for arm in ARMS:
            rp = BASE / 'runs' / m / arm / 'result.json'
            result = record(rp)
            assert sha(rp) == complete['result_sha256'][arm]
            for r in all_receipts(result):
                if r.get('failed') or 'output' not in r:
                    continue
                c = record(Path(r['output']) / 'config.json')
                if r.get('config_sha256'):
                    assert digest(c) == r['config_sha256']
                for name, expected in r.get('endpoint_sha256', {}).items():
                    p = Path(r['output']) / 'model' / name
                    assert sha(p) == expected; files[str(p)] = expected
            arms[arm] = result
        entries.append(dict(
            material=m, formula=reg['formula'], chemical_family=reg['chemical_family'],
            expected_difficulty=reg['expected_difficulty'],
            eligible=True, dft=dft, prediction=prediction, complete=complete, arms=arms,
        ))
    if validate_only:
        dump(BASE / 'pre-freeze-audit.json', dict(
            checked_utc=now(), verified_files=len(files),
            eligible=[r['material'] for r in entries if r['eligible']],
            incomplete=[r['material'] for r in entries if r.get('incomplete')],
            failures={r['material']: r['stage'] for r in entries if not r['eligible']},
            holdout_generated=False,
        ))
        print(f'Pre-freeze audit passed ({len(files)} files verified); holdout not generated')
        return
    dump(BASE / 'freeze.json', dict(
        frozen_utc=now(), files=files, materials=entries, points=pointreg,
        holdout_generated=False, holdout_read=False, all_endpoints_frozen=True,
    ))
    print(f'Frozen {len(files)} files across {len(entries)} registered materials')


def score():
    frozen = load(BASE / 'freeze.json')
    for p, expected in frozen['files'].items():
        assert sha(p) == expected, f'Tamper/drift detected: {p}'
    folder = BASE / 'holdout'
    folder.mkdir(exist_ok=False)
    dump(folder / 'opened.json', dict(
        started_utc=now(), freeze_sha256=sha(BASE / 'freeze.json'),
        generation_after_freeze=True, uses_historical_holdout=False,
    ))
    rng = np.random.default_rng(frozen['points']['holdout_seed'])
    q = np.c_[rng.random((1000, 2)), np.zeros(1000)]
    qpath = folder / 'points.json'; dump(qpath, q.tolist())
    for mesh_n in (16, 24):
        assert not np.any(np.all(np.isclose(q[:, :2] * mesh_n, np.round(q[:, :2] * mesh_n), atol=1e-9, rtol=0), axis=1))
    development = np.asarray(load(BASE / 'points/development224.json'))
    assert not np.any(np.all(np.isclose(q[:, None, :2], development[None, :, :2], atol=1e-9, rtol=0), axis=2))
    rows = []
    for entry in frozen['materials']:
        m = entry['material']
        if not entry['eligible']:
            rows.append(dict(material=m, formula=entry['formula'], chemical_family=entry['chemical_family'],
                             expected_difficulty=entry['expected_difficulty'],
                             eligible=False, stage=entry['stage'], failure=entry['failure']))
            continue
        prediction = entry['prediction']
        ao = AO(entry['dft']['inputs'])
        o, n = prediction['target_offset'], prediction['target_count']
        ref = ao.bands(q)[:, o:o + n]
        row = dict(
            material=m, formula=entry['formula'], chemical_family=entry['chemical_family'],
            expected_difficulty=entry['expected_difficulty'], eligible=True,
            auto_target_orbitals=prediction['auto_target_orbitals'],
            target_offset=o, target_count=n,
            highest_band_mean=prediction['capacity_rule']['highest_target_band_mean'],
            highest_band_min=prediction['highest_target_band_min'],
            predicted_policy=prediction['capacity_rule']['predicted_policy'],
            dft_seconds=entry['dft']['seconds'],
            arm_seconds=entry['complete']['arm_seconds'],
            arms={},
        )
        cache = {}
        for arm, result in entry['arms'].items():
            scores = {}
            for metric, selected in result['selected'].items():
                if selected['failed']:
                    scores[metric] = dict(failed=True, reason=selected.get('reason', 'No valid confirmation'))
                    continue
                receipt = selected['receipt']; out = Path(receipt['output'])
                c = load(out / 'config.json')
                if str(out) not in cache:
                    pred = Model(out / 'model', mesh=c.get('kmesh', [24, 24, 1])).bands(q)[:, :n]
                    cache[str(out)] = metrics(ref, pred, ao.ef)
                scores[metric] = dict(
                    failed=False, num_wann=c['num_wann'], candidate=selected.get('candidate_id'),
                    seed=receipt.get('seed'), source=receipt.get('source'),
                    converged=bool(receipt.get('converged', False)),
                    convergence_quality=receipt.get('convergence_quality'),
                    subspace_opt_performed=bool(receipt.get('subspace_opt_performed', False)),
                    subspace_opt_skipped=bool(receipt.get('subspace_opt_skipped', False)),
                    subspace_opt_converged=receipt.get('subspace_opt_converged'),
                    subspace_opt_grad=receipt.get('subspace_opt_projected_gradient_inf'),
                    post_mlwf_converged=receipt.get('post_mlwf_converged'),
                    post_mlwf_grad=receipt.get('post_mlwf_projected_gradient_inf'),
                    Omega=receipt.get('Omega'), test=cache[str(out)],
                    development=receipt['development'], output=str(out),
                )
            row['arms'][arm] = scores
        rows.append(row); dump(folder / 'materials' / f'{m}.json', row)
        print(m, 'holdout scored', flush=True)
    for p, expected in frozen['files'].items():
        assert sha(p) == expected
    dump(folder / 'results.json', dict(
        materials=rows, points_sha256=sha(qpath), freeze_sha256=sha(BASE / 'freeze.json'),
        once_scoring=True, no_model_selection_after_holdout=True, finished_utc=now(),
    ))
    print('New 1000-point holdout scored once after freeze')


def report():
    results = load(BASE / 'holdout/results.json')
    rows = []
    f = lambda v: 'NA' if v is None else f'{v:.4f}'
    def get(s, key):
        return None if s.get('failed') or s['test'][key] is None else s['test'][key]['RMS_meV']
    lines = [
        '# AutoWannier 跨化学家族普适性前瞻检验结果（18 材料登记名单）',
        '',
        '- **冻结代码与规则**：源码快照 `f015cbc`（`research/dev-lws @ 995f8d1`），全局规则与 L7-Full 超参数完全冻结（与 26 材料 `thesis-7layer-ablation` 逐项一致），零后视镜调参。',
        '- **评测协议**：训练预测先冻结；每材料在 224 新开发点选型并冻结全部端点哈希后，生成 1000 个全新独立留出 k 点一次性评分。误差单位 meV。',
        '',
        '|材料|家族|状态|目标带|最高带均值|策略|L6 nw|L7 nw|L7门控|L6留出目标|L7留出目标|L6/L7 Ef±2|L7收敛|L6/L7耗时(s)|',
        '|---|---|---|---:|---:|---|---:|---:|---|---:|---:|---|---|---|',
    ]
    for x in results['materials']:
        if not x['eligible']:
            lines.append(f"|{x['formula']}|{x['chemical_family']}|失败（{x['stage']}）|||||||||||")
            continue
        a6 = x['arms']['l6']['all_target']; a7 = x['arms']['l7']['all_target']
        m6 = x['arms']['l6']['min_omega']; m7 = x['arms']['l7']['min_omega']
        gate = 'performed' if a7.get('subspace_opt_performed') else ('skipped' if a7.get('subspace_opt_skipped') else 'none')
        row = dict(
            material=x['material'], formula=x['formula'], chemical_family=x['chemical_family'],
            expected_difficulty=x['expected_difficulty'], auto_target_orbitals=x['auto_target_orbitals'],
            target_count=x['target_count'], highest_band_mean=x['highest_band_mean'],
            predicted_policy=x['predicted_policy'],
            l6_num_wann=a6.get('num_wann'), l7_num_wann=a7.get('num_wann'),
            l6_converged=a6.get('converged'), l7_converged=a7.get('converged'),
            l7_gate=gate, l7_subspace_converged=a7.get('subspace_opt_converged'),
            l7_post_mlwf_converged=a7.get('post_mlwf_converged'),
            l7_convergence_quality=a7.get('convergence_quality'),
            l6_holdout_target_RMS=get(a6, 'all_target'), l7_holdout_target_RMS=get(a7, 'all_target'),
            l6_holdout_Ef_RMS=get(a6, 'Ef_pm2'), l7_holdout_Ef_RMS=get(a7, 'Ef_pm2'),
            l6_min_omega_RMS=get(m6, 'all_target'), l7_min_omega_RMS=get(m7, 'all_target'),
            l6_seconds=x['arm_seconds']['l6'], l7_seconds=x['arm_seconds']['l7'],
            dft_seconds=x['dft_seconds'],
        )
        rows.append(row)
        lines.append(
            f"|{row['formula']}|{row['chemical_family']}|完成|{row['target_count']}|{f(row['highest_band_mean'])}|"
            f"{row['predicted_policy']}|{row['l6_num_wann']}|{row['l7_num_wann']}|{gate}|"
            f"{f(row['l6_holdout_target_RMS'])}|{f(row['l7_holdout_target_RMS'])}|"
            f"{f(row['l6_holdout_Ef_RMS'])} / {f(row['l7_holdout_Ef_RMS'])}|"
            f"{row['l7_converged']}|{row['l6_seconds']:.0f} / {row['l7_seconds']:.0f}|"
        )
    valid6 = [r['l6_holdout_target_RMS'] for r in rows if r['l6_holdout_target_RMS'] is not None]
    valid7 = [r['l7_holdout_target_RMS'] for r in rows if r['l7_holdout_target_RMS'] is not None]
    ef6 = [r['l6_holdout_Ef_RMS'] for r in rows if r['l6_holdout_Ef_RMS'] is not None]
    ef7 = [r['l7_holdout_Ef_RMS'] for r in rows if r['l7_holdout_Ef_RMS'] is not None]
    n_total = len(results['materials'])
    n_struct_fail = sum(1 for x in results['materials'] if not x['eligible'] and x['stage'] == 'structure')
    n_dft_fail = sum(1 for x in results['materials'] if not x['eligible'] and x['stage'] == 'dft')
    n_pipe_fail = sum(1 for x in results['materials'] if not x['eligible'] and x['stage'] in ('predict', 'pipeline'))
    lines += ['', '## 汇总统计', '']
    lines.append(f'- **覆盖与失败率**：登记 {n_total} 材料；完成 {len(rows)}/{n_total}；C2DB 归档无结构 {n_struct_fail}；DFT 失败 {n_dft_fail}；AutoWannier 流程失败 {n_pipe_fail}。')
    if valid6 and valid7:
        lines.append(f'- **全目标 Holdout RMS**：L6 均值 `{np.mean(valid6):.4f}` / 中位数 `{np.median(valid6):.4f}` meV（`<1 meV`: {sum(v < 1 for v in valid6)}/{len(valid6)}）；L7-Full 均值 `{np.mean(valid7):.4f}` / 中位数 `{np.median(valid7):.4f}` meV（`<1 meV`: {sum(v < 1 for v in valid7)}/{len(valid7)}）。')
    if ef6 and ef7:
        lines.append(f'- **近费米面 $E_F\\pm 2$ Holdout RMS**：L6 均值 `{np.mean(ef6):.4f}` meV；L7-Full 均值 `{np.mean(ef7):.4f}` meV（`<1 meV`: {sum(v < 1 for v in ef7)}/{len(ef7)}）。')
    lines.append(f'- **严格收敛率（`<=1e-6`）**：L6 {sum(bool(r["l6_converged"]) for r in rows)}/{len(rows)}；L7-Full {sum(bool(r["l7_converged"]) for r in rows)}/{len(rows)}；L7 门控触发 {sum(r["l7_gate"] == "performed" for r in rows)} 例，跳过 {sum(r["l7_gate"] != "performed" for r in rows)} 例。')
    if rows:
        lines.append(f'- **平均耗时**：L6 `{np.mean([r["l6_seconds"] for r in rows]):.0f} s`；L7-Full `{np.mean([r["l7_seconds"] for r in rows]):.0f} s`。')
        with (BASE / 'holdout-comparison.csv').open('w', newline='') as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader(); w.writerows(rows)
    (BASE / 'RESULTS.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    {'freeze': freeze, 'audit': lambda: freeze(True), 'score': score, 'report': report}[sys.argv[1]]()
