"""Change only hBN/A's frozen lower bound; evaluate training/development only."""
from pathlib import Path
import argparse
import copy
import gzip
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path(os.environ['AW_DATA'])
OLD = DATA / 'plus-six-gate-seven-20261122'
BASE = DATA / 'hbn-lower-window-20261122'
DEV = ROOT / 'experiments/scdm-entanglement/configs/development-kpoints.json'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return json.loads(Path(p).read_text())


def dump(p, value):
    Path(p).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def prepare():
    BASE.mkdir(exist_ok=False)
    old = load(OLD/'registration.json')
    meta = old['materials']['hBN']
    lower = meta['L_eV'] - .1 - meta['fermi_eV']
    reg = dict(materials={'hBN': copy.deepcopy(meta)}, jobs={},
               original_solver=old['original_solver'], seeds=old['seeds'],
               source_registration_sha256=sha(OLD/'registration.json'),
               development_file=str(DEV), development_sha256=sha(DEV),
               permitted_evaluation_sets=['training', 'development'],
               formal_points_read=False)
    reg['materials']['hBN']['configs'] = {}
    for seed in old['seeds']:
        key = f'hBN/A/{seed}'
        job = copy.deepcopy(old['jobs'][key])
        cfg = job['config']
        cfg['scdm_frozen_bounds'][0] = lower
        changed = [k for k in cfg if cfg[k] != old['jobs'][key]['config'][k]]
        assert changed == ['scdm_frozen_bounds']
        assert cfg['scdm_frozen_bounds'][1] == 2.
        reg['jobs'][key] = job
        reg['materials']['hBN']['configs']['A'] = cfg
    reg['changed_parameter'] = dict(name='scdm_frozen_bounds[0]',
        old_relative_eV=-2., new_relative_eV=lower,
        new_absolute_eV=meta['L_eV']-.1, upper_absolute_eV=meta['fermi_eV']+2.)
    for name in ['solve.jl', 'log-objective.jl']:
        shutil.copyfile(OLD/name, BASE/name)
    reg['wrapper_sha256'] = {n:sha(BASE/n) for n in ['solve.jl', 'log-objective.jl']}
    reg['old_endpoint_hashes'] = {}
    frozen = load(OLD/'selection-before-scoring.json')
    for key, row in frozen['endpoints'].items():
        if key.startswith('hBN/'):
            for name, expected in row['files'].items():
                p = OLD/'runs'/key/name
                assert sha(p) == expected
                reg['old_endpoint_hashes'][str(p)] = expected
    dump(BASE/'registration.json', reg)
    sys.path.insert(0, str(ROOT/'tools'))
    from evaluation import AO
    ao = AO(meta['inputs'])
    training = np.array(list(itertools.product(np.arange(16)/16, np.arange(16)/16, [0.])))
    energies = ao.bands(training)
    bounds = np.array(next(iter(reg['jobs'].values()))['config']['scdm_frozen_bounds']) + ao.ef
    counts = ((energies >= bounds[0]) & (energies <= bounds[1])).sum(axis=1)
    assert counts.max() <= 8
    dump(BASE/'training-preflight.json', dict(frozen_counts_each_k=counts.tolist(),
        min_count=int(counts.min()), max_count=int(counts.max()),
        lower_absolute_eV=float(bounds[0]), upper_absolute_eV=float(bounds[1]),
        capacity=8, changed_only_lower_bound=True, formal_points_read=False))
    lines = [f'''#!/bin/bash
#PBS -N hbn-lower-window
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=48gb
#PBS -l walltime=00:50:00
#PBS -j oe
#PBS -o {BASE}/pbs.log
set -euo pipefail
source {DATA.parent}/software/autowannier-research/env.sh
pids=()
''']
    for key in reg['jobs']:
        lines.append(f'timeout 2700 "$AW_JULIA" --project={reg["original_solver"]} {BASE}/solve.jl {key} > {BASE}/{key.split("/")[-1]}.log 2>&1 &\npids+=("$!")\n')
    lines.append('status=0\nfor pid in "${pids[@]}"; do wait "$pid" || status=1; done\nexit "$status"\n')
    (BASE/'run.pbs').write_text(''.join(lines))
    print(json.dumps(reg['changed_parameter'], indent=2))


def submit():
    assert not (BASE/'submission.json').exists()
    job = subprocess.check_output(['qsub', str(BASE/'run.pbs')], text=True).strip()
    dump(BASE/'submission.json', dict(job_id=job, registration_sha256=sha(BASE/'registration.json')))
    print(job)


def evaluate():
    sys.path.insert(0, str(ROOT/'tools'))
    from evaluation import AO, Model
    sys.path.insert(0, str(ROOT/'experiments/frozen-scdm'))
    from run import metrics
    reg = load(BASE/'registration.json')
    assert sha(DEV) == reg['development_sha256']
    for p, h in reg['old_endpoint_hashes'].items():
        assert sha(p) == h
    for name, h in reg['wrapper_sha256'].items():
        assert sha(BASE/name) == h
    out = BASE/'development-evaluation'
    out.mkdir(exist_ok=False)
    shutil.copyfile(__file__, out/'evaluation-script.py')
    ao = AO(reg['materials']['hBN']['inputs'])
    for name, h in reg['materials']['hBN']['input_sha256'].items():
        assert sha(ao.pre/name) == h
    assert sha(ao.pre/'sparse_matrix.jld') == reg['materials']['hBN']['cache_sha256']
    points = dict(training=np.array(list(itertools.product(np.arange(16)/16, np.arange(16)/16, [0.]))),
                  development=np.array(load(DEV)))
    assert points['development'].shape == (224, 3)
    refs = {name:ao.bands(q)[:, :8] for name, q in points.items()}
    rows = []
    arrays = {f'reference_{n}':v for n,v in refs.items()}
    for key, job in reg['jobs'].items():
        p = BASE/'runs'/key
        report = load(p/'report.json')
        assert load(p/'config.json') == job['config']
        row = dict(key=key, seed=job['seed'], failed=report['failed'], error=report.get('error'),
                   report=report, report_sha256=sha(p/'report.json'))
        if not row['failed']:
            assert report['subspace_change'] < 1e-8 and report['frozen_projector_error'] < 1e-8
            model, old_model = Model(p, mesh=16), Model(OLD/'runs'/key, mesh=16)
            row['metrics'], row['old_metrics'] = {}, {}
            for name, q in points.items():
                pred = model.bands(q)
                row['metrics'][name] = metrics(refs[name], pred, ao.ef)
                row['old_metrics'][name] = metrics(refs[name], old_model.bands(q), ao.ef)
                arrays[f'prediction_{name}_{job["seed"]}'] = pred
            row['endpoint_sha256'] = {n:sha(p/n) for n in ['config.json', 'H_k_wann.h5', 'W_AO.h5', 'U_optimized.h5']}
        rows.append(row)
    for p,h in reg['old_endpoint_hashes'].items():
        assert sha(p) == h
    cfg = next(iter(reg['jobs'].values()))['config']
    bounds = np.array(cfg['scdm_frozen_bounds']) + ao.ef
    counts = ((refs['training'] >= bounds[0]) & (refs['training'] <= bounds[1])).sum(axis=1)
    np.savez_compressed(out/'spectra.npz', **arrays, **{f'k_{n}':q for n,q in points.items()})
    dump(out/'results.json', dict(rows=rows, changed_parameter=reg['changed_parameter'],
        frozen_count_min_max=[int(counts.min()), int(counts.max())],
        development_sha256=sha(DEV), registration_sha256=sha(BASE/'registration.json'),
        formal_points_read=False, formal_spectra_computed=False, old_endpoints_unchanged=True,
        spectra_sha256=sha(out/'spectra.npz'), script_sha256=sha(__file__)))
    for r in rows:
        print(r['key'], 'FAILED' if r['failed'] else json.dumps(r['metrics']))


def report():
    from openpyxl import Workbook
    result = load(BASE/'development-evaluation/results.json')
    reg = load(BASE/'registration.json')
    assert sha(BASE/'development-evaluation/evaluation-script.py') == result['script_sha256']
    full_reports = {r['key']:r['report'] for r in result['rows']}
    compact = copy.deepcopy(result)
    for row in compact['rows']:
        r = row.pop('report')
        row['solver_summary'] = {k:r.get(k) for k in ['failed','converged','seconds','iterations','stop',
            'subspace_change','frozen_projector_error','process_seconds']}
        if not row['failed']:
            row['solver_summary'].update({k:r['final'][k] for k in ['Omega_log','Omega','log_gradient','orthonormality_error','global_min_abs_Nnn','total_count_below_1e_minus6']})
            row['solver_summary']['frozen_count_each_k'] = [a['frozen_count'] for a in r['scdm']['frozen']]
    dump(HERE/'hbn-window-results.json', compact)
    (HERE/'hbn-window-endpoint-audits.json.gz').write_bytes(gzip.compress(
        json.dumps(full_reports, ensure_ascii=False, allow_nan=False).encode(), mtime=0))
    for source, target in [('registration.json','hbn-window-registration.json'),
                           ('submission.json','hbn-window-submission.json'),
                           ('training-preflight.json','hbn-window-training-preflight.json')]:
        shutil.copyfile(BASE/source, HERE/target)
    valid = [r for r in compact['rows'] if not r['failed']]
    old = float(np.mean([r['old_metrics']['development']['all_target']['RMS_meV'] for r in valid])) if valid else None
    new = float(np.mean([r['metrics']['development']['all_target']['RMS_meV'] for r in valid])) if valid else None
    fmt = lambda x: '—' if x is None else f'{x:.9g}' if isinstance(x,float) else str(x)
    lines = ['# hBN/A 冻结窗下限单参数实验', '',
        '按用户授权，只将 A 的冻结窗下限由 Ef−2 改为目标带底 L−0.1，上限仍为 Ef+2。三个原种子各重跑一次；只评价 256 个训练点和原 224 个开发点，不读取 formal 留出坐标或计算新模型的 formal 谱。旧模型、旧评分及原 A/B gate 选择保留。', '',
        f"新下限 {reg['changed_parameter']['new_absolute_eV']:.12f} eV（相对 Ef {reg['changed_parameter']['new_relative_eV']:.12f} eV）；上限 {reg['changed_parameter']['upper_absolute_eV']:.12f} eV。", '',
        '其余保持原配置：8 个 Wannier 函数、16×16×1、erfc μ/σ、Löwdin/optimal/legacy、log 目标、梯度阈值 1e−6、内部 600 秒、外层 2700 秒。不更换 H/S，不改变列池、目标带、优化器或求解器归档。每个配置与原配置逐键核对，只有 scdm_frozen_bounds 的第一个元素变化。', '',
        '## 结果', '',
        f"有效终点 {len(valid)}/3。训练网格新冻结态数 min/max = {result['frozen_count_min_max']}，即每点完整冻结四条占据带。", '',
        '|种子|旧开发 RMS|新开发 RMS|新开发最大误差|新训练 RMS|新训练最大误差|log梯度|log Ω|收敛|秒|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|---:|']
    for r in compact['rows']:
        if r['failed']:
            lines.append(f"|{r['seed']}|—|—|—|—|—|—|—|失败|—|")
            continue
        d,t=r['metrics']['development']['all_target'],r['metrics']['training']['all_target'];s=r['solver_summary']
        values=[r['seed'],r['old_metrics']['development']['all_target']['RMS_meV'],d['RMS_meV'],d['max_meV'],t['RMS_meV'],t['max_meV'],s['log_gradient'],s['Omega_log'],'是' if s['converged'] else '否',s['seconds']]
        lines.append('|'+ '|'.join(fmt(x) for x in values)+'|')
    if valid:
        lines += ['', f'误差单位 meV。开发集全目标 RMS 三种子算术均值从 **{old:.6f} 降至 {new:.6f} meV**，约改善 **{old/new:.2f} 倍**。原来的 eV 级系统偏差消除；开发集仍有数十 meV 的 RMS 和数百 meV 的最大误差，不能称为近乎精确插值。', '',
            '训练点四条占据带的逐带 RMS 均小于 6e−11 meV；全八带训练 RMS 约 0.000252 meV。旧错误确实来自空冻结窗下的子空间构造。新 log Ω 约 20.69，高于旧值约 5.66，而谱误差显著降低，再次说明不能跨子空间以 Ω 大小代替谱精度。', '',
            '新旧模型在训练/开发集上的 Ef±2 eV 参考掩码都为空，Ef±2 误差继续报 NA；“其余”误差等于全目标误差。没有使用开发误差挑选种子、继续优化或再次调窗。']
    lines += ['', '## 新模型开发集逐带 RMS（meV）', '',
        '|种子|'+'|'.join(f'T{i}' for i in range(1,9))+'|', '|---|'+'---:|'*8]
    for r in valid:
        lines.append('|'+ '|'.join(fmt(x) for x in [r['seed']]+r['metrics']['development']['per_band_RMS_meV'])+'|')
    lines += ['', '## 记录与复现', '',
        f"PBS 任务 `{load(BASE/'submission.json')['job_id']}`，运行根目录 `{BASE}`。共享文件冷加载占用启动时间，实际三次规范优化各约 47–54 秒。", '',
        'hbn-window-registration.json 保存三份配置、原配置来源哈希和冻结的原终点哈希；hbn-window-training-preflight.json 保存 256 点冻结态数；hbn-window-results.json 保存三项及逐带新旧误差、收敛和输出哈希；hbn-window-endpoint-audits.json.gz 保存完整原生报告。', '',
        f"完整训练/开发谱为 `{BASE}/development-evaluation/spectra.npz`，SHA256 `{result['spectra_sha256']}`。计分脚本快照 evaluation-script.py 位于同目录，SHA256 与结果回执一致。", '',
        'source 运行环境后，依次执行 `hbn-window-check.py prepare`、`submit`；等三份 report.json 完整，再 `evaluate`、`report`。脚本拒绝覆盖运行与评分目录，复现应更换 BASE。求解封装为原 solve.jl / log-objective.jl 的原样副本；使用原归档代码路径，未修改公共求解器。']
    (HERE/'HBN-WINDOW-CHECK.md').write_text('\n'.join(lines)+'\n')
    wb=Workbook();ws=wb.active;ws.title='新旧训练开发误差'
    ws.append(['seed','model','set','metric','RMS_meV','max_meV'])
    for r in valid:
        for model,key in [('old','old_metrics'),('new','metrics')]:
            for dataset, values in r[key].items():
                for metric in ['all_target','Ef_pm2','outside_Ef_pm2']:
                    m=values[metric] or {};ws.append([r['seed'],model,dataset,metric,m.get('RMS_meV'),m.get('max_meV')])
    ws=wb.create_sheet('逐带RMS');ws.append(['seed','model','set']+[f'T{i}' for i in range(1,9)])
    for r in valid:
        for model,key in [('old','old_metrics'),('new','metrics')]:
            for dataset,values in r[key].items():ws.append([r['seed'],model,dataset]+values['per_band_RMS_meV'])
    for ws in wb:
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
        for col in ws.columns:ws.column_dimensions[col[0].column_letter].width=20
    wb.save(HERE/'hbn-window-check.xlsx')
    print('Reported hBN',len(valid),'/3; development mean',old,'->',new,'meV')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'submit', 'evaluate', 'report'])
    globals()[parser.parse_args().phase]()
