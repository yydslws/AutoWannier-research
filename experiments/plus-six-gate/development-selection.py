"""Score saved endpoints on 224 development points, freeze choices, compare saved scores."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path(os.environ['AW_DATA'])
BASE = DATA/'development-selection-20261122'
DEV = ROOT/'experiments/scdm-entanglement/configs/development-kpoints.json'
SOURCES = dict(existing=DATA/'spread-form-formal-20261121',
               seven=DATA/'plus-six-gate-seven-20261122')
METRICS = ['all_target', 'Ef_pm2', 'outside_Ef_pm2']


def load(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(p, value):
    Path(p).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def winner(values):
    if len(values) != 2:
        return None
    return 'tie' if values['A'] == values['B'] else min(values, key=values.get)


def means(rows, required=3):
    out = {}
    for arm in ['A', 'B']:
        rr = [r for r in rows if r['arm'] == arm]
        if len(rr) == required and all(not r['failed'] for r in rr):
            out[arm] = {m: float(np.mean([r['metrics'][m]['RMS_meV'] for r in rr]))
                        if all(r['metrics'][m] is not None for r in rr) else None
                        for m in METRICS}
    return out


def choose(arm_means):
    vals = {a:v['all_target'] for a,v in arm_means.items()}
    if len(vals) == 2:
        return dict(selected='A' if vals['A'] <= vals['B'] else 'B',
                    status='comparable', development_tie=vals['A'] == vals['B'])
    if vals:
        return dict(selected=next(iter(vals)), status='availability fallback', development_tie=False)
    return dict(selected=None, status='both arms unavailable', development_tie=False)


def score():
    sys.path.insert(0, str(ROOT/'tools'))
    from evaluation import AO, Model
    sys.path.insert(0, str(ROOT/'experiments/frozen-scdm'))
    from run import metrics
    BASE.mkdir(exist_ok=False)
    shutil.copyfile(__file__, BASE/'scoring-script.py')
    q = np.array(load(DEV))
    assert q.shape == (224, 3) and np.isfinite(q).all()
    regs = {name:load(p/'registration.json') for name,p in SOURCES.items()}
    frozen, manifests = {}, {}
    for source, reg in regs.items():
        manifests[str(SOURCES[source]/'registration.json')] = sha(SOURCES[source]/'registration.json')
        for key, job in reg['jobs'].items():
            p = SOURCES[source]/'runs'/key
            assert load(p/'config.json') == job['config']
            r = load(p/'report.json')
            names = ['report.json', 'config.json']
            if not r['failed']:
                names += ['H_k_wann.h5', 'W_AO.h5', 'U_optimized.h5', 'initial-gauge.h5']
                if (p/'S_k_wann.h5').exists():
                    names += ['S_k_wann.h5']
            frozen[f'{source}/{key}'] = {str(p/n):sha(p/n) for n in names}
        for meta in reg['materials'].values():
            for name, expected in meta['input_sha256'].items():
                p = Path(meta['inputs'])/name
                assert sha(p) == expected
                manifests[str(p)] = expected
    dump(BASE/'endpoint-freeze.json', dict(endpoints=frozen, inputs_and_registrations=manifests,
        development_file=str(DEV), development_sha256=sha(DEV), formal_points_read=False,
        historical_scores_read=False, script_sha256=sha(__file__)))
    rows = []
    for source, reg in regs.items():
        for material, meta in reg['materials'].items():
            ao = AO(meta['inputs'])
            reference = ao.bands(q)
            for key, job in reg['jobs'].items():
                if job['material'] != material:
                    continue
                p = SOURCES[source]/'runs'/key
                r = load(p/'report.json')
                cfg = job['config']
                row = dict(source=source, key=key, material=material, arm=job['arm'],
                    mesh=job['mesh'], form=job['form'], seed=job['seed'], failed=r['failed'],
                    error=r.get('error'), config_sha256=sha(p/'config.json'))
                if not row['failed']:
                    offset, n = cfg['common_target_offset'], cfg['common_target_count']
                    ref = reference[:, offset:offset+n]
                    pred = Model(p, mesh=job['mesh']).bands(q)[:, :n]
                    row['metrics'] = metrics(ref, pred, ao.ef)
                    row['counts'] = dict(all_target=int(ref.size),
                        Ef_pm2=int(np.count_nonzero(abs(ref-ao.ef) <= 2)),
                        outside_Ef_pm2=int(np.count_nonzero(abs(ref-ao.ef) > 2)))
                rows.append(row)
            print('development scored', source, material, flush=True)
            dump(BASE/'development-results.json', dict(rows=rows, complete=False))
    assert len(rows) == 162
    groups = []
    seen = sorted({(r['source'], r['material'], r['mesh'], r['form']) for r in rows})
    for source, material, mesh, form in seen:
        rr = [r for r in rows if (r['source'],r['material'],r['mesh'],r['form']) == (source,material,mesh,form)]
        arm_means = means(rr)
        per_seed = []
        for seed in sorted({r['seed'] for r in rr}):
            single = [r for r in rr if r['seed'] == seed and not r['failed']]
            sm = {r['arm']:{m:r['metrics'][m]['RMS_meV'] if r['metrics'][m] else None for m in METRICS} for r in single}
            per_seed.append(dict(seed=seed, development_means_meV=sm, **choose(sm)))
        groups.append(dict(source=source, material=material, mesh=mesh, form=form,
            main=(mesh==16 and form=='log'), development_means_meV=arm_means,
            per_seed=per_seed, **choose(arm_means)))
    assert sum(g['main'] for g in groups) == 12
    for files in frozen.values():
        for p, h in files.items():
            assert sha(p) == h
    for p,h in manifests.items():
        assert sha(p) == h
    dump(BASE/'development-results.json', dict(rows=rows, complete=True,
        point_count=224, formal_points_read=False, original_endpoints_unchanged=True))
    dump(BASE/'choices-before-comparison.json', dict(groups=groups,
        choice_metric='development all-target RMS; arithmetic mean of 3 seed RMS values',
        tie_policy='A on exact development tie; report ties separately',
        incomplete_arm_policy='require all 3 successes; single valid arm is availability fallback',
        endpoint_freeze_sha256=sha(BASE/'endpoint-freeze.json'),
        development_results_sha256=sha(BASE/'development-results.json'),
        historical_scores_read=False, formal_points_read=False))


def compare_group(g, rows, required=3):
    rr = [r for r in rows if r['material']==g['material']
          and r.get('mesh',16)==g['mesh'] and r.get('form','log')==g['form']]
    vals = means(rr, required=required)
    g['saved_holdout_means_meV'] = vals
    g['comparison'] = {}
    for metric in ['all_target', 'Ef_pm2']:
        errors = {a:v[metric] for a,v in vals.items() if v[metric] is not None}
        best = winner(errors)
        comparable = g['status']=='comparable' and best in ['A','B']
        g['comparison'][metric] = dict(better_holdout_arm=best,
            comparable=comparable, match=(g['selected']==best) if comparable else None,
            selected_regret_meV=(errors[g['selected']]-min(errors.values())) if comparable else None,
            status='comparable' if comparable else 'holdout tie' if best=='tie' else
                   'availability fallback' if g['status']!='comparable' else 'empty Ef mask or missing arm')
    return g


def compare():
    assert not (BASE/'comparison.json').exists()
    frozen = load(BASE/'choices-before-comparison.json')
    assert sha(BASE/'development-results.json') == frozen['development_results_sha256']
    assert sha(BASE/'endpoint-freeze.json') == frozen['endpoint_freeze_sha256']
    endpoint_manifest = load(BASE/'endpoint-freeze.json')
    historical_freeze_paths = dict(existing=SOURCES['existing']/'formal-evaluation/opened.json',
        seven=SOURCES['seven']/'selection-before-scoring.json')
    historical_freezes = {s:load(p)['endpoints'] for s,p in historical_freeze_paths.items()}
    verified = 0
    for label, files in endpoint_manifest['endpoints'].items():
        source, key = label.split('/',1)
        expected = historical_freezes[source][key]
        if source == 'seven':
            expected = expected['files']
        for path, h in files.items():
            assert h == expected[Path(path).name]
        verified += 1
    # Read saved aggregate scores only, after development choices are frozen.
    paths = dict(existing=SOURCES['existing']/'formal-evaluation/results.json',
                 seven=SOURCES['seven']/'holdout-evaluation/results.json')
    historical = {name:load(p)['rows'] for name,p in paths.items()}
    hashes = {str(p):sha(p) for p in paths.values()}
    groups = []
    for g in frozen['groups']:
        group = compare_group(g, historical[g['source']])
        group['per_seed_comparison'] = []
        for v in g['per_seed']:
            h = dict(g, **v)
            h.pop('per_seed', None)
            h.pop('per_seed_comparison', None)
            one = [r for r in historical[g['source']] if r['seed']==v['seed']]
            group['per_seed_comparison'].append(compare_group(h, one, required=1))
        groups.append(group)
    summary = {}
    for metric in ['all_target','Ef_pm2']:
        comparable = [g['comparison'][metric] for g in groups if g['main'] and g['comparison'][metric]['comparable']]
        summary[metric] = dict(matches=sum(r['match'] for r in comparable),
            comparable=len(comparable), excluded_materials=[g['material'] for g in groups
            if g['main'] and not g['comparison'][metric]['comparable']])
    dump(BASE/'comparison.json', dict(groups=groups, main_summary=summary,
        saved_score_sha256=hashes, choices_sha256=sha(BASE/'choices-before-comparison.json'),
        endpoints_matching_historical_freezes=verified,
        historical_freeze_sha256={str(p):sha(p) for p in historical_freeze_paths.values()},
        comparison_script_sha256=sha(__file__),
        formal_coordinates_read=False, formal_spectra_computed=False,
        original_scores_unchanged=all(sha(p)==h for p,h in hashes.items())))
    print(json.dumps(summary, indent=2))


def report():
    from openpyxl import Workbook
    result, dev = load(BASE/'comparison.json'), load(BASE/'development-results.json')
    fmt = lambda v: '—' if v is None else f'{v:.6g}' if isinstance(v,float) else str(v)
    lines = ['# 224 点开发集选择 A/B 与已有留出评分比较', '',
        '只评分保存终点；不读取 formal 坐标，不计算 formal 谱。先冻结开发集全目标 RMS 选择，再读取已有留出评分汇总。材料误差取三个种子 RMS 算术均值；整组缺任一有效种子即不可比较，可用性回退不计命中。精确开发集平局选 A 并单独标记。', '',
        '主表为 12 材料 log / 16×16，72 个原终点；附表覆盖已有五材料的其余 90 个终点，共评分/记录 162 个终点。hBN 改窗新模型不混入本次 A/B 选择。', '']
    for metric, s in result['main_summary'].items():
        lines.append(f"- 留出 {metric}：一致 {s['matches']}/{s['comparable']}；不可比较：{', '.join(s['excluded_materials'])}。")
    lines += ['', f"162 个原终点中 {sum(not r['failed'] for r in dev['rows'])} 个有效、{sum(r['failed'] for r in dev['rows'])} 个构造失败。162 个终点哈希均与原留出评分前的冻结清单一致。", '',
        '## 开发集三项平均误差：log / 16×16', '',
        '|材料|组|全目标 RMS|Ef±2 RMS|其余 RMS|', '|---|---|---:|---:|---:|']
    for g in result['groups']:
        if g['main']:
            for arm in ['A','B']:
                values = g['development_means_meV'].get(arm,{})
                lines.append('|'+ '|'.join(fmt(x) for x in [g['material'],arm]+[values.get(m) for m in METRICS])+'|')
    for main in [True,False]:
        lines += ['', '## 主表：log / 16×16' if main else '## 其他网格/目标附表', '',
            '|材料|mesh/form|开发A全目标|开发B全目标|选择|留出A全目标|留出B全目标|留出全目标更好方/一致|留出A Ef±2|留出B Ef±2|留出Ef±2更好方/一致|状态|',
            '|---|---|---:|---:|---|---:|---:|---|---:|---:|---|---|']
        for g in result['groups']:
            if g['main'] != main:
                continue
            dv, hv = g['development_means_meV'], g['saved_holdout_means_meV']
            def value(v,a,m): return v.get(a,{}).get(m)
            def comp(m):
                c=g['comparison'][m]
                return f"{c['better_holdout_arm'] or '—'}/"+('是' if c['match'] else '否' if c['match'] is not None else 'NA')
            vals=[g['material'],f"{g['mesh']}/{g['form']}",value(dv,'A','all_target'),value(dv,'B','all_target'),g['selected'],
                value(hv,'A','all_target'),value(hv,'B','all_target'),comp('all_target'),value(hv,'A','Ef_pm2'),value(hv,'B','Ef_pm2'),comp('Ef_pm2'),g['status']]
            lines.append('|'+ '|'.join(fmt(x) for x in vals)+'|')
    lines += ['', '所有误差单位 meV。三项开发误差（全目标、Ef±2、其余）、最大误差、逐带误差和失败原因见 JSON / Excel 逐终点表。Ef 空掩码保留 NA。逐种子比较为辅助结果，不改变材料级选择。', '',
        f"开发点文件：`{DEV}`，SHA256 `{sha(DEV)}`。", '',
        f"计分时脚本快照保存在 `{BASE}/scoring-script.py`，其 SHA256 与 endpoint-freeze.json 中的 script_sha256 一致。", '',
        '复现：先 source 运行环境，执行 `development-selection.py score`，然后 `compare`、`report`。输出目录已存在时拒绝重复评分。原端点和输入均核对 SHA256；已有留出评分只读其结果 JSON 并保存 SHA256。']
    (HERE/'DEVELOPMENT-SELECTION.md').write_text('\n'.join(lines)+'\n')
    wb=Workbook();wb.remove(wb.active)
    ws=wb.create_sheet('逐终点开发评分')
    header=['source','key','material','mesh','form','arm','seed','failed','error']
    header += [m+'_'+stat for m in METRICS for stat in ['RMS_meV','max_meV','count']]
    ws.append(header)
    for r in dev['rows']:
        row=[r.get(k) for k in header[:9]]
        row += [(r.get('metrics',{}).get(m) or {}).get(stat) if stat!='count' else r.get('counts',{}).get(m) for m in METRICS for stat in ['RMS_meV','max_meV','count']]
        ws.append(row)
    for sheet, gs in [('材料选择',result['groups']),('逐种子选择',[s for g in result['groups'] for s in g['per_seed_comparison']])]:
        ws=wb.create_sheet(sheet)
        ws.append(['material','mesh','form','seed','main','selected','status','dev_A','dev_B','hold_A','hold_B','hold_Ef_A','hold_Ef_B','match_all','match_Ef','regret_all','regret_Ef'])
        for g in gs:
            d,h=g['development_means_meV'],g['saved_holdout_means_meV'];c=g['comparison']
            ws.append([g.get(k) for k in ['material','mesh','form','seed','main','selected','status']]+[d.get(a,{}).get('all_target') for a in ['A','B']]+[h.get(a,{}).get(m) for m in ['all_target','Ef_pm2'] for a in ['A','B']]+[c[m]['match'] for m in ['all_target','Ef_pm2']]+[c[m]['selected_regret_meV'] for m in ['all_target','Ef_pm2']])
    for ws in wb:
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
        for col in ws.columns: ws.column_dimensions[col[0].column_letter].width=22
    wb.save(HERE/'development-selection.xlsx')
    for name in ['development-results.json','choices-before-comparison.json','comparison.json','endpoint-freeze.json']:
        target = 'development-endpoint-results.json' if name=='development-results.json' else 'development-'+name
        (HERE/target).write_bytes((BASE/name).read_bytes())
    print('Reported',len(dev['rows']),'endpoints; main comparison',result['main_summary'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['score','compare','report'])
    globals()[parser.parse_args().phase]()
