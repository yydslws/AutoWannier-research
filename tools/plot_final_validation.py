#!/usr/bin/env python3
"""Plot frozen endpoints; never fit/select models or reopen holdout coordinates."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
HERE = None  # Set to explicit server output/cache directory by the CLI.
sys.path.insert(0, str(ROOT / 'tools'))

BLUE = {'hBN', 'ZrS2', 'ZrSe2', 'GaSe', 'MoSe2', 'GaTe'}

def load(p):
    return json.loads(Path(p).read_text())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def extract(base):
    from evaluation import AO, Model
    reg = load(base / 'registration.json')
    assert sha(base / 'registration.json') == load(base / 'freeze.json')['registration_sha256']
    summary = load(base / 'summary.json')['materials']
    records = []
    for material, entry in reg['materials'].items():
        complete = load(base / 'complete' / f'{material}.json')
        selected = complete['selected']['all_target']
        receipt = selected['receipt']
        endpoint = Path(receipt['output'])
        config = load(endpoint / 'config.json')
        assert hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest() == receipt['config_sha256']
        for name, digest in receipt['endpoint_sha256'].items():
            assert sha(endpoint / 'model' / name) == digest
        for name, digest in entry['input_sha256'].items():
            assert sha(Path(entry['inputs']) / name) == digest
        ao = AO(entry['inputs'])
        # Input lattices are column-oriented; verify the hexagonal basal plane.
        a, b = ao.lat[:, 0], ao.lat[:, 1]
        assert np.isclose(np.linalg.norm(a), np.linalg.norm(b), rtol=1e-4)
        assert np.isclose(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -.5, atol=1e-4)
        nodes = np.array([[0, 0, 0], [.5, 0, 0], [1/3, 1/3, 0], [0, 0, 0]])
        ks = np.concatenate([np.linspace(a, b, 161)[:-1] for a, b in zip(nodes[:-1], nodes[1:])] + [nodes[-1:]])
        x = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ks, axis=0) @ ao.B.T, axis=1))]
        offset, count = entry['target_offset'], entry['target_count']
        model = Model(endpoint / 'model', mesh=config['kmesh'][0])
        ref = ao.bands(ks)[:, offset:offset+count] - ao.ef
        final = model.bands(ks)[:, :count] - ao.ef
        data = dict(k_fractional=ks, distance_inv_A=x, ticks=x[[0,160,320,480]], pao_eV=ref, final_eV=final)
        start_info = None
        if material in BLUE:
            start = complete['controls']['start-A-standard'][0]
            assert start['seed'] == 2026112211 and not start['failed']
            start_out = Path(start['output'])
            sc = load(start_out / 'config.json')
            for name, digest in start['endpoint_sha256'].items():
                assert sha(start_out / 'model' / name) == digest
            data['start_eV'] = Model(start_out / 'model', mesh=sc['kmesh'][0]).bands(ks)[:, :count] - ao.ef
            start_info = dict(output=str(start_out), seed=start['seed'], H_sha256=sha(start_out/'model/H_k_wann.h5'))
        assert all(np.isfinite(v).all() for v in data.values())
        frozen = config.get('scdm_frozen_bounds', [-config.get('scdm_frozen_halfwidth', 2), config.get('scdm_frozen_halfwidth', 2)])
        frozen = (np.array(frozen) + config['fermi_level'] - ao.ef).tolist()
        final_metrics = next(r for r in summary if r['material'] == material and r['method'] == 'all_target')
        start_metrics = next(r for r in summary if r['material'] == material and r['method'] == 'start-A-standard')
        assert final_metrics['seed'] == selected['selected_seed']
        record = dict(material=material, nw=int(model.h.shape[-1]), target_offset=offset, target_count=count,
                      final_output=str(endpoint), candidate=selected['candidate_id'], seed=selected['selected_seed'],
                      converged=receipt['converged'], H_sha256=sha(endpoint/'model/H_k_wann.h5'),
                      input_sha256=entry['input_sha256'], physical_Ef_eV=ao.ef, frozen_relative_eV=frozen,
                      final_RMS_meV=final_metrics['all_RMS'], final_near_RMS_meV=final_metrics['near_RMS'],
                      start_mean_RMS_meV=start_metrics['all_RMS'], start_curve=start_info,
                      path_target_minmax_eV=[float(ref.min()),float(ref.max())])
        np.savez_compressed(HERE / f'{material}-bands.npz', **data)
        records.append(record)
        print(material, 'nw=', record['nw'], 'targets=', count, flush=True)
    manifest = dict(registration_sha256=sha(base/'registration.json'), summary_sha256=sha(base/'summary.json'),
                    metrics='Previously published sealed 1000-point holdout; no rescoring',
                    path='Gamma-M-K-Gamma; all 16 registered lattices verified hexagonal',
                    points_per_segment=161, materials=records)
    (HERE/'provenance.json').write_text(json.dumps(manifest, indent=2)+'\n')

def supplement_pao(base, cache, output):
    """Compute PAO eigenvalues only, preserving every original Wannier array."""
    from evaluation import AO
    reg = load(base / 'registration.json')
    provenance = load(cache / 'provenance.json')
    if sha(base / 'registration.json') != provenance['registration_sha256']:
        raise ValueError('Registration differs from the frozen cache')
    output.mkdir(parents=True, exist_ok=True)
    checks = []
    for record in provenance['materials']:
        name = record['material']
        pre = Path(reg['materials'][name]['inputs'])
        for filename, digest in record['input_sha256'].items():
            if sha(pre / filename) != digest:
                raise ValueError(f'PAO input changed: {name}/{filename}')
        with np.load(cache / f'{name}-bands.npz') as original:
            ks = original['k_fractional']
            ao = AO(pre)
            full = ao.bands(ks) - ao.ef
            offset, count = record['target_offset'], record['target_count']
            difference = float(np.max(np.abs(full[:, offset:offset+count] - original['pao_eV'])))
            if not np.allclose(full[:, offset:offset+count], original['pao_eV'], atol=1e-9, rtol=0):
                raise ValueError(f'PAO target mismatch: {name}: {difference} eV')
            np.savez_compressed(output / f'{name}-pao.npz', k_fractional=ks, pao_all_eV=full)
        checks.append(dict(material=name, total_PAO_bands=full.shape[1],
                           target_max_difference_eV=difference,
                           original_npz_sha256=sha(cache / f'{name}-bands.npz'),
                           supplementary_npz_sha256=sha(output / f'{name}-pao.npz')))
        print(f'{name}: {full.shape[1]} PAO bands; target max difference {difference:.3g} eV', flush=True)
    (output / 'pao-checks.json').write_text(json.dumps(dict(
        PAO_only=True, Wannier_recalculated=False, target_tolerance_eV=1e-9, materials=checks), indent=2)+'\n')


ERROR_FLOOR = 1e-6  # meV; log plots cannot show exact zero.
COMPARISON = ['hBN', 'ZrS2', 'ZrSe2', 'GaSe', 'MoSe2', 'GaTe']


def supplement_wannier(base, cache, output):
    """Interpolate every band of frozen models on the original path only."""
    from evaluation import Model
    provenance = load(cache / 'provenance.json')
    registration = base / 'registration.json'
    if sha(registration) != provenance['registration_sha256']:
        raise ValueError('Registration differs from the frozen cache')
    output.mkdir(parents=True, exist_ok=True)
    checks = []
    for record in provenance['materials']:
        name = record['material']
        endpoint = Path(record['final_output'])
        # The archived selection receipt is authoritative for model/config hashes.
        selected = load(base / 'complete' / f'{name}.json')['selected']['all_target']
        receipt = selected['receipt']
        if Path(receipt['output']) != endpoint or selected['selected_seed'] != record['seed']:
            raise ValueError(f'Frozen endpoint changed: {name}')
        config = load(endpoint / 'config.json')
        digest = hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if digest != receipt['config_sha256']:
            raise ValueError(f'Frozen config changed: {name}')
        for filename, digest in receipt['endpoint_sha256'].items():
            if sha(endpoint / 'model' / filename) != digest:
                raise ValueError(f'Frozen model changed: {name}/{filename}')
        if sha(endpoint / 'model/H_k_wann.h5') != record['H_sha256']:
            raise ValueError(f'Model differs from original path cache: {name}')
        with np.load(cache / f'{name}-bands.npz') as original:
            ks = original['k_fractional']
            model = Model(endpoint / 'model', mesh=config['kmesh'][0])
            full = model.bands(ks) - record['physical_Ef_eV']
            count = record['target_count']
            if full.shape != (len(ks), record['nw']) or not np.isfinite(full).all():
                raise ValueError(f'Invalid full Wannier spectrum: {name}')
            difference = float(np.max(np.abs(full[:, :count] - original['final_eV'])))
            if not np.allclose(full[:, :count], original['final_eV'], atol=1e-9, rtol=0):
                raise ValueError(f'Wannier target mismatch: {name}: {difference} eV')
            np.savez_compressed(output / f'{name}-wannier.npz', k_fractional=ks, final_all_eV=full)
        checks.append(dict(material=name, nw=record['nw'], target_max_difference_eV=difference,
                           original_npz_sha256=sha(cache / f'{name}-bands.npz'),
                           supplementary_npz_sha256=sha(output / f'{name}-wannier.npz'),
                           config_sha256=receipt['config_sha256'], model_sha256=receipt['endpoint_sha256']))
        print(f'{name}: {record["nw"]} Wannier bands; target max difference {difference:.3g} eV', flush=True)
    (output / 'wannier-checks.json').write_text(json.dumps(dict(
        frozen_model_interpolation_only=True, fitting_or_selection=False, holdout_read=False,
        target_tolerance_eV=1e-9, materials=checks), indent=2)+'\n')


def crossing_statistics(data, record, threshold_meV=50, top_fraction=.1):
    """Mask whole k points using reference PAO bands, independent of W errors."""
    full = data['pao_all_eV']
    target = data['pao_eV']
    offset, count = record['target_offset'], record['target_count']
    other = np.concatenate([full[:, :offset], full[:, offset+count:]], axis=1)
    if other.shape[1]:
        gap = 1000 * np.min(np.abs(target[:, :, None] - other[:, None, :]), axis=(1, 2))
    else:
        gap = np.full(len(target), np.inf)
    crossing = gap < threshold_meV
    squared_error = (1000 * (data['final_eV'] - target))**2
    point_mse = np.mean(squared_error, axis=1)
    n_top = max(1, int(np.ceil(len(target) * top_fraction)))
    # Stable sort makes ties deterministic in original path order.
    worst = np.argsort(-point_mse, kind='stable')[:n_top]
    top_crossing = int(crossing[worst].sum())
    n_crossing = int(crossing.sum())
    sse = float(squared_error.sum())
    kept_sse = float(squared_error[~crossing].sum())
    kept_values = int((~crossing).sum()) * count
    row = dict(material=record['material'], path_points=len(target), target_count=count,
               crossing_points=n_crossing, crossing_fraction=float(crossing.mean()),
               top_error_points=n_top, top_error_crossing_points=top_crossing,
               top_error_crossing_fraction=top_crossing/n_top,
               top_error_enrichment=(top_crossing/n_top)/(n_crossing/len(target)) if n_crossing else None,
               crossing_squared_error_fraction=float(squared_error[crossing].sum())/sse if sse else None,
               path_RMS_meV=float(np.sqrt(point_mse.mean())),
               retained_points=int((~crossing).sum()),
               path_RMS_without_crossings_meV=float(np.sqrt(kept_sse/kept_values)) if kept_values else None)
    details = [dict(path_index=i, distance_inv_A=float(data['distance_inv_A'][i]),
                    k_fractional=data['k_fractional'][i].tolist(),
                    nearest_target_nontarget_gap_meV=float(gap[i]) if np.isfinite(gap[i]) else None,
                    crossing=bool(crossing[i]), point_RMS_meV=float(np.sqrt(point_mse[i])),
                    top_error_point=bool(i in worst)) for i in range(len(target))]
    return row, details, (sse, squared_error.size, kept_sse, kept_values)


def write_crossing_statistics(loaded, records):
    rows, details, totals = [], {}, np.zeros(4)
    for record in records:
        row, points, sums = crossing_statistics(loaded[record['material']], record)
        rows.append(row)
        details[record['material']] = points
        totals += sums
    with (HERE / 'path-crossing-summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(scope='Original 481-point Gamma-M-K-Gamma paths only; not the 1000-point holdout',
                   crossing_definition='Any target/non-target PAO pair at the same k separated by < 50 meV; remove the entire k point',
                   top_error_definition='Top ceil(0.10 * N) points per material ranked by all-target point RMS; stable path-order ties',
                   threshold_meV=50, top_fraction=.1,
                   total_path_points=sum(r['path_points'] for r in rows),
                   total_crossing_points=sum(r['crossing_points'] for r in rows),
                   total_top_error_points=sum(r['top_error_points'] for r in rows),
                   total_top_error_crossing_points=sum(r['top_error_crossing_points'] for r in rows),
                   pooled_path_RMS_meV=float(np.sqrt(totals[0]/totals[1])),
                   pooled_path_RMS_without_crossings_meV=float(np.sqrt(totals[2]/totals[3])) if totals[3] else None,
                   equal_material_mean_path_RMS_meV=float(np.mean([r['path_RMS_meV'] for r in rows])),
                   equal_material_mean_path_RMS_without_crossings_meV=float(np.mean([
                       r['path_RMS_without_crossings_meV'] for r in rows if r['retained_points']])),
                   materials=rows, path_points=details)
    (HERE / 'path-crossing-analysis.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')


def read_cache(cache, record, pao_cache=None, wannier_cache=None):
    with np.load(cache / f'{record["material"]}-bands.npz') as stored:
        data = {key: stored[key] for key in stored.files}
    shape = (len(data['distance_inv_A']), record['target_count'])
    for key in ['pao_eV', 'final_eV'] + (['start_eV'] if record['material'] in BLUE else []):
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f'Invalid cached {key}: {record["material"]}')
    if pao_cache is not None:
        with np.load(pao_cache / f'{record["material"]}-pao.npz') as full:
            if not np.array_equal(full['k_fractional'], data['k_fractional']):
                raise ValueError('Full PAO and target paths differ')
            data['pao_all_eV'] = full['pao_all_eV']
        offset = record['target_offset']
        if not np.allclose(data['pao_all_eV'][:, offset:offset+shape[1]], data['pao_eV'], atol=1e-9, rtol=0):
            raise ValueError('Full PAO disagrees with the original target cache')
        if not np.isfinite(data['pao_all_eV']).all():
            raise ValueError('Nonfinite full PAO spectrum')
    if wannier_cache is not None:
        with np.load(wannier_cache / f'{record["material"]}-wannier.npz') as full:
            if not np.array_equal(full['k_fractional'], data['k_fractional']):
                raise ValueError('Full Wannier and target paths differ')
            data['final_all_eV'] = full['final_all_eV']
        if data['final_all_eV'].shape != (shape[0], record['nw']) or not np.isfinite(data['final_all_eV']).all():
            raise ValueError('Invalid full Wannier spectrum')
        if not np.allclose(data['final_all_eV'][:, :shape[1]], data['final_eV'], atol=1e-9, rtol=0):
            raise ValueError('Full Wannier disagrees with the original target cache')
    return data


def energy_limits(data, record):
    arrays = [data[key] for key in ['pao_eV', 'final_eV', 'final_all_eV', 'start_eV'] if key in data]
    low = min(*(float(a.min()) for a in arrays), *record['frozen_relative_eV'], 0)
    high = max(*(float(a.max()) for a in arrays), *record['frozen_relative_eV'], 0)
    pad = .035 * (high - low)
    return low-pad, high+pad


def draw_panels(ax, error_ax, data, record, compact=False):
    x = data['distance_inv_A']
    low, high = energy_limits(data, record)
    frozen_lo, frozen_hi = record['frozen_relative_eV']
    ax.axhspan(frozen_lo, frozen_hi, color='#43a684', alpha=.12, zorder=0)
    for y in [frozen_lo, frozen_hi]:
        ax.axhline(y, color='#369779', lw=.65, alpha=.7)
    if 'pao_all_eV' in data:
        # Clip complete bands at the displayed energy window, including crossings.
        visible = np.any((data['pao_all_eV'] >= low) & (data['pao_all_eV'] <= high), axis=0)
        ax.plot(x, data['pao_all_eV'][:, visible], color='.68', lw=.55, zorder=1)
    if 'final_all_eV' in data:
        ax.plot(x, data['final_all_eV'][:, record['target_count']:], color='#ee9a9a',
                lw=.55, ls='--', dashes=(4, 3), zorder=1.5)
    ax.plot(x, data['pao_eV'], color='black', lw=.95 if compact else 1.2, zorder=2)
    ax.plot(x, data['final_eV'], color='#d62728', lw=.9 if compact else 1.1, ls='--', dashes=(5,3), zorder=3)
    if 'start_eV' in data:
        ax.plot(x, data['start_eV'], color='#215dcc', lw=.85 if compact else 1, ls=':', alpha=.9, zorder=4)
    ax.axhline(0, color='#666666', lw=.8, ls='-.')
    ax.text(1.005, 0, '$E_f$', transform=ax.get_yaxis_transform(), va='center', fontsize=8 if compact else 10)
    ax.set_ylim(low, high)
    ax.set_ylabel(r'$E-E_f$ (eV)')
    error_arrays = []
    for key, color, style in [('start_eV', '#215dcc', ':'), ('final_eV', '#d62728', '-')]:
        if key not in data:
            continue
        error = 1000 * np.abs(data[key] - data['pao_eV'])
        error_arrays.append(error)
        error_ax.plot(x, np.maximum(error, ERROR_FLOOR), color=color, ls=style,
                      lw=.6 if compact else .75, alpha=.7)
    error_ax.set_yscale('log')
    bottom = ERROR_FLOOR
    top = max(bottom*10, 10.**np.ceil(np.log10(max(float(a.max()) for a in error_arrays))))
    error_ax.set_ylim(bottom, top)
    error_ax.set_ylabel(r'$|E_W-E_{PAO}|$'+'\n(meV)', fontsize=8 if compact else 10)
    error_ax.grid(axis='y', which='major', alpha=.2)
    error_ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=5))
    for panel in [ax, error_ax]:
        for tick in data['ticks'][1:-1]:
            panel.axvline(tick, color='.8', lw=.6, zorder=0)
        panel.set_xlim(x[0], x[-1])
        panel.set_xticks(data['ticks'], [r'$\Gamma$', 'M', 'K', r'$\Gamma$'])
    ax.tick_params(labelbottom=False)


def legend_handles(start=False, all_pao=False, all_wannier=False):
    handles = []
    if all_pao:
        handles.append(Line2D([], [], color='.68', lw=.7, label='All PAO in view'))
    handles += [Line2D([], [], color='k', lw=1.2, label='Target PAO'),
                Line2D([], [], color='#d62728', ls='--', label='Final target Wannier')]
    if all_wannier:
        handles.append(Line2D([], [], color='#ee9a9a', lw=.55, ls='--', label='Final extra Wannier'))
    if start:
        handles.append(Line2D([], [], color='#215dcc', ls=':', label='Start A (seed 2026112211)'))
    handles.append(Patch(facecolor='#43a684', alpha=.2, label='Frozen window'))
    return handles


def save_figure(fig, name):
    for ext in ['png', 'pdf']:
        fig.savefig(HERE / f'{name}.{ext}', dpi=220)
    plt.close(fig)


def render(cache, pao_cache=None, wannier_cache=None):
    records = load(cache/'provenance.json')['materials']
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype':42})
    loaded = {r['material']: read_cache(cache, r, pao_cache, wannier_cache) for r in records}
    if pao_cache is not None:
        write_crossing_statistics(loaded, records)
    for record in records:
        name = record['material']
        data = loaded[name]
        fig, (ax, error_ax) = plt.subplots(2, 1, sharex=True, figsize=(8.4, 8.2),
                                          gridspec_kw={'height_ratios':[3, 1.15], 'hspace':.08})
        fig.subplots_adjust(left=.12, right=.95, bottom=.16, top=.84)
        draw_panels(ax, error_ax, data, record)
        title = name + (' (finite, unconverged endpoint)' if not record['converged'] else '')
        offset = record['target_offset']
        ax.set_title(f'{title}  |  target bands {offset+1}–{offset+record["target_count"]}', pad=12)
        fig.legend(handles=legend_handles('start_eV' in data, 'pao_all_eV' in data, record['nw'] > record['target_count'] and 'final_all_eV' in data),
                   loc='upper center', bbox_to_anchor=(.51,.995), ncol=3, frameon=False, fontsize=9)
        near = 'N/A (no target states)' if record['final_near_RMS_meV'] is None else f'{record["final_near_RMS_meV"]:.4f}'
        fig.text(.5, .085, f'{name}  |  nw = {record["nw"]}  |  All-target / $E_f\\pm2$ RMS = {record["final_RMS_meV"]:.4f} / {near} meV', ha='center', fontsize=10)
        fig.text(.5, .05, 'RMS: published 1000-point holdout; error panel: individual target bands along the path', ha='center', fontsize=8.5, color='.4')
        fig.text(.5, .025, r'Error panel: final red, start blue; values $\leq10^{-6}$ meV displayed at the log floor', ha='center', fontsize=8, color='.4')
        save_figure(fig, f'{name}-bands')
    # Six materials in the requested order; each cell includes the same error panel.
    fig = plt.figure(figsize=(16, 12))
    outer = fig.add_gridspec(2, 3, left=.06, right=.97, bottom=.08, top=.90, wspace=.25, hspace=.26)
    indexed = {r['material']:r for r in records}
    for cell, name in zip(outer, COMPARISON):
        inner = cell.subgridspec(2, 1, height_ratios=[3,1.15], hspace=.08)
        ax = fig.add_subplot(inner[0]);error_ax = fig.add_subplot(inner[1], sharex=ax)
        draw_panels(ax, error_ax, loaded[name], indexed[name], compact=True)
        ax.set_title(f'{name}  |  nw = {indexed[name]["nw"]}', fontsize=12)
        ax.tick_params(labelsize=8);error_ax.tick_params(labelsize=8)
    fig.suptitle('Start vs frozen final Wannier · six materials', y=.985, fontsize=16)
    fig.legend(handles=legend_handles(True, pao_cache is not None, wannier_cache is not None), loc='upper center', bbox_to_anchor=(.5,.96), ncol=3, frameon=False, fontsize=10)
    fig.text(.5,.025,r'Each error curve is one target band; final red, start blue. Log floor: $10^{-6}$ meV. Start seed: 2026112211.',ha='center',fontsize=10,color='.4')
    save_figure(fig, 'start-vs-final-2x3')
    # Preserve the original 16-material holdout overview and its three-seed baseline.
    fig, ax = plt.subplots(figsize=(12,5.5));fig.subplots_adjust(left=.085,right=.98,bottom=.24,top=.89)
    x=np.arange(len(records));start=[r['start_mean_RMS_meV'] for r in records];final=[r['final_RMS_meV'] for r in records]
    ax.vlines(x,np.minimum(start,final),np.maximum(start,final),color='.7',lw=1.5)
    ax.scatter(x,start,color='#215dcc',marker='o',s=40,label='Start A: 3-seed mean',zorder=3)
    ax.scatter(x,final,color='#d62728',marker='D',s=35,label='Frozen final: all-target endpoint',zorder=3)
    ax.set_yscale('log');ax.set_ylabel('All-target RMS (meV)');ax.set_xticks(x,[r['material'] for r in records],rotation=45,ha='right')
    ax.set_title('Final validation · 16 materials');ax.grid(axis='y',which='major',alpha=.2);ax.legend(frameon=False,fontsize=10)
    fig.text(.5,.035,'Published 1000-point holdout · InSe final endpoint is finite but unconverged',ha='center',color='.4',fontsize=10)
    save_figure(fig, 'RMS-overview')
    inputs = [cache/'provenance.json'] + sorted(cache.glob('*-bands.npz'))
    if pao_cache is not None:
        inputs += sorted(pao_cache.glob('*-pao.npz'))
    if wannier_cache is not None:
        inputs += sorted(wannier_cache.glob('*-wannier.npz')) + [wannier_cache/'wannier-checks.json']
    manifest = dict(cache_directory=str(cache), full_pao_cache=str(pao_cache) if pao_cache else None,
                    input_sha256={str(p):sha(p) for p in inputs}, error_floor_meV=ERROR_FLOOR,
                    full_wannier_cache=str(wannier_cache) if wannier_cache else None,
                    frozen_model_path_interpolated=wannier_cache is not None,
                    model_fitted_or_selected=False, holdout_read=False, comparison_order=COMPARISON,
                    output_sha256={p.name:sha(p) for p in sorted(HERE.glob('*')) if p.suffix in ['.png','.pdf','.csv'] or p.name == 'path-crossing-analysis.json'})
    (HERE/'render-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',type=Path,help='Generate original frozen-model cache (not needed for replotting)')
    parser.add_argument('--supplement-pao',type=Path,help='Frozen data root: compute full PAO only; requires --pao-cache-dir')
    parser.add_argument('--cache-dir',type=Path,help='Read-only original NPZ/provenance directory; defaults to output-dir')
    parser.add_argument('--pao-cache-dir',type=Path,help='Optional full PAO spectrum cache on the identical path')
    parser.add_argument('--supplement-wannier',type=Path,help='Frozen data root: interpolate every Wannier band on original path')
    parser.add_argument('--wannier-cache-dir',type=Path,help='Full frozen Wannier spectrum cache on the identical path')
    parser.add_argument('--output-dir',type=Path,required=True,help='Figure directory')
    args=parser.parse_args()
    HERE=args.output_dir.resolve();HERE.mkdir(parents=True,exist_ok=True)
    if args.extract: extract(args.extract)
    cache = (args.cache_dir or HERE).resolve()
    if args.supplement_pao:
        if args.pao_cache_dir is None:
            parser.error('--supplement-pao requires --pao-cache-dir')
        supplement_pao(args.supplement_pao.resolve(), cache, args.pao_cache_dir.resolve())
    if args.supplement_wannier:
        if args.wannier_cache_dir is None:
            parser.error('--supplement-wannier requires --wannier-cache-dir')
        supplement_wannier(args.supplement_wannier.resolve(), cache, args.wannier_cache_dir.resolve())
    render(cache, args.pao_cache_dir.resolve() if args.pao_cache_dir else None,
           args.wannier_cache_dir.resolve() if args.wannier_cache_dir else None)
