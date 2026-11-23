#!/usr/bin/env python3
"""Plot frozen endpoints; never fit/select models or reopen holdout coordinates."""
from pathlib import Path
import argparse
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
from evaluation import AO, Model

BLUE = {'hBN', 'ZrS2', 'ZrSe2', 'GaSe', 'MoSe2', 'GaTe'}

def load(p):
    return json.loads(Path(p).read_text())

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def extract(base):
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

def render():
    records = load(HERE/'provenance.json')['materials']
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype':42})
    for r in records:
        m = r['material']
        with np.load(HERE/f'{m}-bands.npz') as d:
            fig, ax = plt.subplots(figsize=(7.6,6.4))
            fig.subplots_adjust(left=.12, right=.96, bottom=.19, top=.83)
            lo, hi = r['frozen_relative_eV']
            ax.axhspan(lo,hi,color='#43a684',alpha=.12,zorder=0)
            for y in [lo,hi]: ax.axhline(y,color='#369779',lw=.8,alpha=.8)
            # Target envelope shows the actual selected PAO band range at every k.
            ax.fill_between(d['distance_inv_A'],d['pao_eV'].min(axis=1),d['pao_eV'].max(axis=1),color='#d99c31',alpha=.10,zorder=0)
            ax.plot(d['distance_inv_A'],d['pao_eV'],color='black',lw=1.3)
            ax.plot(d['distance_inv_A'],d['final_eV'],color='#d62728',lw=1.15,ls='--',dashes=(5,3))
            if 'start_eV' in d: ax.plot(d['distance_inv_A'],d['start_eV'],color='#215dcc',lw=1.05,ls=':',alpha=.9)
            ax.axhline(0,color='#666666',lw=.9,ls='-.')
            ax.text(1.005,0,'$E_f$',transform=ax.get_yaxis_transform(),va='center',fontsize=10)
            for tick in d['ticks'][1:-1]: ax.axvline(tick,color='.8',lw=.7,zorder=0)
            ax.set_xticks(d['ticks'],[r'$\Gamma$','M','K',r'$\Gamma$'])
            ax.set_xlim(d['distance_inv_A'][0],d['distance_inv_A'][-1])
            arrays=[d['pao_eV'],d['final_eV']]+([d['start_eV']] if 'start_eV' in d else [])
            low=min(float(a.min()) for a in arrays);high=max(float(a.max()) for a in arrays)
            low=min(low,lo,0);high=max(high,hi,0); pad=.035*(high-low)
            ax.set_ylim(low-pad,high+pad)
            ax.set_ylabel(r'Energy $E-E_f$ (eV)')
            ax.set_title(m + ('  (finite, unconverged endpoint)' if not r['converged'] else ''),pad=14)
            handles=[Line2D([],[],color='k',lw=1.3,label='PAO diagonalization'),Line2D([],[],color='#d62728',ls='--',label='Final Wannier')]
            if 'start_eV' in d: handles.append(Line2D([],[],color='#215dcc',ls=':',label='Start A (seed 2026112211)'))
            handles += [Patch(facecolor='#43a684',alpha=.2,label=f'Frozen window [{lo:.2f}, {hi:.2f}] eV'),Patch(facecolor='#d99c31',alpha=.2,label=f'Target bands {r["target_offset"]+1}–{r["target_offset"]+r["target_count"]}')]
            fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.995),ncol=2,frameon=False,fontsize=9)
            near='N/A (no target states)' if r['final_near_RMS_meV'] is None else f'{r["final_near_RMS_meV"]:.4f}'
            fig.text(.5,.07,f'{m}   |   nw = {r["nw"]}   |   All-target / $E_f\\pm2$ RMS = {r["final_RMS_meV"]:.4f} / {near} meV',ha='center',fontsize=10)
            fig.text(.5,.025,'RMS: frozen final endpoint on the published 1000-point holdout',ha='center',fontsize=9,color='.4')
            for ext in ['png','pdf']: fig.savefig(HERE/f'{m}-bands.{ext}',dpi=220)
            plt.close(fig)
    fig, ax = plt.subplots(figsize=(12,5.5));fig.subplots_adjust(left=.085,right=.98,bottom=.24,top=.89)
    x=np.arange(len(records));start=[r['start_mean_RMS_meV'] for r in records];final=[r['final_RMS_meV'] for r in records]
    ax.vlines(x,np.minimum(start,final),np.maximum(start,final),color='.7',lw=1.5)
    ax.scatter(x,start,color='#215dcc',marker='o',s=40,label='Start A: 3-seed mean',zorder=3)
    ax.scatter(x,final,color='#d62728',marker='D',s=35,label='Frozen final: all-target endpoint',zorder=3)
    ax.set_yscale('log');ax.set_ylabel('All-target RMS (meV)');ax.set_xticks(x,[r['material'] for r in records],rotation=45,ha='right')
    ax.set_title('Final validation · 16 materials');ax.grid(axis='y',which='major',alpha=.2);ax.legend(frameon=False,fontsize=10)
    fig.text(.5,.035,'Published 1000-point holdout · InSe final endpoint is finite but unconverged',ha='center',color='.4',fontsize=10)
    for ext in ['png','pdf']:fig.savefig(HERE/f'RMS-overview.{ext}',dpi=220)
    plt.close(fig)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract',type=Path,help='Frozen final-validation data root; omit to render cached path data only')
    parser.add_argument('--output-dir',type=Path,required=True,help='Server cache/figure directory')
    args=parser.parse_args()
    HERE=args.output_dir.resolve()
    HERE.mkdir(parents=True,exist_ok=True)
    if args.extract: extract(args.extract)
    render()
