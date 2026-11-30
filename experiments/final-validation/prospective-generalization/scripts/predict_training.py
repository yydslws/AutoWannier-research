"""Freeze training-only target resolution and capacity predictions before any MLWF/L7 run."""
from pathlib import Path
import datetime
import json
import sys
import numpy as np
import scipy.linalg as la

B = Path(__file__).resolve().parent
sys.path.insert(0, str(B / 'source'))
from workflow.prepare import prepare_training, mesh_grid
from workflow.selection import load, dump, digest
from workflow.run import sha


def predict_one(m):
    out = B / 'predictions' / f'{m}.json'
    assert not out.exists(), f'Refuse overwriting prediction for {m}'
    dft = load(B / 'dft' / m / 'result.json')
    if dft.get('failed'):
        return None
    pre = Path(dft['inputs'])
    c6 = B / 'configs' / 'l6' / f'{m}.json'
    c7 = B / 'configs' / 'l7' / f'{m}.json'
    for f, h in dft['input_sha256'].items():
        assert sha(pre / f) == h
    cs6, ao, info6 = prepare_training(load(c6), pre, 'final')
    cs7, _, info7 = prepare_training(load(c7), pre, 'final')
    assert info6['target_offset'] == info7['target_offset'] and info6['target_count'] == info7['target_count']
    assert info6['capacity_rule'] == info7['capacity_rule']
    grid = mesh_grid(info6['fine_mesh'])
    band = info6['target_offset'] + info6['target_count'] - 1
    ids = info6['capacity_rule']['AO_indices_0based']
    values = []; norm = 0.; residual = 0.
    for k in grid:
        phase = np.exp(2j * np.pi * ao.r @ k)
        h, s = [np.einsum('r,rij->ij', phase, a) for a in (ao.h, ao.s)]
        h = (h + h.conj().T) / 2; s = (s + s.conj().T) / 2
        e, c = la.eigh(h, s, subset_by_index=[band, band])
        sv, su = la.eigh(s)
        z = (su * np.sqrt(sv)) @ su.conj().T @ c
        norm = max(norm, float(abs(np.sum(abs(z) ** 2) - 1)))
        residual = max(residual, float(np.max(abs(h @ c - s @ c * e))))
        values.append(float(np.sum(abs(z[ids]) ** 2)))
    values = np.array(values)
    mean = float(values.mean()); minimum = float(values.min())
    assert abs(mean - info6['capacity_rule']['highest_target_band_mean']) < 1e-12
    assert norm < 1e-10 and residual < 1e-10
    result = dict(
        **info6,
        highest_target_band_min=minimum,
        l6_config_sha256=sha(c6), l7_config_sha256=sha(c7),
        development_read=False, holdout_read=False,
        input_sha256=dft['input_sha256'],
        l6_candidate_ids=[c['id'] for c in cs6], l7_candidate_ids=[c['id'] for c in cs7],
        l6_candidates_sha256=digest(cs6), l7_candidates_sha256=digest(cs7),
        checks=dict(lowdin_normalization_max=norm, eigen_residual_max=residual,
                    mean_reproduction_abs=abs(mean - info6['capacity_rule']['highest_target_band_mean'])),
    )
    dump(out, result)
    np.savez_compressed(B / 'predictions' / f'{m}-training.npz', k=grid, highest_band_projectability=values)
    print(m, info6['auto_target_orbitals'], f'N={info6["target_count"]}',
          f'mean={mean:.4f}', f'min={minimum:.4f}', info6['capacity_rule']['predicted_policy'], flush=True)
    return result


def predict_all():
    assert not (B / 'prediction-registration.json').exists()
    reg = load(B / 'dft-registration.json')
    available = []; dft_failed = []; structure_absent = []; preds = {}
    for m in reg['fixed_materials']:
        if reg['materials'][m].get('failed'):
            structure_absent.append(m); continue
        rp = B / 'dft' / m / 'result.json'
        if not rp.exists():
            dft_failed.append(dict(material=m, error='DFT result.json missing (job failed or timed out)')); continue
        dft = load(rp)
        if dft.get('failed'):
            dft_failed.append(dict(material=m, error=dft.get('error'))); continue
        try:
            res = predict_one(m)
            available.append(m)
            preds[m] = dict(
                auto_target_orbitals=res['auto_target_orbitals'],
                target_offset=res['target_offset'], target_count=res['target_count'],
                highest_target_band_mean=res['capacity_rule']['highest_target_band_mean'],
                highest_target_band_min=res['highest_target_band_min'],
                predicted_policy=res['capacity_rule']['predicted_policy'],
                prediction_sha256=sha(B / 'predictions' / f'{m}.json'),
            )
        except Exception as e:
            dft_failed.append(dict(material=m, phase='predict_training', error=str(e)))
    manifest = dict(
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        training_only=True, development_read=False, holdout_read=False,
        available=available, dft_failed=dft_failed, structure_absent=structure_absent,
        predictions=preds,
    )
    dump(B / 'prediction-registration.json', manifest)
    print(f'Frozen training predictions for {len(available)} materials; DFT failed: {len(dft_failed)}; absent: {len(structure_absent)}')


if __name__ == '__main__':
    predict_all() if sys.argv[1] == 'all' else predict_one(sys.argv[1])
