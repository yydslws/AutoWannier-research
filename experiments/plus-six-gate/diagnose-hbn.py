"""Read-only audit of the saved hBN endpoints; never refit on holdout labels."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import sys

import h5py
import numpy as np
import scipy.linalg as la

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tools'))
from evaluation import AO, Model, read_complex
sys.path.insert(0, str(HERE.parent / 'frozen-scdm'))
from run import metrics


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def blocks(pre):
    """Independently assemble atom blocks, without AO or the Julia cache."""
    counts = [sum(2 * int(l) + 1 for l in row.split())
              for row in (pre / 'orbital_types.dat').read_text().splitlines()]
    offsets = np.r_[0, np.cumsum(counts)]

    def at(k):
        matrices = []
        for name in ['hamiltonians_pred.h5', 'overlaps.h5']:
            a = np.zeros((offsets[-1], offsets[-1]), complex)
            with h5py.File(pre / name) as f:
                for key in f:
                    *r, i, j = json.loads(key)
                    a[offsets[i-1]:offsets[i], offsets[j-1]:offsets[j]] += (
                        read_complex(f[key]) * np.exp(2j * np.pi * np.dot(k, r)))
            matrices.append(a)
        return matrices
    return at


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    base, out = args.base.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    reg = json.loads((base / 'registration.json').read_text())
    frozen = json.loads((base / 'selection-before-scoring.json').read_text())
    old = json.loads((base / 'holdout-evaluation/results.json').read_text())
    meta = reg['materials']['hBN']
    pre = Path(meta['inputs'])
    tracked = [base / 'registration.json', base / 'selection-before-scoring.json',
               base / 'holdout-evaluation/results.json', Path(reg['point_file'])]
    tracked += [pre / n for n in meta['input_sha256']]
    tracked += [pre / 'sparse_matrix.jld', pre / 'cache-source.h5']
    for key, row in frozen['endpoints'].items():
        if key.startswith('hBN/'):
            for name, expected in row['files'].items():
                p = base / 'runs' / key / name
                assert sha(p) == expected
                tracked.append(p)
    before = {str(p): sha(p) for p in tracked}
    for name, expected in meta['input_sha256'].items():
        assert sha(pre / name) == expected
    assert sha(pre / 'sparse_matrix.jld') == meta['cache_sha256']
    assert sha(reg['point_file']) == reg['point_sha256']
    q = np.array(json.loads(Path(reg['point_file']).read_text()))
    train = np.array(list(itertools.product(np.arange(16)/16, np.arange(16)/16, [0.])))
    ao = AO(pre)
    ref = ao.bands(q)[:, :8]
    etrain = ao.bands(train)
    direct = blocks(pre)
    with h5py.File(pre / 'cache-source.h5') as f:
        cr, ch, cs = f['R'][:], f['H'][:], f['S'][:]
    checks = []
    for i in [0, 1, 17, 123, 999]:
        h, s = direct(q[i])
        ev = la.eigvalsh((h+h.conj().T)/2, (s+s.conj().T)/2)
        phase = np.exp(2j*np.pi*cr@q[i])
        hc, sc = (np.einsum('r,rij->ij', phase, a) for a in [ch, cs])
        ce = la.eigvalsh((hc+hc.conj().T)/2, (sc+sc.conj().T)/2)
        checks.append(dict(index=i, k=q[i].tolist(), spectrum_eV=ev.tolist(),
                           reference_max_difference_eV=float(np.max(abs(ev[:8]-ref[i]))),
                           cache_max_difference_eV=float(np.max(abs(ev-ce))),
                           H_hermiticity=float(np.max(abs(h-h.conj().T))),
                           S_hermiticity=float(np.max(abs(s-s.conj().T)))))
    rows = []
    arrays = dict(k_holdout=q, k_training=train, reference_holdout=ref,
                  reference_training=etrain)
    for seed in reg['seeds']:
        key = f'hBN/A/{seed}'
        p = base / 'runs' / key
        model = Model(p, mesh=16)
        pred, pt = model.bands(q), model.bands(train)
        with h5py.File(p / 'W_AO.h5') as f:
            w = read_complex(f['W_AO']).transpose(0, 2, 1)
        with h5py.File(p / 'U_optimized.h5') as f:
            u = read_complex(f['U_optimized']).transpose(0, 2, 1)
        with h5py.File(p / 'H_k_wann.h5') as f:
            hk = read_complex(f['H_k_wann']).transpose(0, 2, 1)
        projection_error = metric_error = orth_error = 0.
        for idx, k in enumerate(train):
            phase = np.exp(2j*np.pi*ao.r@k)
            h, s = (np.einsum('r,rij->ij', phase, a) for a in [ao.h, ao.s])
            projected = w[idx].conj().T @ h @ w[idx]
            projection_error = max(projection_error, float(np.max(abs(projected-hk[idx]))))
            metric_error = max(metric_error, float(np.max(abs(w[idx].conj().T@s@w[idx]-np.eye(8)))))
            orth_error = max(orth_error, float(np.max(abs(u[idx].conj().T@u[idx]-np.eye(8)))))
        cfg = json.loads((p / 'config.json').read_text())
        bounds = np.array(cfg['scdm_frozen_bounds']) + ao.ef
        counts = ((etrain >= bounds[0]) & (etrain <= bounds[1])).sum(axis=1)
        current = metrics(ref, pred, ao.ef)
        previous = next(r for r in old['rows'] if r['key'] == key)['metrics']
        assert np.allclose(current['per_band_RMS_meV'], previous['per_band_RMS_meV'], atol=1e-7, rtol=0)
        assert projection_error < 1e-7 and metric_error < 1e-8 and orth_error < 1e-8
        shift = float(np.mean(pred-ref))
        rows.append(dict(key=key, metrics=current, training_metrics=metrics(etrain[:, :8], pt, ao.ef),
            projected_H_max_difference_eV=projection_error, W_SW_max_error=metric_error,
            U_U_max_error=orth_error,
            interpolation_training_roundtrip_eV=float(np.max(abs(pt-np.linalg.eigvalsh(hk)))),
            diagnostic_best_constant_shift_eV=shift,
            diagnostic_RMS_after_shift_eV=float(np.sqrt(np.mean((pred-ref-shift)**2))),
            gamma_reference_eV=etrain[0, :8].tolist(), gamma_model_eV=pt[0].tolist(),
            gamma_target_projector_diagonal=np.sum(abs(u[0, :8])**2, axis=1).tolist(),
            frozen_absolute_bounds_eV=bounds.tolist(),
            frozen_count_min_max=[int(counts.min()), int(counts.max())],
            lowest_band_frozen_points=int(np.count_nonzero((etrain[:, 0]>=bounds[0]) & (etrain[:, 0]<=bounds[1])))))
        arrays[f'prediction_holdout_{seed}'] = pred
        arrays[f'prediction_training_{seed}'] = pt
    conventions = {}
    for m, data in reg['materials'].items():
        pp = Path(data['inputs'])
        a, b = np.loadtxt(pp/'lat.dat'), np.loadtxt(pp/'rlat.dat')
        conventions[m] = dict(lattice_columns_A=a.tolist(), reciprocal_columns_invA=b.tolist(),
            duality_max_error=float(np.max(abs(a.T@b-2*np.pi*np.eye(3)))),
            fermi_eV=json.loads((pp/'info.json').read_text())['fermi_level'])
    assert max(c['reference_max_difference_eV'] for c in checks) < 1e-8
    assert max(c['cache_max_difference_eV'] for c in checks) < 1e-8
    assert before == {str(p): sha(p) for p in tracked}
    np.savez_compressed(out/'spectra.npz', **arrays)
    result = dict(material='hBN', independent_holdout_checks=checks, rows=rows,
        coordinate_conventions=conventions,
        energy_convention='Absolute H eigenvalues in eV; no energy alignment. Ef only defines masks; different materials need not share numerical Ef.',
        conclusion='Error is already present in the saved training subspace, not introduced by holdout scoring or Fourier interpolation. Lowest band is outside the A frozen window.',
        training_VBM_CBM_eV=[float(etrain[:, 3].max()), float(etrain[:, 4].min())],
        historical_files_unchanged=True, hashes=before,
        diagnostic_script_sha256=sha(__file__), spectra_sha256=sha(out/'spectra.npz'),
        other_materials_reevaluated=False, endpoints_retrained=False)
    (out/'results.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(dict(checks=checks, rows=rows), indent=2))


if __name__ == '__main__':
    main()
