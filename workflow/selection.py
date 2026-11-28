"""The registered 14-candidate protocol, independent of experiment archives.

Only development coordinates enter this module. Confirmation starts are fresh;
Omega is compared within one configuration, never across Wannier dimensions.
"""
import hashlib
import json
import math
from pathlib import Path
from .configuration import active_config

SEARCH_SEED = 2026111921
SEEDS = [2026112211, 2026112212, 2026112213, 2026112314]
EXTRAS = (0, 1, 2, 4, 6, 9)
EXTRAS_FINAL = (0, 1, 2, 4, 6)
METRICS = ('all_target', 'Ef_pm2')


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def valid(row):
    return not row.get('failed', True) and math.isfinite(row.get('Omega', float('nan')))


def choose_error(rows, metric):
    """Choose finite endpoints by development error, breaking ties by input order."""
    eligible = [i for i, r in enumerate(rows) if valid(r) and r['development'][metric] is not None]
    return min(eligible, key=lambda i: (rows[i]['development'][metric]['RMS_meV'], i)) if eligible else None


def choose_omega(rows):
    """Compare Omega only among fresh starts of the same configuration."""
    eligible = [i for i, r in enumerate(rows) if valid(r)]
    return min(eligible, key=lambda i: (rows[i]['Omega'], i)) if eligible else None


def metrics(reference, predicted, ef):
    """Score a fixed target; the physical reference alone defines the Ef mask."""
    import numpy as np
    if reference.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError('Invalid prediction')
    delta = 1000 * (predicted - reference)
    near = abs(reference - ef) <= 2
    def stat(x):
        return None if not x.size else dict(RMS_meV=float(np.sqrt(np.mean(x*x))), max_meV=float(np.max(abs(x))))
    return dict(all_target=stat(delta), Ef_pm2=stat(delta[near]), outside_Ef_pm2=stat(delta[~near]))


def capacity(energies, lower, ef, nw):
    """Keep the registered Ef+3.6, -0.2 eV schedule and closed boundaries."""
    for step in range(2000):
        upper = 3.6 - .2 * step
        if ef + upper <= lower:
            return None, step, 'No nonempty capacity-feasible frozen window'
        if ((energies >= lower) & (energies <= ef + upper)).sum(axis=1).max() <= nw:
            return upper, step, None
    return None, 2000, 'Capacity iteration bound'


def candidates(a, b, energies, lower, upper, ef, count, offset, *, clip_to_manifold=False,
               kmesh=None, extras=None, mlwf_seconds=600., mlwf_iterations=10000000):
    """A/B retain explicit historical pools/weights; grid always uses fixed N."""
    width = upper - lower
    if width <= 0:
        raise ValueError('Target bandwidth must be positive')
    mesh = [16,16,1] if kmesh is None else [int(x) for x in kmesh]
    extra_list = EXTRAS if extras is None else tuple(extras)
    frozen_energies = energies[:,offset:] if clip_to_manifold else energies
    a, b = active_config(a), active_config(b)
    for cfg in (a, b):
        cfg.pop('mlwf_initial_global_seed', None)
        cfg.update(calc_job='scdm_entanglement', methods={'scdm_entanglement': True},
                   kmesh=mesh, use_MLWF=True, mlwf_backend='native', spread_form='log',
                   mlwf_seconds=float(mlwf_seconds), mlwf_iterations=int(mlwf_iterations), mlwf_g_tol=1e-6,
                   mlwf_f_tol=0., scdm_frozen=True,
                   scdm_frozen_gauge='legacy', scdm_frozen_prefix=0,
                   scdm_frozen_allow_rank_deficient_alignment=True,
                   common_target_offset=offset, common_target_count=count,
                   scdm_exclude_bands=offset, fermi_level=ef)
    a['scdm_frozen_bounds'] = [lower-.1-ef, 2.]
    u, steps, error = capacity(frozen_energies, lower-.1, ef, b['num_wann'])
    b['scdm_frozen_bounds'] = [lower-.1-ef, u if u is not None else 3.6]
    result = [dict(id='new-A', config=a, error=None), dict(id='B', config=b, error=error, capacity_steps=steps)]
    for extra in extra_list:
        for mi, mu in enumerate((upper-.1*width, upper+.05*width)):
            u, steps, error = capacity(frozen_energies, lower-.1, ef, count+extra)
            cfg = dict(b, num_wann=count+extra, scdm_mu=mu, scdm_sigma=.2*width,
                       scdm_frozen_bounds=[lower-.1-ef, u if u is not None else 3.6])
            result.append(dict(id=f'grid-extra{extra}-mu{mi}', config=cfg, error=error, capacity_steps=steps))
    for c in result:
        cfg = c['config']
        if len(cfg['scdm_column_pool']) < cfg['num_wann']:
            c['error'] = 'Column pool smaller than num_wann'
        if cfg['num_wann'] > energies.shape[1]-offset:
            c['error'] = 'Wannier dimension exceeds input manifold'
        if clip_to_manifold:
            cfg['scdm_frozen_clip_to_manifold'] = True
        c['config_sha256'] = digest(cfg)
    return result
