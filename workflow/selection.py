"""The registered 14-candidate protocol, independent of experiment archives.

Only development coordinates enter this module. Confirmation starts are fresh;
Omega is compared within one configuration, never across Wannier dimensions.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
from .configuration import active_config

SEARCH_SEED = 2026111921
SEEDS = [2026112211, 2026112212, 2026112213, 2026112314]
EXTRAS = (0, 1, 2, 4, 6, 9)
EXTRAS_FINAL = (0, 1, 2, 4, 6)
EXTRAS_SOC = (0, 2, 4, 8, 12)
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


# Development errors closer than this count as a tie; a strictly converged
# endpoint is then preferred over an unconverged one (e.g. ZrNCl: 1.0760 meV
# unconverged vs 1.0761 meV converged).
TIE_ABS_MEV = 1e-3
TIE_REL = 1e-3


def choose_error(rows, metric):
    """Choose finite endpoints by development error.

    Among endpoints within a tie tolerance of the best error, prefer strictly
    converged ones; remaining ties are broken by error, then input order.
    """
    eligible = [i for i, r in enumerate(rows) if valid(r) and r['development'][metric] is not None]
    if not eligible:
        return None
    err = lambda i: rows[i]['development'][metric]['RMS_meV']
    best = min(err(i) for i in eligible)
    tol = max(TIE_ABS_MEV, TIE_REL * best)
    tied = [i for i in eligible if err(i) <= best + tol]
    converged = [i for i in tied if rows[i].get('converged') is True]
    return min(converged or tied, key=lambda i: (err(i), i))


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


def degeneracy_groups(e, tol=0.005):
    groups = []
    for i, val in enumerate(e):
        if i == 0 or (val - e[i - 1]) >= tol:
            groups.append([i])
        else:
            groups[-1].append(i)
    return groups


def frozen_indices_soc(e, lower, upper_abs, tol=0.005):
    """Multiplet-safe even frozen band indices for non-magnetic SOC (matches Julia exactly)."""
    in_win = [i for i, v in enumerate(e) if lower <= v <= upper_abs]
    in_set = set(in_win)
    groups = degeneracy_groups(e, tol=tol)
    kept_groups = []
    for g in groups:
        # Never cut a near-degenerate multiplet at the upper boundary
        if all(i in in_set for i in g):
            kept_groups.append(g)
    kept = [i for g in kept_groups for i in g]
    # Enforce strictly even frozen count by releasing the highest group(s) if odd
    while len(kept) % 2 != 0 and kept_groups:
        kept_groups.pop()
        kept = [i for g in kept_groups for i in g]
    return kept


def capacity(energies, lower, ef, nw, *, spinful=False, degeneracy_tol=0.005):
    """Keep the registered Ef+3.6, -0.2 eV schedule and closed boundaries."""
    for step in range(2000):
        upper = 3.6 - .2 * step
        if ef + upper <= lower:
            return None, step, 'No nonempty capacity-feasible frozen window'
        if spinful:
            mx = max(len(frozen_indices_soc(row, lower, ef + upper, tol=degeneracy_tol)) for row in energies)
        else:
            mx = int(((energies >= lower) & (energies <= ef + upper)).sum(axis=1).max())
        if mx <= nw:
            return upper, step, None
    return None, 2000, 'Capacity iteration bound'


def candidates(a, b, energies, lower, upper, ef, count, offset, *, clip_to_manifold=False,
               kmesh=None, extras=None, mlwf_seconds=600., mlwf_iterations=10000000,
               spinful=False, soc_scdm_mode='paired_qr', soc_degeneracy_tol_eV=0.005,
               subspace_opt=None):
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
    u, steps, error = capacity(frozen_energies, lower-.1, ef, b['num_wann'], spinful=spinful, degeneracy_tol=soc_degeneracy_tol_eV)
    b['scdm_frozen_bounds'] = [lower-.1-ef, u if u is not None else 3.6]
    result = [dict(id='new-A', config=a, error=None), dict(id='B', config=b, error=error, capacity_steps=steps)]
    for extra in extra_list:
        nw = count + extra
        sigma = .2 * width
        e_nw_max = float(energies[:, offset + nw - 1].max()) if (extra > 0 and offset + nw <= energies.shape[1]) else None
        for mi, mu in enumerate((upper-.1*width, upper+.05*width)):
            eff_mu = max(mu, e_nw_max - 3.5 * sigma) if e_nw_max is not None else mu
            u, steps, error = capacity(frozen_energies, lower-.1, ef, nw, spinful=spinful, degeneracy_tol=soc_degeneracy_tol_eV)
            cfg = dict(b, num_wann=nw, scdm_mu=eff_mu, scdm_sigma=sigma,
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
        if spinful:
            cfg['soc_scdm_mode'] = soc_scdm_mode
            cfg['soc_degeneracy_tol_eV'] = float(soc_degeneracy_tol_eV)
        if subspace_opt:
            for sk, sv in subspace_opt.items():
                cfg.setdefault(sk, copy.deepcopy(sv))
        c['config_sha256'] = digest(cfg)
    return result
