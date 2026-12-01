"""Published automatic Wannierisation protocols run on our AO inputs, for scoring with our own standard.

vitale: Vitale et al., npj Comput. Mater. 6, 66 (2020). One Wannier function per projector; projectability p_nk
        on the projector set is fitted by erfc, mu = mu_fit - 3 sigma_fit, sigma = sigma_fit (their Eq. 23);
        SCDM columns selected at Gamma; no SMV disentanglement; MLWF on the fixed SCDM subspace.
pdwf:   Qiao, Pizzi & Marzari, npj Comput. Mater. 9, 208 (2023). Lowdin-orthonormalised PAO projectors;
        p < pmin discarded, p >= pmax frozen, plus energy-frozen states below E_F + 2 eV (metals) or
        CBM + 2 eV (insulators); SMV disentanglement (mixing 0.5), projection gauge, MLWF.
        Default (pmax, pmin) = (0.95, 0.01); if eta_2 > 10 meV, scan pmax 0.99 -> 0.80 (step 0.01) x pmin
        {0.01, 0.02} until eta_2 <= 10 meV, else keep the minimum-eta_2 run. eta_2 uses development points only.

Both use our training mesh (24x24 in 2D, the registered mesh in 3D), midpoint overlaps, the standard (non-log) spread and the same projectors that
define our target bands (num_wann = target count). Holdout points are never read here.
"""
import argparse, copy, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import scipy.linalg as la
from scipy.optimize import least_squares
from scipy.special import erfc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.evaluation import AO, Model
from workflow.selection import load, dump, metrics
from workflow.run import Server, CONSTRAINTS
from workflow.targets import minimal_valence_orbitals, orbital_indices

MESH = [24, 24, 1]


def grid(mesh):
    n1, n2, n3 = (int(x) for x in mesh)
    return np.array([[i / n1, j / n2, l / n3] for i in range(n1) for j in range(n2) for l in range(n3)])
PDWF_DEFAULT = (0.95, 0.01)
PDWF_GRID = [(round(0.99 - 0.01 * i, 2), pmin) for i in range(20) for pmin in (0.01, 0.02)]
ETA_THRESHOLD_MEV = 10.0
SIGMA_FD = 0.1


def fermi(e, mu):
    return 0.5 * (1.0 - np.tanh((e - mu) / (2 * SIGMA_FD)))


def eta2(ref, pred, e0):
    """Qiao et al. Eq. 6-7 with nu = 2 eV, sigma = 0.1 eV, on the given points (meV)."""
    mu = e0 + 2.0
    w = np.sqrt(fermi(ref, mu) * fermi(pred, mu)); d = 1000 * (pred - ref)
    return float(np.sqrt((w * d * d).sum() / w.sum())), float((w * np.abs(d)).max())


def energy_zero(full, ef):
    """VBM for gapped spectra (same band count below E_F at every k), otherwise E_F."""
    occ = (full <= ef).sum(axis=1)
    if np.all(occ == occ[0]) and occ[0] > 0:
        vbm = float(full[:, occ[0] - 1].max()); cbm = float(full[:, occ[0]].min())
        if cbm - vbm > 0.05:
            return vbm, cbm, 'insulator'
    return float(ef), None, 'metal'


def spectrum(ao, ids, mesh):
    """Energies and projectability on the training mesh, p = (SC)_I^dagger S_II^-1 (SC)_I."""
    energies, proj = [], []
    for k in grid(mesh):
        phase = np.exp(2j * np.pi * ao.r @ k)
        h, s = [np.einsum('r,rij->ij', phase, a) for a in (ao.h, ao.s)]
        h, s = (h + h.conj().T) / 2, (s + s.conj().T) / 2
        e, c = la.eigh(h, s)
        x = (s @ c)[ids]
        p = np.sum(x.conj() * la.solve(s[np.ix_(ids, ids)], x, assume_a='pos'), axis=0).real
        assert p.min() > -1e-8 and p.max() < 1 + 1e-8
        energies.append(e); proj.append(np.clip(p, 0, 1))
    return np.array(energies), np.array(proj)


def fit_erfc(e, p):
    """Unbinned least squares of p(e) = erfc((e - mu)/sigma)/2 with nine deterministic starts."""
    x, y = e.ravel(), p.ravel(); width = float(np.ptp(x))
    bounds = ([x.min() - width, np.log(width * 1e-7)], [x.max() + width, np.log(width * 10)])
    fits = []
    for q in (.25, .5, .75):
        for f in (.05, .2, .5):
            fits.append(least_squares(lambda v: .5 * erfc((x - v[0]) / np.exp(v[1])) - y,
                                      [np.quantile(x, q), np.log(width * f)], bounds=bounds,
                                      ftol=1e-11, xtol=1e-11, gtol=1e-9, max_nfev=2000))
    good = [r for r in fits if r.success and np.isfinite(r.fun).all()]
    if not good:
        raise ValueError('No converged erfc fit')
    r = min(good, key=lambda r: float(r.fun @ r.fun))
    return dict(mu_fit_eV=float(r.x[0]), sigma_fit_eV=float(np.exp(r.x[1])),
                RMSE=float(np.sqrt(np.mean(r.fun ** 2))), hit_bounds=bool(np.any(r.active_mask)))


def base_config(ao, offset, count, mesh):
    return dict(calc_job='scdm_entanglement', methods={'scdm_entanglement': True}, kmesh=list(mesh),
                overlap_mode='midpoint', init_gauge='single', num_wann=count, fermi_level=float(ao.ef),
                scdm_exclude_bands=offset, common_target_offset=offset, common_target_count=count,
                scdm_frozen=False, use_MLWF=True, mlwf_backend='native', spread_form='standard',
                mlwf_seconds=3600., mlwf_iterations=10000000, mlwf_g_tol=1e-6, mlwf_f_tol=0.,
                subspace_opt_mode='none')


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('material'); a.add_argument('--registry', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True); a.add_argument('--workers', type=int, default=6)
    a.add_argument('--methods', default='vitale,pdwf')
    v = a.parse_args()
    reg = load(v.registry)['materials'][v.material]
    pre = Path(reg['inputs']); offset, count = reg['target_offset'], reg['target_count']
    dest = v.output / v.material; dest.mkdir(parents=True, exist_ok=True)
    ao = AO(pre); elements = np.loadtxt(pre / 'element.dat', dtype=int, ndmin=1)
    spec = reg.get('projection_orbitals') or minimal_valence_orbitals(elements, ao.types)
    ids = orbital_indices(spec, elements, ao.types)
    if len(ids) != count:
        raise ValueError(f'{len(ids)} projectors for {count} target bands')
    dev = np.asarray(load(reg['dev_kpoints'])); full_dev = ao.bands(dev); ref = full_dev[:, offset:offset + count]
    e0, _, kind_dev = energy_zero(full_dev, ao.ef)
    mesh = [int(x) for x in reg.get('kmesh', MESH)]
    e, p = spectrum(ao, ids, mesh)
    vbm_t, cbm_t, kind = energy_zero(e, ao.ef)
    froz_max = (cbm_t if kind == 'insulator' else float(ao.ef)) + 2.0
    fit = fit_erfc(e[:, offset:], p[:, offset:])
    np.savez_compressed(dest / 'projectability.npz', energies_eV=e, projectability=p, projector_ids=ids)
    info = dict(material=v.material, kmesh=mesh, projectors=spec, projector_ids_0based=ids, num_wann=count,
                target_offset=offset, target_count=count, kind_training=kind, E_F=float(ao.ef),
                VBM_training=vbm_t, CBM_training=cbm_t, pdwf_froz_max_eV=froz_max,
                eta_energy_zero_dev=e0, erfc_fit=fit, vitale_mu=fit['mu_fit_eV'] - 3 * fit['sigma_fit_eV'],
                vitale_sigma=fit['sigma_fit_eV'])
    dump(dest / 'protocol.json', info)
    base = base_config(ao, offset, count, mesh)
    local = threading.local(); servers = []; lock = threading.Lock()

    def solve(name, cfg):
        folder = dest / name; folder.mkdir(parents=True, exist_ok=True); dump(folder / 'config.json', cfg)
        row = dict(id=name, failed=True, output=str(folder)); t = time.monotonic()
        try:
            if getattr(local, 'server', None) is None:
                local.server = Server(pre, dest / 'solver-config.json', os.environ['AW_JULIA'],
                                      dest / f'solver-{threading.get_ident()}.log')
                with lock:
                    servers.append(local.server)
            ans = local.server.invoke(cfg, folder / 'model')
            if not ans['success']:
                raise RuntimeError(ans['error'])
            r = ans['report']
            if not all(np.isfinite(r[c]) and 0 <= r[c] < 1e-8 for c in CONSTRAINTS):
                raise ValueError('Endpoint constraints failed')
            pred = Model(folder / 'model', mesh=mesh).bands(dev)[:, :count]
            x, xm = eta2(ref, pred, e0)
            st = r.get('convergence_stages') or {}
            row.update(failed=False, Omega=r['Omega'], Omega_I=r.get('Omega_I_final'), converged=r['MLWF_converged'],
                       gradient=r['MLWF_projected_gradient_inf'], stop=r['MLWF_stop_reason'],
                       smv=st.get('subspace_opt'), init=r.get('scdm'), development=metrics(ref, pred, ao.ef),
                       development_eta2_meV=x, development_eta2max_meV=xm)
        except Exception as ex:
            row['error'] = str(ex)
            s = getattr(local, 'server', None)
            if s and (isinstance(ex, TimeoutError) or s.p.poll() is not None):
                s.close(); local.server = None
        row['seconds'] = time.monotonic() - t
        dump(dest / name / 'receipt.json', row)
        print(v.material, name, row.get('development_eta2_meV', row.get('error')), flush=True)
        return row

    methods = v.methods.split(',')
    vit = dict(base, scdm_entanglement='erfc', scdm_basis='lowdin', scdm_anchor='gamma',
               scdm_mu=info['vitale_mu'], scdm_sigma=info['vitale_sigma'])
    dump(dest / 'solver-config.json', vit)
    result = dict(protocol=info, methods={})
    try:
        if 'vitale' in methods:
            row = solve('vitale', vit)
            result['methods']['vitale'] = dict(selected=None if row['failed'] else 'vitale', runs=[row])
        if 'pdwf' in methods:
            def pd(pmax, pmin):
                return dict(base, init_method='pdwf', pdwf_projector_ids=[i + 1 for i in ids], pdwf_pmax=pmax,
                            pdwf_pmin=pmin, pdwf_froz_max_eV=froz_max, subspace_opt_mode='damped_smv',
                            subspace_opt_lambda=0., subspace_opt_prox=0., subspace_opt_alpha=0.5,
                            subspace_opt_iters=4000, subspace_opt_seconds=1800.)
            runs = [solve('pdwf-%.2f-%.2f' % PDWF_DEFAULT, pd(*PDWF_DEFAULT))]
            ok = lambda r: not r['failed'] and r['development_eta2_meV'] <= ETA_THRESHOLD_MEV
            if not ok(runs[0]):
                grid = [g for g in PDWF_GRID if g != PDWF_DEFAULT]
                with ThreadPoolExecutor(max_workers=v.workers) as pool:
                    for i in range(0, len(grid), v.workers):
                        batch = grid[i:i + v.workers]
                        rows = list(pool.map(lambda g: solve('pdwf-%.2f-%.2f' % g, pd(*g)), batch))
                        runs += rows
                        if any(ok(r) for r in rows):
                            break
            good = [r for r in runs if not r['failed']]
            first = next((r for r in runs if ok(r)), None)
            pick = first or (min(good, key=lambda r: r['development_eta2_meV']) if good else None)
            result['methods']['pdwf'] = dict(selected=None if pick is None else pick['id'],
                                             threshold_met=first is not None, runs=runs)
        dump(dest / 'result.json', result)
    finally:
        for s in servers:
            if not s.log.closed:
                s.close()


if __name__ == '__main__':
    main()
