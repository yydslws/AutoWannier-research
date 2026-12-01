"""Prepare candidates from AO inputs and explicitly fixed target-band metadata."""
import itertools
import math
import numpy as np
import scipy.linalg as la
from pathlib import Path
from tools.evaluation import AO, normalize_mesh
from .selection import candidates, EXTRAS_FINAL, EXTRAS_SOC
from .targets import resolve_target, orbital_indices, minimal_valence_orbitals
from .configuration import preset, extract_subspace_opt

TRAIN = np.array([[i/16,j/16,0.] for i in range(16) for j in range(16)])
DK_FINE_3D = 0.16
DK_COARSE_3D = 0.24
MAX_3D_KPTS = 2048


def mesh_grid(mesh):
    nx, ny, nz = normalize_mesh(mesh)
    return np.array(list(itertools.product(np.arange(nx)/nx, np.arange(ny)/ny, np.arange(nz)/nz)), dtype=float)


def _round_even_clip(val, lo=4, hi=24):
    n = int(math.ceil(val))
    n = max(lo, min(hi, n))
    if n % 2 != 0:
        n = min(hi, n + 1)
    return n


def auto_dk_mesh(B, dk_target, periodic=(True, True, True), max_kpts=MAX_3D_KPTS):
    """Even-rounded reciprocal-spacing mesh with isotropic rescaling under max_kpts."""
    B = np.asarray(B, dtype=float)
    b_lens = [float(np.linalg.norm(B[:, d])) for d in range(3)]
    dk = float(dk_target)
    for _ in range(16):
        mesh = [_round_even_clip(b_lens[d] / dk) if periodic[d] else 1 for d in range(3)]
        prod = mesh[0] * mesh[1] * mesh[2]
        if prod <= max_kpts:
            return mesh
        active = sum(1 for p in periodic if p)
        dk *= (prod / max_kpts) ** (1.0 / max(1, active)) * 1.02
    return mesh


def resolve_meshes(config, ao, mesh_policy=None):
    """Resolve (fine_mesh, coarse_mesh, effective_policy) for final selection."""
    explicit_fine = config.get('kmesh')
    explicit_coarse = config.get('coarse_kmesh')
    periodic = tuple(config.get('periodic', (True, True, True)))
    if explicit_fine is not None:
        fine = list(normalize_mesh(explicit_fine))
        eff_policy = mesh_policy or config.get('mesh_policy') or ('auto_dk' if fine[2] > 1 else 'fixed24')
    else:
        eff_policy = mesh_policy or config.get('mesh_policy') or 'fixed24'
        if eff_policy not in ('fixed24', 'auto_dk'):
            raise ValueError(f'Unknown mesh_policy: {eff_policy}')
        if eff_policy == 'fixed24':
            fine = [24, 24, 1]
        else:
            fine = auto_dk_mesh(ao.B, DK_FINE_3D, periodic=periodic)
    if explicit_coarse is not None:
        coarse = list(normalize_mesh(explicit_coarse))
    elif fine == [24, 24, 1]:
        coarse = [16, 16, 1]
    else:
        coarse = [max(4, 2 * int(round(fine[d] / 3))) if fine[d] > 1 else 1 for d in range(3)]
    return fine, coarse, eff_policy


def training(ao, mesh=None):
    """Solve only the fixed training mesh and average Lowdin AO weights."""
    grid = TRAIN if (mesh is None or tuple(normalize_mesh(mesh)) == (16, 16, 1)) else mesh_grid(mesh)
    energies = []
    weight = np.zeros((len(ao.h[0]),len(ao.h[0])))
    for k in grid:
        phase = np.exp(2j*np.pi*ao.r@k)
        h,s = [np.einsum('r,rij->ij',phase,a) for a in (ao.h,ao.s)]
        if np.max(abs(h-h.conj().T)) >= 1e-6 or np.max(abs(s-s.conj().T)) >= 1e-7:
            raise ValueError('Non-Hermitian AO inputs')
        h,s = (h+h.conj().T)/2,(s+s.conj().T)/2
        sv,su = la.eigh(s)
        if sv.min() <= 0:
            raise ValueError('Nonpositive AO overlap')
        e,c = la.eigh(h,s)
        energies.append(e)
        weight += abs((su*np.sqrt(sv))@su.conj().T@c)**2/len(grid)
    return np.array(energies),weight


def column_pool(ao, pre, weights, offset):
    """Remove full radial shells whose majority weight belongs to excluded bands (spin-paired when spinful)."""
    shells = {}; start = 1
    for z, types in zip(np.loadtxt(Path(pre)/'element.dat',dtype=int,ndmin=1),ao.types):
        n_sp = sum(2*l+1 for l in types)
        radial = {}; loc = 0
        for l in types:
            radial[l] = radial.get(l,0)+1
            deg = 2*l+1
            if ao.spinful:
                shells.setdefault((int(z),l,radial[l]),[]).extend(range(start+loc, start+loc+deg))
                shells.setdefault((int(z),l,radial[l]),[]).extend(range(start+n_sp+loc, start+n_sp+loc+deg))
            else:
                shells.setdefault((int(z),l,radial[l]),[]).extend(range(start+loc, start+loc+deg))
            loc += deg
        start += n_sp * (2 if ao.spinful else 1)
    removed = set()
    for ids in shells.values():
        w = weights[np.array(ids)-1].sum(axis=0)
        if w[:offset].sum()/w.sum() > .5:
            removed.update(ids)
    return sorted(set(range(1,start))-removed)


def prepare_training(config, pre, capacity_policy='legacy', *, mesh_policy=None,
                     screen_seconds=None, screen_iterations=None):
    """Resolve targets and capacity decisions using training data only."""
    if capacity_policy not in ('legacy', 'auto', 'scan', 'none', 'final'):
        raise ValueError('Unknown capacity policy')
    ao = AO(pre)
    spinful = bool(ao.spinful)
    soc_mode = config.get('soc_scdm_mode', 'paired_qr')
    soc_tol = float(config.get('soc_degeneracy_tol_eV', 0.005))
    sub_opts = extract_subspace_opt(config)
    if capacity_policy == 'final':
        fine_mesh, coarse_mesh, eff_mesh_policy = resolve_meshes(config, ao, mesh_policy=mesh_policy)
        en, weight = training(ao, fine_mesh)
    else:
        fine_mesh, coarse_mesh, eff_mesh_policy = [16, 16, 1], None, 'legacy16'
        en, weight = training(ao)
    elements = np.loadtxt(Path(pre)/'element.dat', dtype=int, ndmin=1)
    o,n = resolve_target(config, en, weight, elements, ao.types, float(ao.ef), spinful=spinful)
    if spinful and n % 2 != 0:
        raise ValueError(f'Non-magnetic SOC target_count must be even, got {n}')
    L,U = float(en[:,o:o+n].min()),float(en[:,o:o+n].max())
    ef = float(ao.ef); W = U-L; full = list(range(1,en.shape[1]+1))
    has_lower_gap = not o or en[:,o].min()-en[:,o-1].max() > 1e-6
    raw_target = config.get('target')
    auto_target = (raw_target is None and 'target_offset' not in config and 'target_count' not in config) or (isinstance(raw_target, dict) and set(raw_target) == {'auto'})
    auto_spec = minimal_valence_orbitals(elements, ao.types, energies=en, weights=weight, ef=ef, spinful=spinful) if auto_target else None
    projected_target = auto_target or bool(set(raw_target or {}) & {'orbitals', 'energy'})
    if not has_lower_gap and not projected_target:
        raise ValueError('No global semicore/target gap')
    a = preset(config, 'reference') or dict(num_wann=n, target_orbitals=full, scdm_column_pool=full,
        scdm_entanglement='erfc', scdm_basis='lowdin', scdm_anchor='optimal',
        scdm_mu=U, scdm_sigma=.1*W, overlap_mode='midpoint')
    pool = column_pool(ao,pre,weight,o)
    b = preset(config, 'expanded') or dict(a,num_wann=n+(12 if spinful else 6), target_orbitals=pool,scdm_column_pool=pool,
                               scdm_mu=U+.05*W,scdm_sigma=.2*W)
    # Projection/energy targets may cut through valence bands. Capacity and
    # freezing must both use the chosen input manifold, including near its edge.
    if capacity_policy == 'final':
        s_sec = float(screen_seconds if screen_seconds is not None else config.get('screen_mlwf_seconds', 1800.))
        s_iter = int(screen_iterations if screen_iterations is not None else config.get('screen_mlwf_iterations', 10000000))
        cs = candidates(a, b, en, L, U, ef, n, o, clip_to_manifold=projected_target and o>0,
                        kmesh=fine_mesh, extras=EXTRAS_SOC if spinful else EXTRAS_FINAL,
                        mlwf_seconds=s_sec, mlwf_iterations=s_iter,
                        spinful=spinful, soc_scdm_mode=soc_mode, soc_degeneracy_tol_eV=soc_tol,
                        subspace_opt=sub_opts)
    else:
        cs = candidates(a,b,en,L,U,ef,n,o,clip_to_manifold=projected_target and o>0,
                        extras=EXTRAS_SOC if spinful else None,
                        spinful=spinful, soc_scdm_mode=soc_mode, soc_degeneracy_tol_eV=soc_tol,
                        subspace_opt=sub_opts)
    info = dict(L=L,U=U,fermi_level=ef,target_offset=o,target_count=n,spinful=spinful)
    if auto_spec is not None:
        info['auto_target_orbitals'] = auto_spec
    if sub_opts:
        info['subspace_opt'] = sub_opts
    if capacity_policy == 'final':
        info.update(fine_mesh=fine_mesh, coarse_mesh=coarse_mesh, mesh_policy=eff_mesh_policy)
    if capacity_policy != 'legacy':
        gap = isolation_gap(en, o, n)
        rule_mode = 'auto' if capacity_policy == 'final' else capacity_policy
        decision = capacity_decision(gap, rule_mode)
        if capacity_policy == 'final':
            decision['requested_policy'] = 'final'
        info['capacity_rule'] = dict(
            definition='min over training k of the direct gap between the target bands and the nearest outside band',
            training_mesh=list(fine_mesh),training_points=int(len(en)),threshold_eV=GAP_THRESHOLD_EV,
            isolation_gap_eV=None if np.isinf(gap) else gap,
            gap_below_eV=_side_gap(en, o-1, o), gap_above_eV=_side_gap(en, o+n-1, o+n),**decision)
        # Fixed mu0/sigma grid only; no historical A/B or second-mu candidates.
        cs = [c for c in cs if c['id'].startswith('grid-') and c['id'].endswith('-mu0')]
        if decision['effective_policy'] == 'none':
            cs = cs[:1]
    return cs, ao, info


GAP_THRESHOLD_EV = 0.3


def _side_gap(energies, below, above):
    """Smallest direct gap between two band columns on the training mesh (None if one is absent)."""
    if below < 0 or above >= energies.shape[1]:
        return None
    return float(np.min(energies[:, above] - energies[:, below]))


def isolation_gap(energies, offset, count):
    """Smallest direct gap (eV) between the target bands and any outside band; inf if none exist."""
    gaps = [g for g in (_side_gap(energies, offset-1, offset), _side_gap(energies, offset+count-1, offset+count)) if g is not None]
    return min(gaps) if gaps else float('inf')


def capacity_decision(gap, policy='auto'):
    """Isolated targets (gap >= 0.3 eV at every training k) are spanned exactly by N orbitals; entangled ones scan."""
    if np.isnan(gap) or gap < -1e-9:
        raise ValueError('Invalid isolation gap')
    if policy not in ('auto','scan','none'):
        raise ValueError('Capacity rule policy must be auto, scan or none')
    predicted = 'scan' if gap < GAP_THRESHOLD_EV else 'none'
    return dict(requested_policy=policy,predicted_policy=predicted,
                effective_policy=predicted if policy=='auto' else policy)



def check_offgrid_points(points, meshes, tol=1e-9):
    """Reject development k-points coinciding with any point on the given training meshes (mod 1)."""
    q = np.asarray(points, dtype=float)
    for mesh in meshes:
        m = np.asarray(normalize_mesh(mesh), dtype=float)
        dist = np.max(np.abs(((q * m + 0.5) % 1.0) - 0.5), axis=1)
        bad = np.where(dist <= tol)[0]
        if bad.size > 0:
            raise ValueError(
                f'3D development k-points overlap training mesh {list(normalize_mesh(mesh))} '
                f'at {int(bad.size)} point(s) (first index {int(bad[0])})'
            )


def prepare(config, pre, points, capacity_policy='legacy', *, mesh_policy=None,
            screen_seconds=None, screen_iterations=None):
    """Freeze the training-only rule before preparing development references."""
    if capacity_policy == 'final':
        cs,ao,info = prepare_training(config,pre,capacity_policy,mesh_policy=mesh_policy,
                                      screen_seconds=screen_seconds,screen_iterations=screen_iterations)
    else:
        cs,ao,info = prepare_training(config,pre,capacity_policy)
    q = np.asarray(points, dtype=float)
    fine_mesh = info.get('fine_mesh', [16, 16, 1])
    if fine_mesh[2] == 1:
        if q.shape != (224,3) or not np.isfinite(q).all() or np.any(q[:,2] != 0):
            raise ValueError('Development coordinates must be 224 finite 2D points')
    else:
        if q.ndim != 2 or q.shape[1] != 3 or len(q) < 1 or not np.isfinite(q).all():
            raise ValueError('Development coordinates must be finite 3D points with shape (N, 3)')
        check_meshes = [fine_mesh]
        coarse_mesh = info.get('coarse_mesh') or config.get('coarse_kmesh')
        if coarse_mesh is not None:
            check_meshes.append(list(normalize_mesh(coarse_mesh)))
        check_offgrid_points(q, check_meshes)
        info['development_offgrid_checked'] = True
        info['development_offgrid_meshes'] = [list(normalize_mesh(m)) for m in check_meshes]
    o,n=info['target_offset'],info['target_count']
    return cs,q,ao.bands(q)[:,o:o+n],info
