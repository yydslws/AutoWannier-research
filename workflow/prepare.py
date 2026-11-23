"""Prepare candidates from AO inputs and explicitly fixed target-band metadata."""
import numpy as np
import scipy.linalg as la
from pathlib import Path
from tools.evaluation import AO
from .selection import candidates, digest
from .targets import resolve_target
from .configuration import preset

TRAIN = np.array([[i/16,j/16,0.] for i in range(16) for j in range(16)])


def training(ao):
    """Solve only the fixed training mesh and average Lowdin AO weights."""
    energies = []
    weight = np.zeros((len(ao.h[0]),len(ao.h[0])))
    for k in TRAIN:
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
        weight += abs((su*np.sqrt(sv))@su.conj().T@c)**2/len(TRAIN)
    return np.array(energies),weight


def column_pool(ao, pre, weights, offset):
    """Remove full radial shells whose majority weight belongs to excluded bands."""
    shells = {}; index = 1
    for z, types in zip(np.loadtxt(Path(pre)/'element.dat',dtype=int,ndmin=1),ao.types):
        radial = {}
        for l in types:
            radial[l] = radial.get(l,0)+1
            shells.setdefault((int(z),l,radial[l]),[]).extend(range(index,index+2*l+1))
            index += 2*l+1
    removed = set()
    for ids in shells.values():
        w = weights[np.array(ids)-1].sum(axis=0)
        if w[:offset].sum()/w.sum() > .5:
            removed.update(ids)
    return sorted(set(range(1,index))-removed)


def prepare(config, pre, points):
    """Fix targets on training data before computing any development errors."""
    ao = AO(pre)
    if ao.spinful:
        raise ValueError('Final selection currently supports non-SOC inputs only')
    en,weight = training(ao)
    elements = np.loadtxt(Path(pre)/'element.dat', dtype=int, ndmin=1)
    o,n = resolve_target(config, en, weight, elements, ao.types, float(ao.ef))
    L,U = float(en[:,o:o+n].min()),float(en[:,o:o+n].max())
    ef = float(ao.ef); W = U-L; full = list(range(1,en.shape[1]+1))
    has_lower_gap = not o or en[:,o].min()-en[:,o-1].max() > 1e-6
    projected_target = bool(set(config.get('target', {})) & {'orbitals', 'energy'})
    if not has_lower_gap and not projected_target:
        raise ValueError('No global semicore/target gap')
    a = preset(config, 'reference') or dict(num_wann=n, target_orbitals=full, scdm_column_pool=full,
        scdm_entanglement='erfc', scdm_basis='lowdin', scdm_anchor='optimal',
        scdm_mu=U, scdm_sigma=.1*W, overlap_mode='midpoint')
    pool = column_pool(ao,pre,weight,o)
    b = preset(config, 'expanded') or dict(a,num_wann=n+6, target_orbitals=pool,scdm_column_pool=pool,
                               scdm_mu=U+.05*W,scdm_sigma=.2*W)
    q = np.asarray(points, dtype=float)
    if q.shape != (224,3) or not np.isfinite(q).all() or np.any(q[:,2] != 0):
        raise ValueError('Development coordinates must be 224 finite 2D points')
    cs = candidates(a,b,en,L,U,ef,n,o)
    if not has_lower_gap:
        # A target inside valence bands need not be a semicore boundary.
        # Keep the requested input manifold explicit instead of freezing omitted states.
        for candidate in cs:
            candidate['config']['scdm_frozen_clip_to_manifold'] = True
            candidate['config_sha256'] = digest(candidate['config'])
    return cs, q, ao.bands(q)[:,o:o+n], dict(L=L,U=U,fermi_level=ef,target_offset=o,target_count=n)
