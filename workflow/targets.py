"""Resolve all target specifications on training data into one fixed band interval."""
import re
import numpy as np

# Atomic numbers keep configuration independent of optional chemistry libraries.
SYMBOLS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe '
           'Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn '
           'Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W '
           'Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn').split()


def orbital_indices(spec, elements, types):
    """Select complete first-radial shells; an optional suffix selects another radial."""
    requested = set()
    for token in spec.split(','):
        match = re.fullmatch(r'\s*([A-Z][a-z]?):([spdf])([1-9][0-9]*)?\s*', token)
        if not match or match[1] not in SYMBOLS:
            raise ValueError(f'Invalid orbital target: {token}')
        requested.add((SYMBOLS.index(match[1])+1, 'spdf'.index(match[2]), int(match[3] or 1)))
    found = set(); indices = []; start = 0
    for z, shells in zip(elements, types):
        radial = {}
        for angular in shells:
            radial[angular] = radial.get(angular, 0)+1
            key = (int(z), angular, radial[angular])
            if key in requested:
                found.add(key)
                indices.extend(range(start, start+2*angular+1))
            start += 2*angular+1
    if found != requested:
        raise ValueError('Requested orbital shell absent from AO basis')
    return indices


def resolve_target(config, energies, weights, elements, types, ef):
    """Orbital targets maximize mean Lowdin weight in a contiguous N-band block."""
    target = config.get('target')
    if target is None:
        target = dict(offset=config.get('target_offset'), count=config.get('target_count'))
    elif 'target_offset' in config or 'target_count' in config:
        raise ValueError('Use target or legacy target_offset/count, not both')
    mode = set(target)
    if mode == {'offset', 'count'}:
        offset, count = target['offset'], target['count']
    elif mode == {'orbitals'}:
        ids = orbital_indices(target['orbitals'], elements, types)
        count = len(ids)
        scores = weights[ids].sum(axis=0)
        offset = int(np.argmax(np.convolve(scores, np.ones(count), mode='valid')))
    elif mode <= {'energy', 'reference'} and 'energy' in mode:
        bounds = np.asarray(target['energy'], dtype=float)
        reference = target.get('reference', 'fermi')
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError('Target energy needs two finite increasing bounds')
        if reference not in ('fermi', 'absolute'):
            raise ValueError('Energy reference must be fermi or absolute')
        bounds = bounds + (ef if reference == 'fermi' else 0.)
        selected = np.flatnonzero(((energies >= bounds[0]) & (energies <= bounds[1])).any(axis=0))
        if not selected.size or np.any(np.diff(selected) != 1):
            raise ValueError('Energy target must resolve to a nonempty contiguous band interval')
        offset, count = int(selected[0]), len(selected)
    else:
        raise ValueError('Target requires offset/count, orbitals, or energy')
    if type(offset) is not int or type(count) is not int or offset < 0 or count <= 0:
        raise ValueError('Target offset>=0 and count>0 must be integers')
    if offset+count > energies.shape[1]:
        raise ValueError('Target exceeds AO bands')
    return offset, count
