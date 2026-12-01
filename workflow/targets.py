"""Resolve all target specifications on training data into one fixed band interval."""
import re
import numpy as np

# Atomic numbers keep configuration independent of optional chemistry libraries.
SYMBOLS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe '
           'Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn '
           'Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W '
           'Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn').split()

_S_BLOCK = {1, 2, 3, 4, 11, 12, 19, 20, 37, 38, 55, 56}
_P_BLOCK = {5, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18,
            31, 32, 33, 34, 35, 36, 49, 50, 51, 52, 53, 54,
            81, 82, 83, 84, 85, 86}
_D_BLOCK = set(range(21, 31)) | set(range(39, 49)) | {57} | set(range(72, 81))
_F_BLOCK = set(range(58, 72))


def minimal_valence_shells(z):
    """Return minimal valence angular-momentum labels for atomic number z."""
    z = int(z)
    if z in _S_BLOCK:
        return ('s',)
    if z in _P_BLOCK:
        return ('s', 'p')
    if z in _D_BLOCK:
        return ('d',)
    if z in _F_BLOCK:
        return ('d', 'f')
    raise ValueError(f'Unsupported atomic number for auto minimal valence basis: {z}')


SEMICORE_DEPTH_EV = 15.0
SEMICORE_WEIGHT_THRESHOLD = 0.50


def _shell_deep_fractions(elements, types, energies, weights, ef, *, spinful=False):
    """Fraction of each (Z, l, radial) shell Lowdin weight lying below ef - SEMICORE_DEPTH_EV."""
    emean = np.asarray(energies, dtype=float).mean(axis=0) - float(ef)
    deep_mask = emean < -SEMICORE_DEPTH_EV
    shells = {}
    start = 0
    for z, atom_types in zip(elements, types):
        zi = int(z)
        n_sp = sum(2 * int(l) + 1 for l in atom_types)
        radial = {}
        loc = 0
        for l in atom_types:
            li = int(l)
            radial[li] = radial.get(li, 0) + 1
            deg = 2 * li + 1
            key = (zi, li, radial[li])
            ids = shells.setdefault(key, [])
            ids.extend(range(start + loc, start + loc + deg))
            if spinful:
                ids.extend(range(start + n_sp + loc, start + n_sp + loc + deg))
            loc += deg
        start += n_sp * (2 if spinful else 1)
    fracs = {}
    for key, ids in shells.items():
        ws = weights[ids].sum(axis=0)
        tot = float(ws.sum())
        fracs[key] = float(ws[deep_mask].sum() / tot) if tot > 0 else 0.0
    return fracs


def _fmt_shell(sym, lbl, radial):
    return f'{sym}:{lbl}' if radial == 1 else f'{sym}:{lbl}{radial}'


def minimal_valence_orbitals(elements, types, *, energies=None, weights=None, ef=None, spinful=False):
    """Derive a canonical comma-separated orbital spec from minimal valence shells present in AO basis.
    When training-mesh (energies, weights, ef) are supplied:
      - Exclude semicore s1 shells (deep weight >= 0.50 below E_F - 15 eV) on alkali/alkaline-earth
        elements, falling back to the first non-semicore s radial only if no other element contributes.
      - For pure d-block metals/intermetallics, include each element's first non-semicore valence s
        shell alongside its first non-semicore d shell (capturing s-d hybridization, e.g. W:s,W:d).
    """
    seen_el = []
    present = {}
    radials = {}
    for z, shells in zip(elements, types):
        zi = int(z)
        if zi not in present:
            seen_el.append(zi)
            present[zi] = set()
            radials[zi] = {}
        counts = {}
        for l in shells:
            li = int(l)
            present[zi].add(li)
            counts[li] = counts.get(li, 0) + 1
        for li, cnt in counts.items():
            radials[zi][li] = max(radials[zi].get(li, 0), cnt)
    if energies is None or weights is None or ef is None:
        tokens = []
        for zi in seen_el:
            if not 1 <= zi <= len(SYMBOLS):
                raise ValueError(f'Unsupported atomic number: {zi}')
            sym = SYMBOLS[zi - 1]
            avail = present[zi]
            chosen = [lbl for lbl in minimal_valence_shells(zi) if 'spdf'.index(lbl) in avail]
            if not chosen:
                raise ValueError(f'No minimal valence shell available in AO basis for {sym}')
            for lbl in chosen:
                tokens.append(f'{sym}:{lbl}')
        return ','.join(tokens)

    deep = _shell_deep_fractions(elements, types, energies, weights, ef, spinful=spinful)
    all_d = bool(seen_el) and all(zi in _D_BLOCK for zi in seen_el)

    def first_non_semicore(zi, li):
        for r in range(1, radials[zi].get(li, 0) + 1):
            if deep.get((zi, li, r), 0.0) < SEMICORE_WEIGHT_THRESHOLD:
                return r
        return None

    tokens = []
    deferred_s_metals = []
    for zi in seen_el:
        if not 1 <= zi <= len(SYMBOLS):
            raise ValueError(f'Unsupported atomic number: {zi}')
        sym = SYMBOLS[zi - 1]
        avail = present[zi]
        if zi in _S_BLOCK:
            if 0 not in avail:
                raise ValueError(f'No minimal valence shell available in AO basis for {sym}')
            if zi <= 2 or deep.get((zi, 0, 1), 0.0) < SEMICORE_WEIGHT_THRESHOLD:
                tokens.append(f'{sym}:s')
            else:
                deferred_s_metals.append((zi, sym))
        elif zi in _P_BLOCK:
            chosen = [lbl for lbl in ('s', 'p') if 'spdf'.index(lbl) in avail]
            if not chosen:
                raise ValueError(f'No minimal valence shell available in AO basis for {sym}')
            for lbl in chosen:
                tokens.append(f'{sym}:{lbl}')
        elif zi in _D_BLOCK:
            added = False
            if all_d and 0 in avail:
                rs = first_non_semicore(zi, 0)
                if rs is not None:
                    tokens.append(_fmt_shell(sym, 's', rs))
                    added = True
            if 2 in avail:
                rd = first_non_semicore(zi, 2)
                if rd is not None:
                    tokens.append(_fmt_shell(sym, 'd', rd))
                    added = True
            if not added:
                raise ValueError(f'No minimal valence shell available in AO basis for {sym}')
        elif zi in _F_BLOCK:
            added = False
            for lbl, li in (('d', 2), ('f', 3)):
                if li in avail:
                    r = first_non_semicore(zi, li)
                    if r is not None:
                        tokens.append(_fmt_shell(sym, lbl, r))
                        added = True
            if not added:
                raise ValueError(f'No minimal valence shell available in AO basis for {sym}')
        else:
            raise ValueError(f'Unsupported atomic number for auto minimal valence basis: {zi}')

    if not tokens and deferred_s_metals:
        for zi, sym in deferred_s_metals:
            rs = first_non_semicore(zi, 0)
            if rs is not None:
                tokens.append(_fmt_shell(sym, 's', rs))
    if not tokens:
        raise ValueError('No valence orbital shell remained after semicore filtering')
    return ','.join(tokens)


def orbital_indices(spec, elements, types, *, spinful=False):
    """Select complete first-radial shells; optional suffix selects another radial.
    In spinful mode, maps each spatial orbital to per-atom [up, down] spinor indices.
    """
    requested = set()
    for token in spec.split(','):
        match = re.fullmatch(r'\s*([A-Z][a-z]?):([spdf])([1-9][0-9]*)?\s*', token)
        if not match or match[1] not in SYMBOLS:
            raise ValueError(f'Invalid orbital target: {token}')
        requested.add((SYMBOLS.index(match[1])+1, 'spdf'.index(match[2]), int(match[3] or 1)))
    found = set(); indices = []; start = 0
    for z, shells in zip(elements, types):
        n_spatial = sum(2*angular+1 for angular in shells)
        radial = {}; loc = 0
        for angular in shells:
            radial[angular] = radial.get(angular, 0)+1
            key = (int(z), angular, radial[angular])
            deg = 2*angular+1
            if key in requested:
                found.add(key)
                if spinful:
                    indices.extend(range(start + loc, start + loc + deg))
                    indices.extend(range(start + n_spatial + loc, start + n_spatial + loc + deg))
                else:
                    indices.extend(range(start + loc, start + loc + deg))
            loc += deg
        start += n_spatial * (2 if spinful else 1)
    if found != requested:
        raise ValueError('Requested orbital shell absent from AO basis')
    return sorted(indices) if spinful else indices


def resolve_target(config, energies, weights, elements, types, ef, *, spinful=False):
    """Orbital targets maximize mean Lowdin weight in a contiguous N-band block.
    When target is omitted or {auto: true}, derive minimal valence orbitals automatically.
    """
    target = config.get('target')
    has_legacy = 'target_offset' in config or 'target_count' in config
    if target is None:
        if has_legacy:
            target = dict(offset=config.get('target_offset'), count=config.get('target_count'))
        else:
            target = dict(orbitals=minimal_valence_orbitals(elements, types, energies=energies, weights=weights, ef=ef, spinful=spinful))
    elif has_legacy:
        raise ValueError('Use target or legacy target_offset/count, not both')
    elif set(target) == {'auto'}:
        if target['auto'] is not True:
            raise ValueError('target.auto must be true')
        target = dict(orbitals=minimal_valence_orbitals(elements, types, energies=energies, weights=weights, ef=ef, spinful=spinful))
    mode = set(target)
    if mode == {'offset', 'count'}:
        offset, count = target['offset'], target['count']
    elif mode == {'orbitals'}:
        ids = orbital_indices(target['orbitals'], elements, types, spinful=spinful)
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
        raise ValueError('Target requires offset/count, orbitals, energy, or auto')
    if type(offset) is not int or type(count) is not int or offset < 0 or count <= 0:
        raise ValueError('Target offset>=0 and count>0 must be integers')
    if offset+count > energies.shape[1]:
        raise ValueError('Target exceeds AO bands')
    return offset, count
