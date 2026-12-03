"""Rough literature-style band distance (Qiao/Pizzi/Marzari 2023, Eq. 6-7) on existing L7 dual-endpoint models.

Same 1000 holdout points and endpoints as l7-dual-36mat-20261201/score.py.
eta_2 = sqrt(sum w d^2 / sum w), eta_2^max = max w|d|, w = sqrt(f(ref) f(pred)),
f = Fermi-Dirac at mu = E_F + 2 eV, sigma = 0.1 eV, over the target bands.
E_F: OpenMX ef for metals; VBM for gapped materials (our convention, assumption).
miss = Fermi weight of reference bands above the target set / weight of bands from the target offset upward.
"""
import json, sys
from pathlib import Path
import numpy as np

BASE = Path("/home/public/dftcourse3/liwensheng/autowannier-data/l7-dual-36mat-20261201")
OUT = Path(__file__).resolve().parent
REG = json.loads((BASE / 'materials.json').read_text())
sys.path.insert(0, str(Path(REG['source'])))
from workflow.selection import load, dump
from tools.evaluation import AO, Model
sys.path.insert(0, str(BASE))
from score import points

SEED0 = REG['holdout_seed_base']
SIG = 0.1


def fermi(e, mu):
    return 0.5 * (1.0 - np.tanh((e - mu) / (2 * SIG)))


def eta(ref, pred, mu):
    w = np.sqrt(fermi(ref, mu) * fermi(pred, mu))
    d = 1000 * (pred - ref)
    return float(np.sqrt((w * d * d).sum() / w.sum())), float((w * np.abs(d)).max())


rows = []
for i, (m, entry) in enumerate(REG['materials'].items()):
    if m != sys.argv[1]: continue
    dev = np.asarray(load(entry['dev_kpoints']))
    q = points(SEED0 + i, dev)
    ao = AO(entry['inputs'])
    info = load(BASE / 'runs' / m / 'run.json')
    o, n = info['target_offset'], info['target_count']
    full = ao.bands(q)
    ef = float(ao.ef)
    below, above = full[full <= ef], full[full > ef]
    vbm, cbm = float(below.max()), float(above.min())
    gap = cbm - vbm if np.all((full <= ef).sum(1) == (full <= ef).sum(1)[0]) else 0.0
    e0 = vbm if gap > 0.05 else ef
    mu = e0 + 2.0
    ref = full[:, o:o + n]
    fw = fermi(full[:, o:], mu)
    miss = float(fw[:, n:].sum() / fw.sum())
    row = dict(material=m, set=entry['set'], N=n, gap_eV=gap, E0='VBM' if gap > 0.05 else 'Ef', miss=miss)
    for name in (sys.argv[2],):
        out = OUT / (m + '-' + name); c = load(out / 'config.json')
        pred = Model(out / 'model', mesh=c.get('kmesh', [24, 24, 1])).bands(q)[:, :n]
        e2, e2max = eta(ref, pred, mu)
        rms = float(np.sqrt(((1000 * (pred - ref)) ** 2).mean()))
        row[name] = dict(eta2=e2, eta2max=e2max, rms_all=rms, num_wann=c['num_wann'], arm=name)
    rows.append(row)
    print(m, json.dumps({k: (round(v['eta2'], 4), round(v['eta2max'], 3)) for k, v in row.items() if isinstance(v, dict)}), round(miss, 3), flush=True)
dump(out / 'eta.json', dict(materials=rows, sigma=SIG, nu=2.0))
print('done')
