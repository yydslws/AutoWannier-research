"""Run one development-only arm. Specify the shared data directory and a fresh output directory."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.evaluation import AO, Model
from workflow.run import Server
from workflow.selection import metrics


def ws_fold(model, mesh, lat):
    shifts = np.array(list(itertools.product(range(-3, 4), repeat=3))) * mesh
    residues = {}
    for r, h, s in zip(model.r, model.h, model.s):
        key = tuple(r % mesh)
        prev_h, prev_s = residues.get(key, (0, 0))
        residues[key] = prev_h + h, prev_s + s
    rows = []
    for key, (h, s) in residues.items():
        images = key + shifts
        norms = np.linalg.norm(images @ lat, axis=1)
        if norms.min() >= 3 * min(mesh) * np.linalg.svd(lat, compute_uv=False)[-1]:
            raise ValueError("Cannot certify closest lattice image")
        copies = images[np.isclose(norms, norms.min(), rtol=0, atol=1e-8)]
        rows.extend((r, h/len(copies), s/len(copies)) for r in copies)
    model.r, model.h, model.s = map(np.array, zip(*rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('material', choices=['W', 'InPd', 'AsB'])
    parser.add_argument('arm', choices=['reference', 'old-count', 'plus2', 'plus4', 'plus6',
        'plus8', 'target-top', 'target-bands', 'center', 'width', 'smv', 'mesh14', 'mesh16',
        'joint-off', 'no-fallback', 'box', 'ws'])
    parser.add_argument('out', type=Path)
    parser.add_argument('--julia', default='julia')
    args = parser.parse_args()
    lit = args.data/'bulk-literature-20261201'
    run = args.data/'large-system-perf-20261202/stage2/r16'/args.material
    pre = lit/'dft'/args.material/'preprocessed'
    source = run/'all_target'
    cfg = json.loads((source/'scdm_config.json').read_text())
    arm = args.arm
    count = cfg['common_target_count']
    if arm == 'old-count':
        old = lit/'wannier-sample/ours'/args.material/'all_target/scdm_config.json'
        cfg['num_wann'] = json.loads(old.read_text())['num_wann']
    elif arm.startswith('plus'):
        cfg['num_wann'] = count + int(arm[4:])
    elif arm.startswith('mesh'):
        cfg['kmesh'] = [int(arm[4:])] * 3
    elif arm in ('center', 'target-top'):
        mesh = cfg['kmesh']
        grid = np.array(list(itertools.product(*(np.arange(n)/n for n in mesh))))
        ao = AO(pre)
        idx = cfg['common_target_offset'] + count - 1
        top = max(ao.bands(chunk)[:, idx].max() for chunk in np.array_split(grid, 64))
        if arm == 'center':
            cfg['scdm_mu'] = top + 0.25 * cfg['scdm_sigma']
        else:
            cfg['scdm_frozen_bounds'][1] = top - cfg['fermi_level']
    elif arm == 'width':
        cfg['scdm_sigma'] *= 1.5
    elif arm == 'smv':
        cfg['pre_joint_smv'] = True
    elif arm == 'target-bands':
        cfg['scdm_frozen_policy'] = 'target_bands'
    elif arm == 'joint-off':
        cfg['subspace_opt_mode'] = 'none'
    elif arm == 'no-fallback':
        cfg['allow_freeze_fallback'] = False

    args.out.mkdir(parents=True, exist_ok=False)
    config = args.out/'config.json'
    config.write_text(json.dumps(cfg, indent=2))
    start = time.monotonic()
    if arm not in ('box', 'ws'):
        server = Server(pre, config, args.julia, args.out/'solver.log')
        try:
            source = args.out/'model'
            result = server.invoke(cfg, source, timeout=30000)
            (args.out/'solver.json').write_text(json.dumps(result))
            if not result['success']:
                raise RuntimeError(result['error'])
        finally:
            server.close()
    model = Model(source, mesh=cfg['kmesh'])
    if arm == 'ws':
        ws_fold(model, np.array(cfg['kmesh']), np.loadtxt(pre/'lat.dat').T)
    with np.load(run/'development-reference.npz') as dev:
        scores = metrics(dev['reference'], model.bands(dev['k'])[:, :count], cfg['fermi_level'])
    scores['elapsed_seconds'] = time.monotonic() - start
    (args.out/'development.json').write_text(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
