"""One command for the whole pipeline.

    python3 autowannier.py run   --config cfg.json --deeph_dir pre/ --scdm_dir out/
    python3 autowannier.py bands --deeph_dir pre/ --scdm_dir out/

`run` chains the stages that used to be launched one by one with a different
`calc_job` each time:

    isolated bands   diag_all_k -> find_valid_anchors -> anchor -> mlwf
    entangled bands  scdm_entanglement

`select` runs the final development-only method: 14 candidates (native 600 s),
independent all-target / Ef+-2 configuration choices, then fresh four-seed
confirmation (native 3600 s) and minimum log Omega within each chosen config.
Pass 224 development coordinates explicitly. No holdout data is loaded.
Explicit baseline=original/fixed exports pinned historical source.

`bands` runs wannier_interp.py on the finished model.

`evaluate` compares the finished model with the AO bands at random off-grid
k-points (training mesh points excluded by construction) and writes
<scdm_dir>/evaluation.json: RMS/max over all target bands and over Ef +- 2 eV,
gap and effective-mass errors, and the convergence category. It uses
tools/final/evaluate.py, the same evaluator as the published results.
"""
from pathlib import Path
import argparse, json, os, shutil, subprocess, sys, time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'methods'))
from switches import normalize

ISOLATED = ['diag_all_k', 'find_valid_anchors', 'anchor', 'mlwf']
ENTANGLED = ['scdm_entanglement']


def stages_for(config):
    """Stage list implied by the config after switch normalization."""
    c, _ = normalize(config)
    return ([c['calc_job']] if c.get('calc_job') == 'scdm_entanglement' else ISOLATED), c


def best_anchor(scdm_dir):
    """k-point written by find_valid_anchors to best_anchor.dat."""
    for line in (Path(scdm_dir) / 'best_anchor.dat').read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            return [float(x) for x in line.split()[1:4]]
    raise ValueError('best_anchor.dat has no data line')


def git_commit():
    try:
        return subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(args):
    if getattr(args, 'spin', None) == 'both':
        base_out = Path(args.scdm_dir)
        base_out.mkdir(parents=True, exist_ok=True)
        rcs = {}
        for ch, sub in (('up', 'spin_up'), ('dn', 'spin_dn')):
            ch_args = argparse.Namespace(**vars(args))
            ch_args.spin = ch
            ch_args.scdm_dir = str(base_out / sub)
            rcs[ch] = run(ch_args)
        summary = {
            'spin_mode': 'collinear',
            'spin_channel': 'both',
            'channels': {
                'up': {'dir': 'spin_up', 'returncode': rcs['up']},
                'dn': {'dir': 'spin_dn', 'returncode': rcs['dn']},
            },
            'status': 'passed' if (rcs['up'] == 0 and rcs['dn'] == 0) else 'failed',
        }
        (base_out / 'collinear_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        return 0 if (rcs['up'] == 0 and rcs['dn'] == 0) else 1
    config = json.loads(Path(args.config).read_text())
    stages, normalized = stages_for(config)
    columns = config.get('chosen_orbitals')
    if columns is not None:
        if (stages != ISOLATED or not isinstance(columns, list)
                or len(columns) != config.get('num_wann')
                or any(type(x) is not int or x < 1 for x in columns)
                or len(set(columns)) != len(columns)):
            raise ValueError('chosen_orbitals must contain num_wann distinct positive 1-based indices for isolated bands')
        stages = ['diag_all_k', 'mlwf']
    scdm = Path(args.scdm_dir); work = scdm / 'stages'; work.mkdir(parents=True, exist_ok=True)
    if columns is not None:
        (scdm / 'chosen_orbitals.dat').write_text('\n'.join(map(str, columns)) + '\n')
    julia = args.julia or os.environ.get('AUTOWANNIER_JULIA', 'julia')
    manifest = dict(config=str(Path(args.config).resolve()), commit=git_commit(), stages=[],
                    anchor=args.anchor, methods=normalized['methods'])
    if columns is not None:
        manifest['chosen_orbitals'] = columns
    write = lambda: (work / 'run-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for stage in stages:
        cfg = dict(normalized, calc_job=stage)
        if getattr(args, 'save_w_ao', None) is not None:
            cfg['save_w_ao'] = bool(args.save_w_ao)
        if getattr(args, 'benchmark_external', False):
            cfg['benchmark_external'] = True
        if getattr(args, 'spin', None) in ('up', 'dn'):
            cfg['spin_channel'] = args.spin
        if stage == 'anchor' and args.anchor == 'search' and normalized['selection_rule'] != 'c2' and 'anchor_point' not in config:
            # Without this the anchor job silently falls back to Gamma and the
            # find_valid_anchors result is unused. c2 reads selection.json itself.
            cfg['anchor_point'] = best_anchor(scdm)
            manifest['anchor_point'] = cfg['anchor_point']
        path = work / f'{stage}.json'; path.write_text(json.dumps(cfg, indent=2) + '\n')
        cmd = [julia, f'--project={ROOT}', str(ROOT / 'sparse_calc_scdm_frozen_band.jl'),
               '--config', str(path), '--deeph_dir', str(args.deeph_dir), '--scdm_dir', str(scdm)]
        row = dict(stage=stage, config=str(path), command=cmd); manifest['stages'].append(row); write()
        start = time.monotonic()
        with (work / f'{stage}.log').open('w') as log:
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.stage_seconds).returncode
            except subprocess.TimeoutExpired:
                rc = 'timeout'
        row.update(returncode=rc, seconds=round(time.monotonic() - start, 3)); write()
        if rc != 0:
            print(f'{stage} failed ({rc}); log: {work / (stage + ".log")}', file=sys.stderr)
            return 1
    # wannier_interp.py reads <scdm_dir>/scdm_config.json; provide it if absent.
    target = scdm / 'scdm_config.json'
    if not target.exists():
        shutil.copyfile(work / f'{stages[-1]}.json', target)
    print(f'done: {", ".join(stages)}; manifest: {work / "run-manifest.json"}')
    return 0


def bands(args):
    cmd = [sys.executable, str(ROOT / 'wannier_interp.py'), '--deeph_dir', str(args.deeph_dir), '--scdm_dir', str(args.scdm_dir)]
    return subprocess.run(cmd).returncode


def offgrid_kpoints(count, mesh, seed, exclude_meshes=None):
    """Random 2D or 3D k-points that avoid every point of the training mesh(es)."""
    import numpy as np
    rng = np.random.default_rng(seed); out = []
    is_3d = len(mesh) >= 3 and int(mesh[2]) > 1
    meshes = [list(mesh[:3])] + [list(m[:3]) for m in (exclude_meshes or [])]
    while len(out) < count:
        if is_3d:
            k = rng.random(3)
            if all(np.min(np.abs((k * m + .5) % 1 - .5)) > 1e-3 for m in meshes):
                out.append([float(k[0]), float(k[1]), float(k[2])])
        else:
            k = rng.random(2)
            if all(np.min(np.abs((k * m[:2] + .5) % 1 - .5)) > 1e-3 for m in meshes):
                out.append([float(k[0]), float(k[1]), 0.])
    return out


def evaluate(args):
    import importlib.util
    spec = importlib.util.spec_from_file_location('final_evaluate', ROOT / 'tools' / 'final' / 'evaluate.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    final_evaluate = module.evaluate
    scdm = Path(args.scdm_dir)
    config = json.loads((scdm / 'scdm_config.json').read_text())
    mesh = [int(x) for x in config['kmesh']]
    if mesh[2] == 1 and mesh[0] != mesh[1]:
        raise SystemExit(f'evaluate supports square 2D meshes or 3D meshes, got kmesh={mesh}')
    reports = sorted(p for p in scdm.glob('*report.json'))
    c = dict(pre=str(Path(args.deeph_dir)), model=str(scdm), mesh=mesh[0] if mesh[2] == 1 else list(mesh), config=config,
             offset=args.offset, occupied=args.occupied,
             ks=json.loads(Path(args.kpoints).read_text()) if args.kpoints else offgrid_kpoints(args.points, mesh, args.seed), seed=args.seed)
    if reports:
        c['report'] = str(reports[0])
    result = final_evaluate(c)
    target = Path(args.output) if args.output else scdm / 'evaluation.json'
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    summary = {k: result.get(k) for k in ('Ef_pm2', 'all_target', 'gap_error_meV')}
    print(json.dumps(summary, ensure_ascii=False)); print(f'written: {target}')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run', help='run all stages for one config')
    r.add_argument('--config', required=True)
    r.add_argument('--deeph_dir', required=True)
    r.add_argument('--scdm_dir', required=True)
    r.add_argument('--julia', help='Julia executable (default: $AUTOWANNIER_JULIA or julia)')
    r.add_argument('--anchor', choices=['search', 'gamma'], default='search',
                   help='min_eig rule without anchor_point in config: use best_anchor.dat (search) or Gamma (old default)')
    r.add_argument('--stage-seconds', type=float, default=None, help='wall-clock limit per stage')
    r.add_argument('--save-w-ao', dest='save_w_ao', action='store_true', default=None,
                   help='materialize full W_AO.h5 (opt-in; omitted by default outside debug policy)')
    r.add_argument('--no-save-w-ao', dest='save_w_ao', action='store_false',
                   help='omit W_AO.h5 materialization')
    r.add_argument('--benchmark-external', dest='benchmark_external', action='store_true', default=False,
                   help='run external wannier90.x SMV / Wannier.jl benchmark baselines')
    r.add_argument('--spin', dest='spin', choices=['up', 'dn', 'both'], default=None,
                   help='collinear spin channel: up, dn, or both (builds spin_up/ and spin_dn/)')
    sel = sub.add_parser('select', help='14 candidates, development selection, four seeds, minimum log Omega')
    sel.add_argument('--config', required=True, help='target (offset/count, orbitals or energy) and optional reference/expanded presets')
    sel.add_argument('--deeph_dir', required=True)
    sel.add_argument('--scdm_dir', required=True, help='new output directory; existing paths are refused')
    sel.add_argument('--development-kpoints', required=True, help='JSON array of 224 development coordinates')
    sel.add_argument('--julia')
    sel.add_argument('--workers', type=int, choices=range(1,9), default=4)
    sel.add_argument('--capacity-policy',choices=['legacy','auto','scan','none','final'],default='legacy',
                     help='final: 24x24 (or auto_dk 3D) hybrid 5-candidate pipeline; auto/scan/none/legacy keep 16x16 workflows')
    sel.add_argument('--mesh-policy',choices=['fixed24','auto_dk'],default=None,
                     help='Mesh policy for --capacity-policy final (default: fixed24 for 2D, auto_dk for 3D)')
    sel.add_argument('--mlwf-seconds',type=float,default=None,help='Override confirmation/coarse/bootstrap MLWF wall-clock seconds')
    sel.add_argument('--mlwf-iterations',type=int,default=None,help='Override confirmation/coarse/bootstrap MLWF iteration cap')
    sel.add_argument('--screen-seconds',type=float,default=None,help='Override screening MLWF wall-clock seconds')
    sel.add_argument('--screen-iterations',type=int,default=None,help='Override screening MLWF iteration cap')
    pred = sub.add_parser('predict', help='training-only highest-band projectability and capacity prediction; no optimization')
    pred.add_argument('--config',required=True)
    pred.add_argument('--deeph_dir',required=True)
    pred.add_argument('--output',required=True,help='new prediction JSON; existing files refused')
    b = sub.add_parser('bands', help='interpolate bands from a finished model')
    b.add_argument('--deeph_dir', required=True)
    b.add_argument('--scdm_dir', required=True)
    bld = sub.add_parser('build', help='unified production fewband CLI (--mode, --incremental-from, --solver-precision, --adaptive-k-audit, --distributed-nodes)')
    bld.add_argument('fewband_args', nargs=argparse.REMAINDER, help='arguments forwarded directly to ./autowannier')
    e = sub.add_parser('evaluate', help='band errors of a finished model at off-grid k-points')
    e.add_argument('--deeph_dir', required=True)
    e.add_argument('--scdm_dir', required=True)
    e.add_argument('--offset', type=int, required=True, help='0-based index of the first target band among all AO bands')
    e.add_argument('--occupied', type=int, required=True, help='number of occupied AO bands (sets the band edges)')
    e.add_argument('--kpoints', help='JSON file with frozen evaluation k-points (overrides --points/--seed)')
    e.add_argument('--points', type=int, default=200, help='number of random off-grid k-points (default 200)')
    e.add_argument('--seed', type=int, default=20261112)
    e.add_argument('--output', help='default: <scdm_dir>/evaluation.json')
    a = p.parse_args(argv)
    if a.command == 'predict':
        from workflow.prepare import prepare_training
        from workflow.selection import load, digest
        from workflow.run import sha
        output=Path(a.output)
        if output.exists():
            raise FileExistsError(output)
        cs,ao,info=prepare_training(load(a.config),Path(a.deeph_dir),'auto')
        result=dict(**info,config_sha256=sha(a.config),development_read=False,
                    input_sha256={name:sha(Path(a.deeph_dir)/name) for name in
                       ('hamiltonians_pred.h5','overlaps.h5','info.json','lat.dat','rlat.dat',
                        'site_positions.dat','orbital_types.dat','element.dat')},
                    candidate_ids=[c['id'] for c in cs],candidates_sha256=digest(cs))
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x') as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write('\n')
        print(json.dumps(result['capacity_rule'],ensure_ascii=False))
        return 0
    if a.command == 'build':
        exe = ROOT / 'autowannier'
        return subprocess.call([str(exe), *a.fewband_args])
    if a.command == 'select':
        from workflow.run import run as select_run
        return select_run(a)
    return {'run': run, 'bands': bands, 'evaluate': evaluate}[a.command](a)


if __name__ == '__main__':
    sys.exit(main())
