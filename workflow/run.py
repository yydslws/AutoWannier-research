"""One-material runner with reusable AO preparation, fresh optimizations and receipts."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import hashlib
import os
import select
import subprocess
import threading
import time
import numpy as np
from tools.evaluation import Model
from tools import ao_bloch_seed
from .selection import (SEARCH_SEED, SEEDS, METRICS, dump, load, digest,
                        metrics, choose_error, choose_omega)
from .prepare import prepare

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()



def assess_trs_quality(offgrid_max_diff_meV, dev_max_diff_meV=None):
    """Assess time-reversal symmetry quality for SOC calculations.
    
    Args:
        offgrid_max_diff_meV: Maximum (k,-k) eigenvalue difference on holdout/offgrid points
        dev_max_diff_meV: Maximum (k,-k) eigenvalue difference on development points
    
    Returns:
        tuple: (quality_level, warning_message)
            quality_level: "good", "acceptable", "poor", "fail", or "unknown"
            warning_message: str or None
    """
    # Take the worse of the two metrics; always use max to avoid under-reporting
    candidates = [v for v in (offgrid_max_diff_meV, dev_max_diff_meV) if v is not None]
    if not candidates:
        return "unknown", None
    max_diff = max(candidates)

    if max_diff < 0.005:
        return "good", None
    elif max_diff < 0.05:
        return "acceptable", None
    elif max_diff < 0.2:
        return "poor", (
            f"WARNING: Off-grid TRS error {max_diff:.4f} meV -- use cautiously for "
            f"topological invariants or spin texture; select the lowest-TRS-error "
            f"candidate from the pool"
        )
    else:
        return "fail", (
            f"CRITICAL: Off-grid TRS error {max_diff:.4f} meV -- not suitable for "
            f"applications requiring strict TRS; prefer the lowest-TRS-error pool "
            f"candidate and await constrained Sp(nw/2) optimization in a future release"
        )

ROOT = Path(__file__).resolve().parents[1]
CONSTRAINTS = ('orthonormality_error', 'final_frozen_projector_error', 'subspace_change_after_MLWF')


class Server:
    """Reuse AO geometry while constructing every trial from a fresh SCDM gauge."""
    def __init__(self, pre, config, julia, log):
        self.log = Path(log).open('w')
        self.p = subprocess.Popen([julia, '--project='+str(ROOT), str(ROOT/'workflow/solver.jl'),
                                  str(pre),str(config)], stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                  stderr=self.log,text=True,bufsize=1)
        try:
            if not self.receive(1800)['ready']:
                raise RuntimeError('Solver not ready')
        except BaseException:
            self.close()
            raise

    def receive(self, timeout):
        if not select.select([self.p.stdout],[],[],timeout)[0]:
            raise TimeoutError('Outer solver deadline')
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f'Solver exited: {self.p.poll()}')
        return json.loads(line)

    def invoke(self, cfg, out, *, timeout=None):
        self.p.stdin.write(json.dumps(dict(config=cfg,out=str(out)))+'\n')
        self.p.stdin.flush()
        if timeout is None:
            extra = (float(cfg.get('subspace_opt_seconds', 1800.)) + float(cfg.get('subspace_opt_post_mlwf_seconds', 600.))) if cfg.get('subspace_opt_mode', 'none') != 'none' else 0.0
            timeout = cfg['mlwf_seconds'] + extra + 1200
        return self.receive(timeout)

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.p.kill(); self.p.wait()
        for pipe in (self.p.stdin,self.p.stdout):
            pipe.close()
        self.log.close()


def run(args):
    """Freeze development choices before independent four-start confirmation (or final 5-candidate hybrid)."""
    config = load(args.config)
    pre = Path(args.deeph_dir).resolve()
    out = Path(args.scdm_dir).resolve()
    # Never silently reuse old attempts, endpoints or choices.
    out.mkdir(parents=True, exist_ok=False)
    local = threading.local(); servers = []; lock = threading.Lock()
    julia = args.julia or os.environ.get('AW_JULIA',os.environ.get('AUTOWANNIER_JULIA','julia'))
    try:
        policy = getattr(args,'capacity_policy','legacy')
        mesh_policy = getattr(args,'mesh_policy',None)
        cli_screen_sec = getattr(args,'screen_seconds',None)
        cli_screen_iter = getattr(args,'screen_iterations',None)
        cli_confirm_sec = getattr(args,'mlwf_seconds',None)
        cli_confirm_iter = getattr(args,'mlwf_iterations',None)
        eff_screen_sec = float(cli_screen_sec if cli_screen_sec is not None else config.get('screen_mlwf_seconds', 600.))
        eff_screen_iter = int(cli_screen_iter if cli_screen_iter is not None else config.get('screen_mlwf_iterations', 10000000))
        eff_confirm_sec = float(cli_confirm_sec if cli_confirm_sec is not None else config.get('mlwf_seconds', 3600.))
        eff_confirm_iter = int(cli_confirm_iter if cli_confirm_iter is not None else config.get('mlwf_iterations', 10000000))

        if policy == 'legacy':
            cs,q,ref,info = prepare(config,pre,load(args.development_kpoints))
        elif policy == 'final':
            cs,q,ref,info = prepare(config,pre,load(args.development_kpoints),'final',
                                    mesh_policy=mesh_policy,screen_seconds=eff_screen_sec,
                                    screen_iterations=eff_screen_iter)
        else:
            cs,q,ref,info = prepare(config,pre,load(args.development_kpoints),policy)

        no_scan = info.get('capacity_rule',{}).get('effective_policy') == 'none'
        if 'capacity_rule' in info:
            dump(out/'capacity-decision.json',info['capacity_rule'])
        dump(out/'candidates.json',cs)
        dump(out/'development-kpoints.json',q.tolist())
        np.savez_compressed(out/'development-reference.npz',k=q,reference=ref)
        dump(out/'solver-config.json',cs[0]['config'])
        input_hashes = {name:sha(pre/name) for name in ('hamiltonians_pred.h5','overlaps.h5','info.json',
                        'lat.dat','rlat.dat','site_positions.dat','orbital_types.dat','element.dat')}
        source_files = [*ROOT.glob('*.jl'),* (ROOT/'workflow').glob('*.py'),ROOT/'workflow/solver.jl',
                        ROOT/'jobs/job_scdm_entanglement.jl',ROOT/'autowannier.py']
        source_hashes = {str(p.relative_to(ROOT)):sha(p) for p in source_files}
        dump(out/'run.json',dict(input_sha256=input_hashes,source_sha256=source_hashes,config=config,inputs=str(pre),development_sha256=digest(q.tolist()),
             candidates_sha256=digest(cs),search_seed=SEARCH_SEED,confirmation_seeds=SEEDS,
             screen_seconds=eff_screen_sec,confirmation_seconds=eff_confirm_sec,
             screen_iterations=eff_screen_iter,confirmation_iterations=eff_confirm_iter,
             capacity_policy=policy,**info))

        def get_server(cfg):
            mesh_key = tuple(int(x) for x in cfg.get('kmesh', [16, 16, 1]))
            srv_map = getattr(local, 'servers', None)
            if srv_map is None:
                srv_map = {}
                local.servers = srv_map
            if mesh_key not in srv_map:
                tag = 'x'.join(map(str, mesh_key))
                cfg_path = out / f'solver-config-{tag}.json'
                with lock:
                    if not cfg_path.exists():
                        dump(cfg_path, cfg)
                s = Server(pre, cfg_path if policy == 'final' else out/'solver-config.json',
                           julia, out/f'solver-{tag}-{threading.get_ident()}.log')
                srv_map[mesh_key] = s
                with lock:
                    servers.append(s)
            return srv_map[mesh_key]

        def solve(cfg, folder, seed, label, *, source=None):
            folder.mkdir(parents=True,exist_ok=False)
            cfg = dict(cfg)
            if seed is not None:
                cfg['mlwf_initial_global_seed'] = seed
            else:
                cfg.pop('mlwf_initial_global_seed', None)
            dump(folder/'config.json',cfg)
            row = dict(label=label,seed=seed,failed=True,converged=False,config_sha256=digest(cfg),output=str(folder))
            if source is not None:
                row['source'] = source
            start = time.monotonic()
            mesh_key = tuple(int(x) for x in cfg.get('kmesh', [16, 16, 1]))
            try:
                s = get_server(cfg)
                answer = s.invoke(cfg,folder/'model')
                if not answer['success']:
                    raise RuntimeError(answer['error'])
                r = answer['report']
                active_constraints = ('orthonormality_error', 'final_frozen_projector_error') if r.get('subspace_opt_performed') else CONSTRAINTS
                if not all(np.isfinite(r[k]) and 0 <= r[k] < 1e-8 for k in active_constraints):
                    raise ValueError('Invalid endpoint constraints')
                if not np.isfinite(r['Omega']) or not np.isfinite(r['MLWF_projected_gradient_inf']):
                    raise ValueError('Nonfinite objective or gradient')
                mdl = Model(folder/'model',mesh=cfg.get('kmesh', 16))
                pred = mdl.bands(q)[:,:ref.shape[1]]
                row.update(failed=False,converged=r['MLWF_converged'],Omega=r['Omega'],
                    gradient=r['MLWF_projected_gradient_inf'],mlwf_seconds=r['MLWF_seconds'],
                    iterations=r['MLWF_iterations_actual'],stop=r['MLWF_stop_reason'],
                    constraints={k:r[k] for k in CONSTRAINTS},
                    endpoint_sha256={n:sha(folder/'model'/n) for n in
                        ('H_k_wann.h5','U_optimized.h5','W_AO.h5','disentangle-report.json')},
                    development=metrics(ref,pred,info['fermi_level']))
                if r.get('convergence_stages') is not None:
                    row['convergence_stages'] = r['convergence_stages']
                if r.get('subspace_opt_requested') or r.get('subspace_opt_mode', 'none') != 'none':
                    row.update(
                        subspace_opt_mode=r.get('subspace_opt_mode'),
                        subspace_opt_performed=bool(r.get('subspace_opt_performed', False)),
                        subspace_opt_skipped=bool(r.get('subspace_opt_skipped', False)),
                        subspace_opt_converged=r.get('subspace_opt_converged'),
                        subspace_opt_projected_gradient_inf=r.get('subspace_opt_projected_gradient_inf'),
                        post_mlwf_performed=bool(r.get('post_mlwf_performed', False)),
                        post_mlwf_converged=r.get('post_mlwf_converged'),
                        post_mlwf_projected_gradient_inf=r.get('post_mlwf_projected_gradient_inf'),
                    )
                if info.get('spinful'):
                    pred_neg = mdl.bands(-q)[:,:ref.shape[1]]
                    row.update(
                        spinful=True,
                        trs_optimization_constrained=r.get('trs_optimization_constrained', False),
                        kramers_trim_max_splitting_meV=r.get('kramers_trim_max_splitting_meV'),
                        trs_k_minus_k_offgrid_max_diff_meV=r.get('trs_k_minus_k_offgrid_max_diff_meV'),
                        trs_dev_k_minus_k_max_diff_meV=float(1000.0 * np.max(np.abs(pred - pred_neg))),
                    )
                    # Assess TRS quality
                    trs_offgrid = row.get("trs_k_minus_k_offgrid_max_diff_meV")
                    trs_dev = row.get("trs_dev_k_minus_k_max_diff_meV")
                    trs_quality, trs_warning = assess_trs_quality(trs_offgrid, trs_dev)
                    row["trs_quality"] = trs_quality
                    if trs_warning:
                        row["trs_warning"] = trs_warning
            except Exception as e:
                row['error'] = str(e)
                srv_map = getattr(local,'servers',{})
                s = srv_map.get(mesh_key)
                if s and (isinstance(e,TimeoutError) or s.p.poll() is not None):
                    s.close(); srv_map.pop(mesh_key, None)
            row['total_seconds'] = time.monotonic()-start
            dump(folder/'receipt.json',row)
            print(label,seed,'failed: '+row['error'] if row['failed'] else row['development']['all_target']['RMS_meV'],flush=True)
            if not row["failed"] and row.get("trs_warning"):
                print("  " + row["trs_warning"], flush=True)
            # Report convergence quality for subspace optimization
            if not row["failed"] and row.get("subspace_opt_performed"):
                subspace_grad = row.get("subspace_opt_projected_gradient_inf")
                subspace_converged = row.get("subspace_opt_converged")
                post_converged = row.get("post_mlwf_converged")
                if subspace_grad is not None:
                    if subspace_converged and post_converged:
                        cq = "converged"
                        print(f"  Converged: joint+MLWF both reached g_tol (gradient {subspace_grad:.2e})", flush=True)
                    elif subspace_converged and not post_converged:
                        post_grad = row.get("post_mlwf_projected_gradient_inf")
                        cq = "post_mlwf_not_converged"
                        msg = "  Note: Joint converged but post-MLWF did not reach g_tol"
                        if post_grad is not None:
                            msg += f" (gradient {post_grad:.2e})"
                        print(msg, flush=True)
                    elif not subspace_converged and subspace_grad <= 5e-5:
                        cq = "near_converged"
                        print(f"  Note: Joint optimization stopped at gradient {subspace_grad:.2e}"
                              f" (below 5e-5; check band-interpolation error before relying on the result)", flush=True)
                    elif not subspace_converged and subspace_grad <= 1e-3:
                        cq = "not_converged"
                        print(f"  Note: Joint optimization stopped at gradient {subspace_grad:.2e}"
                              f" (not converged; check band-interpolation error, or increase time budget / iteration limit)", flush=True)
                    else:
                        cq = "poor_convergence"
                        print(f"  WARNING: Joint optimization stopped at gradient {subspace_grad:.2e}"
                              f" -- consider increasing time budget, iteration limit, or capacity (extra)", flush=True)
                    row["convergence_quality"] = cq
                dump(folder/'receipt.json', row)
            return row

        def screen(item):
            i,c = item
            folder = out/'screen'/f'{i:02d}'
            if c['error']:
                row = dict(label=c['id'],failed=True,converged=False,error=c['error'],seed=SEARCH_SEED)
                dump(folder/'receipt.json',row)
                return row
            return solve(c['config'],folder,SEARCH_SEED,c['id'])

        if policy == 'final':
            fine_mesh = info['fine_mesh']
            coarse_mesh = info['coarse_mesh']
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                if no_scan:
                    assert len(cs)==1 and cs[0]['config']['num_wann']==info['target_count']
                    rows = []
                    choice = 0 if not cs[0]['error'] else None
                else:
                    rows = list(pool.map(screen, enumerate(cs)))
                    choice = choose_error(rows, 'all_target')
                choices = dict(all_target=choice)
                dump(out/'choices.json', dict(indices=choices,
                     candidate_ids={k:None if i is None else cs[i]['id'] for k,i in choices.items()},
                     screen_sha256=digest(rows)))
                if choice is None:
                    selected = dict(
                        all_target=dict(failed=True, reason='No valid candidate'),
                        min_omega=dict(failed=True, reason='No valid candidate')
                    )
                    result = dict(screen=rows, confirmations={}, coarse={}, coarse_selected=None,
                                  bootstrap=None, pool5=[], selected=selected, development_only=True,
                                  capacity_policy=policy, screen_performed=not no_scan,
                                  fine_mesh=fine_mesh, coarse_mesh=coarse_mesh)
                    dump(out/'result.json', result)
                    return 1
                fine_cfg = dict(cs[choice]['config'], kmesh=list(fine_mesh),
                                mlwf_seconds=eff_confirm_sec, mlwf_iterations=eff_confirm_iter)
                key = digest(fine_cfg)
                coarse_cfg = dict(fine_cfg, kmesh=list(coarse_mesh))
                # 1. Four fresh fine-mesh random starts
                fine_rows = list(pool.map(
                    lambda s: solve(fine_cfg, out/'confirmation'/key/str(s), s, key, source='random'),
                    SEEDS))
                # 2. Four fresh coarse-mesh random starts
                coarse_rows = list(pool.map(
                    lambda s: solve(coarse_cfg, out/'coarse'/key/str(s), s, f'coarse-{key}', source='coarse'),
                    SEEDS))
            # 3. Minimum finite valid Omega on coarse mesh -> AO Bloch seed -> 5th fine candidate
            ci = choose_omega(coarse_rows)
            coarse_selected = None if ci is None else coarse_rows[ci]
            bootstrap_row = None
            bootstrap_seed_audit = None
            if coarse_selected is not None:
                boot_dir = out/'bootstrap'/key
                try:
                    seed_h5, bootstrap_seed_audit = ao_bloch_seed.prepare(
                        Path(coarse_selected['output'])/'model', boot_dir, fine_mesh, source_mesh=coarse_mesh)
                    boot_cfg = dict(fine_cfg, mlwf_initial_ao_file=str(seed_h5))
                    bootstrap_row = solve(boot_cfg, boot_dir/'run', None, f'bootstrap-{key}', source='bootstrap')
                except Exception as e:
                    bootstrap_row = dict(label=f'bootstrap-{key}', seed=None, source='bootstrap',
                                         failed=True, converged=False, error=str(e), output=str(boot_dir/'run'))
                    dump(boot_dir/'run'/'receipt.json', bootstrap_row)
            else:
                bootstrap_row = dict(label=f'bootstrap-{key}', seed=None, source='bootstrap',
                                     failed=True, converged=False, error='No valid finite coarse endpoint')
            pool5 = list(fine_rows) + [bootstrap_row]
            sel_dev = choose_error(pool5, 'all_target')
            sel_omg = choose_omega(pool5)
            selected = dict(
                all_target=dict(candidate_index=choice, candidate_id=cs[choice]['id'],
                                failed=sel_dev is None, receipt=None if sel_dev is None else pool5[sel_dev]),
                min_omega=dict(candidate_index=choice, candidate_id=cs[choice]['id'],
                               failed=sel_omg is None, receipt=None if sel_omg is None else pool5[sel_omg]),
            )
            for name, entry in selected.items():
                if not entry['failed']:
                    (out/name).symlink_to(Path(entry['receipt']['output'])/'model', target_is_directory=True)
            result = dict(screen=rows, confirmations={key: fine_rows}, coarse={key: coarse_rows},
                          coarse_selected=coarse_selected, bootstrap=bootstrap_row,
                          bootstrap_seed_audit=bootstrap_seed_audit, pool5=pool5,
                          selected=selected, development_only=True, capacity_policy=policy,
                          screen_performed=not no_scan, fine_mesh=fine_mesh, coarse_mesh=coarse_mesh)
            dump(out/'result.json', result)
            return 0 if not selected['all_target']['failed'] else 1

        # Legacy / auto / scan / none paths preserved bit-for-bit
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            if no_scan:
                assert len(cs)==1 and cs[0]['config']['num_wann']==info['target_count']
                rows=[]
                # The fixed branch has no development screen or error-based choice.
                mask=abs(ref-info['fermi_level'])<=2
                choices={metric:0 if not cs[0]['error'] and (metric=='all_target' or mask.any()) else None for metric in METRICS}
            else:
                rows = list(pool.map(screen,enumerate(cs)))
                choices = {metric:choose_error(rows,metric) for metric in METRICS}
            # Freeze configuration choices before fresh four-seed confirmation.
            dump(out/'choices.json',dict(indices=choices,candidate_ids={k:None if i is None else cs[i]['id'] for k,i in choices.items()},screen_sha256=digest(rows)))
            unique = {}; keys = {}
            for i in choices.values():
                if i is not None:
                    cfg = dict(cs[i]['config'],mlwf_seconds=eff_confirm_sec,mlwf_iterations=eff_confirm_iter)
                    key = digest(cfg); keys[i] = key; unique[key] = cfg
            tasks = [(k,c,s) for k,c in unique.items() for s in SEEDS]
            endpoints = list(pool.map(lambda t: (t[0],solve(t[1],out/'confirmation'/t[0]/str(t[2]),t[2],t[0])),tasks))
            confirmations = {k:[r for key,r in endpoints if key==k] for k in unique}
        selected = {}
        for metric,i in choices.items():
            if i is None:
                selected[metric] = dict(failed=True,reason='No valid candidate / no reference items')
                continue
            rr = confirmations[keys[i]]; si = choose_omega(rr)
            selected[metric] = dict(candidate_index=i,candidate_id=cs[i]['id'],
                failed=si is None,receipt=None if si is None else rr[si])
            if si is not None:
                # Selected path is directly consumable by bands/evaluate.
                (out/metric).symlink_to(Path(rr[si]['output'])/'model',target_is_directory=True)
        result = dict(screen=rows,confirmations=confirmations,selected=selected,development_only=True,
                      capacity_policy=policy,screen_performed=not no_scan)
        dump(out/'result.json',result)
        return 0 if not selected['all_target']['failed'] else 1
    finally:
        for server in servers:
            if not server.log.closed:
                server.close()
