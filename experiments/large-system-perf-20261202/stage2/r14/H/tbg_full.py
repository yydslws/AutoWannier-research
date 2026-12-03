"""Full single-candidate TBG run (same candidate/limits as tbg-13p17-20261201/profile) with dev-set errors.
usage: tbg_full.py CODE OUT STALL_WINDOW"""
import json, os, sys, time, resource
from pathlib import Path
code, out, win = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, code)
import numpy as np
from tools.evaluation import AO, Model
from workflow.selection import dump, metrics
from workflow.run import Server
T0 = Path('/home/public/dftcourse3/liwensheng/autowannier-data/tbg-13p17-20261201')
pre = T0 / 'preprocessed'; out.mkdir(parents=True, exist_ok=True)
info = json.load(open(T0 / 'profile' / 'info.json')); o, n = info['target_offset'], info['target_count']
dev = np.array(json.load(open(T0 / 'profile' / 'development224.json')))
cfg = json.load(open(T0 / 'profile' / 'config.json'))
cfg.update(pre_joint_out=str(out / 'l6' / 'model'))
if win > 0:
    cfg.update(mlwf_stall_window=win, mlwf_stall_rtol=1e-4, subspace_opt_stall_window=win, subspace_opt_stall_rtol=1e-4)
initial, joint, post = map(int, sys.argv[4:7])
cfg.update(mlwf_seconds=initial, subspace_opt_seconds=joint, subspace_opt_post_mlwf_seconds=post)
if initial == 0:
    cfg["mlwf_iterations"] = 0
if post == 0:
    cfg["subspace_opt_post_mlwf"] = False
if len(sys.argv) > 7:
    cfg["mlwf_initial_global_seed"] = int(sys.argv[7])
cfg.pop('mlwf_initial_global_seed')
dump(out / 'config.json', cfg)
ao = AO(pre); ref = ao.bands(dev)[:, o:o + n]
t = time.monotonic(); s = Server(pre, out / 'config.json', os.environ['AW_JULIA'], out / 'solver.log'); t_start = time.monotonic() - t
t = time.monotonic(); ans = s.invoke(cfg, out / 'l7' / 'model', timeout=20000); t_solve = time.monotonic() - t
s.close()
res = dict(code=code, stall_window=win, start_s=t_start, solve_s=t_solve, success=ans['success'], error=ans.get('error'),
           peak_rss_GB_children=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6)
if ans['success']:
    r = ans['report']
    res['report'] = {k: r.get(k) for k in ('Omega', 'Omega_I_final', 'MLWF_stop_reason', 'MLWF_iterations_actual', 'MLWF_seconds',
        'subspace_opt_iterations', 'subspace_opt_seconds', 'subspace_opt_stop_reason', 'post_mlwf_iterations',
        'post_mlwf_seconds', 'post_mlwf_stop_reason', 'orthonormality_error')}
    for name in ('l6', 'l7'):
        d = out / name / 'model'
        if (d / 'H_k_wann.h5').exists():
            res[name.upper() + '_development'] = metrics(ref, Model(d, mesh=[6, 6, 1]).bands(dev)[:, :n], ao.ef)
dump(out / 'result.json', res); print(json.dumps(res, indent=1))
