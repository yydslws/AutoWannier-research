"""Thread benchmark: one fixed candidate, fixed iteration caps, old vs new solver code.
usage: bench.py CODE PRE CONFIG OUT ITERS"""
import json, os, sys, time
from pathlib import Path
code, pre, cfgp, out, iters = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, code)
from workflow.run import Server
cfg = json.load(open(cfgp))
cfg.update(mlwf_seconds=1e8, subspace_opt_seconds=1e8, subspace_opt_post_mlwf_seconds=1e8,
           mlwf_initial_global_seed=cfg.get("mlwf_initial_global_seed") or 2026112211, pre_joint_out=str(out / "l6" / "model"))
out.mkdir(parents=True, exist_ok=True)
json.dump(cfg, open(out / "config.json", "w"), indent=1)
t = time.monotonic(); s = Server(pre, out / "config.json", os.environ["AW_JULIA"], out / "solver.log"); t_start = time.monotonic() - t
t = time.monotonic(); ans = s.invoke(cfg, out / "model", timeout=86000); t_solve = time.monotonic() - t
s.close()
keys = ("Omega", "MLWF_iterations_actual", "MLWF_seconds", "subspace_opt_iterations", "subspace_opt_seconds",
        "post_mlwf_iterations", "post_mlwf_seconds", "orthonormality_error", "Omega_I_final")
r = ans.get("report") or {}
res = dict(code=code, threads=dict(julia=os.environ.get("JULIA_NUM_THREADS"), blas=os.environ.get("OPENBLAS_NUM_THREADS"),
           aw_blas=os.environ.get("AW_BLAS_THREADS")), success=ans["success"], error=ans.get("error"),
           start_s=t_start, solve_s=t_solve, report=r)
json.dump(res, open(out / "bench.json", "w"), indent=1); print(json.dumps(res))
