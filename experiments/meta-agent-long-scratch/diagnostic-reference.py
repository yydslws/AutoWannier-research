"""Post-blind timeout investigation; never replaces registered receipts or scores."""
from common import *
import concurrent.futures

DEST = BASE / 'timeout-investigation'
ARCHIVE = BASE / 'code/5b6b5cf4bcd591d48bcb249c574baa00810e83dc'

def replay(seed):
    original = BASE / 'reference/ZrS2' / f'init-{seed}'
    cfg = json.loads((original / 'config.json').read_text())
    out = DEST / f'init-{seed}'
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'config.json', cfg)
    assert sha(out / 'config.json') == sha(original / 'config.json')
    start = time.monotonic()
    with (out / 'solve.log').open('w') as log:
        try:
            rc = subprocess.run([
                os.environ['AW_JULIA'], '--project=' + str(ARCHIVE),
                str(ARCHIVE / 'sparse_calc_scdm_frozen_band.jl'),
                '--config', str(out / 'config.json'),
                '--deeph_dir', registration('ZrS2')['inputs'],
                '--scdm_dir', str(out),
            ], stdout=log, stderr=subprocess.STDOUT, timeout=1200).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    receipt = dict(seed=seed, failed=rc != 0, returncode=rc,
                   seconds=time.monotonic() - start, process_timeout=1200,
                   mlwf_limit=cfg['mlwf_seconds'], original=str(original),
                   config_sha256=sha(out / 'config.json'),
                   code_commit=ARCHIVE.name, post_blind_diagnostic=True)
    if rc == 0:
        report = json.loads((out / 'disentangle-report.json').read_text())
        endpoint(report)
        _, q, ref = development('ZrS2')
        receipt.update(metrics=evaluate(out, q, ref, cfg),
                       gradient=report['MLWF_projected_gradient_inf'],
                       converged=report['MLWF_converged'],
                       MLWF_seconds=report['MLWF_seconds'],
                       stop=report['MLWF_stop_reason'])
    dump(out / 'receipt.json', receipt)
    return receipt

if __name__ == '__main__':
    DEST.mkdir(parents=True, exist_ok=False)
    dump(DEST / 'PLAN.json', dict(
        reason='Separate process timeout from initialization-dependent convergence',
        seeds=[2026111911, 2026111913], mlwf_seconds=600, process_timeout=1200,
        fixed_config_and_archived_solver=True, no_blind_access=True,
        replaces_formal_results=False))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(replay, [2026111911, 2026111913]))
    dump(DEST / 'complete.json', dict(receipts=receipts))
