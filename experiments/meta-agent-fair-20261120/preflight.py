"""One common-baseline CLI smoke test; no search, API call, tuning or blind access."""
from common import *
out=BASE.parent/('fair-preflight-20261120'+('-'+sys.argv[1] if len(sys.argv)>1 else ''))
out.mkdir(parents=True,exist_ok=False)
cfg=short_config(registration('ZrS2')['config'],2,1)
cfg.update(scdm_entanglement='mixture',scdm_weight_mix=.9999,mlwf_initial_global_seed=INIT[0])
dump(out/'config.json',cfg)
start=time.monotonic()
with (out/'solve.log').open('w') as log:
    r=subprocess.run([os.environ['AW_JULIA'],'--project='+str(ROOT),str(HERE/'timed-solve.jl'),
        '--config',str(out/'config.json'),'--deeph_dir',registration('ZrS2')['inputs'],
        '--scdm_dir',str(out)],stdout=log,stderr=subprocess.STDOUT,timeout=1800,
        env=dict(os.environ,AW_TIMING_FILE=str(out/'timing.json')))
assert r.returncode==0,(out/'solve.log').read_text()[-3000:]
report=json.loads((out/'disentangle-report.json').read_text());endpoint(report)
timing=json.loads((out/'timing.json').read_text());assert timing['status']=='success'
phases={p['name'] for p in timing['phases']}
assert {'module_loading','input_io_and_assembly','preparation','scdm_construction','mlwf','output_io'}<=phases
assert all(p['wall_seconds']>=0 and p['compile_seconds_inclusive']>=0 for p in timing['phases'])
normalized=json.loads((out/'structured-config.json').read_text())
assert normalized['scdm_entanglement']=='mixture' and normalized['scdm_weight_mix']==.9999
dump(out/'complete.json',dict(passed=True,seconds=time.monotonic()-start,phases=sorted(phases),
    mixture_public_entry=True,not_a_search_or_scientific_comparison=True))
print('End-to-end mixture and phase timing preflight passed')
