"""Prepare baseline input character only, with no candidates, recipes or blind access."""
from common import *
from space import limits

for m in ['ZrS2','GaS']:
    meta=BASE/'metadata'/m
    meta.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();server=Server(m,meta/'server');ready=server.ready;server.close()
    for seed in SEARCH:
        out=BASE/'runs'/m/str(seed);out.mkdir(parents=True,exist_ok=False)
        dump(out/'shared.json',dict(ready=ready,space=limits(m,ready),
            seconds=time.monotonic()-start,summary_sha256=sha(HERE/'SUMMARY.md'),
            registration_sha256=sha(HERE/'configs/registration.json')))
    dump(meta/'complete.json',dict(material=m,seconds=time.monotonic()-start))
