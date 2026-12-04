"""Submit twelve batches of 24 independent single-core fits."""
import itertools
from pathlib import Path
import subprocess

template = Path('e1c.pbs').read_text().replace('E1cFit', 'E1dFit').replace(
    'material arm extra shell weight seed mu', 'material extra shell weight seed mu epsilon').replace(
    'e1c_fit.py "$material" "$arm"', 'e1d_fit.py "$material"').replace('"$mu" &', '"$mu" "$epsilon" &')
for material, shell, extra in itertools.product(('GaN', 'graphene'), (1, 2), (0, 2, 4)):
    prefix = f'{material}-{shell}-{extra}'
    receipt = Path(prefix+'.job')
    if receipt.exists():
        continue
    manifest = Path(prefix+'.txt')
    manifest.write_text(''.join(f'{material} {extra} {shell} {w} {s} {mu} {eps}\n'
                                for w, s, mu, eps in itertools.product((1, 4), range(3), (1, 10), (.0001, .001))))
    script = Path(prefix+'.pbs')
    script.write_text(template.replace('$MANIFEST', manifest.name))
    job = subprocess.check_output(['qsub', str(script)], text=True).strip()
    receipt.write_text(job+'\n')
    print(prefix, job, flush=True)
