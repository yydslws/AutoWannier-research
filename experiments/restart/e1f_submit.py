"""Instantiate one PBS script per GaN shell and orbital count."""
from itertools import product
from pathlib import Path
from subprocess import check_output

template = Path('e1f.pbs').read_text()
for shell, extra in product((1, 2), (2, 4)):
    script = Path(f'GaN-{shell}-{extra}.pbs')
    receipt = script.with_suffix('.job')
    if receipt.exists():
        continue
    script.write_text(template.replace('SHELL_VALUE', str(shell)).replace('EXTRA_VALUE', str(extra)))
    job = check_output(['qsub', str(script)], text=True).strip()
    receipt.write_text(job + '\n')
    print(script, job, flush=True)
