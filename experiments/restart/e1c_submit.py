"""Prepare 12 single-node E1c jobs after manual review of the smoke result."""
import itertools
import json
import subprocess
from pathlib import Path


def main():
    smoke = Path('fits/GaN-main-0-2-1-0-1.0-warm/result.json')
    if not smoke.exists():
        raise SystemExit('Missing smoke result')
    template = Path('e1c.pbs').read_text()
    for material, (arm, mu), shell in itertools.product(
            ['GaN', 'graphene'], [('main', .1), ('main', 1.), ('control', 0.)], [1, 2]):
        group = f'{material}-{arm}-{mu}-{shell}'
        jobs = Path(group+'.jobs')
        attempts = jobs.read_text().splitlines() if jobs.exists() else []
        if attempts:
            last = subprocess.run(['qstat', '-xf', attempts[-1]], capture_output=True, text=True)
            if last.returncode or 'job_state = F' not in last.stdout:
                raise SystemExit('Verify previous job before retry: '+attempts[-1])
        lines = []
        for extra, weight, seed in itertools.product([0, 2, 4], [1, 4], range(3)):
            args = [material, arm, extra, shell, weight, seed, mu]
            stage = 'warm' if arm == 'main' else 'control'
            result = Path('fits')/'-'.join(map(str, [*args, stage]))/'result.json'
            if not result.exists():
                lines.append(' '.join(map(str, args)))
        if not lines:
            continue
        if len(attempts)>=3:
            raise SystemExit('Three-hour allocation reached for '+group)
        manifest = group+f'-{len(attempts)+1}.txt'
        Path(manifest).write_text('\n'.join(lines)+'\n')
        script = Path(manifest+'.pbs')
        script.write_text(template.replace('$MANIFEST', manifest))
        job = subprocess.check_output(['qsub', str(script)], text=True).strip()
        with jobs.open('a') as f:
            print(job, file=f)
        print(json.dumps(dict(job=job, group=group, fits=len(lines))), flush=True)


if __name__ == '__main__':
    main()
