"""Launch the preregistered E2 grid from the w003 batch directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PRIMARY = ('BP', 'hBN', 'MoS2')
BROAD = ('AlN', 'SnS2', 'MgCl2', 'ZrS2', 'WS2', 'MoSe2', 'InSe', 'GaS')
ARMS = {'frozen': (0.1, 1000), 'no_period': (0.1, 0), 'mu0': (0., 1000), 'mu1': (1., 1000)}


def capacity(material):
    src = Path(os.environ['AW_DATA'])/'l7-dual-36mat-20261201/runs'/material
    n = json.loads((src/'run.json').read_text())['target_count']
    nw = json.loads((src/'all_target/scdm_config.json').read_text())['num_wann']
    if nw < n:
        raise ValueError(f'{material}: B0 has fewer orbitals than targets')
    return n, nw


def grid(group, material, shell):
    n, nw = capacity(material)
    offsets = (0, 2) if group == 'a' else (0,)
    arms = list(ARMS)[1:] if group == 'c' else ['frozen']
    for offset, seed, arm in product(offsets, range(8 if group == 'a' else 3), arms):
        yield material, shell, nw-n+offset, seed, arm


def run_fit(task, cwd, preflight=False):
    material, shell, extra, seed, arm = task
    warm = cwd/'warm'
    warm.mkdir(exist_ok=True)
    key = f'{material}-main-{extra}-{shell}-4-{seed}-1.0-fidelity'
    folder = warm/'fits'/key
    with (warm/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = folder/('initial.npz' if preflight else 'result.json')
        if not ready.exists() or not (folder/'model.npz').exists():
            cmd = [sys.executable, ROOT/'e1c_fit.py', material, 'main', extra, shell, 4, seed,
                   '1.0', '--stage', 'fidelity']
            if preflight:
                cmd.append('--check-only')
            with (warm/(key+'.log')).open('a') as log:
                subprocess.run(list(map(str, cmd)), cwd=warm, stdout=log, check=True)
            if preflight:
                (folder/'model.npz').symlink_to('initial.npz')
    mu, interval = ARMS[arm]
    cmd = [sys.executable, ROOT/'e1e_fit.py', material, extra, shell, 4, seed, mu,
           '--interval', interval, '--warm-dir', warm/'fits']
    if preflight:
        cmd.append('--check-only')
    subprocess.run(list(map(str, cmd)), cwd=cwd, check=True)


def batches(group):
    if group == 'a':
        for material, shell in product(PRIMARY, (1, 2)):
            yield (material,), (shell,)
    elif group == 'b':
        for start in (0, 4):
            yield BROAD[start:start+4], (1, 2)
    else:
        for material in PRIMARY:
            yield (material,), (1, 2)


def submit(group):
    for materials, shells in batches(group):
        key = f'E2{group}-' + '-'.join(materials) + '-' + ''.join(map(str, shells))
        receipt = Path(key+'.job')
        if receipt.exists():
            continue
        script = Path(key+'.pbs')
        script.write_text(f"""#!/bin/bash
#PBS -N E2{group}Fit
#PBS -q cmt
#PBS -l select=1:ncpus=24:mpiprocs=1:mem=88gb
#PBS -l walltime=08:00:00
#PBS -j oe
set -eu
cd "$PBS_O_WORKDIR"
status=".$PBS_JOBID.status"
echo "STARTED $(date -Is) $(hostname)" > "$status"
trap 'rc=$?; echo "EXITED $rc $(date -Is)" >> "$status"; exit "$rc"' EXIT
source ./e2-env.sh
"$AW_PYTHON" e2.py run {group} {','.join(materials)} {' '.join(map(str, shells))}
""")
        job = subprocess.check_output(['qsub', script], text=True).strip()
        receipt.write_text(job+'\n')
        print(key, job, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    launch = sub.add_parser('submit')
    launch.add_argument('group', choices='abc')
    launch.add_argument('--auto-b0', required=True, action='store_true')
    check = sub.add_parser('check')
    check.add_argument('--ablation', action='store_true')
    run = sub.add_parser('run')
    run.add_argument('group', choices=['a', 'b', 'c'])
    run.add_argument('material')
    run.add_argument('shells', nargs='+', type=int)
    args = parser.parse_args()
    if args.command == 'submit':
        submit(args.group)
    elif args.command == 'check':
        subprocess.run([sys.executable, ROOT/'test_e1e_reselection.py'], check=True)
        for material in (PRIMARY if args.ablation else PRIMARY + BROAD):
            n, nw = capacity(material)
            extras = [nw-n, nw-n+2] if material in PRIMARY and not args.ablation else [nw-n]
            for extra, shell in product(extras, (1, 2)):
                with tempfile.TemporaryDirectory() as tmp:
                    for arm in (list(ARMS)[1:] if args.ablation else ['frozen']):
                        run_fit((material, shell, extra, 0, arm), Path(tmp), preflight=True)
                print(material, nw, extra, shell, 'passed', flush=True)
    else:
        tasks = [t for material in args.material.split(',') for shell in args.shells
                 for t in grid(args.group, material, shell)]
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            list(pool.map(lambda t: run_fit(t, Path.cwd()), tasks))
