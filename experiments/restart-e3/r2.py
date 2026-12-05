"""Batch launcher and preflight checker for R2 (pilot, dev8, e3a, e3b)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile

from r2_core import capacity

ROOT = Path(__file__).resolve().parent
DEV8 = ("GaN", "graphene", "BP", "hBN", "MoS2", "WS2", "GaS", "InSe")
E3A = ("WSe2", "MoTe2", "PtS2", "GeS", "ZnO", "NbSe2")
E3B = (
    "GaSe", "GaTe", "HfS2", "HfSe2", "InS", "InTe", "MgOH2", "Nb2CO2",
    "PtSe2", "Sb2S3", "SnSe2", "Ti2CO2", "TiS2", "ZnPS3", "ZrNCl", "ZrSe2", "ZrTe2",
)
# Longest-processing-time-first submit order (heaviest materials start in wave 1 alongside E3A)
E3B_SUBMIT_ORDER = (
    "ZnPS3", "ZrNCl", "Sb2S3", "GaTe", "InTe", "InS", "GaSe", "Nb2CO2",
    "Ti2CO2", "ZrTe2", "HfS2", "HfSe2", "PtSe2", "ZrSe2", "SnSe2", "TiS2", "MgOH2",
)
MUS = (0.0, 0.1)


def run_task(task, cwd, lam_sc, guard_mode="active", out_sub="fits", preflight=False):
    material, shell, extra, seed, mu = task
    warm_root = cwd / "warm"
    warm_root.mkdir(exist_ok=True)
    warm_key = f"{material}-warm-{extra}-{shell}-{seed}"
    warm_folder = warm_root / "fits" / warm_key
    with (warm_root / (warm_key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = warm_folder / ("initial.npz" if preflight else "result.json")
        if not ready.exists() or (not preflight and not (warm_folder / "model.npz").exists()):
            cmd = [
                sys.executable, str(ROOT / "r2_warm.py"),
                material, str(extra), str(shell), str(seed),
                "--out-dir", str(warm_root / "fits"),
            ]
            if preflight:
                cmd.append("--check-only")
            with (warm_root / (warm_key + ".log")).open("a") as log:
                subprocess.run(cmd, cwd=cwd, stdout=log, check=True)
    cmd = [
        sys.executable, str(ROOT / "r2_fit.py"),
        material, str(extra), str(shell), "4", str(seed), str(mu),
        "--lam-sc", str(lam_sc),
        "--interval", "1000",
        "--guard-mode", guard_mode,
        "--warm-dir", str(warm_root / "fits"),
        "--out-dir", str(cwd / out_sub),
    ]
    if preflight:
        cmd.append("--check-only")
    subprocess.run(cmd, cwd=cwd, check=True)


def tasks_for(materials, shells, seeds=(0, 1, 2), mus=MUS):
    out = []
    for m in materials:
        n, _, nw = capacity(m)
        extra = nw - n
        for sh, seed, mu in product(shells, seeds, mus):
            out.append((m, sh, extra, seed, mu))
    return out


def submit_pbs(name, job_key, run_cmd, walltime="08:00:00", ncpus=24):
    receipt = ROOT / f"{job_key}.job"
    if receipt.exists():
        print(f"SKIP {job_key} (already submitted: {receipt.read_text().strip()})", flush=True)
        return receipt.read_text().strip()
    script = ROOT / f"{job_key}.pbs"
    script.write_text(f"""#!/bin/bash
#PBS -N {name}
#PBS -q cmt
#PBS -l select=1:ncpus={ncpus}:mpiprocs=1:mem=88gb
#PBS -l walltime={walltime}
#PBS -j oe
set -eu
cd "$PBS_O_WORKDIR"
status=".$PBS_JOBID.status"
echo "STARTED $(date -Is) $(hostname)" > "$status"
trap 'rc=$?; echo "EXITED $rc $(date -Is)" >> "$status"; exit "$rc"' EXIT
source ./r2-env.sh
{run_cmd}
""")
    job = subprocess.check_output(["qsub", str(script)], cwd=ROOT, text=True).strip()
    receipt.write_text(job + "\n")
    print(job_key, job, flush=True)
    return job


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pilot = sub.add_parser("run-pilot")
    p_pilot.add_argument("--guard-mode", default="active")

    p_sub_pilot = sub.add_parser("submit-pilot")
    p_sub_pilot.add_argument("--guard-mode", default="active")

    p_check = sub.add_parser("check")
    p_check.add_argument("group", choices=("dev8", "e3a", "e3b"))
    p_check.add_argument("--lam-sc", type=float, required=True)
    p_check.add_argument("--guard-mode", default="active")

    p_run = sub.add_parser("run")
    p_run.add_argument("materials")
    p_run.add_argument("shells", nargs="+", type=int)
    p_run.add_argument("--lam-sc", type=float, required=True)
    p_run.add_argument("--guard-mode", default="active")
    p_run.add_argument("--out-sub", default="fits")

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("group", choices=("dev8", "e3a", "e3b"))
    p_sub.add_argument("--lam-sc", type=float, required=True)
    p_sub.add_argument("--guard-mode", default="active")

    args = parser.parse_args()
    if args.cmd == "run-pilot":
        pilot_specs = []
        for mat, sh in [("GaN", 2), ("InSe", 1)]:
            n, _, nw = capacity(mat)
            extra = nw - n
            for lsc in (1.0, 10.0):
                pilot_specs.append(((mat, sh, extra, 0, 0.1), lsc))
        with ThreadPoolExecutor(max_workers=len(pilot_specs)) as pool:
            futs = [
                pool.submit(run_task, t, ROOT, lsc, args.guard_mode, "pilot_spec", False)
                for t, lsc in pilot_specs
            ]
            for f in futs:
                f.result()
    elif args.cmd == "submit-pilot":
        submit_pbs(
            "R2PilotS",
            "R2-pilot-spec",
            f'"$AW_PYTHON" r2.py run-pilot --guard-mode {args.guard_mode}',
            walltime="02:00:00",
        )
    elif args.cmd == "check":
        subprocess.run([sys.executable, "-m", "unittest", "-v", str(ROOT / "test_r2.py")], cwd=ROOT, check=True)
        mats = {"dev8": DEV8, "e3a": E3A, "e3b": E3B}[args.group]
        for m in mats:
            n, _, nw = capacity(m)
            extra = nw - n
            for sh in (1, 2):
                with tempfile.TemporaryDirectory() as tmp:
                    for mu in MUS:
                        run_task((m, sh, extra, 0, mu), Path(tmp), args.lam_sc, args.guard_mode, "fits", preflight=True)
                print(f"preflight {m:8s} nw={nw:2d} extra={extra:2d} sh{sh} PASSED", flush=True)
    elif args.cmd == "run":
        mats = args.materials.split(",")
        tasks = tasks_for(mats, args.shells)
        with ThreadPoolExecutor(max_workers=min(len(tasks), 24)) as pool:
            futs = [
                pool.submit(run_task, t, ROOT, args.lam_sc, args.guard_mode, args.out_sub, False)
                for t in tasks
            ]
            for f in futs:
                f.result()
    elif args.cmd == "submit":
        if args.group == "dev8":
            for mat in DEV8:
                key = f"R2dev-{mat}"
                cmd = f'"$AW_PYTHON" r2.py run {mat} 1 2 --lam-sc {args.lam_sc} --guard-mode {args.guard_mode} --out-sub fits'
                submit_pbs(f"R2D-{mat}", key, cmd, walltime="04:00:00")
        elif args.group == "e3a":
            for mat in E3A:
                key = f"R2e3a-{mat}"
                cmd = f'"$AW_PYTHON" r2.py run {mat} 1 2 --lam-sc {args.lam_sc} --guard-mode {args.guard_mode} --out-sub fits_e3a'
                submit_pbs(f"E3A-{mat}", key, cmd, walltime="12:00:00")
        elif args.group == "e3b":
            assert set(E3B_SUBMIT_ORDER) == set(E3B) and len(E3B_SUBMIT_ORDER) == len(E3B)
            for mat in E3B_SUBMIT_ORDER:
                key = f"R2e3b-{mat}"
                cmd = f'"$AW_PYTHON" r2.py run {mat} 1 2 --lam-sc {args.lam_sc} --guard-mode {args.guard_mode} --out-sub fits_e3b'
                submit_pbs(f"E3B-{mat}", key, cmd, walltime="24:00:00")


if __name__ == "__main__":
    main()
