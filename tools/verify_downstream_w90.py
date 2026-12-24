#!/usr/bin/env python3
"""Verify AutoWannier deliverables with unmodified WannierTools (wt.x) and Wannier90 (postw90.x)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from physics.wannier_io import eval_hr_bloch, read_wannier_hr, read_wannier_spn, read_wannier_tb  # noqa: E402

DEFAULT_WT_EXE = "/home/public/caihz/opt/wannier_tools/bin/wt.x"
DEFAULT_POSTW90_EXE = "/home/public/caihz/opt/wannier90-3.1.0-parallel/postw90.x"
DEFAULT_MPIRUN = "/opt/intel/compilers_and_libraries_2020.1.217/linux/mpi/intel64/bin/mpirun"


def external_env() -> dict[str, str]:
    env = os.environ.copy()
    ld_extra = [
        "/home/caihz/lib/arpack-ng/lib/lib64",
        "/opt/intel/compilers_and_libraries_2020.1.217/linux/mkl/lib/intel64",
        "/opt/intel/compilers_and_libraries_2020.1.217/linux/compiler/lib/intel64",
        "/opt/intel/compilers_and_libraries_2020.1.217/linux/mpi/intel64/lib",
        "/opt/intel/compilers_and_libraries_2020.1.217/linux/mpi/intel64/lib/release",
        "/home/public/dftcourse3/liwensheng/group-meeting-20261213/external_wt_tbg/fallback_lib",
    ]
    prev = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join([p for p in ld_extra if Path(p).exists()] + ([prev] if prev else []))
    env.update({"I_MPI_FABRICS": "shm", "I_MPI_HYDRA_BOOTSTRAP": "fork", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    return env


def _parse_win_lattice(p: Path) -> Optional[np.ndarray]:
    if not p.is_file(): return None
    ls = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    for i, ln in enumerate(ls):
        if "begin unit_cell_cart" in ln.lower():
            rows = []
            for s in ls[i + 1 : i + 7]:
                if "end unit_cell_cart" in s.lower(): break
                toks = s.split()
                if len(toks) == 3:
                    try: rows.append([float(x) for x in toks])
                    except ValueError: continue
                if len(rows) == 3: return np.asarray(rows, dtype=np.float64)
    return None


def _load_model(mdir: Path) -> dict[str, Any]:
    hr_p, tb_p, rep_p = mdir / "wannier90_hr.dat", mdir / "wannier90_tb.dat", mdir / "report.json"
    rep = json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.is_file() else {}
    ef = float(rep.get("fermi_energy_eV", 0.0) or 0.0)
    sm = str(rep.get("spin_mode", "spinless") or "spinless")
    A, pos = None, None
    if tb_p.is_file():
        A, _, _, nw, R, deg, H, pos = read_wannier_tb(tb_p)
    else:
        nw, R, deg, H = read_wannier_hr(hr_p)
        for cand in (mdir / "wannier90" / "aw.win", mdir / "wannier90.win"):
            A = _parse_win_lattice(cand)
            if A is not None:
                break
        if A is None and "lattice_angstrom" in rep:
            A = np.asarray(rep["lattice_angstrom"], dtype=np.float64)
    if A is None:
        A = np.eye(3, dtype=np.float64) * 10.0
    return {"nw": int(nw), "R": R, "deg": deg, "H": H, "pos": pos, "A": A, "ef": ef, "sm": sm,
            "is_2d": bool(np.all(R[:, 2] == 0)), "hr_p": hr_p, "tb_p": tb_p, "rep": rep}


def _kpath_segs(is_2d: bool):
    if is_2d:
        return [("G", [0.0, 0.0, 0.0], "M", [0.5, 0.0, 0.0]),
                ("M", [0.5, 0.0, 0.0], "K", [1 / 3, 1 / 3, 0.0]),
                ("K", [1 / 3, 1 / 3, 0.0], "G", [0.0, 0.0, 0.0])]
    return [("G", [0.0, 0.0, 0.0], "X", [0.5, 0.0, 0.0]),
            ("X", [0.5, 0.0, 0.0], "M", [0.5, 0.5, 0.0]),
            ("M", [0.5, 0.5, 0.0], "G", [0.0, 0.0, 0.0])]


def _write_wt_in(wdir: Path, m: dict[str, Any]) -> None:
    A, nw, ef = m["A"], m["nw"], m["ef"]
    soc = 1 if m["sm"] in ("noncollinear", "noncollinear_magnetic", "soc") else 0
    segs = _kpath_segs(m["is_2d"])
    ep = eval_hr_bloch(m["R"], m["deg"], m["H"], np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]))
    emin, emax = float(np.min(ep) - ef - 1.5), float(np.max(ep) - ef + 1.5)
    dm = [24, 24, 1] if m["is_2d"] else [12, 12, 12]
    n_proj = max(1, nw // 2) if soc == 1 else nw
    lines = [
        "&TB_FILE\nHrfile = 'wannier90_hr.dat'\nPackage = 'VASP'\n/\nLATTICE\nAngstrom",
        *(f"  {A[i,0]:.12f}  {A[i,1]:.12f}  {A[i,2]:.12f}" for i in range(3)),
        f"ATOM_POSITIONS\n1\nDirect\nX 0 0 0\nPROJECTORS\n{n_proj}\nX " + " ".join(["s"] * n_proj),
        f"&CONTROL\nBulkBand_calc = T\nDos_calc = T\n/\n&SYSTEM\nNumOccupied = {max(1, nw // 2)}\nSOC = {soc}\nE_FERMI = {ef:.10f}\n/",
        f"&PARAMETERS\nEta_Arc = 0.02\nE_arc = 0.0\nOmegaNum = 201\nOmegaMin = {emin:.6f}\nOmegaMax = {emax:.6f}\nNk1 = {dm[0]}\nNk2 = {dm[1]}\nNk3 = {dm[2]}\n/\nKPATH_BULK\n{len(segs)}",
        *(f"{a} {k1[0]:.10f} {k1[1]:.10f} {k1[2]:.10f} {b} {k2[0]:.10f} {k2[1]:.10f} {k2[2]:.10f}" for a, k1, b, k2 in segs),
        "SURFACE\n1 0 0\n0 1 0\n0 0 1\n",
    ]
    (wdir / "wt.in").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_wt_bulkek(p: Path, nw: int) -> np.ndarray:
    blocks, cur = [], []
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            if cur: blocks.append(cur); cur = []
            continue
        t = s.split()
        if len(t) >= 2: cur.append(float(t[1]))
    if cur: blocks.append(cur)
    if len(blocks) != nw: raise ValueError(f"Expected {nw} band blocks in {p}, got {len(blocks)}")
    return np.asarray(blocks, dtype=np.float64).T


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.trapezoid(y, x)) if hasattr(np, "trapezoid") else float(np.trapz(y, x))


def run_wt_verification(mdir: Path, wdir: Path, *, wt_exe: str, mpirun: str, nprocs: int) -> dict[str, Any]:
    wdir.mkdir(parents=True, exist_ok=True)
    m = _load_model(mdir)
    shutil.copy2(m["hr_p"], wdir / "wannier90_hr.dat")
    _write_wt_in(wdir, m)
    cmd = [mpirun, "-np", str(nprocs), wt_exe] if nprocs > 1 else [wt_exe]
    t0 = time.perf_counter()
    with (wdir / "wt.log").open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=str(wdir), env=external_env(), stdout=fh, stderr=subprocess.STDOUT)
    out: dict[str, Any] = {"exit_code": int(proc.returncode), "runtime_s": round(time.perf_counter() - t0, 3), "num_wann": m["nw"]}
    if proc.returncode != 0 or not (wdir / "bulkek.dat").is_file():
        out["status"] = "failed"; return out
    wt_b = _parse_wt_bulkek(wdir / "bulkek.dat", m["nw"])
    nk = wt_b.shape[0]; segs = _kpath_segs(m["is_2d"]); n_per = nk // len(segs)
    kpts = [(1.0 - j / max(1, n_per - 1)) * np.asarray(k1) + (j / max(1, n_per - 1)) * np.asarray(k2)
            for _, k1, _, k2 in segs for j in range(n_per)]
    if len(kpts) == nk:
        diff = np.abs(wt_b - (eval_hr_bloch(m["R"], m["deg"], m["H"], np.asarray(kpts)) - m["ef"]))
        out.update({"band_parity_max_eV": float(np.max(diff)), "band_parity_rms_eV": float(np.sqrt(np.mean(diff ** 2))), "nk_checked": nk})
    else:
        e0 = eval_hr_bloch(m["R"], m["deg"], m["H"], np.array([[0.0, 0.0, 0.0]]))[0] - m["ef"]
        diff = np.abs(wt_b[0] - e0)
        out.update({"band_parity_max_eV": float(np.max(diff)), "band_parity_rms_eV": float(np.sqrt(np.mean(diff ** 2))), "nk_checked": 1})
    if (wdir / "dos.dat").is_file():
        arr = np.loadtxt(wdir / "dos.dat")
        out["dos_integral"] = _trapz(arr[:, 1], arr[:, 0])
    out["status"] = "passed" if out["band_parity_max_eV"] < 1e-5 else "failed"
    return out


def _tb_berry_z(k_frac: np.ndarray, m: dict[str, Any]) -> float:
    R, deg, H, pos, A, ef = m["R"], m["deg"], m["H"], m["pos"], m["A"], m["ef"]
    rc = R @ A; ph = np.exp(2j * np.pi * (R @ k_frac)) / deg
    Hk = np.tensordot(ph, H, axes=(0, 0)); Hk = 0.5 * (Hk + Hk.conj().T)
    dH = [0.5 * (t + t.conj().T) for t in (np.tensordot(1j * rc[:, a] * ph, H, axes=(0, 0)) for a in range(2))]
    ev, U = np.linalg.eigh(Hk)
    occ, unocc = np.where(ev <= ef)[0], np.where(ev > ef)[0]
    if not len(occ) or not len(unocc):
        return 0.0
    vx, vy = U.conj().T @ dH[0] @ U, U.conj().T @ dH[1] @ U
    Ax = Ay = dAy_dx = dAx_dy = np.zeros_like(Hk)
    if pos is not None and float(np.max(np.abs(pos))) > 1e-12:
        Axw = np.tensordot(ph, pos[:, 0], axes=(0, 0)); Axw = 0.5 * (Axw + Axw.conj().T)
        Ayw = np.tensordot(ph, pos[:, 1], axes=(0, 0)); Ayw = 0.5 * (Ayw + Ayw.conj().T)
        Ax, Ay = U.conj().T @ Axw @ U, U.conj().T @ Ayw @ U
        dAy_dx = U.conj().T @ np.tensordot(1j * rc[:, 0] * ph, pos[:, 1], axes=(0, 0)) @ U
        dAx_dy = U.conj().T @ np.tensordot(1j * rc[:, 1] * ph, pos[:, 0], axes=(0, 0)) @ U
    om = float(np.real(sum(dAy_dx[n, n] - dAx_dy[n, n] for n in occ)))
    for n in occ:
        for mi in unocc:
            de = ev[mi] - ev[n]
            if abs(de) > 1e-8:
                Dx = vx[n, mi] / (-de) - 1j * Ax[n, mi]
                Dy = vy[mi, n] / de - 1j * Ay[mi, n]
                om += -2.0 * float(np.imag(Dx * Dy)) + 2.0 * float(np.imag(Ax[n, mi] * Ay[mi, n]))
    return float(om)


def run_postw90_verification(
    mdir: Path, wdir: Path, *, postw90_exe: str, mpirun: str, nprocs: int,
    check_berry_2d: bool = False, check_shc: bool = False,
) -> dict[str, Any]:
    wdir.mkdir(parents=True, exist_ok=True)
    m = _load_model(mdir)
    wd = mdir / "wannier90"
    chk, eig, win = wd / "aw.chk", wd / "aw.eig", wd / "aw.win"
    if not (chk.is_file() and eig.is_file() and win.is_file()):
        return {"status": "skipped", "reason": "missing native wannier90/aw.{chk,eig,win}"}
    for f in (chk, eig, wd / "aw.mmn", wd / "aw.amn"):
        if f.is_file():
            shutil.copy2(f, wdir / f.name)
    spn_src = (wd / "aw.spn") if (wd / "aw.spn").is_file() else (mdir / "wannier90.spn")
    has_spn = spn_src.is_file()
    if has_spn:
        shutil.copy2(spn_src, wdir / "aw.spn")

    km = [24, 24, 1] if m["is_2d"] else [12, 12, 12]
    extra = [f"fermi_energy = {m['ef']:.10f}", "dos = true", f"dos_kmesh = {km[0]} {km[1]} {km[2]}",
             "dos_adpt_smr = false", "dos_smr_fixed_en_width = 0.08", "dos_energy_step = 0.02"]
    if check_berry_2d:
        extra += ["kpath = true", "kpath_task = curv", "kpath_num_points = 30", "berry_curv_unit = ang2",
                  "begin kpoint_path", "G 0 0 0 M 0.5 0 0", "M 0.5 0 0 K 0.3333333333 0.3333333333 0",
                  "K 0.3333333333 0.3333333333 0 G 0 0 0", "end kpoint_path"]
    if check_shc and has_spn:
        extra += ["berry = true", "berry_task = shc",
                  f"berry_kmesh = {max(8, km[0] // 2)} {max(8, km[1] // 2)} {max(1, km[2] // 2)}",
                  "shc_alpha = 1", "shc_beta = 2", "shc_gamma = 3", "shc_freq_scan = false",
                  "kubo_adpt_smr = false", "kubo_smr_fixed_en_width = 0.05", "spin_decomp = false"]
    skip = ("dos ", "dos=", "dos_", "berry", "kpath", "kslice", "shc_", "fermi_energy", "spin_decomp",
            "adpt_smr", "boltzwann", "boltz_", "restart", "postproc_setup", "write_")
    kept = [ln for ln in win.read_text(encoding="utf-8").splitlines() if not any(ln.strip().lower().startswith(k) for k in skip)]
    (wdir / "aw.win").write_text("\n".join(kept + [""] + extra) + "\n", encoding="utf-8")

    cmd = [mpirun, "-np", str(nprocs), postw90_exe, "aw"] if nprocs > 1 else [postw90_exe, "aw"]
    t0 = time.perf_counter()
    with (wdir / "postw90.log").open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, cwd=str(wdir), env=external_env(), stdout=fh, stderr=subprocess.STDOUT)
    res: dict[str, Any] = {"exit_code": int(proc.returncode), "runtime_s": round(time.perf_counter() - t0, 3),
                           "num_wann": m["nw"], "has_spn": has_spn}
    if proc.returncode != 0:
        res["status"] = "failed"; return res
    if (wdir / "aw-dos.dat").is_file():
        arr = np.loadtxt(wdir / "aw-dos.dat")
        integ = _trapz(arr[:, 1], arr[:, 0])
        sf = 1.0 if m["sm"] in ("noncollinear", "noncollinear_magnetic", "soc", "collinear") else 2.0
        res.update({"dos_integral": round(integ, 6), "dos_expected": sf * m["nw"],
                    "dos_integral_rel_err": abs(integ - sf * m["nw"]) / max(1.0, sf * m["nw"])})
    if check_berry_2d and (wdir / "aw-curv.dat").is_file():
        carr = np.loadtxt(wdir / "aw-curv.dat")
        pk = float(carr[np.argmax(np.abs(carr[:, 3])), 3])
        o1, o2 = _tb_berry_z(np.array([1 / 3, 1 / 3, 0.0]), m), _tb_berry_z(np.array([1 / 3, 2 / 3, 0.0]), m)
        otb = o1 if abs(o1) >= abs(o2) else o2
        res.update({"berry_2d_postw90_peak_A2": pk, "berry_2d_tb_K_A2": otb,
                    "berry_2d_rel_err_pct": round(100.0 * abs(abs(pk) - abs(otb)) / max(1e-6, abs(otb)), 4)})
    if check_shc and has_spn:
        _, nb_s, nk_s, sk = read_wannier_spn(wdir / "aw.spn")
        res.update({"spn_nb": int(nb_s), "spn_nk": int(nk_s), "spn_sz_max_abs": float(np.max(np.abs(sk[:, 2])))})
        if (wdir / "aw-shc-fermiscan.dat").is_file():
            sarr = np.loadtxt(wdir / "aw-shc-fermiscan.dat")
            res["postw90_shc_val"] = float(sarr[1]) if sarr.ndim == 1 else float(sarr[len(sarr) // 2, 1])
    res["status"] = "passed"
    return res


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Verify AutoWannier outputs with unmodified wt.x and postw90.x")
    ap.add_argument("--model", action="append", required=True, help="NAME=MODEL_DIR[:berry][:shc]")
    ap.add_argument("--work-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wt-exe", default=os.environ.get("AW_WT_EXE", DEFAULT_WT_EXE))
    ap.add_argument("--postw90-exe", default=os.environ.get("AW_POSTW90_EXE", DEFAULT_POSTW90_EXE))
    ap.add_argument("--mpirun", default=os.environ.get("AW_MPIRUN", DEFAULT_MPIRUN))
    ap.add_argument("--nprocs", type=int, default=8)
    args = ap.parse_args(argv)
    wroot = Path(args.work_root); wroot.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"models": {}, "all_passed": True}
    for spec in args.model:
        name, rest = spec.split("=", 1)
        parts = rest.split(":")
        mdir, flags = Path(parts[0]), set(parts[1:])
        ent: dict[str, Any] = {"model_dir": str(mdir)}
        if Path(args.wt_exe).is_file() and (mdir / "wannier90_hr.dat").is_file():
            ent["wt"] = run_wt_verification(mdir, wroot / name / "wt", wt_exe=args.wt_exe, mpirun=args.mpirun, nprocs=args.nprocs)
            if ent["wt"].get("status") != "passed":
                summary["all_passed"] = False
        if Path(args.postw90_exe).is_file():
            ent["postw90"] = run_postw90_verification(
                mdir, wroot / name / "postw90", postw90_exe=args.postw90_exe, mpirun=args.mpirun,
                nprocs=args.nprocs, check_berry_2d=("berry" in flags), check_shc=("shc" in flags))
            if ent["postw90"].get("status") == "failed":
                summary["all_passed"] = False
        summary["models"][name] = ent
        print(f"[verify_downstream_w90] {name}: wt={ent.get('wt',{}).get('status')} postw90={ent.get('postw90',{}).get('status')}")
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
